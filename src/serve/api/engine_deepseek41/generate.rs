//! Serial Flash-1017 generation. E5 owns the slot and its exact token ledger;
//! E8 owns every sampling and grammar transition, including forced closes.

mod output;

use std::sync::atomic::AtomicU64;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use mlx_native::MlxBuffer;
use tokio::sync::mpsc;

use super::Deepseek41LoadedModel;
use crate::core::deepseek_v41_encoding::{EncodeOptions, ThinkingMode};
use crate::inference::models::deepseek4::cache::flash1017::prefix::Prefill;
use crate::serve::api::engine::{
    is_fatal_command_buffer_error, serial_stream_client_closed, slot_stream_stats,
    supervised_gpu_call, GenerationResult, SamplingParams, SerialStreamEnd, SerialStreamResult,
};
use crate::serve::api::engine_deepseek4::sampling::{
    decode_token_limit, flash1017::Flash1017Sampler,
};
use crate::serve::api::engine_supervisor::EngineSupervisor;
use crate::serve::api::handlers::choice_logprobs;
use crate::serve::api::registry::{ModelRegistration, DEEPSEEK41};
use crate::serve::api::sse::GenerationEvent;
use crate::serve::api::token_text::TokenTextDecoder;
use output::Output;

fn check_client(events: Option<&mpsc::Sender<GenerationEvent>>) -> Result<()> {
    ensure!(
        !events.is_some_and(mpsc::Sender::is_closed),
        "DeepSeek-V4.1 SSE client disconnected"
    );
    Ok(())
}

impl Deepseek41LoadedModel {
    fn context_limit(&self) -> usize {
        self.context_length
            .unwrap_or(self.cfg.max_position_embeddings as usize)
    }

    fn prefill(
        &mut self,
        prompt: &[u32],
        options: &EncodeOptions,
        events: Option<&mpsc::Sender<GenerationEvent>>,
        supervisor: &EngineSupervisor,
    ) -> Result<Prefill> {
        // Bound each GPU transaction, not the sum of all prompt chunks. E5
        // revokes the old turn before writing and publishes only a full prompt.
        self.session.prefill_with(prompt, options, None, |model, chunk| {
            check_client(events)?;
            supervised_gpu_call(supervisor, "deepseek41_prefill", || model.forward(chunk))
        })
    }

    pub(in crate::serve::api) fn warmup(&mut self, supervisor: &EngineSupervisor) -> Result<()> {
        let eos = *self
            .eos_token_ids
            .first()
            .context("DeepSeek-V4.1 warmup requires an EOS token")?;
        let context = self.context_limit();
        let prompt = [eos; 64];
        let rows = prompt.len().min(context.saturating_sub(1).max(1));
        self.prefill(
            &prompt[..rows],
            &EncodeOptions::new(ThinkingMode::Chat),
            None,
            supervisor,
        )
        .context("warm DeepSeek-V4.1 matrix prefill and output head")?;
        if rows < context {
            supervised_gpu_call(supervisor, "deepseek41_warmup_decode", || {
                self.session.commit_token(eos)
            })?;
        }
        // Neither a live suffix nor a recovery anchor from this synthetic
        // transaction may contribute to a user's cached-token count.
        self.session.reset().context("reset DeepSeek-V4.1 after warmup")
    }
}

/// The prompt tail may contain several rows. G4 finishes the graph before
/// returning this owned F32 projection, so E8 can mask its final row in place.
fn next_row(logits: &mut MlxBuffer, vocab: usize) -> Result<&mut [f32]> {
    ensure!(
        matches!(logits.shape(), [_, width] if *width == vocab),
        "DeepSeek-V4.1 expected a {vocab}-wide logits matrix, got {:?}",
        logits.shape()
    );
    logits
        .as_logical_mut_slice::<f32>()?
        .rchunks_exact_mut(vocab)
        .next()
        .context("empty DeepSeek-V4.1 logits matrix")
}

fn generate(
    loaded: &mut Deepseek41LoadedModel,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    registration: Option<&ModelRegistration>,
    events: Option<&mpsc::Sender<GenerationEvent>>,
    supervisor: &EngineSupervisor,
) -> Result<GenerationResult> {
    check_client(events)?;
    ensure!(params.max_tokens > 0, "DeepSeek-V4.1 requires max_tokens > 0");
    ensure!(
        params.vision_fingerprint.is_none(),
        "DeepSeek-V4.1 supports text only"
    );
    let chat = EncodeOptions::new(ThinkingMode::Chat);
    let (options, registration) = match &params.v41_options {
        Some(options) => {
            ensure!(
                registration == Some(&DEEPSEEK41),
                "DeepSeek-V4.1 chat requires its native registration"
            );
            (options, registration)
        }
        // Raw completions do not interpret literal markers as chat channels.
        None => (&chat, None),
    };
    let started = Instant::now();
    let counters = events.map(|_| (mlx_native::sync_count(), mlx_native::dispatch_count()));
    let max_tokens = decode_token_limit(params.max_tokens, prompt_tokens.len(), loaded.context_limit());
    let Prefill {
        mut logits,
        cached_tokens,
        source,
    } = loaded.prefill(prompt_tokens, options, events, supervisor)?;
    let prefill_duration = started.elapsed();
    tracing::info!(?source, cached_tokens, prompt_tokens = prompt_tokens.len(), "DeepSeek-V4.1 prefill complete");
    let decode_started = Instant::now();
    let mut sampler = Flash1017Sampler::new(params, &loaded.eos_token_ids)?;
    let mut output = Output::new(params, registration, events, started);
    let mut decoder = TokenTextDecoder::default();
    let mut generated = Vec::with_capacity(max_tokens);
    let mut logprobs = params.logprobs.then(|| Vec::with_capacity(max_tokens));
    let mut finish_reason = "length";
    for step in 0..max_tokens {
        check_client(events)?;
        let row = next_row(&mut logits, loaded.cfg.vocab_size as usize)?;
        let (token, record) = sampler.sample(row, &generated)?;
        drop(logits);
        if loaded.eos_token_ids.contains(&token) {
            finish_reason = "stop";
            break;
        }
        generated.push(token);
        if let (Some(records), Some(record)) = (&mut logprobs, record) {
            records.push(record);
        }
        let fragment = decoder.push(&loaded.tokenizer, token);
        if output.push(&fragment)? {
            decoder.discard();
            finish_reason = "stop";
            break;
        }
        if sampler.tool_complete() {
            finish_reason = "tool_calls";
            break;
        }
        // The final sample needs no new logits. In particular, a full slot
        // can return its prediction without an out-of-bounds cache write.
        if step + 1 == max_tokens {
            break;
        }
        check_client(events)?;
        logits = supervised_gpu_call(supervisor, "deepseek41_decode", || {
            loaded.session.commit_token(token)
        })?;
    }
    let tail = decoder.finish();
    if output.push_text(&tail)? {
        finish_reason = "stop";
    }
    sampler.finish(finish_reason)?;
    let answer = output.finish(finish_reason)?;
    let result = GenerationResult {
        text: answer.text,
        reasoning_text: answer.reasoning_text,
        reasoning_tokens: answer.reasoning_tokens,
        prompt_tokens: prompt_tokens.len(),
        completion_tokens: generated.len(),
        finish_reason: answer.finish_reason,
        cached_tokens,
        prefill_duration,
        decode_duration: decode_started.elapsed(),
        logprobs,
    };
    if let (Some(events), Some((syncs, dispatches))) = (events, counters) {
        let mut stats = slot_stream_stats(&result);
        stats.time_to_first_token_ms = answer.first_visible.map(|t| t.as_secs_f64() * 1000.0);
        stats.gpu_sync_count = Some(mlx_native::sync_count().saturating_sub(syncs));
        stats.gpu_dispatch_count = Some(mlx_native::dispatch_count().saturating_sub(dispatches));
        let send = |event| {
            events
                .blocking_send(event)
                .map_err(|_| anyhow::anyhow!("DeepSeek-V4.1 SSE client disconnected"))
        };
        // The router can buffer many pieces before a single visible event.
        // SSE carries only one pending logprob payload; attach the complete
        // records to the terminal frame instead of overwriting earlier ones.
        if let Some(records) = &result.logprobs {
            send(GenerationEvent::Logprobs(choice_logprobs(&loaded.tokenizer, records)))?;
        }
        send(GenerationEvent::Done {
            finish_reason: result.finish_reason,
            prompt_tokens: result.prompt_tokens,
            completion_tokens: result.completion_tokens,
            stats,
        })?;
    }
    Ok(result)
}

pub(in crate::serve::api) fn generate_once(
    loaded: &mut Deepseek41LoadedModel,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    registration: Option<&ModelRegistration>,
    supervisor: &EngineSupervisor,
) -> Result<GenerationResult> {
    generate(loaded, prompt_tokens, params, registration, None, supervisor)
}

pub(in crate::serve::api) fn generate_stream(
    loaded: &mut Deepseek41LoadedModel,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    events: &mpsc::Sender<GenerationEvent>,
    registration: Option<&ModelRegistration>,
    cancellation_counter: Option<&AtomicU64>,
    supervisor: &EngineSupervisor,
) -> SerialStreamResult {
    match generate(loaded, prompt_tokens, params, registration, Some(events), supervisor) {
        Ok(_) => Ok(SerialStreamEnd::TerminalSent),
        Err(error) if events.is_closed() && supervisor.is_healthy() && !is_fatal_command_buffer_error(&error) => {
            // Completed appends are exact. E5 checks the entire live prefix
            // and controls, or restores its prompt/recovery anchor on retry.
            serial_stream_client_closed(cancellation_counter)
        }
        Err(error) => Err(error),
    }
}
