//! Serial and joint Flash-1017 generation. E5 owns each exact token ledger;
//! E8 owns every sampling and grammar transition, including forced closes.

mod output;
mod progress;
mod spec;
pub(in crate::serve::api) use progress::RequestActivity;
pub(in crate::serve::api) use spec::joint::{Block, JointSpec};
pub(in crate::serve::api) use spec::solo_dice;

#[cfg(test)]
mod f5_tests;

use crate::core::token_noise::Dice;
use std::sync::atomic::AtomicU64;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use mlx_native::MlxBuffer;
use tokenizers::Tokenizer;
use tokio::sync::{mpsc, oneshot};

use super::Deepseek41LoadedModel;
use crate::core::deepseek_v41_encoding::{EncodeOptions, ThinkingMode};
use crate::inference::models::deepseek4::cache::flash1017::prefix::Prefill;
use crate::serve::api::engine::{
    is_fatal_command_buffer_error, serial_stream_client_closed, slot_stream_stats,
    supervised_gpu_call, GenerationResult, SamplingParams, SerialStreamEnd, SerialStreamResult,
    TokenLogprobRecord,
};
use crate::serve::api::engine_deepseek4::sampling::{
    decode_token_limit,
    flash1017::{Flash1017Sampler, Flash1017State},
};
use crate::serve::api::engine_supervisor::EngineSupervisor;
use crate::serve::api::handlers::choice_logprobs;
use crate::serve::api::omp_trace::{F5Counters, F5Response, F5};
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

#[derive(Clone, Copy)]
enum Client<'a> {
    Warmup,
    Unary(&'a oneshot::Sender<Result<GenerationResult>>),
    Stream(&'a mpsc::Sender<GenerationEvent>),
}

impl<'a> Client<'a> {
    fn events(self) -> Option<&'a mpsc::Sender<GenerationEvent>> {
        match self {
            Self::Stream(events) => Some(events),
            _ => None,
        }
    }

    fn check(self) -> Result<()> {
        match self {
            Self::Warmup => Ok(()),
            Self::Unary(reply) => {
                ensure!(!reply.is_closed(), "DeepSeek-V4.1 unary client disconnected");
                Ok(())
            }
            Self::Stream(events) => check_client(Some(events)),
        }
    }
}

impl Deepseek41LoadedModel {
    pub(in crate::serve::api) fn context_limit(&self) -> usize {
        self.context_length
            .unwrap_or(self.cfg.max_position_embeddings as usize)
    }

    fn prefill(
        &mut self,
        prompt: &[u32],
        options: &EncodeOptions,
        images: Option<&super::vision::PromptImages>,
        trace: Option<&super::super::omp_trace::Witness>,
        activity: Option<&RequestActivity>,
        client: Client<'_>,
        supervisor: &EngineSupervisor,
    ) -> Result<Prefill> {
        // Bound each GPU transaction, not the sum of all prompt chunks. E5
        // revokes the old turn before writing and publishes only a full prompt.
        let mut first = true;
        let mut spans = Vec::new();
        let pictures = images.map(|images| images.pictures.clone()).unwrap_or_default();
        client.check()?;
        let mut restore = if self.session.persistent() && images.is_none() {
            Some(supervisor.arm("deepseek41_prompt_restore", super::PROMPT_IO_TIMEOUT)?)
        } else {
            None
        };
        let result = self.session.prefill_with(
            prompt,
            options,
            None,
            &pictures,
            |model, chunk, remaining, scratch| {
                if let Some(lease) = restore.take() {
                    lease.finish()?;
                }
                client.check()?;
                if first {
                    if let Some(activity) = activity {
                        activity.plan(model.cache().position());
                    }
                    if let Some(trace) = trace {
                        trace.restored(model.cache().committed_tokens(), "pending");
                    }
                    first = false;
                }
                if let Some(images) = images {
                    let start = model.cache().position();
                    supervised_gpu_call(supervisor, "deepseek41_vision", || {
                        images.encode(self.vision.as_mut(), start..start + chunk.len(), &mut spans)
                    })?;
                    client.check()?;
                }
                let result = supervised_gpu_call(supervisor, "deepseek41_prefill", || {
                    model.prompt_chunk(chunk, &spans, remaining, self.draft.as_ref(), scratch)
                })?;
                if let Some(activity) = activity {
                    activity.prefill(model.cache().position());
                }
                client.check()?;
                if let Some(trace) = trace {
                    trace.prefill(model.cache().position(), prompt.len());
                }
                Ok(result)
            },
        )?;
        if let Some(trace) = trace {
            trace.set_action(super::super::omp_trace::action(result.source));
        }
        Ok(result)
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
            None,
            None,
            Client::Warmup,
            supervisor,
        )
        .context("warm DeepSeek-V4.1 matrix prefill and output head")?;
        if rows < context {
            supervised_gpu_call(supervisor, "deepseek41_warmup_decode", || {
                if let Some(draft) = &self.draft {
                    let model = self.session.decode_model()?;
                    let (logits, taps) = model.forward_with_taps(&[eos])?;
                    draft.capture(model, &taps, 0..1)?;
                    Ok(logits)
                } else {
                    self.session.commit_token(eos, &mut Default::default())
                }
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

/// Per-request state, independent of the model's physical slot. The worker
/// retains the same request inputs and lends them back for each transition.
pub(in crate::serve::api) struct Decode {
    sampler: Flash1017State,
    output: Output,
    decoder: TokenTextDecoder,
    generated: Vec<u32>,
    logprobs: Option<Vec<TokenLogprobRecord>>,
    finish_reason: &'static str,
    prompt_tokens: usize,
    max_tokens: usize,
    started: Instant,
    counters: Option<(u64, u64)>,
    prefill: Option<(Instant, usize)>,
    activity: F5Counters,
    pub(in crate::serve::api) ui: RequestActivity,
    eos: bool,
}

impl Decode {
    pub(in crate::serve::api) fn record_plain(&mut self) {
        self.activity.record(false, 0, 0);
    }

    pub(in crate::serve::api) fn new(
        params: &SamplingParams,
        registration: Option<&ModelRegistration>,
        events: Option<&mpsc::Sender<GenerationEvent>>,
        prompt_tokens: usize,
        context: usize,
        eos: &[u32],
    ) -> Result<Self> {
        check_client(events)?;
        ensure!(params.max_tokens > 0, "DeepSeek-V4.1 requires max_tokens > 0");
        ensure!(
            params.v41_images.as_ref().map_or(params.pictures.is_empty(), |images| params.pictures == images.pictures)
                && (params.v41_images.is_none() || params.v41_options.is_some()),
            "DeepSeek-V4.1 requires native image spans and matching content identity"
        );
        let registration = if params.v41_options.is_some() {
            ensure!(
                registration == Some(&DEEPSEEK41),
                "DeepSeek-V4.1 chat requires its native registration"
            );
            Some(&DEEPSEEK41)
        } else {
            // Raw completions do not interpret literal markers as chat channels.
            None
        };
        let started = Instant::now();
        let counters = events.map(|_| (mlx_native::sync_count(), mlx_native::dispatch_count()));
        let max_tokens = decode_token_limit(params.max_tokens, prompt_tokens, context);
        Ok(Self {
            sampler: Flash1017Sampler::new(params, eos)?.into_state(),
            output: Output::new(params, registration, events, started),
            decoder: TokenTextDecoder::default(),
            generated: Vec::with_capacity(max_tokens),
            logprobs: params.logprobs.then(|| Vec::with_capacity(max_tokens)),
            finish_reason: "length",
            prompt_tokens,
            max_tokens,
            started,
            counters,
            prefill: None,
            activity: F5Counters::default(),
            ui: RequestActivity::default(),
            eos: false,
        })
    }

    /// Consume the prompt's final projection or one committed decode step.
    /// Only a returned token needs another cache append and forward.
    pub(in crate::serve::api) fn sample(
        &mut self,
        params: &SamplingParams,
        events: Option<&mpsc::Sender<GenerationEvent>>,
        tokenizer: &Tokenizer,
        eos: &[u32],
        vocab: usize,
        mut logits: MlxBuffer,
        cached_tokens: usize,
    ) -> Result<Option<u32>> {
        self.prefill.get_or_insert_with(|| (Instant::now(), cached_tokens));
        check_client(events)?;
        let row = next_row(&mut logits, vocab)?;
        let (token, terminal) = self.draw(params, events, tokenizer, eos, row)?;
        self.report_ui();
        Ok((!terminal).then_some(token))
    }

    pub(in crate::serve::api) fn report_ui(&self) {
        if let Some((started, _)) = self.prefill {
            self.ui.decode(self.generated.len(), self.max_tokens, started.elapsed());
        }
    }

    /// The drafter's copy of the randomness for the next target draws.
    pub(in crate::serve::api) fn dice(&self, params: &SamplingParams) -> Option<Dice> {
        self.sampler.dice(params, self.generated.len())
    }

    fn draw(
        &mut self,
        params: &SamplingParams,
        events: Option<&mpsc::Sender<GenerationEvent>>,
        tokenizer: &Tokenizer,
        eos: &[u32],
        row: &mut [f32],
    ) -> Result<(u32, bool)> {
        let (token, record) = self.sampler.sample(params, eos, row, &self.generated)?;
        if eos.contains(&token) {
            self.eos = true;
            self.finish_reason = "stop";
            return Ok((token, true));
        }
        self.generated.push(token);
        if let (Some(records), Some(record)) = (&mut self.logprobs, record) {
            records.push(record);
        }
        let fragment = self.decoder.push(tokenizer, token);
        if self.output.push(&fragment, &params.stop_strings, events)? {
            self.decoder.discard();
            self.finish_reason = "stop";
        } else if self.sampler.tool_complete(params) {
            self.finish_reason = "tool_calls";
        } else if self.generated.len() < self.max_tokens {
            // A full slot can still return its last prediction without
            // attempting an out-of-bounds cache write.
            check_client(events)?;
            return Ok((token, false));
        }
        Ok((token, true))
    }

    pub(in crate::serve::api) fn finish(
        mut self,
        params: &SamplingParams,
        events: Option<&mpsc::Sender<GenerationEvent>>,
        tokenizer: &Tokenizer,
        complete: impl FnOnce(F5Response<'_>) -> Result<()>,
    ) -> Result<GenerationResult> {
        let (decode_started, cached_tokens) =
            self.prefill.context("DeepSeek-V4.1 missing prompt logits")?;
        let tail = self.decoder.finish();
        if self.output.push_text(&tail, &params.stop_strings, events)? {
            self.finish_reason = "stop";
        }
        self.sampler.finish(params, self.finish_reason)?;
        let answer = self.output.finish(self.finish_reason, events)?;
        let result = GenerationResult {
            text: answer.text,
            reasoning_text: answer.reasoning_text,
            reasoning_tokens: answer.reasoning_tokens,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.generated.len(),
            finish_reason: answer.finish_reason,
            cached_tokens,
            prefill_duration: decode_started.duration_since(self.started),
            decode_duration: decode_started.elapsed(),
            logprobs: self.logprobs,
        };
        if let (Some(events), Some((syncs, dispatches))) = (events, self.counters) {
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
            // Send all logprobs with the terminal frame, not one per delta.
            if let Some(records) = &result.logprobs {
                send(GenerationEvent::Logprobs(choice_logprobs(tokenizer, records)))?;
            }
            send(GenerationEvent::Done {
                finish_reason: result.finish_reason,
                prompt_tokens: result.prompt_tokens,
                completion_tokens: result.completion_tokens,
                stats,
            })?;
        }
        if let Some(trace) = &params.omp_trace {
            trace.terminal_published();
        }
        complete(F5Response {
            counters: &self.activity,
            generated_token_ids: &self.generated,
            eos: self.eos,
            masked_draws: self.sampler.masked_draws(),
            grammar: self.sampler.grammar_label(params),
            finish_reason: result.finish_reason,
        }).map_err(|error| {
            tracing::error!(%error, "V4.1 completion evidence failed after output finalization");
            anyhow::Error::new(crate::serve::api::omp_trace::CompletionFailure(error))
        })?;
        Ok(result)
    }
}

fn generate_inner(
    loaded: &mut Deepseek41LoadedModel,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    registration: Option<&ModelRegistration>,
    client: Client<'_>,
    supervisor: &EngineSupervisor,
    ui: &RequestActivity,
) -> Result<GenerationResult> {
    client.check()?;
    let events = client.events();
    let mut decode = Decode::new(
        params,
        registration,
        events,
        prompt_tokens.len(),
        loaded.context_limit(),
        &loaded.eos_token_ids,
    )?;
    decode.ui = ui.clone();
    let chat = EncodeOptions::new(ThinkingMode::Chat);
    let options = params.v41_options.as_ref().unwrap_or(&chat);
    let Prefill {
        mut logits,
        cached_tokens,
        source,
    } = loaded.prefill(
        prompt_tokens,
        options,
        params.v41_images.as_deref(),
        params.omp_trace.as_deref(),
        Some(ui),
        client,
        supervisor,
    )?;
    tracing::info!(
        ?source,
        cached_tokens,
        prompt_tokens = prompt_tokens.len(),
        "DeepSeek-V4.1 prefill complete"
    );
    // Layer temporaries can be recycled after each synchronous commit. Keep
    // them local to this response, separate from prefill, logits and KV state.
    let mut scratch = Default::default();
    while let Some(token) = decode.sample(
        params,
        events,
        &loaded.tokenizer,
        &loaded.eos_token_ids,
        loaded.cfg.vocab_size as usize,
        logits,
        cached_tokens,
    )? {
        if loaded.draft.is_some() {
            spec::run(
                loaded,
                &mut decode,
                params,
                client,
                supervisor,
                token,
                cached_tokens,
            )?;
            break;
        }
        client.check()?;
        logits = supervised_gpu_call(supervisor, "deepseek41_decode", || {
            loaded.session.commit_token(token, &mut scratch)
        })?;
        decode.record_plain();
    }
    client.check()?;
    let result = decode.finish(params, events, &loaded.tokenizer, |response| {
        if let Some(trace) = &params.omp_trace {
            let cache = loaded.session.decode_model()?.cache();
            let identity = cache.identity();
            trace.complete_f5(
                prompt_tokens,
                cache.committed_tokens(),
                cached_tokens,
                F5::new(response, identity, "serial"),
            )?;
        }
        Ok(())
    })?;
    if loaded.session.persistent() && params.v41_images.is_none() {
        super::save_prompt(supervisor, || loaded.session.save_prompt())?;
    }
    Ok(result)
}

pub(in crate::serve::api) fn generate_once(
    loaded: &mut Deepseek41LoadedModel,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    registration: Option<&ModelRegistration>,
    reply: &oneshot::Sender<Result<GenerationResult>>,
    supervisor: &EngineSupervisor,
    activity: &mut RequestActivity,
) -> Result<GenerationResult> {
    *activity = RequestActivity::new(
        Some(0), "serial-unary", prompt_tokens.len(), params.max_tokens,
    );
    let result = generate_inner(
        loaded, prompt_tokens, params, registration, Client::Unary(reply), supervisor, activity,
    );
    if result.is_err() {
        activity.finish_result(
            &result,
            cancelled_result(&result, reply.is_closed(), supervisor.is_healthy()),
        );
    }
    // The caller owns the actual oneshot send. Keep successful work active
    // until send_unary observes delivery or receiver disconnection.
    result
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
    let activity = RequestActivity::new(
        Some(0), "serial-sse", prompt_tokens.len(), params.max_tokens,
    );
    let result = generate_inner(
        loaded, prompt_tokens, params, registration, Client::Stream(events), supervisor, &activity,
    );
    activity.finish_result(
        &result,
        cancelled_result(&result, events.is_closed(), supervisor.is_healthy()),
    );
    classify_stream_result(result, events.is_closed(), supervisor.is_healthy(), cancellation_counter)
}

fn cancelled_result(
    result: &Result<GenerationResult>,
    client_closed: bool,
    supervisor_healthy: bool,
) -> bool {
    client_closed && supervisor_healthy && result.as_ref().is_err_and(|error| {
        !is_fatal_command_buffer_error(error)
            && !error.is::<crate::serve::api::omp_trace::CompletionFailure>()
    })
}

fn classify_stream_result(
    result: Result<GenerationResult>,
    client_closed: bool,
    supervisor_healthy: bool,
    cancellation_counter: Option<&AtomicU64>,
) -> SerialStreamResult {
    let cancelled = cancelled_result(&result, client_closed, supervisor_healthy);
    match result {
        Ok(_) => Ok(SerialStreamEnd::TerminalSent),
        Err(_) if cancelled => {
            // Completed appends are exact. E5 checks the entire live prefix
            // and controls, or restores its prompt/recovery anchor on retry.
            serial_stream_client_closed(cancellation_counter)
        }
        Err(error) => Err(error),
    }
}
