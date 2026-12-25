//! Flash-1017 generation for every slot count. E5 owns each exact token ledger;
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
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use mlx_native::MlxBuffer;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::Deepseek41LoadedModel;
use crate::serve::api::engine::{
    slot_stream_stats, GenerationResult, SamplingParams, TokenLogprobRecord,
};
use crate::serve::api::engine_deepseek4::sampling::{
    decode_token_limit,
    flash1017::{Flash1017Sampler, Flash1017State},
};
use crate::serve::api::handlers::choice_logprobs;
use crate::serve::api::omp_trace::{F5Counters, F5Response};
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
    pub(in crate::serve::api) fn context_limit(&self) -> usize {
        self.context_length
            .unwrap_or(self.cfg.max_position_embeddings as usize)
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
