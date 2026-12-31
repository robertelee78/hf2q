//! Interleavable DeepSeek-V4 request state for full-context agent slots.
//!
//! The verifier model is shared, while the caller swaps the selected slot's
//! cache into `Deepseek4LoadedModel` for one tick. Everything that used to
//! live on the stack of `generate_stream`/`generate_once` is retained here so
//! another agent can run between decode tokens without changing tokenization,
//! sampling, reasoning splitting, or DSML tool routing.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use mlx_native::MlxBuffer;
use tokio::sync::mpsc;

use crate::serve::api::engine::{
    validate_grammar_terminal, GenerationResult, SamplingParams, TokenLogprobRecord,
};
use crate::serve::api::engine_supervisor::EngineSupervisor;
use crate::serve::api::grammar::GrammarRuntime;
use crate::serve::api::registry::ModelRegistration;
use crate::serve::api::sse::GenerationEvent;
use crate::serve::sampler_pure;

use super::progress::RequestProgress;
use super::sampling::{
    accept_forced_token, accepted_single_tool_call_is_terminal, decode_token_limit,
    grammar_runtime, sample, sampler_config, split_reasoning,
};
use super::stream::StreamRouter;
use super::{
    plan_resumable_prefill_chunk, release_completed_prefill_scratch, Deepseek4LoadedModel,
    Deepseek4ResumablePrefill, Deepseek4ResumablePrefillAdvance, RequestScratchGuard,
    ResumablePrefillChunk,
};

pub(crate) struct Deepseek4SlotCompletion {
    pub(crate) result: GenerationResult,
    pub(crate) semantic_ttft: Duration,
}

pub(crate) enum Deepseek4PrefillAdvance {
    Pending {
        state: Deepseek4PrefillState,
        advanced_tokens: usize,
    },
    Ready {
        state: Deepseek4SlotState,
        advanced_tokens: usize,
        cold_wave: bool,
    },
}

pub(crate) struct Deepseek4PrefillState {
    prompt_tokens: Vec<u32>,
    params: SamplingParams,
    stream: bool,
    request_started: Instant,
    prefill_started: Instant,
    progress: RequestProgress,
    scratch_guard: RequestScratchGuard,
    plan: Deepseek4ResumablePrefill,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Deepseek4CooperativePrefillPlan {
    start: usize,
    token_count: usize,
    capture_anchor_after: bool,
}

impl Deepseek4CooperativePrefillPlan {
    pub(crate) fn start(self) -> usize {
        self.start
    }

    pub(crate) fn token_count(self) -> usize {
        self.token_count
    }

    pub(crate) fn end(self) -> usize {
        self.start + self.token_count
    }

    pub(crate) fn captures_anchor(self) -> bool {
        self.capture_anchor_after
    }
}

impl Deepseek4PrefillState {
    pub(crate) fn begin(
        loaded: &mut Deepseek4LoadedModel,
        prompt_tokens: Vec<u32>,
        params: SamplingParams,
        stream: bool,
    ) -> Result<Self> {
        let scratch_guard = RequestScratchGuard::new();
        let request_started = Instant::now();
        params.left_queue();
        let mut progress = RequestProgress::start(
            if stream {
                "slot-stream-yielding-prefill"
            } else {
                "slot-unary-yielding-prefill"
            },
            prompt_tokens.len(),
            params.max_tokens,
        );
        progress.trace = params.omp_trace.clone();
        let plan = loaded.begin_resumable_cold_prefill(
            &prompt_tokens,
            params.max_tokens,
            &mut progress,
        )?;
        Ok(Self {
            prompt_tokens,
            params,
            stream,
            request_started,
            prefill_started: Instant::now(),
            progress,
            scratch_guard,
            plan,
        })
    }

    pub(crate) fn begin_cached(
        loaded: &mut Deepseek4LoadedModel,
        prompt_tokens: Vec<u32>,
        params: SamplingParams,
        stream: bool,
    ) -> Result<Self> {
        let scratch_guard = RequestScratchGuard::new();
        let request_started = Instant::now();
        params.left_queue();
        let mut progress = RequestProgress::start(
            if stream {
                "slot-stream-yielding-cached-prefill"
            } else {
                "slot-unary-yielding-cached-prefill"
            },
            prompt_tokens.len(),
            params.max_tokens,
        );
        progress.trace = params.omp_trace.clone();
        let plan = loaded.begin_resumable_cached_prefill(
            &prompt_tokens,
            params.max_tokens,
            &mut progress,
        )?;
        Ok(Self {
            prompt_tokens,
            params,
            stream,
            request_started,
            prefill_started: Instant::now(),
            progress,
            scratch_guard,
            plan,
        })
    }

    /// Owning-worker metadata only; does not predict sampled decode tokens.
    pub(crate) fn f2_forward_ready(&self) -> bool {
        self.plan.cursor < self.prompt_tokens.len()
    }

    pub(crate) fn initial_cached_tokens(&self) -> usize {
        self.plan.initial_cached_tokens()
    }

    pub(crate) fn is_cold_wave(&self) -> bool {
        self.plan.is_cold_wave()
    }

    pub(crate) fn uncached_tokens(&self) -> usize {
        self.prompt_tokens
            .len()
            .saturating_sub(self.plan.initial_cached_tokens())
    }

    /// True only while this request owns the bounded incremental suffix after
    /// its rollback anchor. The tail is at most `RECOVERY_TAIL_TOKENS`; a
    /// completed prefill is no longer active tail work.
    pub(crate) fn is_recovery_tail(&self) -> bool {
        self.plan.cursor >= self.plan.recovery_position
            && self.plan.cursor < self.prompt_tokens.len()
    }

    /// Plan a cooperative FFN chunk without changing request, cache, or
    /// scheduler state. Aligned matrix work through the recovery anchor is
    /// eligible; incremental replay and final head publication stay on the
    /// established serial path.
    pub(crate) fn plan_cooperative_prefill(
        &self,
        cache_position: usize,
        committed_tokens: usize,
        sliding_window: usize,
        max_rows: usize,
    ) -> Result<Option<Deepseek4CooperativePrefillPlan>> {
        anyhow::ensure!(
            cache_position == self.plan.cursor && committed_tokens == self.plan.cursor,
            "DeepSeek-V4 cooperative candidate cursor {} disagrees with cache {} / token ledger {}",
            self.plan.cursor,
            cache_position,
            committed_tokens
        );
        if self.plan.cursor >= self.plan.recovery_position || max_rows < sliding_window {
            return Ok(None);
        }
        let remaining = self.plan.recovery_position - self.plan.cursor;
        let window_multiplier = self.plan.window_multiplier.min(max_rows / sliding_window);
        let slice = plan_resumable_prefill_chunk(
            cache_position,
            remaining,
            sliding_window,
            window_multiplier,
            self.plan.recovery_position,
        )?;
        let ResumablePrefillChunk::Matrix(token_count) = slice.chunk else {
            return Ok(None);
        };
        let plan = Deepseek4CooperativePrefillPlan {
            start: self.plan.cursor,
            token_count,
            capture_anchor_after: slice.capture_anchor_after,
        };
        if token_count > max_rows || plan.end() > self.plan.recovery_position {
            return Ok(None);
        }
        Ok(Some(plan))
    }

    pub(crate) fn cooperative_tokens(
        &self,
        plan: Deepseek4CooperativePrefillPlan,
    ) -> Result<&[u32]> {
        anyhow::ensure!(
            plan.start == self.plan.cursor && plan.end() <= self.prompt_tokens.len(),
            "DeepSeek-V4 cooperative prefill plan no longer matches request cursor"
        );
        Ok(&self.prompt_tokens[plan.start..plan.end()])
    }

    pub(crate) fn validate_cooperative_prefill_commit(
        &self,
        plan: Deepseek4CooperativePrefillPlan,
    ) -> Result<()> {
        anyhow::ensure!(
            plan.start == self.plan.cursor
                && plan.end() <= self.plan.recovery_position
                && plan.captures_anchor() == (plan.end() == self.plan.recovery_position),
            "DeepSeek-V4 cooperative publication crossed a recovery checkpoint"
        );
        Ok(())
    }

    pub(crate) fn cooperative_anchor_tokens(
        &self,
        plan: Deepseek4CooperativePrefillPlan,
    ) -> Result<Option<&[u32]>> {
        if !plan.captures_anchor() {
            return Ok(None);
        }
        anyhow::ensure!(
            plan.start == self.plan.cursor && plan.end() == self.plan.recovery_position,
            "DeepSeek-V4 cooperative anchor plan no longer matches the recovery checkpoint"
        );
        Ok(Some(&self.prompt_tokens[..self.plan.recovery_position]))
    }

    pub(crate) fn publish_cooperative_prefill(&mut self, plan: Deepseek4CooperativePrefillPlan) {
        debug_assert_eq!(plan.start, self.plan.cursor);
        debug_assert!(plan.end() <= self.plan.recovery_position);
        self.plan.cursor = plan.end();
        self.progress.advance_prefill(plan.token_count, plan.end());
        if plan.captures_anchor() {
            self.progress
                .recovery_anchor_captured(self.plan.recovery_position);
        }
    }

    pub(crate) fn advance(
        mut self,
        loaded: &mut Deepseek4LoadedModel,
        registration: Option<&ModelRegistration>,
        cancelled: impl Fn() -> bool,
        max_matrix_prefill_windows: Option<usize>,
        supervisor: &EngineSupervisor,
    ) -> Result<Deepseek4PrefillAdvance> {
        let cold_wave = self.plan.is_cold_wave();
        let advance = match loaded.advance_resumable_prefill(
            &self.prompt_tokens,
            &mut self.plan,
            &cancelled,
            &mut self.progress,
            max_matrix_prefill_windows,
            supervisor,
        ) {
            Ok(advance) => advance,
            Err(error) => {
                if cancelled() {
                    self.progress.cancelled();
                }
                return Err(error);
            }
        };
        match advance {
            Deepseek4ResumablePrefillAdvance::Pending { advanced_tokens } => {
                Ok(Deepseek4PrefillAdvance::Pending {
                    state: self,
                    advanced_tokens,
                })
            }
            Deepseek4ResumablePrefillAdvance::Ready {
                logits,
                cached_tokens,
                advanced_tokens,
            } => {
                let prefill_duration = self.prefill_started.elapsed();
                self.progress.finish_prefill(prefill_duration);
                release_completed_prefill_scratch();
                self.progress.start_decode();
                let state = Deepseek4SlotState::from_prefill(
                    self.prompt_tokens,
                    self.params,
                    logits,
                    cached_tokens,
                    self.stream,
                    self.request_started,
                    prefill_duration,
                    self.progress,
                    self.scratch_guard,
                    loaded,
                    registration,
                )?;
                Ok(Deepseek4PrefillAdvance::Ready {
                    state,
                    advanced_tokens,
                    cold_wave,
                })
            }
        }
    }
}

pub(crate) struct Deepseek4SlotState {
    prompt_tokens: Vec<u32>,
    params: SamplingParams,
    logits: MlxBuffer,
    sampler: sampler_pure::SamplingParams,
    runtime: Option<GrammarRuntime>,
    thinking_budget: Option<Deepseek4ThinkingBudgetState>,
    max_tokens: usize,
    generated: Vec<u32>,
    logprobs: Option<Vec<TokenLogprobRecord>>,
    decoder: super::super::token_text::TokenTextDecoder,
    decoded_running: String,
    /// Bytes of `decoded_running` already handed out; an ending that may still
    /// become a stop string is not.
    sent_text: usize,
    finish_reason: &'static str,
    finished: bool,
    request_started: Instant,
    prefill_duration: Duration,
    decode_started: Instant,
    cached_tokens: usize,
    stream_router: Option<StreamRouter>,
    progress: RequestProgress,
    scratch_guard: Option<RequestScratchGuard>,
}

#[derive(Debug, Clone)]
struct Deepseek4ThinkingBudgetState {
    limit: usize,
    reasoning_tokens: usize,
    forced_tokens: Arc<Vec<u32>>,
    close_tokens: Arc<Vec<u32>>,
    forced_cursor: Option<usize>,
    closed: bool,
}

impl Deepseek4ThinkingBudgetState {
    fn from_params(params: &SamplingParams) -> Option<Self> {
        let limit = params.thinking_token_budget?;
        let forced_tokens = params.reasoning_end_tokens.clone()?;
        let close_tokens = params.reasoning_close_tokens.clone()?;
        (params.reasoning_forced_open
            && limit > 0
            && !forced_tokens.is_empty()
            && !close_tokens.is_empty())
        .then_some(Self {
            limit,
            reasoning_tokens: 0,
            forced_tokens,
            close_tokens,
            forced_cursor: None,
            closed: false,
        })
    }

    fn next_forced_token(&mut self) -> Option<(u32, bool)> {
        if self.closed {
            return None;
        }
        let started = self.forced_cursor.is_none() && self.reasoning_tokens >= self.limit;
        if started {
            self.forced_cursor = Some(0);
        }
        let cursor = self.forced_cursor?;
        let token = self.forced_tokens.get(cursor).copied()?;
        self.forced_cursor = Some(cursor + 1);
        Some((token, started))
    }

    fn observe_generated(&mut self, generated_tokens: &[u32]) {
        if self.closed {
            return;
        }
        if generated_tokens.ends_with(self.close_tokens.as_slice()) {
            self.closed = true;
            return;
        }
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(1);
    }
}

impl Deepseek4SlotState {
    pub(crate) fn prefill_seed(
        loaded: &mut Deepseek4LoadedModel,
        prompt_tokens: Vec<u32>,
        params: SamplingParams,
        registration: Option<&ModelRegistration>,
        stream: bool,
        cancelled: impl Fn() -> bool,
        supervisor: &EngineSupervisor,
    ) -> Result<Self> {
        let scratch_guard = RequestScratchGuard::new();
        let request_started = Instant::now();
        params.left_queue();
        let mut progress = RequestProgress::start(
            if stream { "slot-stream" } else { "slot-unary" },
            prompt_tokens.len(),
            params.max_tokens,
        );
        let prefill_started = Instant::now();
        progress.trace = params.omp_trace.clone();
        let (logits, cached_tokens) = loaded.prefill_suffix(
            &prompt_tokens,
            params.max_tokens,
            cancelled,
            &mut progress,
            supervisor,
        )?;
        let prefill_duration = prefill_started.elapsed();
        progress.finish_prefill(prefill_duration);
        release_completed_prefill_scratch();
        progress.start_decode();
        Self::from_prefill(
            prompt_tokens,
            params,
            logits,
            cached_tokens,
            stream,
            request_started,
            prefill_duration,
            progress,
            scratch_guard,
            loaded,
            registration,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_prefill(
        prompt_tokens: Vec<u32>,
        params: SamplingParams,
        logits: MlxBuffer,
        cached_tokens: usize,
        stream: bool,
        request_started: Instant,
        prefill_duration: Duration,
        progress: RequestProgress,
        scratch_guard: RequestScratchGuard,
        loaded: &Deepseek4LoadedModel,
        registration: Option<&ModelRegistration>,
    ) -> Result<Self> {
        let max_tokens = decode_token_limit(
            params.max_tokens,
            prompt_tokens.len(),
            loaded.graft_context_limit(),
        );
        let sampler = sampler_config(&params);
        let runtime = grammar_runtime(&params, registration)?;
        let thinking_budget = Deepseek4ThinkingBudgetState::from_params(&params);
        let logprobs = params.logprobs.then(|| Vec::with_capacity(max_tokens));
        let stream_router = stream.then(|| {
            StreamRouter::new(registration, params.reasoning_forced_open, request_started)
        });
        Ok(Self {
            prompt_tokens,
            params,
            logits,
            sampler,
            runtime,
            thinking_budget,
            max_tokens,
            generated: Vec::with_capacity(max_tokens),
            logprobs,
            decoder: Default::default(),
            decoded_running: String::new(),
            sent_text: 0,
            finish_reason: "length",
            finished: false,
            request_started,
            prefill_duration,
            decode_started: Instant::now(),
            cached_tokens,
            stream_router,
            progress,
            scratch_guard: Some(scratch_guard),
        })
    }

    /// Sample and route one token without advancing the model cache.
    ///
    /// `Some(token)` means the caller must commit that token to the lane's
    /// cache and then call [`Self::install_next_logits`]. `None` means this
    /// request reached a terminal condition and no cache transaction is
    /// required. Keeping sampling outside cache advancement lets the strict
    /// four-lane scheduler path submit one shared GPU transaction without
    /// changing the established serial token semantics.
    pub(crate) fn prepare_tick(
        &mut self,
        loaded: &mut Deepseek4LoadedModel,
        registration: Option<&ModelRegistration>,
        events: Option<&mpsc::Sender<GenerationEvent>>,
        supervisor: &EngineSupervisor,
    ) -> Result<Option<u32>> {
        if self.finished {
            return Ok(None);
        }
        let forced_token = self
            .thinking_budget
            .as_mut()
            .and_then(Deepseek4ThinkingBudgetState::next_forced_token);
        if forced_token.is_some_and(|(_, started)| started) {
            tracing::warn!(
                request_id = self.progress.id(),
                budget = self.params.thinking_token_budget,
                generated_tokens = self.generated.len(),
                "DeepSeek-V4 required-tool thinking budget reached; forcing reasoning close"
            );
        }
        let (token, logprob) = if let Some((token, _)) = forced_token {
            accept_forced_token(&mut self.runtime, &self.params, token)?;
            // Forced (thinking-budget close) tokens are not sampled: report
            // the degenerate certain logprob with no alternatives.
            let record = TokenLogprobRecord {
                token_id: token,
                logprob: 0.0,
                top: Vec::new(),
            };
            (token, self.params.logprobs.then_some(record))
        } else {
            sample(
                loaded,
                &self.logits,
                &self.params,
                &self.sampler,
                &self.generated,
                &mut self.runtime,
                supervisor,
            )?
        };
        if loaded.eos_token_ids.contains(&token)
            || self.runtime.as_ref().is_some_and(GrammarRuntime::is_dead)
        {
            self.finish_reason = "stop";
            self.finished = true;
            return Ok(None);
        }

        self.generated.push(token);
        if let Some(budget) = self.thinking_budget.as_mut() {
            budget.observe_generated(&self.generated);
        }
        if let (Some(values), Some(value)) = (self.logprobs.as_mut(), logprob) {
            values.push(value);
        }
        let mut stopped = false;
        let fragment = self.decoder.push(&loaded.tokenizer, token);
        if !fragment.is_empty() {
            self.decoded_running.push_str(&fragment);
            let (visible, hit) = super::super::token_text::visible_until_stop(
                &mut self.decoded_running,
                &mut self.sent_text,
                &self.params.stop_strings,
            );
            stopped = hit;
            if let Some(router) = self.stream_router.as_mut() {
                let events = events.context("DeepSeek-V4 slot stream has no event channel")?;
                router.push(
                    &visible,
                    &self.decoded_running,
                    &mut self.runtime,
                    registration,
                    events,
                )?;
                if let Some(ttft) = router.first_visible_at() {
                    self.progress.first_semantic_token(ttft);
                }
            }
        }

        if stopped {
            self.finish_reason = "stop";
            self.finished = true;
        } else if self.generated.len() >= self.max_tokens {
            self.finished = true;
        } else if accepted_single_tool_call_is_terminal(&self.params, self.runtime.as_ref()) {
            self.finish_reason = "stop";
            self.finished = true;
            tracing::info!(
                target: "hf2q::serve::api::engine_deepseek4::progress",
                request_id = self.progress.id(),
                "DeepSeek-V4 single-tool terminal commit skipped"
            );
        }

        if self.finished {
            self.progress.advance_decode(self.generated.len());
            Ok(None)
        } else {
            Ok(Some(token))
        }
    }

    pub(crate) fn install_next_logits(&mut self, logits: MlxBuffer) {
        debug_assert!(!self.finished);
        self.logits = logits;
        self.progress.advance_decode(self.generated.len());
    }

    pub(crate) fn tick(
        &mut self,
        loaded: &mut Deepseek4LoadedModel,
        registration: Option<&ModelRegistration>,
        events: Option<&mpsc::Sender<GenerationEvent>>,
        supervisor: &EngineSupervisor,
    ) -> Result<()> {
        if let Some(token) = self.prepare_tick(loaded, registration, events, supervisor)? {
            let logits = loaded.commit_generated_token(token, supervisor)?;
            self.install_next_logits(logits);
        }
        Ok(())
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.finished
    }

    pub(crate) fn request_id(&self) -> u64 {
        self.progress.id()
    }

    pub(crate) fn finish(
        mut self,
        committed_tokens: &[u32],
        registration: Option<&ModelRegistration>,
        events: Option<&mpsc::Sender<GenerationEvent>>,
    ) -> Result<Deepseek4SlotCompletion> {
        if let Some(router) = self.stream_router.as_mut() {
            let events = events.context("DeepSeek-V4 slot stream has no event channel")?;
            router.push(
                &self.decoded_running[self.sent_text..],
                &self.decoded_running,
                &mut self.runtime,
                registration,
                events,
            )?;
            if router.finish(&mut self.runtime, registration, events)? {
                self.finish_reason = "tool_calls";
            }
        }
        validate_grammar_terminal(
            self.runtime.as_ref(),
            self.params.grammar_kind,
            self.finish_reason,
        )?;
        if let Some(trace) = &self.params.omp_trace {
            // Joint ticks share a model, not a KV ledger. Read the owning
            // session only after the scheduler has selected this finalizer.
            trace.complete(&self.prompt_tokens, committed_tokens, self.cached_tokens)?;
        }
        let semantic_ttft = self
            .stream_router
            .as_ref()
            .and_then(StreamRouter::first_visible_at)
            .unwrap_or_else(|| self.request_started.elapsed());
        let (text, reasoning_text) = split_reasoning(
            &self.decoded_running,
            registration,
            self.params.reasoning_forced_open,
        );
        let decode_duration = self.decode_started.elapsed();
        self.progress.complete(
            self.finish_reason,
            self.generated.len(),
            self.stream_router.as_ref().map(|_| semantic_ttft),
        );
        if let Some(guard) = self.scratch_guard.take() {
            guard.complete();
        }
        Ok(Deepseek4SlotCompletion {
            result: GenerationResult {
                text,
                reasoning_text,
                prompt_tokens: self.prompt_tokens.len(),
                completion_tokens: self.generated.len(),
                reasoning_tokens: None,
                finish_reason: self.finish_reason,
                prefill_duration: self.prefill_duration,
                decode_duration,
                cached_tokens: self.cached_tokens,
                logprobs: self.logprobs,
            },
            semantic_ttft,
        })
    }

    pub(crate) fn cancelled(&self) {
        self.progress.cancelled();
    }

    pub(crate) fn failed(&self, error: &anyhow::Error) {
        self.progress.failed(error);
    }
}
