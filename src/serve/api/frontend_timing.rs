//! ADR-063 C5 — opt-in warm-request frontend timing.
//!
//! `HF2Q_FRONTEND_TIMING=1` makes every dispatched chat completion emit one
//! `frontend timing` line (target `hf2q::serve::frontend_timing`, INFO) with
//! microsecond spans for the handler-owned work: pool admission, vision
//! preflight, constraint compilation, primary render and tokenization, the
//! stable-prefix render/tokenize/match, the reasoning probe render and the
//! thinking-budget marker encoding. The same line carries the time from
//! request receipt to the first semantic stream event (or to unary
//! completion), so frontend work can be compared against warm TTFT without
//! timestamped logs.
//!
//! The variable is read once per process. When it is unset every span is a
//! branch on `None`: no clock reads, no allocation, no extra task and no
//! extra stream hop.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use super::sse::{DeltaKind, GenerationEvent};

pub(super) const FRONTEND_TIMING_ENV: &str = "HF2Q_FRONTEND_TIMING";

/// Handler-owned phases. Each accumulates, so a phase entered twice
/// (constraint compilation) reports its total.
#[derive(Clone, Copy, Debug)]
pub(super) enum Span {
    /// Pool resolution and model lease (`resolve_engine_for_request`).
    Admission,
    /// Image fetch/preprocess/ViT preflight; zero for text-only requests.
    Vision,
    /// Request output constraint and tool grammar compilation.
    Constraint,
    /// Primary chat-template render (with generation prompt).
    Render,
    /// Primary prompt tokenization.
    Tokenize,
    /// Truncate/summarize rewrite; zero unless the prompt overflowed.
    OverflowRewrite,
    /// Stable-prefix render (no generation prompt; Gemma 4 and Qwen 3.5+).
    StableRender,
    /// Stable-prefix tokenization.
    StableTokenize,
    /// Stable-prefix token match and Gemma full-input checkpoint tag.
    PrefixMatch,
    /// Check of the prompt's end for an open reasoning block.
    ProbeRender,
    /// Thinking-budget resolution, including marker tokenization.
    Budget,
    /// Stream budget admission and worker enqueue; zero for unary.
    Enqueue,
}

const SPAN_COUNT: usize = Span::Enqueue as usize + 1;

static NEXT_SEQ: AtomicU64 = AtomicU64::new(0);

static ENABLED: LazyLock<bool> =
    LazyLock::new(|| env_enables(std::env::var(FRONTEND_TIMING_ENV).ok().as_deref()));

fn env_enables(value: Option<&str>) -> bool {
    value == Some("1")
}

fn micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

struct Record {
    seq: u64,
    started: Instant,
    stream: bool,
    messages: usize,
    tools: usize,
    family: String,
    rendered_bytes: usize,
    prompt_tokens: usize,
    stable_prefix_tokens: Option<usize>,
    span_us: [u64; SPAN_COUNT],
    prepare_us: u64,
}

impl Record {
    fn emit(
        &self,
        outcome: &'static str,
        first_output_us: Option<u64>,
        completion_us: Option<u64>,
    ) {
        let s = &self.span_us;
        tracing::info!(
            target: "hf2q::serve::frontend_timing",
            seq = self.seq,
            family = %self.family,
            stream = self.stream,
            outcome,
            messages = self.messages,
            tools = self.tools,
            rendered_bytes = self.rendered_bytes,
            prompt_tokens = self.prompt_tokens,
            stable_prefix_tokens = self.stable_prefix_tokens,
            admission_us = s[Span::Admission as usize],
            vision_us = s[Span::Vision as usize],
            constraint_us = s[Span::Constraint as usize],
            render_us = s[Span::Render as usize],
            tokenize_us = s[Span::Tokenize as usize],
            overflow_rewrite_us = s[Span::OverflowRewrite as usize],
            stable_render_us = s[Span::StableRender as usize],
            stable_tokenize_us = s[Span::StableTokenize as usize],
            prefix_match_us = s[Span::PrefixMatch as usize],
            probe_render_us = s[Span::ProbeRender as usize],
            budget_us = s[Span::Budget as usize],
            enqueue_us = s[Span::Enqueue as usize],
            prepare_us = self.prepare_us,
            first_output_us,
            completion_us,
            "frontend timing"
        );
    }
}

/// Per-request timing record; `None` inside when the env gate is off.
pub(super) struct FrontendTiming(Option<Box<Record>>);

impl FrontendTiming {
    /// Gate on `HF2Q_FRONTEND_TIMING=1` (read once per process).
    pub(super) fn from_env(stream: bool, messages: usize, tools: usize) -> Self {
        Self::new(*ENABLED, stream, messages, tools)
    }

    pub(super) fn new(enabled: bool, stream: bool, messages: usize, tools: usize) -> Self {
        if !enabled {
            return Self(None);
        }
        Self(Some(Box::new(Record {
            seq: NEXT_SEQ.fetch_add(1, Ordering::Relaxed),
            started: Instant::now(),
            stream,
            messages,
            tools,
            family: String::new(),
            rendered_bytes: 0,
            prompt_tokens: 0,
            stable_prefix_tokens: None,
            span_us: [0; SPAN_COUNT],
            prepare_us: 0,
        })))
    }

    pub(super) fn disabled() -> Self {
        Self(None)
    }

    /// Clock read only when enabled; pass the result to [`Self::record`].
    #[inline]
    pub(super) fn start(&self) -> Option<Instant> {
        self.0.as_ref().map(|_| Instant::now())
    }

    #[inline]
    pub(super) fn record(&mut self, span: Span, started: Option<Instant>) {
        if let (Some(record), Some(started)) = (self.0.as_mut(), started) {
            record.span_us[span as usize] =
                record.span_us[span as usize].saturating_add(micros(started.elapsed()));
        }
    }

    pub(super) fn set_family(&mut self, family: impl FnOnce() -> String) {
        if let Some(record) = self.0.as_mut() {
            record.family = family();
        }
    }

    pub(super) fn set_rendered_bytes(&mut self, bytes: usize) {
        if let Some(record) = self.0.as_mut() {
            record.rendered_bytes = bytes;
        }
    }

    /// Final prompt shape handed to the worker; closes the prepare window.
    pub(super) fn mark_prepared(
        &mut self,
        prompt_tokens: usize,
        stable_prefix_tokens: Option<usize>,
    ) {
        if let Some(record) = self.0.as_mut() {
            record.prompt_tokens = prompt_tokens;
            record.stable_prefix_tokens = stable_prefix_tokens;
            record.prepare_us = micros(record.started.elapsed());
        }
    }

    /// Unary path: one line once the worker result (or error) is back.
    pub(super) fn finish_unary(self, succeeded: bool) {
        if let Some(record) = self.0 {
            let completion_us = micros(record.started.elapsed());
            record.emit(
                if succeeded { "ok" } else { "error" },
                None,
                Some(completion_us),
            );
        }
    }

    /// Streaming path: when enabled, interpose a relay that emits the line
    /// at the first semantic event and forwards every event unchanged and
    /// in order. Disabled returns `upstream` itself (no relay).
    ///
    /// Dropping the returned receiver (client disconnect) ends the relay,
    /// which drops `upstream`, so the worker still observes cancellation
    /// on its next send.
    pub(super) fn relay_stream(
        self,
        mut upstream: mpsc::Receiver<GenerationEvent>,
    ) -> mpsc::Receiver<GenerationEvent> {
        let Some(record) = self.0 else {
            return upstream;
        };
        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            let mut pending = Some(record);
            while let Some(event) = upstream.recv().await {
                if let Some(outcome) = first_output_outcome(&event) {
                    if let Some(record) = pending.take() {
                        let elapsed = micros(record.started.elapsed());
                        record.emit(outcome, Some(elapsed), None);
                    }
                }
                if tx.send(event).await.is_err() {
                    break;
                }
            }
            if let Some(record) = pending.take() {
                record.emit("closed_before_output", None, None);
            }
        });
        rx
    }
}

/// Classify the event that ends the wait for semantic output: any
/// reasoning/content/tool-call delta, or a terminal event. Logprobs alone
/// do not count.
fn first_output_outcome(event: &GenerationEvent) -> Option<&'static str> {
    match event {
        GenerationEvent::Delta {
            kind: DeltaKind::Reasoning,
            ..
        } => Some("first_reasoning"),
        GenerationEvent::Delta {
            kind: DeltaKind::Content,
            ..
        } => Some("first_content"),
        GenerationEvent::ToolCallDelta { .. } => Some("first_tool_call"),
        GenerationEvent::Done { .. } => Some("done_without_output"),
        GenerationEvent::Error(_) => Some("error"),
        GenerationEvent::Logprobs(_) => None,
    }
}
