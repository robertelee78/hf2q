//! Server-Sent Events (SSE) stream encoding for OpenAI-compatible streaming
//! chat completions.
//!
//! Restored from `fe54bc2~1:src/serve/sse.rs` (the commit preceding the MLX
//! divorce) after engine-agnostic review. Two intentional deletions from the
//! restore:
//!   1. The `super::tool_parser::{...}` import path — tool-call parsing is
//!      obsoleted by grammar-constrained decoding (ADR-005 Decision #6);
//!      model output is well-formed JSON by construction, so the
//!      `generation_events_to_sse_with_tools` function in the original file
//!      is not restored. It is superseded by a per-model **boundary-marker**
//!      splitter landing alongside the per-model tool-call registration
//!      (Decision #21; task tracked separately) — whose job is classification
//!      (reasoning vs content vs tool-call), not parsing.
//!   2. `crate::inference::engine::GenerationStats` — candle-era struct that
//!      no longer exists under ADR-008 (mlx-native). Replaced by
//!      `StreamStats` (a neutral, engine-agnostic timing/usage handoff).
//!
//! Decision #20 — SSE keepalive comment every 15s. Implemented via axum's
//! `KeepAlive` helper. Keepalive text is `""` so the line `: \n\n` functions
//! as a comment frame, which proxies and OpenAI SDK clients tolerate.
//!
//! Decision #2 — serialized FIFO queue with silent wait + SSE keepalive. A
//! queue-wait keepalive is emitted by the HTTP handler BEFORE the generation
//! starts (while the request sits in the queue); once generation starts, the
//! axum `KeepAlive` layered on the returned Sse stream takes over.
//!
//! Decision #21 — reasoning_content split. Callers route tokens into the
//! appropriate `ChunkDelta` slot (`content` vs `reasoning_content`) via
//! `GenerationEvent::Delta{kind,text}`, classified upstream by the
//! boundary-marker state machine (lands with per-model registration). This
//! file treats the classification as pre-computed and just encodes.
//!
//! # ADR-040 §6 Phase C C3 — per-slot keepalive seam
//!
//! **cfa-iter-A5b MINOR #1 wording fix**: this section was previously
//! titled "per-slot keepalive accounting", which overclaimed —
//! `slot_id` is traced ONCE at stream construction, not per
//! keepalive frame. The 15-second keepalive itself IS wired through
//! axum's `KeepAlive` (see [`SSE_KEEPALIVE_INTERVAL_SECS`]); what
//! C3 added is a typed SEAM ([`SseStreamOptions::slot_id`] +
//! [`generation_events_to_sse_with_slot`]) so the Phase C2c+
//! SlotAware runtime can attribute streams to the responsible
//! physical slot via the construction-time trace event. Per-frame
//! attribution is a future iter (not in scope for C3 / iter-A5b).
//!
//! Under `SchedulerPolicy::FifoSerial` (ADR-040 §3.2 +
//! §3.6) `max_slots = 1` and there is at most one in-flight streaming
//! request per engine — keepalive is "per-slot" trivially because per-stream
//! ≡ per-slot ≡ per-connection at that bound. Each HTTP handler call at
//! `handlers.rs::chat_completions_stream` constructs its OWN
//! `mpsc::channel(64)` + its OWN `Sse<...>` wrapper at
//! [`generation_events_to_sse`]; the axum `KeepAlive` layered on that
//! `Sse` lives entirely inside the per-request future, so its 15s
//! "last-emission" timer is already scoped to that single stream's state.
//!
//! Under [`crate::serve::scheduler::SchedulerPolicy::InflightBatched`]
//! (the real scheduler-policy enum variant; gated behind
//! `EngineMode::SlotAware { max_slots = N }` at Phase C2c future per
//! ADR-040 §6 Phase C), the same per-request construction shape
//! preserves the per-slot association because each concurrent slot is
//! serviced by its own handler future + its own
//! `generation_events_to_sse` call + its own `KeepAlive` layer — the
//! N streams share zero keepalive state. This module therefore needs NO
//! cross-stream aggregation refactor for the per-slot promise; the
//! structural shape is already correct.
//!
//! What C3 DOES add: an optional [`SseStreamOptions::slot_id`] field so
//! the stream's per-slot association is *typed* at the boundary (rather
//! than implicit-per-task) for diagnostics + future per-slot
//! observability hooks. Under FifoSerial the field is `None` (legacy
//! shape, byte-identical to pre-C3); under InflightBatched the handler
//! will populate it from the `SlotHandle` returned by `Scheduler::admit`
//! so the construction-time trace event attributes the stream to the
//! responsible physical slot. The keepalive INTERVAL + TEXT are
//! unchanged (15s + `""`), satisfying ADR-040 §1.4's "continuous
//! batching changes WHEN the request executes, not the request/response
//! shape" contract for clients at N=1.

use std::convert::Infallible;
use std::sync::Arc;

use axum::response::sse::{Event, KeepAlive, Sse};
use futures::stream::Stream;
use futures::StreamExt;
use tokio::sync::mpsc;

use super::schema::{
    ChatCompletionChunk, ChoiceLogprobs, ChunkChoice, ChunkDelta, CompletionTokensDetails,
    PromptTokensDetails, StreamingTimingInfo, UsageStats,
};
use super::state::ServerMetrics;
use super::token_text::without_written;

/// Which delta slot a token fragment belongs to (per Decision #21).
///
/// The classification is performed upstream by the per-model boundary-marker
/// state machine — this file just emits into the corresponding JSON slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaKind {
    /// Goes into `delta.content` — the final answer text.
    Content,
    /// Goes into `delta.reasoning_content` — the model's pre-answer reasoning.
    Reasoning,
}

/// Neutral, engine-agnostic timing + usage handoff carried on the final
/// `GenerationEvent::Done`. Replaces the candle-era `GenerationStats` import.
///
/// All fields are `Option` so producers that don't yet instrument a given
/// metric can populate `None`. The handler serializes into the
/// `x_hf2q_timing` field and, when `stream_options.include_usage = true`,
/// into the final chunk's `usage` field.
#[derive(Debug, Clone, Default)]
pub struct StreamStats {
    pub prefill_time_secs: Option<f64>,
    pub decode_time_secs: Option<f64>,
    pub total_time_secs: Option<f64>,
    pub time_to_first_token_ms: Option<f64>,
    pub prefill_tokens_per_sec: Option<f64>,
    pub decode_tokens_per_sec: Option<f64>,
    pub gpu_sync_count: Option<u64>,
    pub gpu_dispatch_count: Option<u64>,
    /// Prompt tokens served from prompt cache (Decision #24).
    /// Guarantees tune-up item 5a (2026-08-20): producers report a
    /// known-zero count as `Some(0)`; `None` means "not measured" and
    /// the usage frame reports it as 0 — the emitted
    /// `prompt_tokens_details.cached_tokens` field is never omitted
    /// when usage is emitted.
    pub cached_prompt_tokens: Option<usize>,
    /// Tokens spent on pre-answer reasoning (Decision #21).
    pub reasoning_tokens: Option<usize>,
}

/// Events sent from the blocking generation thread to the async SSE stream.
///
/// Token deltas carry a `DeltaKind` so the encoder can route them to
/// `content` vs `reasoning_content` without re-classifying. Tool-call deltas
/// are emitted directly by the upstream grammar-aware pipeline as
/// `ToolCallDeltaEvent` — they are well-formed by construction (Decision #6)
/// and carry their own index/id/name/arguments fragments.
#[derive(Debug)]
pub enum GenerationEvent {
    /// A generated token fragment in a specific delta slot.
    Delta { kind: DeltaKind, text: String },
    /// A tool-call delta emitted by the grammar-aware sampler.
    ToolCallDelta {
        index: usize,
        /// Present only on the first delta for this `index`.
        id: Option<String>,
        /// Always `"function"`; present only on the first delta for this `index`.
        call_type: Option<String>,
        /// Function name fragment (present only on the first delta for `index`).
        name: Option<String>,
        /// Arguments JSON fragment (appended across deltas).
        arguments: Option<String>,
    },
    /// Per-token logprobs for the current position, if `logprobs: true` was set.
    Logprobs(ChoiceLogprobs),
    /// Generation completed successfully. `finish_reason` is typically
    /// `"stop"` (saw a stop sequence) or `"length"` (hit `max_tokens`).
    /// `"tool_calls"` is emitted when the model finishes inside a tool call.
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        stats: StreamStats,
    },
    /// Generation failed mid-stream. The error is logged + an `"error"`
    /// finish_reason is emitted so the client sees a clean termination.
    Error(String),
}

/// Options controlling the SSE stream's final chunk composition.
///
/// These are populated from the `ChatCompletionRequest` by the handler:
///   - `include_usage` ← `stream_options.include_usage`
///   - `logprobs`      ← request's `logprobs`
///
/// **ADR-040 C3 note**: per-slot association is NOT carried on this
/// struct. It is passed as a separate parameter to
/// [`generation_events_to_sse_with_slot`] so the legacy struct-literal
/// constructions in `handlers.rs` remain compile-stable (no additive
/// public-field requirement at the call site). The fields here are
/// the OpenAI-surface options only; the slot id is a Phase C
/// scheduler concept that belongs to the function signature, not the
/// wire-format options.
#[derive(Debug, Clone, Default)]
pub struct SseStreamOptions {
    /// If true, the final SSE chunk includes a `usage` field.
    pub include_usage: bool,
    /// If true, each content/reasoning delta chunk carries a `logprobs` slot.
    pub logprobs: bool,
    /// Optional system fingerprint to tag every chunk with.
    pub system_fingerprint: Option<String>,
}

/// Build the inner SSE event stream WITHOUT the outer `Sse`/keepalive
/// wrapping. Tests use this directly so they can assert on the raw frames
/// without dragging in `http_body_util` / `hyper` body-collection plumbing.
/// The public entrypoint `generation_events_to_sse` wraps this with
/// `Sse::new(...).keep_alive(...)`.
pub fn generation_events_stream(
    rx: mpsc::Receiver<GenerationEvent>,
    request_id: String,
    model_name: String,
    created: i64,
    opts: SseStreamOptions,
) -> impl Stream<Item = Result<Event, Infallible>> {
    generation_events_stream_with_metrics(rx, request_id, model_name, created, opts, None)
}

fn generation_events_stream_with_metrics(
    mut rx: mpsc::Receiver<GenerationEvent>,
    request_id: String,
    model_name: String,
    created: i64,
    opts: SseStreamOptions,
    metrics: Option<Arc<ServerMetrics>>,
) -> impl Stream<Item = Result<Event, Infallible>> {
    async_stream::stream! {
        let sfp = opts.system_fingerprint.clone();
        let include_usage = opts.include_usage;

        let role_chunk = ChatCompletionChunk {
            id: request_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_name.clone(),
            system_fingerprint: sfp.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: Some("assistant".into()),
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
            x_hf2q_timing: None,
        };
        yield Ok(Event::default().data(serde_json::to_string(&role_chunk).unwrap_or_default()));

        // Carried across token events so we can attach logprobs to the next
        // delta chunk (OpenAI pairs logprobs with the chunk whose content
        // delta they correspond to).
        let mut pending_logprobs: Option<ChoiceLogprobs> = None;

        while let Some(event) = rx.recv().await {
            match event {
                GenerationEvent::Delta { kind, text } => {
                    let text = without_written(text);
                    let (content, reasoning) = match kind {
                        DeltaKind::Content => (Some(text), None),
                        DeltaKind::Reasoning => (None, Some(text)),
                    };
                    let chunk = ChatCompletionChunk {
                        id: request_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        system_fingerprint: sfp.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta {
                                role: None,
                                content,
                                reasoning_content: reasoning,
                                tool_calls: None,
                            },
                            finish_reason: None,
                            logprobs: pending_logprobs.take(),
                        }],
                        usage: None,
                        x_hf2q_timing: None,
                    };
                    yield Ok(Event::default()
                        .data(serde_json::to_string(&chunk).unwrap_or_default()));
                }
                GenerationEvent::ToolCallDelta {
                    index,
                    id,
                    call_type,
                    name,
                    arguments,
                } => {
                    use super::schema::{ToolCallDelta, ToolCallFunctionDelta};
                    let name = name.map(without_written);
                    let arguments = arguments.map(without_written);
                    let function = if name.is_some() || arguments.is_some() {
                        Some(ToolCallFunctionDelta { name, arguments })
                    } else {
                        None
                    };
                    let chunk = ChatCompletionChunk {
                        id: request_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        system_fingerprint: sfp.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta {
                                role: None,
                                content: None,
                                reasoning_content: None,
                                tool_calls: Some(vec![ToolCallDelta {
                                    index,
                                    id,
                                    call_type,
                                    function,
                                }]),
                            },
                            finish_reason: None,
                            logprobs: None,
                        }],
                        usage: None,
                        x_hf2q_timing: None,
                    };
                    yield Ok(Event::default()
                        .data(serde_json::to_string(&chunk).unwrap_or_default()));
                }
                GenerationEvent::Logprobs(lp) => {
                    if opts.logprobs {
                        pending_logprobs = Some(lp);
                    }
                }
                GenerationEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    stats,
                } => {
                    if let Some(metrics) = metrics.as_ref() {
                        metrics.record_chat_completion_success(prompt_tokens, completion_tokens);
                    }
                    let usage = if include_usage {
                        Some(UsageStats {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens: prompt_tokens + completion_tokens,
                            // Guarantees tune-up item 5a (2026-08-20):
                            // when usage is emitted, cached_tokens is
                            // ALWAYS reported explicitly — a cache miss
                            // is `cached_tokens: 0`, never an omitted
                            // field (omission was indistinguishable
                            // from "server doesn't report caching",
                            // while unary always reported it).
                            prompt_tokens_details: Some(PromptTokensDetails {
                                cached_tokens: stats.cached_prompt_tokens.unwrap_or(0),
                            }),
                            completion_tokens_details: stats
                                .reasoning_tokens
                                .map(|reasoning_tokens| CompletionTokensDetails { reasoning_tokens }),
                        })
                    } else {
                        None
                    };
                    let timing = StreamingTimingInfo {
                        prefill_time_secs: stats.prefill_time_secs,
                        decode_time_secs: stats.decode_time_secs,
                        total_time_secs: stats.total_time_secs,
                        time_to_first_token_ms: stats.time_to_first_token_ms,
                        prefill_tokens_per_sec: stats.prefill_tokens_per_sec,
                        decode_tokens_per_sec: stats.decode_tokens_per_sec,
                        gpu_sync_count: stats.gpu_sync_count,
                        gpu_dispatch_count: stats.gpu_dispatch_count,
                    };
                    let timing = (!timing.is_empty()).then_some(timing);
                    let final_chunk = ChatCompletionChunk {
                        id: request_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        system_fingerprint: sfp.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta {
                                role: None,
                                content: None,
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: Some(finish_reason.into()),
                            logprobs: pending_logprobs.take(),
                        }],
                        usage,
                        x_hf2q_timing: timing,
                    };
                    yield Ok(Event::default()
                        .data(serde_json::to_string(&final_chunk).unwrap_or_default()));
                    yield Ok(Event::default().data("[DONE]"));
                    return;
                }
                GenerationEvent::Error(msg) => {
                    tracing::error!(error = %msg, "Generation error during streaming");
                    // iter-228a Phase-2c (Codex review of 3811f5d, finding #3
                    // medium): emit the error message as a content delta
                    // BEFORE the finish_reason chunk. Pre-Phase-2c the
                    // streaming path discarded the diagnostic — clients
                    // only saw a chunk with finish_reason='error' followed
                    // by [DONE], with no actionable message (e.g. the
                    // qwen3vl_text_forward_pending sentinel from iter-228a's
                    // engine seam was effectively invisible). Emitting the
                    // message as content matches what real OpenAI clients
                    // surface to users (Continue, OpenWebUI, etc. render
                    // delta.content even when finish_reason='error').
                    let message_chunk = ChatCompletionChunk {
                        id: request_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        system_fingerprint: sfp.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta {
                                role: None,
                                content: Some(msg.clone()),
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: None,
                            logprobs: None,
                        }],
                        usage: None,
                        x_hf2q_timing: None,
                    };
                    yield Ok(Event::default()
                        .data(serde_json::to_string(&message_chunk).unwrap_or_default()));
                    let error_chunk = ChatCompletionChunk {
                        id: request_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        system_fingerprint: sfp.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta {
                                role: None,
                                content: None,
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: Some("error".into()),
                            logprobs: None,
                        }],
                        usage: None,
                        x_hf2q_timing: None,
                    };
                    yield Ok(Event::default()
                        .data(serde_json::to_string(&error_chunk).unwrap_or_default()));
                    yield Ok(Event::default().data("[DONE]"));
                    return;
                }
            }
        }

        // Channel closed without Done/Error — sender dropped. This is
        // abnormal; emit an `error` finish_reason so clients see a clean
        // termination instead of hanging.
        tracing::warn!("Generation channel closed unexpectedly");
        let error_chunk = ChatCompletionChunk {
            id: request_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_name.clone(),
            system_fingerprint: sfp.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: None,
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: Some("error".into()),
                logprobs: None,
            }],
            usage: None,
            x_hf2q_timing: None,
        };
        yield Ok(Event::default().data(serde_json::to_string(&error_chunk).unwrap_or_default()));
        yield Ok(Event::default().data("[DONE]"));
    }
}

/// 15-second SSE keepalive interval (Decision #20).
///
/// Exposed as a `pub const` so tests can pin the value without
/// constructing an `Sse<...>` + introspecting axum internals. Changing
/// this constant changes the wire-level keepalive cadence — see
/// ADR-040 §1.4 (client-invisibility contract): under
/// `SchedulerPolicy::FifoSerial`, the byte output at
/// N=1 must remain byte-identical to pre-ADR-040, which includes
/// keeping this interval at 15s.
pub const SSE_KEEPALIVE_INTERVAL_SECS: u64 = 15;

/// Empty comment text for keepalive frames (proxies + OpenAI SDK clients
/// tolerate the bare `:\n\n` frame).
pub const SSE_KEEPALIVE_TEXT: &str = "";

/// Public entrypoint: build an `Sse` response from a `GenerationEvent` stream.
///
/// Follows the OpenAI SSE format:
///   1. First chunk:   `delta: {"role": "assistant"}`
///   2. Token chunks:  `delta: {"content": "..."}` or
///                     `delta: {"reasoning_content": "..."}`
///   3. Tool chunks:   `delta: {"tool_calls": [...]}`
///   4. Final chunk:   `finish_reason: "stop" | "length" | "tool_calls" | "error"`
///                     (with `usage` when `include_usage`)
///   5. Terminator:    `data: [DONE]`
///
/// The returned `Sse<...>` has a 15-second keepalive layer (Decision #20) —
/// an empty SSE comment (`:\n\n`) is sent if no chunks have been written for
/// 15s. This prevents reverse-proxy and client idle-timeout disconnects.
///
/// # ADR-040 §6 Phase C C3 — per-slot keepalive seam
///
/// **cfa-iter-A5b MINOR #1 wording fix**: this section was previously
/// titled "per-slot keepalive accounting", which overclaimed —
/// `slot_id` is traced ONCE at stream construction, not per
/// keepalive frame. The 15-second keepalive itself IS wired through
/// axum's `KeepAlive`; what C3 added is a typed SEAM for future
/// per-slot attribution (per-frame accounting is a future iter).
///
/// The keepalive timer is implemented by axum's `KeepAlive`, whose
/// "last-emission" clock lives entirely inside the returned `Sse<...>`
/// future — i.e. per-`generation_events_to_sse`-call. Under
/// [`crate::serve::scheduler::SchedulerPolicy::FifoSerial`] (today,
/// `max_slots=1`) there is at most one such call in flight per engine,
/// so per-stream ≡ per-slot. Under
/// [`crate::serve::scheduler::SchedulerPolicy::InflightBatched`] (gated
/// behind `EngineMode::SlotAware { max_slots = N }` at Phase C2c
/// future), N concurrent handler futures each invoke this function
/// once, each gets its own `Sse<...>` + its own `KeepAlive` timer —
/// per-stream remains ≡ per-slot. **No cross-stream state aggregation**
/// is required to satisfy the "per-slot keepalive seam" promise in
/// ADR-040 §6 Phase C row C3; the structural shape is correct by
/// construction.
///
/// This entrypoint preserves the pre-C3 4-arg signature for the
/// existing `handlers.rs` call sites — it delegates to
/// [`generation_events_to_sse_with_slot`] with `slot_id = None`, which
/// is the FifoSerial path. Phase C2c+ will switch the handler call
/// site to [`generation_events_to_sse_with_slot`] directly so the
/// scheduler-allocated `SlotId.0` can be threaded through.
pub fn generation_events_to_sse(
    rx: mpsc::Receiver<GenerationEvent>,
    request_id: String,
    model_name: String,
    created: i64,
    opts: SseStreamOptions,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    generation_events_to_sse_with_slot(rx, request_id, model_name, created, opts, None)
}

/// Build an SSE response whose successful terminal event contributes to the
/// process-wide chat-completion and token counters. The legacy public encoder
/// remains metrics-neutral for callers and focused wire-format tests that do
/// not own server state.
pub(crate) fn generation_events_to_sse_with_metrics(
    rx: mpsc::Receiver<GenerationEvent>,
    request_id: String,
    model_name: String,
    created: i64,
    opts: SseStreamOptions,
    metrics: Arc<ServerMetrics>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    Sse::new(generation_events_stream_with_metrics(
        rx,
        request_id,
        model_name,
        created,
        opts,
        Some(metrics),
    ))
    .keep_alive(
        KeepAlive::new()
            .interval(std::time::Duration::from_secs(SSE_KEEPALIVE_INTERVAL_SECS))
            .text(SSE_KEEPALIVE_TEXT),
    )
}

/// Metrics-aware SSE whose stream owns an arbitrary lifetime guard. The
/// guard is dropped only when the stream terminates or the HTTP body is
/// dropped, which lets ADR-047 bind a model lease to the complete SSE body.
pub(crate) fn generation_events_to_sse_with_metrics_and_guard<G>(
    rx: mpsc::Receiver<GenerationEvent>,
    request_id: String,
    model_name: String,
    created: i64,
    opts: SseStreamOptions,
    metrics: Arc<ServerMetrics>,
    guard: G,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>>
where
    G: Send + 'static,
{
    let inner = generation_events_stream_with_metrics(
        rx,
        request_id,
        model_name,
        created,
        opts,
        Some(metrics),
    );
    let guarded = async_stream::stream! {
        let _guard = guard;
        futures::pin_mut!(inner);
        while let Some(item) = inner.next().await {
            yield item;
        }
    };
    Sse::new(guarded).keep_alive(
        KeepAlive::new()
            .interval(std::time::Duration::from_secs(SSE_KEEPALIVE_INTERVAL_SECS))
            .text(SSE_KEEPALIVE_TEXT),
    )
}

/// **ADR-040 §6 Phase C C3** — slot-aware variant of
/// [`generation_events_to_sse`]. Accepts an optional `slot_id: Option<u32>`
/// carrying the scheduler-allocated `SlotId.0` for this stream.
///
/// The argument is `Option<u32>` (rather than
/// `Option<crate::serve::multi_seq_kv::SlotId>`) so this module remains
/// decoupled from `multi_seq_kv` — `sse.rs` is a wire-format encoder and
/// intentionally does not import the scheduler/KV types.
///
/// Semantics:
/// - **`slot_id = None` (FifoSerial today)**: legacy shape; the
///   per-stream `Sse<...>` + `KeepAlive` is the per-slot scope by
///   construction (`max_slots = 1`). Byte-identical to pre-C3 behaviour
///   (ADR-040 §1.4 client-invisibility contract). No tracing emitted on
///   the hot path.
/// - **`slot_id = Some(_)` (SlotAware future, C2c+)**: the handler
///   populates this from `SlotHandle::slot_id().0` so per-slot tracing
///   + `/metrics` can attribute keepalive frames to the physical slot.
///   The 15s interval ([`SSE_KEEPALIVE_INTERVAL_SECS`]) +
///   empty-comment-text ([`SSE_KEEPALIVE_TEXT`]) contract is unchanged
///   regardless of `slot_id`, preserving ADR-040 §1.4's "continuous
///   batching changes WHEN the request executes, not the
///   request/response shape" contract.
///
/// # Why a separate function (not an additional field on
/// [`SseStreamOptions`])
///
/// Adding a public field to `SseStreamOptions` would break the
/// existing struct-literal construction at
/// `src/serve/api/handlers.rs::chat_completions_stream` (which
/// constructs `SseStreamOptions { include_usage, logprobs,
/// system_fingerprint }` without a `..Default::default()` tail). The
/// brief for iter-C3 constrains edits to `sse.rs` + `schema.rs` +
/// the ADR doc, so a field addition would require an edit to
/// `handlers.rs` outside scope. The function-signature approach
/// preserves the wire-format struct's surface AND keeps the slot id
/// as a scheduler concept that lives on the function call, not the
/// per-chunk options.
pub fn generation_events_to_sse_with_slot(
    rx: mpsc::Receiver<GenerationEvent>,
    request_id: String,
    model_name: String,
    created: i64,
    opts: SseStreamOptions,
    slot_id: Option<u32>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    // ADR-040 C3: record the per-slot association at stream
    // construction so /metrics + diagnostics can correlate the stream
    // with the responsible physical slot when SlotAware lands
    // (C2c+).  Under FifoSerial slot_id is None and we emit no trace
    // — the hot path remains byte-identical to pre-C3.
    //
    // cfa-iter-A5b MINOR #1 wording fix: this trace fires ONCE at
    // construction, not per keepalive frame; previous "per-slot
    // accounting" wording overclaimed. Per-frame attribution is a
    // future iter.
    if let Some(slot_id_value) = slot_id {
        tracing::trace!(
            request_id = %request_id,
            slot_id = slot_id_value,
            keepalive_interval_secs = SSE_KEEPALIVE_INTERVAL_SECS,
            "sse stream constructed (ADR-040 C3 per-slot seam)"
        );
    }
    Sse::new(generation_events_stream(
        rx, request_id, model_name, created, opts,
    ))
    .keep_alive(
        KeepAlive::new()
            .interval(std::time::Duration::from_secs(SSE_KEEPALIVE_INTERVAL_SECS))
            .text(SSE_KEEPALIVE_TEXT),
    )
}
