//! Exact, opt-in Qwen4 chat consumer. The ordinary family registry uses
//! textual splitters; this protocol instead owns control IDs end to end.
//! Registration is for a graph already admitted by the artifact/launch owner,
//! never by a substring of a client-supplied model name.
mod decode;
mod request;
mod schedule;
mod server;
mod slot;
#[cfg(test)]
mod tests;
mod tools;
mod turn;
mod vision;
mod vocabulary;
mod worker;

pub(in crate::serve) use server::{serve, Model};
pub(in crate::serve) use worker::generate;

use super::{
    middleware::{bearer_auth, cors_layer, request_id_layer},
    schema::{
        ApiError, ChatCompletionChoice, ChatCompletionResponse, ChatMessage,
        CompletionTokensDetails, MessageContent, PromptTokensDetails, ToolCall, ToolCallFunction,
        UsageStats,
    },
    sse::{
        generation_events_to_sse_with_metrics, DeltaKind, GenerationEvent, SseStreamOptions,
        StreamStats,
    },
    state::{AppState, ServerMetrics},
};
use crate::{arch::entries::qwen4exp::ENTRY, core::qwen4_encoding::Qwen4Tokenizer};
use anyhow::{ensure, Result};
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    middleware::{from_fn, from_fn_with_state},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use decode::Decode;
use request::Request;
use std::{
    sync::{atomic::Ordering::Relaxed, Arc},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;
use vocabulary::Vocabulary;

/// G2 owns weights, prefix state and rollback. Each returned logits row is
/// scratch (sampling modifies it); never expose a cached prefix's saved row.
/// Poll cancellation between bounded native submissions, including prefill.
/// `finish(false)` must discard *all* pending rows and join outstanding work,
/// even after a failed prefill. `finish(true)` publishes only processed IDs,
/// not a final sampled token that was never fed back into the graph.
trait Graph {
    fn prefill(&mut self, req: &Request, cancel: &dyn Fn() -> bool) -> Result<(usize, &mut [f32])>;
    fn decode(&mut self, id: u32, req: &Request, cancel: &dyn Fn() -> bool) -> Result<&mut [f32]>;
    fn finish(&mut self, commit: bool) -> Result<()>;
}

#[cfg(test)]
struct Endpoint {
    state: AppState,
    model: String,
    context: usize,
    vocab: Arc<Vocabulary>,
    queue: mpsc::Sender<Job>,
}

#[cfg(test)]
/// Mount this chat route *instead* of the textual-template handler on the
/// already admitted Qwen4 endpoint. There is no default engine registration.
pub(crate) fn register(
    state: AppState,
    architecture: &str,
    model: String,
    context: usize,
    tokenizer: Qwen4Tokenizer,
) -> Result<(Router, mpsc::Receiver<Job>)> {
    ensure!(
        architecture == ENTRY.arch,
        "expected exact Qwen4 architecture"
    );
    ensure!(
        std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        "Qwen4 serving requires HF2Q_UNSAFE_EXPERIMENTS=1"
    );
    ensure!(
        !model.is_empty() && (1..=1_048_576).contains(&context),
        "invalid Qwen4 endpoint"
    );
    ensure!(
        state.config.queue_capacity != 0,
        "Qwen4 requires a bounded generation queue"
    );
    let (queue, jobs) = mpsc::channel(state.config.queue_capacity);
    let endpoint = Arc::new(Endpoint {
        state: state.clone(),
        model,
        context,
        vocab: Arc::new(Vocabulary::new(tokenizer)?),
        queue,
    });
    let route = Router::new()
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(8 * 1024 * 1024))
        .layer(from_fn_with_state(state.clone(), bearer_auth))
        .layer(from_fn(request_id_layer))
        .layer(cors_layer(&state.config.cors_allowed_origins))
        .with_state(endpoint);
    Ok((route, jobs))
}

pub(crate) struct Job {
    id: String,
    req: Request,
    vocab: Arc<Vocabulary>,
    tx: mpsc::Sender<GenerationEvent>,
    metrics: Arc<ServerMetrics>,
    start: Instant,
    timeout: u64,
    namespace: [u8; 32],
    shutdown: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(test)]
async fn chat(State(endpoint): State<Arc<Endpoint>>, body: Bytes) -> Result<Response, ApiError> {
    let start = Instant::now();
    let metrics = &endpoint.state.metrics;
    metrics.requests_total.fetch_add(1, Relaxed);
    let permit = endpoint.queue.try_reserve().map_err(|e| match e {
        mpsc::error::TrySendError::Full(_) => {
            metrics.chat_completions_queue_full.fetch_add(1, Relaxed);
            ApiError::queue_full()
        }
        mpsc::error::TrySendError::Closed(_) => ApiError::engine_failed("Qwen4 worker unavailable"),
    })?;
    let source = endpoint.clone();
    let req = tokio::task::spawn_blocking(move || {
        request::prepare(
            &body,
            &source.model,
            source.context,
            &source.state.config,
            &source.vocab,
            false,
        )
    })
    .await
    .map_err(|_| ApiError::internal_error())?
    .inspect_err(|_| {
        metrics.requests_rejected_total.fetch_add(1, Relaxed);
    })?;
    respond(
        &endpoint.state,
        &endpoint.model,
        endpoint.vocab.clone(),
        req,
        start,
        permit,
        [0; 32],
        Arc::default(),
    )
    .await
}

async fn respond(
    state: &AppState,
    model: &str,
    vocab: Arc<Vocabulary>,
    req: Request,
    start: Instant,
    permit: mpsc::Permit<'_, Job>,
    namespace: [u8; 32],
    shutdown: Arc<std::sync::atomic::AtomicBool>,
) -> Result<Response, ApiError> {
    let metrics = &state.metrics;
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let stream = req.stream;
    let opts = SseStreamOptions {
        include_usage: req.usage,
        system_fingerprint: state.config.system_fingerprint.clone(),
        ..Default::default()
    };
    let (tx, rx) = mpsc::channel(32 + 1);
    metrics.chat_completions_started.fetch_add(1, Relaxed);
    permit.send(Job {
        id: id.clone(),
        req,
        vocab,
        tx,
        metrics: metrics.clone(),
        start,
        timeout: state.config.request_timeout_seconds,
        namespace,
        shutdown,
    });
    if stream {
        Ok(generation_events_to_sse_with_metrics(
            rx,
            id,
            model.into(),
            created,
            opts,
            metrics.clone(),
        )
        .into_response())
    } else {
        unary(rx, id, model, created, opts.system_fingerprint, metrics).await
    }
}

async fn unary(
    mut rx: mpsc::Receiver<GenerationEvent>,
    id: String,
    model: &str,
    created: i64,
    system_fingerprint: Option<String>,
    metrics: &ServerMetrics,
) -> Result<Response, ApiError> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    let mut pending = None;
    while let Some(event) = rx.recv().await {
        match event {
            GenerationEvent::Delta { kind, text } => match kind {
                DeltaKind::Content => content.push_str(&text),
                DeltaKind::Reasoning => reasoning.push_str(&text),
            },
            GenerationEvent::ToolCallDelta {
                index,
                id: Some(call_id),
                call_type: Some(call_type),
                name: Some(name),
                arguments: None,
            } if calls.len() == index && pending.is_none() => {
                pending = Some((call_id, call_type, name));
            }
            GenerationEvent::ToolCallDelta {
                index,
                id: None,
                call_type: None,
                name: None,
                arguments: Some(arguments),
            } if calls.len() == index => {
                let (call_id, call_type, name) =
                    pending.take().ok_or_else(ApiError::internal_error)?;
                calls.push(ToolCall {
                    id: call_id,
                    call_type,
                    function: ToolCallFunction { name, arguments },
                });
            }
            GenerationEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                stats,
            } => {
                metrics.record_chat_completion_success(prompt_tokens, completion_tokens);
                let cached_tokens = stats.cached_prompt_tokens.unwrap_or_default();
                let message = ChatMessage {
                    role: "assistant".into(),
                    content: (!content.is_empty() || calls.is_empty())
                        .then_some(MessageContent::Text(content)),
                    reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                    tool_calls: (!calls.is_empty()).then_some(calls),
                    tool_call_id: None,
                    name: None,
                };
                let mut response = Json(ChatCompletionResponse {
                    id,
                    object: "chat.completion",
                    created,
                    model: model.into(),
                    system_fingerprint,
                    choices: vec![ChatCompletionChoice {
                        index: 0,
                        message,
                        finish_reason: finish_reason.into(),
                        logprobs: None,
                    }],
                    usage: UsageStats {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                        prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
                        completion_tokens_details: stats
                            .reasoning_tokens
                            .map(|reasoning_tokens| CompletionTokensDetails { reasoning_tokens }),
                    },
                    x_hf2q_timing: None,
                })
                .into_response();
                response
                    .headers_mut()
                    .insert("x-hf2q-cached-tokens", cached_tokens.into());
                return Ok(response);
            }
            GenerationEvent::Error(message) => return Err(ApiError::generation_error(message)),
            _ => return Err(ApiError::internal_error()),
        }
    }
    Err(ApiError::engine_failed(
        "Qwen4 worker closed without completion",
    ))
}
