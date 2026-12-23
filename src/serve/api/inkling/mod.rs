//! Inkling's native HTTP protocol, shared by the strict source control and
//! ordinary public GGUF serving. Both use one bounded native worker queue.
mod activation;
mod constraints;
mod decode;
pub(crate) mod native;
mod request;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::{panel::PanelRequest, GreedyControl};

use super::{
    middleware::{bearer_auth, cors_layer, request_id_layer},
    schema::{
        ApiError, ChatCompletionChoice, ChatCompletionResponse, ChatMessage,
        CompletionTokensDetails, MessageContent, PromptTokensDetails, ToolCall, ToolCallFunction,
        UsageStats,
    },
    sse::{generation_events_to_sse_with_metrics, DeltaKind, GenerationEvent, SseStreamOptions},
    state::{AppState, ServerMetrics},
};
use crate::arch::entries::inkling2_loop::{ENTRY, REPO, REVISION};
use crate::inference::glp::{
    envelope::{Envelope, Index},
    GlpMode,
};
use crate::inference::models::inkling2_loop::{
    forward::recovery::ProjectedSpan, MAX_IMAGES, MAX_IMAGE_PIXELS, MAX_IMAGE_TOKENS,
};
use anyhow::{ensure, Result};
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Path, State},
    http::HeaderMap,
    middleware::{from_fn, from_fn_with_state},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use decode::Vocabulary;
use request::{Defaults, Request};
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{mpsc, oneshot};

const ALIAS: &str = "Inkling-2-Mini";

fn known_model(name: &str) -> bool {
    matches!(name, REPO | ALIAS)
}

struct RuntimeModel {
    id: String,
    aliases: Vec<String>,
    image: bool,
    public: bool,
    owned_by: String,
}

impl RuntimeModel {
    fn source() -> Self {
        Self {
            id: REPO.into(),
            aliases: vec![ALIAS.into()],
            image: true,
            public: false,
            owned_by: "thinkingmachines".into(),
        }
    }

    fn accepts(&self, name: &str) -> bool {
        name == self.id || self.aliases.iter().any(|alias| alias == name)
    }
}

/// Keep only the applied policy in HTTP state, never the vector or its path.
#[derive(serde::Serialize)]
struct GlpReport {
    identity: String,
    alpha: f32,
    hook: &'static str,
    mode: &'static str,
    index: Index,
    version: u32,
}

impl From<&Envelope> for GlpReport {
    fn from(glp: &Envelope) -> Self {
        let coords = glp.coordinates().expect("Inkling requires a site envelope");
        Self {
            identity: hex::encode(glp.cache_identity()),
            alpha: glp.alpha(),
            hook: glp.vector().hook_point.as_str(),
            mode: match glp.vector().mode {
                GlpMode::Add => "add",
                GlpMode::Project => "project",
            },
            index: coords.index,
            version: coords.version,
        }
    }
}

struct Endpoint {
    app: AppState,
    model: RuntimeModel,
    context: usize,
    slots: usize,
    persistent: bool,
    gate: Arc<activation::Gate>,
    defaults: Defaults,
    arithmetic: &'static str,
    binary_sha256: String,
    activation: String,
    vocab: Arc<Vocabulary>,
    queue: mpsc::Sender<Job>,
    outstanding: Arc<AtomicUsize>,
}

// One writer per job. Leave one slot for the terminal even when the peer
// stops reading. A dropped owner closes every stream without a blocking send:
// unary treats EOF as engine_failed, SSE emits error and [DONE].
struct Delivery {
    tx: mpsc::Sender<GenerationEvent>,
    start: Instant,
    timeout_seconds: u64,
    outstanding: Arc<AtomicUsize>,
    ui: Option<crate::serve::operator_ui::RequestLifecycle>,
    ui_outcome: &'static str,
}

impl Delivery {
    fn new(
        start: Instant,
        timeout_seconds: u64,
        outstanding: Arc<AtomicUsize>,
    ) -> (Self, mpsc::Receiver<GenerationEvent>) {
        let (tx, rx) = mpsc::channel(33);
        outstanding.fetch_add(1, Relaxed);
        (
            Self {
                tx,
                start,
                timeout_seconds,
                outstanding,
                ui: None,
                ui_outcome: "cancelled",
            },
            rx,
        )
    }

    fn expired(&self) -> bool {
        self.timeout_seconds != 0 && self.start.elapsed().as_secs() >= self.timeout_seconds
    }

    fn cancelled(&self) -> bool {
        self.tx.is_closed() || self.expired()
    }

    fn delta(&self, event: GenerationEvent) -> Result<()> {
        ensure!(self.tx.capacity() > 1, "Inkling output stalled");
        self.tx
            .try_send(event)
            .map_err(|_| anyhow::anyhow!("Inkling client disconnected"))
    }

    fn cancellation_reason(&self) -> &'static str {
        if self.expired() {
            "Inkling request timed out"
        } else {
            "Inkling server stopping"
        }
    }

    fn cancel(&self) {
        if !self.tx.is_closed() {
            let _ = self.tx.try_send(GenerationEvent::Error(self.cancellation_reason().into()));
        }
    }
}

impl Drop for Delivery {
    fn drop(&mut self) {
        if let Some(ui) = &self.ui {
            ui.finish(self.ui_outcome);
        }
        self.outstanding.fetch_sub(1, Relaxed);
    }
}

struct Job {
    id: String,
    req: Request,
    session: Option<String>,
    delivery: Delivery,
    image_validation: Option<oneshot::Sender<Result<(), ApiError>>>,
    projected: Vec<ProjectedSpan>,
}

pub(crate) fn check_gate() -> Result<()> {
    ensure!(
        std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        "Inkling requires HF2Q_UNSAFE_EXPERIMENTS=1"
    );
    Ok(())
}

/// A fresh queue, immutable profile, tokenizer and generation ID per load.
/// The native owner must close and drain this queue before dropping its target.
fn activate(
    app: AppState,
    context: usize,
    slots: usize,
    persistent: bool,
    gate: Arc<activation::Gate>,
    mut defaults: Defaults,
    vocab: Arc<Vocabulary>,
    arithmetic: &'static str,
    binary_sha256: String,
    model: RuntimeModel,
) -> Result<(Router, mpsc::Receiver<Job>)> {
    check_gate()?;
    defaults.repetition_penalty = app
        .config
        .default_repetition_penalty
        .or(defaults.repetition_penalty);
    defaults.thinking_token_budget = app
        .config
        .default_thinking_token_budget
        .or(defaults.thinking_token_budget);
    defaults.tool_thinking_token_budget = app
        .config
        .default_tool_thinking_token_budget
        .or(defaults.tool_thinking_token_budget);
    defaults.validate()?;
    ensure!(
        !gate.identity.is_empty() && (1..=1_048_576).contains(&context),
        "invalid Inkling activation"
    );
    ensure!(app.config.queue_capacity > 0, "a bounded queue is required");
    let (queue, jobs) = mpsc::channel(app.config.queue_capacity);
    let endpoint = Arc::new(Endpoint {
        app: app.clone(),
        model,
        context,
        slots,
        persistent,
        gate,
        defaults,
        vocab,
        arithmetic,
        binary_sha256,
        activation: uuid::Uuid::new_v4().simple().to_string(),
        queue,
        outstanding: Arc::default(),
    });
    let mut router = Router::new();
    if endpoint.gate.deferred {
        router = router.route("/hf2q/v1/models/activate", post(activation::select));
    }
    let router = router
        .route(
            "/shutdown",
            post(|State(e): State<Arc<Endpoint>>| async move {
                super::handlers::shutdown_response(&e.app, e.persistent)
            }),
        )
        .route(
            "/metrics",
            get(|State(e): State<Arc<Endpoint>>| async move {
                super::handlers::metrics(State(e.app.clone())).await
            }),
        )
        .route("/v1/chat/completions", post(chat))
        .route("/v1/models", get(models))
        .route("/v1/models/*name", get(self::model))
        .route(
            "/v1/embeddings",
            post(|| async { ApiError::embeddings_unsupported(ENTRY.arch) }),
        )
        .route(
            "/v1/audio/transcriptions",
            post(|| async { request::unsupported("audio") }),
        )
        .route(
            "/v1/audio/speech",
            post(|| async { request::unsupported("audio") }),
        )
        .route(
            "/v1/videos",
            post(|| async { request::unsupported("video") }),
        )
        .route("/hf2q/v1/runtime", get(runtime))
        .route(
            "/readyz",
            get(|State(e): State<Arc<Endpoint>>| async move { endpoint_probe(&e, true) }),
        )
        .route(
            "/health",
            get(|State(e): State<Arc<Endpoint>>| async move { endpoint_probe(&e, false) }),
        )
        .fallback(super::middleware::fallback)
        .layer(DefaultBodyLimit::max(8 * 1024 * 1024))
        .layer(from_fn_with_state(app.clone(), bearer_auth))
        .layer(from_fn(request_id_layer))
        .layer(cors_layer(&app.config.cors_allowed_origins))
        .with_state(endpoint);
    Ok((router, jobs))
}

fn unavailable(closed: bool) -> ApiError {
    if closed {
        worker_failed()
    } else {
        ApiError::engine_failed("Inkling is not active; use /hf2q/v1/models/activate")
    }
}

fn probe<T>(
    queue: &mpsc::Sender<T>,
    context: usize,
    loaded: bool,
    require_ready: bool,
) -> Result<Json<Value>, ApiError> {
    let ready = loaded && !queue.is_closed();
    if require_ready && !ready {
        return Err(unavailable(queue.is_closed()));
    }
    Ok(Json(
        json!({"status":if ready {"ok"} else {"error"},"ready":ready,
        "model":ready.then_some(REPO),"context_length":ready.then_some(context)}),
    ))
}

fn endpoint_probe(e: &Endpoint, require_ready: bool) -> Result<Json<Value>, ApiError> {
    let Json(mut report) = probe(&e.queue, e.context, e.gate.loaded(), require_ready)?;
    report["model"] = if e.ready() {
        json!(e.model.id)
    } else {
        Value::Null
    };
    Ok(Json(report))
}

fn worker_failed() -> ApiError {
    ApiError::engine_failed("Inkling worker unavailable; restart the process")
}

fn model_info(e: &Endpoint, name: &str, loaded: bool) -> Value {
    json!({"id":name,"object":"model","created":0,"owned_by":e.model.owned_by,
           "arch":ENTRY.arch,"loaded":loaded,"context_length":e.context,"candidate_id":e.gate.identity,
           "input_modalities":if e.model.image {json!(["text","image"])} else {json!(["text"])},
           "output_modalities":["text"],"experimental":true})
}

async fn models(State(e): State<Arc<Endpoint>>) -> Json<Value> {
    Json(json!({"object":"list","data":[model_info(&e, &e.model.id, e.ready())]}))
}

async fn model(
    State(e): State<Arc<Endpoint>>,
    Path(name): Path<String>,
) -> Result<Json<Value>, ApiError> {
    if !e.model.accepts(&name) {
        return Err(ApiError::model_not_found(&name));
    }
    Ok(Json(model_info(&e, &name, e.ready())))
}

async fn runtime(State(e): State<Arc<Endpoint>>) -> Json<Value> {
    // The optional one-model gate is not the ordinary multi-model pool.
    let (revision, policy) = e.gate.snapshot();
    let ready = policy.is_some() && !e.queue.is_closed();
    Json(json!({
        "schema_version":if e.model.public {"hf2q.inkling.public.v1"} else {"hf2q.inkling.control.v1"},
        "model":e.model.id, "aliases":e.model.aliases, "alias":(!e.model.public).then_some(ALIAS),
        "revision":(!e.model.public).then_some(REVISION), "artifact":e.gate.identity,
        "binary_sha256":(!e.model.public).then_some(&e.binary_sha256),
        "activation":ready.then_some(&e.activation), "arithmetic":e.arithmetic, "source_numeric":false,
        "qualified":false, "ready":ready, "context_length":e.context,"pool_revision":revision,
        "outstanding_requests":e.outstanding.load(Relaxed),"request_timeout_seconds":e.app.config.request_timeout_seconds,
        "scheduler":if !e.model.public { "cooperative-control" } else { match e.app.config.engine_mode {
            super::engine::EngineMode::SerialFifo => "serial_fifo",
            super::engine::EngineMode::SlotAware { .. } => "slot_aware",
        }},
        "scheduler_origin":e.app.config.scheduler_origin.as_wire_str(),
        "max_slots_origin":e.app.config.max_slots_origin.as_wire_str(),
        "port":e.app.config.port, "port_origin":e.app.config.port_origin.as_wire_str(),
        "slots":e.slots, "sampling_defaults":e.defaults.describe(),
        "overflow_policy":"reject",
        "glp":policy,
        "gcd":{"prose":e.app.config.gcd,"schema":e.app.config.gcd_schema_grammar.is_some(),"locked":e.app.config.gcd_schema_locked},
        "capabilities":{"chat":true,"tools":true,"embeddings":false,"audio":false,
            "video":false,"image":e.model.image,"kv_persist":e.persistent,"model_activation":e.gate.deferred},
        "image_limits":{"count":MAX_IMAGES,"pixels":MAX_IMAGE_PIXELS,"tokens":MAX_IMAGE_TOKENS.min(e.context)},
    }))
}

async fn chat(
    State(e): State<Arc<Endpoint>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    if !e.gate.loaded() {
        return Err(unavailable(e.queue.is_closed()));
    }
    let start = Instant::now();
    let metrics = &e.app.metrics;
    metrics.requests_total.fetch_add(1, Relaxed);
    let session = headers
        .get("x-hf2q-session-id")
        .map(|h| {
            h.to_str()
                .ok()
                .filter(|s| !s.is_empty() && s.len() <= 128)
                .map(str::to_owned)
                .ok_or_else(|| request::invalid("x-hf2q-session-id", "invalid session identifier"))
        })
        .transpose()?;
    // Retain the queue grant through blocking header/render preparation even
    // if the HTTP future is cancelled. Pixels belong only to the native front.
    let permit = e
        .queue
        .clone()
        .try_reserve_owned()
        .map_err(|err| match err {
            mpsc::error::TrySendError::Full(_) => {
                metrics.chat_completions_queue_full.fetch_add(1, Relaxed);
                ApiError::queue_full()
            }
            mpsc::error::TrySendError::Closed(_) => worker_failed(),
        })?;
    let source = e.clone();
    let (req, permit) = tokio::task::spawn_blocking(move || {
        request::prepare_named(
            &body,
            source.context,
            &source.defaults,
            &source.vocab,
            &source.app.config,
            |name| source.model.accepts(name),
        )
        .map(|req| (req, permit))
    })
    .await
    .map_err(|_| ApiError::internal_error())?
    .inspect_err(|_| {
        metrics.requests_rejected_total.fetch_add(1, Relaxed);
    })?;
    if !e.model.image && !req.images.is_empty() {
        return Err(ApiError::no_mmproj_loaded());
    }
    let generation = uuid::Uuid::new_v4();
    let id = format!("chatcmpl-{}", generation.simple());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let stream = req.stream;
    let (image_validation, validation) = if req.images.is_empty() {
        (None, None)
    } else {
        let (tx, rx) = oneshot::channel();
        (Some(tx), Some(rx))
    };
    let model = req.model.clone();
    let options = SseStreamOptions {
        include_usage: req.usage,
        system_fingerprint: Some(e.activation.clone()),
        ..Default::default()
    };
    let p = &req.sampling;
    let effective = json!({"effort":req.effort,"budget":req.budget,"max_tokens":p.max_tokens,
        "temperature":p.temperature,"top_p":p.top_p,"top_k":p.top_k,"min_p":p.min_p,
        "seed":p.seed,"repetition_penalty":p.repetition_penalty,"frequency_penalty":req.frequency,"presence_penalty":req.presence});
    // A permit acquired before tokenizer work can outlive a retired receiver.
    if e.queue.is_closed() {
        return Err(worker_failed());
    }
    let (mut delivery, rx) = Delivery::new(
        start,
        e.app.config.request_timeout_seconds,
        e.outstanding.clone(),
    );
    delivery.ui = crate::serve::operator_ui::track_request(
        "inkling2_loop",
        generation.as_u64_pair().0,
        None,
        if e.slots == 1 {
            "serial_fifo"
        } else {
            "slot_aware"
        },
        req.prompt.len(),
        req.sampling.max_tokens,
    );
    metrics.chat_completions_started.fetch_add(1, Relaxed);
    permit.send(Job {
        id: id.clone(),
        req,
        session,
        delivery,
        image_validation,
        projected: Vec::new(),
    });
    // Validate real pixels on the native projection owner before committing
    // even SSE headers. Text requests do not wait for an acknowledgement.
    if let Some(validation) = validation {
        validation
            .await
            .map_err(|_| worker_failed())?
            .inspect_err(|_| {
                metrics.requests_rejected_total.fetch_add(1, Relaxed);
            })?;
    }
    let mut response = if stream {
        generation_events_to_sse_with_metrics(rx, id, model, created, options, metrics.clone())
            .into_response()
    } else {
        unary(rx, id, model, created, options.system_fingerprint, metrics).await?
    };
    response.headers_mut().insert(
        "x-hf2q-inkling-settings",
        effective
            .to_string()
            .parse()
            .map_err(|_| ApiError::internal_error())?,
    );
    Ok(response)
}

async fn unary(
    mut rx: mpsc::Receiver<GenerationEvent>,
    id: String,
    model: String,
    created: i64,
    system_fingerprint: Option<String>,
    metrics: &ServerMetrics,
) -> Result<Response, ApiError> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    while let Some(event) = rx.recv().await {
        match event {
            GenerationEvent::Delta {
                kind: DeltaKind::Content,
                text,
            } => content.push_str(&text),
            GenerationEvent::Delta {
                kind: DeltaKind::Reasoning,
                text,
            } => reasoning.push_str(&text),
            GenerationEvent::ToolCallDelta {
                index,
                id: Some(id),
                call_type: Some(call_type),
                name: Some(name),
                arguments: None,
            } if index == calls.len() => {
                calls.push(ToolCall {
                    id,
                    call_type,
                    function: ToolCallFunction {
                        name,
                        arguments: String::new(),
                    },
                });
            }
            GenerationEvent::ToolCallDelta {
                index,
                id: None,
                call_type: None,
                name: None,
                arguments: Some(arguments),
            } => {
                let call = calls.get_mut(index).ok_or_else(ApiError::internal_error)?;
                call.function.arguments = arguments;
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
                    model,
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
            GenerationEvent::Error(reason) => return Err(ApiError::generation_error(reason)),
            _ => return Err(ApiError::internal_error()),
        }
    }
    Err(ApiError::engine_failed(
        "Inkling worker closed without completion",
    ))
}
