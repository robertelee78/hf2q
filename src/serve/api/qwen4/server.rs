//! The one model this server was started with. Request strings only name it;
//! they never become filesystem paths, Hub references or download authority.
mod pool;

use super::*;
use crate::inference::models::qwen4exp::files::Files;
use crate::serve::{
    api::{control::ModelActivationRequest, handlers},
    multi_model::{EngineConfig, LoadedPool},
};
use anyhow::Context;
use axum::{extract::Query, http::HeaderMap, routing::get};
use pool::Pool;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    net::TcpListener,
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering::Release},
};
use tokio::sync::{Mutex, Semaphore};

pub(in crate::serve) struct Model {
    pub id: String,
    pub path: PathBuf,
    /// Holds the open files, so a replaced file cannot change the model.
    pub files: Arc<Files>,
    pub quant: String,
    pub context: usize,
    pub peak: u64,
}

impl Model {
    fn candidate(&self) -> String {
        hex::encode(self.files.identity())
    }

    /// Clients name the model by its id, its path or its file name.
    fn answers(&self, name: &str) -> bool {
        self.id == name
            || self.path.as_os_str() == name
            || self.path.file_name().is_some_and(|file| file == name)
    }

    fn json(&self, loaded: bool) -> Value {
        json!({
            "object":"model", "id":self.id, "created":0, "owned_by":"hf2q",
            "architecture":ENTRY.arch, "quant":self.quant, "loaded":loaded,
            "context_length":self.context, "peak_bytes":self.peak,
            "candidate_id":self.candidate(), "vision":self.files.projector().is_some(),
            "request_model":self.id, "selectable":true, "qualified":false,
        })
    }
}

struct Service {
    state: AppState,
    catalog: Vec<Model>,
    vocab: Arc<Vocabulary>,
    pool: Arc<Mutex<Pool>>,
    pending: Semaphore,
    shutdown: Arc<AtomicBool>,
}

impl Service {
    fn index(&self, model: &str) -> Result<usize, ApiError> {
        self.catalog
            .iter()
            .position(|m| m.answers(model))
            .ok_or_else(|| ApiError::model_not_found(model))
    }

    async fn transaction<T: Send + 'static>(
        self: &Arc<Self>,
        action: impl FnOnce(&mut Pool, &Service) -> Result<T> + Send + 'static,
    ) -> Result<T, ApiError> {
        let mut pool = self.pool.clone().lock_owned().await;
        let service = self.clone();
        tokio::task::spawn_blocking(move || action(&mut pool, &service))
            .await
            .map_err(|_| ApiError::internal_error())?
            .map_err(|error| {
                tracing::error!(%error, "Qwen4 activation refused");
                ApiError::engine_failed(
                    "Qwen4 activation refused; check pool revision and server log",
                )
            })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Filter {
    model: Option<String>,
}

async fn catalog(
    State(service): State<Arc<Service>>,
    Query(filter): Query<Filter>,
) -> Result<Json<Value>, ApiError> {
    let selected = filter
        .model
        .as_deref()
        .map(|id| service.index(id))
        .transpose()?;
    let pool = service.pool.lock().await;
    let data: Vec<_> = service
        .catalog
        .iter()
        .enumerate()
        .filter(|(i, _)| selected.is_none_or(|n| n == *i))
        .map(|(_, m)| m.json(pool.ready(&m.id)))
        .collect();
    Ok(Json(json!({"object":"list","data":data})))
}

async fn runtime(State(service): State<Arc<Service>>) -> Json<Value> {
    let pool = service.pool.lock().await;
    let mut status = pool.status();
    status["capabilities"] = json!({"qwen4_video":{
        "enabled":false,
        "reason":"requires a qualified Qwen4 video decoder, profile and paired projector",
        "part_schema":serde_json::from_str::<Value>(include_str!("../../../../docs/research/adr069-qwen4-video-v1.json")).expect("bundled video schema"),
    }});
    Json(status)
}

async fn activate(
    State(service): State<Arc<Service>>,
    Json(request): Json<ModelActivationRequest>,
) -> Result<Json<Value>, ApiError> {
    let index = service.index(&request.model)?;
    service
        .transaction(move |pool, s| pool.control(s, &s.catalog[index], request))
        .await
        .map(Json)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Eviction {
    model: String,
    expected_revision: u64,
}

async fn evict(
    State(service): State<Arc<Service>>,
    Json(request): Json<Eviction>,
) -> Result<Json<Value>, ApiError> {
    let index = service.index(&request.model)?;
    service
        .transaction(move |pool, s| {
            pool.evict(&s.catalog[index], request.expected_revision)?;
            Ok(Json(pool.status()))
        })
        .await
}

#[derive(Deserialize)]
struct Selection {
    model: String,
    user: Option<String>,
}

fn namespace(selection: &Selection, headers: &HeaderMap) -> [u8; 32] {
    // The server is single-operator. Separate users/sessions even for equal
    // prompts; when omitted the exact full prompt prefix remains mandatory.
    let mut hash = Sha256::new();
    for part in [
        Some(selection.model.as_bytes()),
        selection.user.as_deref().map(str::as_bytes),
        headers.get("x-hf2q-session-id").map(|v| v.as_bytes()),
        headers.get("x-session-id").map(|v| v.as_bytes()),
    ] {
        match part {
            Some(bytes) => {
                hash.update((bytes.len() as u64).to_be_bytes());
                hash.update(bytes);
            }
            None => hash.update(u64::MAX.to_be_bytes()),
        }
    }
    hash.finalize().into()
}

async fn deferred(
    State(service): State<Arc<Service>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let start = Instant::now();
    let state = &service.state;
    let metrics = &state.metrics;
    metrics.requests_total.fetch_add(1, Relaxed);
    let queue_full = || {
        metrics.chat_completions_queue_full.fetch_add(1, Relaxed);
        ApiError::queue_full()
    };
    let _permit = service.pending.try_acquire().map_err(|_| queue_full())?;
    let source = service.clone();
    let (index, namespace, req) = tokio::task::spawn_blocking(move || {
        let choice: Selection = serde_json::from_slice(&body)
            .map_err(|e| ApiError::invalid_request(e.to_string(), Some("body".into())))?;
        let index = source.index(&choice.model)?;
        let req = request::prepare(
            &body,
            &choice.model,
            source.catalog[index].context,
            &source.state.config,
            &source.vocab,
            source.catalog[index].files.projector().is_some(),
        )?;
        Ok::<_, ApiError>((index, namespace(&choice, &headers), req))
    })
    .await
    .map_err(|_| ApiError::internal_error())?
    .inspect_err(|_| {
        metrics.requests_rejected_total.fetch_add(1, Relaxed);
    })?;
    // No native mapping until after E1 rendering, schema and context checks.
    let queue = service
        .transaction(move |pool, s| pool.load(s, &s.catalog[index]))
        .await?;
    let permit = queue.try_reserve().map_err(|error| match error {
        mpsc::error::TrySendError::Full(_) => queue_full(),
        mpsc::error::TrySendError::Closed(_) => ApiError::engine_failed("Qwen4 worker unavailable"),
    })?;
    respond(
        state,
        &service.catalog[index].id,
        service.vocab.clone(),
        req,
        start,
        permit,
        namespace,
        service.shutdown.clone(),
    )
    .await
}

pub(in crate::serve) fn serve(
    listener: TcpListener,
    state: AppState,
    config: EngineConfig,
    model: Model,
    tokenizer: Qwen4Tokenizer,
    quiet: bool,
) -> Result<()> {
    let budget = LoadedPool::configured_budget(state.hardware.total_memory_bytes);
    let service = Arc::new(Service {
        pending: Semaphore::new(config.queue_capacity),
        state: state.clone(),
        catalog: vec![model],
        vocab: Arc::new(Vocabulary::new(tokenizer)?),
        pool: Arc::new(Mutex::new(Pool::new(budget, config))),
        shutdown: Arc::default(),
    });
    // Load before accepting anyone: a model that cannot load ends the command
    // with the reason, and the first request does not pay for the load.
    let address = listener.local_addr()?;
    service
        .pool
        .blocking_lock()
        .load(&service, &service.catalog[0])
        .context("loading the Qwen4 model")?;
    if !quiet {
        eprintln!("Ready: http://{address}/v1 (model {})", service.catalog[0].id);
    }
    async fn ready(State(service): State<Arc<Service>>) -> Response {
        if service.pool.lock().await.failed() {
            return ApiError::engine_failed("Qwen4 worker failed; evict before reload")
                .into_response();
        }
        handlers::readyz(State(service.state.clone()))
            .await
            .into_response()
    }

    async fn one(
        State(service): State<Arc<Service>>,
        axum::extract::Path(id): axum::extract::Path<String>,
    ) -> Result<Json<Value>, ApiError> {
        let model = &service.catalog[service.index(&id)?];
        let loaded = service.pool.lock().await.ready(&model.id);
        Ok(Json(model.json(loaded)))
    }
    async fn health(State(service): State<Arc<Service>>) -> Json<Value> {
        let pool = service.pool.lock().await;
        let model = service.catalog.iter().find(|m| pool.ready(&m.id));
        Json(json!({
            "status":if pool.failed() { "error" } else { "ok" }, "backend":"mlx-native",
            "model":model.map(|m| &m.id),
            "context_length":model.map(|m| m.context),
            "uptime_seconds":service.state.uptime_seconds(),
        }))
    }
    let routes = Router::new()
        .route("/shutdown", post(handlers::shutdown))
        .with_state(state.clone())
        .route("/readyz", get(ready))
        .route("/health", get(health))
        .route("/hf2q/v1/runtime", get(runtime))
        .route("/hf2q/v1/models/catalog", get(catalog))
        .route("/hf2q/v1/models/local-artifacts", get(catalog))
        .route("/hf2q/v1/models/activate", post(activate))
        .route("/hf2q/v1/models/evict", post(evict))
        .route("/v1/models", get(catalog))
        .route("/v1/models/:id", get(one))
        .route("/v1/chat/completions", post(deferred))
        .layer(DefaultBodyLimit::max(8 * 1024 * 1024))
        .layer(from_fn_with_state(state.clone(), bearer_auth))
        .layer(from_fn(request_id_layer))
        .layer(cors_layer(&state.config.cors_allowed_origins))
        .with_state(service.clone());
    listener.set_nonblocking(true)?;
    tokio::runtime::Runtime::new()?.block_on(async move {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let signal = service.clone();
        state.mark_ready_for_gen();
        let result = axum::serve(listener, routes)
            .with_graceful_shutdown(async move {
                crate::serve::shutdown_signal().await;
                signal.shutdown.store(true, Release);
                signal.state.mark_not_ready();
            })
            .await;
        service.shutdown.store(true, Release);
        let mut pool = service.pool.clone().lock_owned().await;
        tokio::task::spawn_blocking(move || pool.stop()).await??;
        result.context("Qwen4 HTTP server")
    })
}

#[test]
fn cache_namespaces_frame_user_and_session_independently() {
    let selection = |user: &str| Selection {
        model: "worker".into(),
        user: Some(user.to_owned()),
    };
    let mut headers = HeaderMap::new();
    headers.insert("x-hf2q-session-id", "bc".parse().unwrap());
    let original = namespace(&selection("a"), &headers);
    assert_ne!(original, namespace(&selection("b"), &headers));
    headers.insert("x-hf2q-session-id", "c".parse().unwrap());
    assert_ne!(original, namespace(&selection("ab"), &headers));
}
