//! The one model this server was started with. Request strings only name it;
//! they never become filesystem paths, Hub references or download authority.
mod pool;

use super::*;
use crate::inference::models::qwen4exp::files::Files;
use crate::serve::{
    api::{
        control::{self, ModelActivationRequest},
        handlers,
    },
    multi_model::{EngineConfig, LoadedPool},
};
use anyhow::Context;
use axum::{extract::Query, routing::get};
use pool::Pool;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    io::Write,
    net::TcpListener,
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering::Release},
    time::Duration,
};
use tokio::{
    signal::unix::{signal, Signal, SignalKind},
    sync::{Mutex, Semaphore},
};

pub(in crate::serve) struct Model {
    pub id: String,
    pub path: PathBuf,
    /// Holds the open files, so a replaced file cannot change the model.
    pub files: Arc<Files>,
    pub quant: String,
    /// Why this server takes no images.
    pub images_off: Option<String>,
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
        let mut row = json!({
            "object":"model", "id":self.id, "created":0, "owned_by":"hf2q",
            "arch":ENTRY.arch, "architecture":ENTRY.arch, "quant":self.quant, "loaded":loaded,
            "context_length":self.context, "peak_bytes":self.peak,
            "candidate_id":self.candidate(), "vision":self.files.projector().is_some(), "video":self.files.projector().is_some(),
            "input_modalities":if self.files.projector().is_some() { json!(["text", "image", "video"]) } else { json!(["text"]) },
            "request_model":self.id, "selectable":true, "qualified":false,
        });
        super::request::thinking_levels().add_to(&mut row);
        row
    }
}

struct Service {
    state: AppState,
    catalog: Vec<Model>,
    vocab: Arc<Vocabulary>,
    pool: Arc<Mutex<Pool>>,
    pending: Arc<Semaphore>,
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
                tracing::error!("Qwen4 activation refused: {error:#}");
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
    let runtime = service.pool.lock().await.runtime();
    Json(runtime)
}

async fn activate(
    State(service): State<Arc<Service>>,
    Json(mut request): Json<ModelActivationRequest>,
) -> Result<Response, ApiError> {
    let index = service.index(&request.model)?;
    // The shared activation shape, with the Qwen4 candidate and pool kept.
    let action = std::mem::take(&mut request.action);
    let id = service.catalog[index].id.clone();
    let resident = service.pool.lock().await.ready(&id);
    let answer = service
        .transaction(move |pool, s| pool.control(s, &s.catalog[index], request))
        .await?;
    let loaded = answer["candidate"]["loaded"] == serde_json::Value::Bool(true);
    // A probe never loads, so it answers like the shared plane: 404 unless the
    // model is really resident and its worker is alive.
    if action == control::ModelActivationAction::Probe && !loaded {
        return Ok((
            axum::http::StatusCode::NOT_FOUND,
            Json(json!({
                "schema_version": control::HF2Q_ACTIVATION_SCHEMA,
                "status": "not_resident",
                "pool": answer["pool"],
            })),
        )
            .into_response());
    }
    let status = match action {
        control::ModelActivationAction::Probe => "resident",
        control::ModelActivationAction::Switch => "switched",
        control::ModelActivationAction::Load if resident => "resident",
        control::ModelActivationAction::Load => "loaded",
    };
    Ok(Json(json!({
        "schema_version": control::HF2Q_ACTIVATION_SCHEMA,
        "status": status,
        "pool_revision": answer["pool"]["revision"],
        "request_model": id,
        "candidate": answer["candidate"],
        "pool": answer["pool"],
    }))
    .into_response())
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
}

async fn deferred(
    State(service): State<Arc<Service>>,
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
    // The request keeps it until its last token, so waiting ones are bounded.
    let admitted = service.pending.clone().try_acquire_owned();
    let admitted = Arc::new(admitted.map_err(|_| queue_full())?);
    let client = Arc::new(());
    let caller = request::Caller {
        admitted: Some(admitted.clone()),
        client: Some(Arc::downgrade(&client)),
    };
    let source = service.clone();
    let (index, req) = tokio::task::spawn_blocking(move || {
        let choice: Selection = serde_json::from_slice(&body)
            .map_err(|e| ApiError::invalid_request(e.to_string(), Some("body".into())))?;
        let index = source.index(&choice.model)?;
        let req = request::prepare(
            &body,
            &choice.model,
            source.catalog[index].context,
            &source.state.config,
            &source.vocab,
            source.catalog[index].files.projector().map(|p| {
                let memory = source.state.hardware.total_memory_bytes;
                (p.identity(), crate::inference::vision::qwen4::largest_picture(memory))
            }).ok_or(source.catalog[index].images_off.as_deref()),
            &caller,
        )?;
        Ok::<_, ApiError>((index, req))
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
        admitted,
        service.shutdown.clone(),
    )
    .await
}

/// Returns the name of the signal.
async fn asked_to_stop(signals: &mut [Signal; 2]) -> &'static str {
    let [interrupt, terminate] = signals;
    tokio::select! {
        _ = interrupt.recv() => "SIGINT",
        _ = terminate.recv() => "SIGTERM",
    }
}

/// The first request to stop finishes what is being saved, which may take a
/// slow disk some time. The second one ends the process at once.
async fn stop_now(mut signals: [Signal; 2], saves: bool) {
    let second = asked_to_stop(&mut signals);
    if tokio::time::timeout(Duration::from_secs(1), second).await.is_err() {
        if saves {
            // A terminal that takes no output must not hold up the second one.
            std::thread::spawn(|| {
                let line = "saving the last conversation, press Ctrl-C again to quit without it";
                let _ = writeln!(std::io::stderr(), "{line}");
            });
        }
        asked_to_stop(&mut signals).await;
    }
    // SAFETY: only ends the process. What is on disk survives a kill.
    unsafe { libc::_exit(130) }
}

pub(in crate::serve) fn serve(
    listener: TcpListener,
    state: AppState,
    config: EngineConfig,
    model: Model,
    tokenizer: Qwen4Tokenizer,
    quiet: bool,
    ready_at: impl FnOnce(u16) -> Result<()>,
) -> Result<()> {
    let budget = LoadedPool::configured_budget(state.hardware.total_memory_bytes);
    let saves = config.kv_persist_dir.is_some();
    let service = Arc::new(Service {
        pending: Arc::new(Semaphore::new(config.queue_capacity)),
        state: state.clone(),
        catalog: vec![model],
        vocab: Arc::new(Vocabulary::new(tokenizer)?),
        pool: Arc::new(Mutex::new(Pool::new(budget, config))),
        shutdown: Arc::default(),
    });
    crate::inference::vision::qwen4::video::sweep();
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
        .layer(DefaultBodyLimit::max(crate::serve::api::router::MAX_REQUEST_BYTES))
        .layer(from_fn_with_state(state.clone(), bearer_auth))
        .layer(from_fn(crate::serve::api::middleware::unfinished_body_layer))
        .layer(from_fn(request_id_layer))
        .layer(cors_layer(&state.config.cors_allowed_origins))
        .with_state(service.clone());
    listener.set_nonblocking(true)?;
    tokio::runtime::Runtime::new()?.block_on(async move {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let stopping = service.clone();
        let mut signals = [signal(SignalKind::interrupt())?, signal(SignalKind::terminate())?];
        state.mark_ready_for_gen();
        ready_at(address.port())?;
        let result = axum::serve(listener, routes)
            .with_graceful_shutdown(async move {
                let name = asked_to_stop(&mut signals).await;
                stopping.shutdown.store(true, Release);
                stopping.state.mark_not_ready();
                tokio::spawn(stop_now(signals, saves));
                tracing::info!("received {name}, shutting down");
            })
            .await;
        service.shutdown.store(true, Release);
        let mut pool = service.pool.clone().lock_owned().await;
        tokio::task::spawn_blocking(move || pool.stop()).await??;
        result.context("Qwen4 HTTP server")
    })
}
