//! ADR-047 authenticated, versioned diagnostic lifecycle control plane.

use std::sync::Arc;

use axum::extract::{Extension, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;

use super::artifact_catalog::{
    ArtifactCatalogCoordinator, CatalogError, StoredArtifact, ARTIFACT_CATALOG_SCHEMA,
    LOCAL_ARTIFACT_CATALOG_SCHEMA,
};
use super::cancellation::{
    run_consistent_result_task, run_preparation_command, PreparationError, PreparationLimits,
};
use super::handlers::map_hotswap_error_to_response;
use super::lifecycle::{LifecycleError, SwitchConfirmation};
use super::middleware::RequestCancellation;
use super::schema::ApiError;
use super::state::AppState;
use super::{DIAGNOSTIC_NO_EVICT_HEADER, DIAGNOSTIC_NO_EVICT_VALUE};
use crate::serve::auto_pipeline;
use crate::serve::multi_model::{
    AdmissionOutcome, EngineConfig, HotSwapError, LoadedSummary, NonEvictingLoad,
};
use crate::serve::quant_select::QuantType;

const HF2Q_RUNTIME_SCHEMA: &str = "hf2q.runtime.v1";
const HF2Q_ACTIVATION_SCHEMA: &str = "hf2q.model-activation.v2";

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelActivationRequest {
    pub model: String,
    /// Opaque server-issued id for an exact revision/size/SHA artifact.
    #[serde(default)]
    pub candidate_id: Option<String>,
    #[serde(default)]
    pub action: ModelActivationAction,
    pub expected_revision: Option<u64>,
    #[serde(default)]
    pub victims: Vec<ModelActivationVictim>,
}

#[derive(Debug, serde::Deserialize)]
pub struct HubGgufCatalogQuery {
    pub model: String,
}

#[derive(Debug, serde::Deserialize)]
pub struct LocalGgufCatalogQuery {
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Default, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelActivationAction {
    #[default]
    Load,
    Switch,
    Probe,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct ModelActivationVictim {
    pub pool_key: String,
    pub quant: String,
    pub bytes_resident: u64,
    pub generation: u64,
}

fn normalize_hub_repository(model: &str) -> std::result::Result<Option<String>, Response> {
    let model = model.trim();
    if !model.contains("://") && !auto_pipeline::looks_like_hf_repo_id(model) {
        return Ok(None);
    }
    let reference =
        crate::input::hf_reference::HfModelReference::parse(model, None).map_err(|error| {
            ApiError::invalid_request(
                format!("invalid Hugging Face model reference: {error}"),
                Some("model".into()),
            )
            .into_response()
        })?;
    if reference.requested_revision().is_some() || reference.filename().is_some() {
        return Err(ApiError::invalid_request(
            "diagnostic hosted selection requires a repository id or base model URL; choose the exact artifact in the hf2q picker",
            Some("model".into()),
        )
        .into_response());
    }
    Ok(Some(reference.repo_id().to_owned()))
}

impl From<ModelActivationVictim> for LoadedSummary {
    fn from(value: ModelActivationVictim) -> Self {
        Self {
            pool_key: value.pool_key,
            quant: value.quant,
            bytes_resident: value.bytes_resident,
            generation: value.generation,
        }
    }
}

fn loaded_summary_json(summary: &LoadedSummary) -> serde_json::Value {
    serde_json::json!({
        "pool_key": summary.pool_key,
        "quant": summary.quant,
        "bytes_resident": summary.bytes_resident,
        "generation": summary.generation,
    })
}

/// The configuration a loaded model really runs with.
pub(super) fn resident_config_json(
    loaded: &crate::serve::multi_model::LoadedEngine<crate::serve::api::engine::Engine>,
) -> serde_json::Value {
    let mut identity = loaded.config_identity.clone();
    if let crate::serve::api::engine::EngineMode::SlotAware { max_slots } =
        &mut identity.engine_mode
    {
        *max_slots = loaded.engine.max_slots();
    }
    engine_config_identity_json(&identity)
}

pub(super) fn engine_config_identity_json(
    identity: &crate::serve::multi_model::EngineConfigIdentity,
) -> serde_json::Value {
    let scheduler = match identity.engine_mode {
        crate::serve::api::engine::EngineMode::SerialFifo => {
            serde_json::json!({"mode": "serial_fifo"})
        }
        crate::serve::api::engine::EngineMode::SlotAware { max_slots } => {
            serde_json::json!({"mode": "slot_aware", "max_slots": max_slots})
        }
    };
    serde_json::json!({
        "queue_capacity": identity.queue_capacity,
        "warmup_synchronously": identity.warmup_synchronously,
        "kv_metrics_sink": identity.kv_metrics_sink,
        "scheduler": scheduler,
        "requested_context_tokens": identity.requested_context_tokens,
        "kv_cache_budget_bytes": identity.kv_cache_budget_bytes,
        "kv_persist_enabled": identity.kv_persist_enabled,
        "kv_persist_budget_bytes": identity.kv_persist_budget_bytes,
        "lcp_resume_budget_bytes": identity.lcp_resume_budget_bytes,
        "slot_spill_budget_bytes": identity.slot_spill_budget_bytes,
        "explicit_tokenizer": identity.explicit_tokenizer,
        "explicit_config": identity.explicit_config,
        "dwq_overlay": identity.dwq_overlay,
        "glp_active": identity.glp_active,
        "glp_alpha_bits": identity.glp_alpha_bits,
    })
}

fn activation_candidate_json(
    model: &str,
    repo: &str,
    quant: QuantType,
    bytes_resident: u64,
) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "pool_key": format!("{repo}@{}", quant.as_str()),
        "repo": repo,
        "quant": quant.as_str(),
        "bytes_resident": bytes_resident,
    })
}

/// Versioned hf2q capability/runtime view. Existing global Bearer middleware
/// protects this route whenever serve auth is configured; no credential is
/// ever reflected in the response.
pub async fn hf2q_runtime(State(state): State<AppState>) -> Response {
    state
        .metrics
        .requests_total
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let manager = match state.pool.read() {
        Ok(manager) => manager,
        Err(_) => return ApiError::internal_error().into_response(),
    };
    let stats = manager.pool_stats();
    let engines = manager.snapshot_engines();
    let measurement_snapshot = super::measurement::snapshot(&state, &engines);
    // ADR-062 D1 — each effective serve value with its origin ("cli" |
    // "config" | "builtin"). Under `fifo-serial` the slot count is
    // structural (1), so no slot origin is reported.
    let (scheduler_mode, max_slots, max_slots_origin) = match state.config.engine_mode {
        crate::serve::api::engine::EngineMode::SerialFifo => ("serial_fifo", None, None),
        crate::serve::api::engine::EngineMode::SlotAware { max_slots } => (
            "slot_aware",
            // The one loaded model may run fewer slots than were asked for.
            // With several, each resident entry reports its own.
            Some(match engines.as_slice() {
                [loaded] => loaded.engine.max_slots(),
                _ => max_slots,
            }),
            Some(state.config.max_slots_origin.as_wire_str()),
        ),
    };
    let resident = manager
        .snapshot_engines()
        .into_iter()
        .map(|engine| {
            serde_json::json!({
                "pool_key": format!("{}@{}", engine.repo, engine.quant.as_str()),
                "quant": engine.quant.as_str(),
                "bytes_resident": engine.bytes_resident,
                "generation": engine.generation,
                "engine_config": resident_config_json(&engine),
            })
        })
        .collect::<Vec<_>>();
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "schema_version": HF2Q_RUNTIME_SCHEMA,
            "backend": "mlx-native",
            "serve": {
                "scheduler_mode": scheduler_mode,
                "scheduler_origin": state.config.scheduler_origin.as_wire_str(),
                "max_slots": max_slots,
                "max_slots_origin": max_slots_origin,
                "port": state.config.port,
                "port_origin": state.config.port_origin.as_wire_str(),
            },
            "measurement_snapshot": measurement_snapshot,
            "capabilities": {
                "model_activation": HF2Q_ACTIVATION_SCHEMA,
                "artifact_resolution": ARTIFACT_CATALOG_SCHEMA,
                "local_artifact_resolution": LOCAL_ARTIFACT_CATALOG_SCHEMA,
                "non_evicting_load": true,
                "diagnostic_no_evict_header": {
                    "name": DIAGNOSTIC_NO_EVICT_HEADER,
                    "value": DIAGNOSTIC_NO_EVICT_VALUE,
                },
                "explicit_revision_bound_switch": true,
                "request_generation_leases": true,
            },
            "pool": {
                "revision": stats.revision,
                "loaded_count": stats.loaded_count,
                "capacity_models": stats.capacity_models,
                "total_resident_bytes": stats.total_resident_bytes,
                "memory_budget_bytes": stats.memory_budget_bytes,
                "resident": resident,
            }
        })),
    )
        .into_response()
}

/// Bounded server-local hf2q artifact inventory. The optional model filter is
/// a bare Hub repository id; omitting it supports the initial diagnostic
/// picker on an empty chat-owned server.
pub async fn local_gguf_catalog(
    State(state): State<AppState>,
    Query(query): Query<LocalGgufCatalogQuery>,
) -> Response {
    state
        .metrics
        .requests_total
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let repository = match query.model.as_deref() {
        Some(model) if model.trim().is_empty() => {
            return ApiError::invalid_request("model must not be empty", Some("model".into()))
                .into_response()
        }
        Some(model) => match normalize_hub_repository(model) {
            Ok(Some(repository)) => Some(repository),
            Ok(None) => {
                return ApiError::invalid_request(
                    "local artifact filtering requires an owner/repository model id",
                    Some("model".into()),
                )
                .into_response()
            }
            Err(response) => return response,
        },
        None => None,
    };
    let (cache_root, manifest) = match state.cache.lock() {
        Ok(cache) => {
            let root = cache.root().to_path_buf();
            match cache.manifest_snapshot() {
                Ok(manifest) => (root, manifest),
                Err(error) => {
                    tracing::warn!(%error, "cannot refresh local artifact cache manifest");
                    (root, cache.manifest().clone())
                }
            }
        }
        Err(_) => return ApiError::internal_error().into_response(),
    };
    let inventory = state.local_artifacts.clone();
    let catalog = match tokio::task::spawn_blocking(move || {
        inventory.discover(repository.as_deref(), Some((&cache_root, &manifest)))
    })
    .await
    {
        Ok(catalog) => catalog,
        Err(_) => return ApiError::internal_error().into_response(),
    };
    match state.artifact_catalog.register_local(catalog) {
        Ok(view) => (StatusCode::OK, Json(view)).into_response(),
        Err(_) => ApiError::internal_error().into_response(),
    }
}

/// Metadata-only hosted GGUF inventory. This endpoint never downloads model
/// payload and is protected by the same bearer middleware as activation.
pub async fn hub_gguf_catalog(
    State(state): State<AppState>,
    Extension(cancellation): Extension<RequestCancellation>,
    Query(query): Query<HubGgufCatalogQuery>,
) -> Response {
    state
        .metrics
        .requests_total
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let requested_model = query.model.trim();
    if requested_model.is_empty() {
        return ApiError::invalid_request("model must not be empty", Some("model".into()))
            .into_response();
    }
    let model = match normalize_hub_repository(requested_model) {
        Ok(Some(repository)) => repository,
        Ok(None) => {
            return ApiError::invalid_request(
                "hosted artifact catalog requires an owner/repository model id",
                Some("model".into()),
            )
            .into_response()
        }
        Err(response) => return response,
    };
    let slot = match state.artifact_catalog.try_hub_slot() {
        Ok(slot) => slot,
        Err(CatalogError::Busy) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                [(header::RETRY_AFTER, "1")],
                Json(serde_json::json!({"error":{"message":"artifact catalog is busy; retry shortly","type":"server_busy","code":"artifact_catalog_busy"}})),
            )
                .into_response()
        }
        Err(_) => return ApiError::internal_error().into_response(),
    };
    let executable = match std::env::current_exe() {
        Ok(executable) => executable,
        Err(_) => return ApiError::internal_error().into_response(),
    };
    let mut command = tokio::process::Command::new(executable);
    command.args(["__catalog-hub-gguf", "--repository", &model]);
    let output = match run_preparation_command(
        command,
        cancellation.0,
        state.preparations.clone(),
        PreparationLimits::catalog(),
        Some(slot),
    )
    .await
    {
        Ok(output) => output,
        Err(PreparationError::Cancelled(_)) => return StatusCode::REQUEST_TIMEOUT.into_response(),
        Err(error) => {
            return ApiError::generation_error(format!(
                "hosted artifact catalog helper failed: {error}"
            ))
            .into_response()
        }
    };
    if !output.status.success() {
        tracing::warn!(
            status = %output.status,
            stderr_bytes = output.stderr.len(),
            "hosted artifact catalog helper failed"
        );
        return ApiError::invalid_request(
            format!(
                "cannot catalog hosted GGUFs (helper exited {}); verify the repository, network access, and HF_TOKEN",
                output.status
            ),
            Some("model".into()),
        )
        .into_response();
    }
    let catalog: crate::input::hf_download::HubGgufCatalog =
        match serde_json::from_slice(&output.stdout) {
            Ok(catalog) => catalog,
            Err(_) => return ApiError::internal_error().into_response(),
        };
    if catalog.schema_version != "hf2q.hub-gguf-catalog.v2" {
        return ApiError::internal_error().into_response();
    }
    match state.artifact_catalog.register_hosted(catalog) {
        Ok(view) => (StatusCode::OK, Json(view)).into_response(),
        Err(_) => ApiError::internal_error().into_response(),
    }
}

fn activation_engine_config(
    state: &AppState,
    path: &std::path::Path,
) -> std::result::Result<EngineConfig, Response> {
    state.engine_config_for_path(path).map_err(|error| {
        tracing::error!(%error, "cannot resolve activation engine load policy");
        ApiError::internal_error().into_response()
    })
}

enum ActivationPayload {
    ExplicitLocal(std::path::PathBuf),
    VerifiedLocal(super::local_artifacts::LocalGgufArtifact),
    Hosted(crate::input::hf_download::HubGgufArtifact),
}

const fn diagnostic_gguf_file_type(quant: QuantType) -> u32 {
    quant.gguf_file_type()
}

fn diagnostic_quant_from_file_type(file_type: u32) -> Option<QuantType> {
    QuantType::from_gguf_file_type(file_type)
}

struct ActivationTarget {
    repo: String,
    quant: QuantType,
    bytes: u64,
    request_model: String,
    payload: ActivationPayload,
}

impl ActivationTarget {
    fn verified_local_path(&self) -> Option<&std::path::Path> {
        match &self.payload {
            ActivationPayload::VerifiedLocal(artifact) => Some(&artifact.path),
            _ => None,
        }
    }
}

impl ActivationTarget {
    async fn materialize(
        self,
        cancellation: super::cancellation::CancellationSignal,
        supervisor: super::cancellation::PreparationSupervisor,
        catalog: &ArtifactCatalogCoordinator,
    ) -> std::result::Result<(String, QuantType, std::path::PathBuf, u64, String), Response> {
        let (path, validate_catalog_type) = match self.payload {
            ActivationPayload::ExplicitLocal(path) => (path, false),
            ActivationPayload::VerifiedLocal(artifact) => {
                let permit = catalog.try_local_verify_slot().map_err(|error| match error {
                    CatalogError::LocalVerifyBusy => (
                        StatusCode::SERVICE_UNAVAILABLE,
                        [(header::RETRY_AFTER, "1")],
                        Json(serde_json::json!({"error":{"message":error.to_string(),"type":"server_busy","code":"local_artifact_verification_busy"}})),
                    )
                        .into_response(),
                    _ => ApiError::internal_error().into_response(),
                })?;
                (
                    verify_local_gguf_cancellable(&artifact, cancellation, supervisor, permit)
                        .await?,
                    false,
                )
            }
            ActivationPayload::Hosted(artifact) => {
                let permit = catalog.try_transfer_slot().map_err(|error| match error {
                    CatalogError::TransferBusy => (
                        StatusCode::SERVICE_UNAVAILABLE,
                        [(header::RETRY_AFTER, "1")],
                        Json(serde_json::json!({"error":{"message":error.to_string(),"type":"server_busy","code":"artifact_transfer_busy"}})),
                    )
                        .into_response(),
                    _ => ApiError::internal_error().into_response(),
                })?;
                (
                    fetch_hub_gguf_cancellable(&artifact, cancellation, supervisor, permit).await?,
                    true,
                )
            }
        };
        if !validate_catalog_type {
            return Ok((self.repo, self.quant, path, self.bytes, self.request_model));
        }
        let actual = crate::inference::gguf_storage::open(&path).map_err(|error| {
            ApiError::invalid_request(
                format!("selected artifact is not a loadable GGUF: {error}"),
                Some("artifact".into()),
            )
            .into_response()
        })?;
        crate::serve::qwen4_admission::require_ordinary_arch(
            actual.metadata_string("general.architecture"),
        )
        .map_err(|error| ApiError::invalid_request(
            error.to_string(), Some("artifact".into()),
        ).into_response())?;
        let actual_ftype = actual.metadata_u32("general.file_type");
        let expected_ftype = diagnostic_gguf_file_type(self.quant);
        if actual_ftype != Some(expected_ftype) {
            return Err(ApiError::invalid_request(
                format!(
                    "selected GGUF file type {:?} does not match catalog quant {}",
                    actual_ftype, self.quant
                ),
                Some("artifact".into()),
            )
            .into_response());
        }
        let bytes = crate::inference::gguf_storage::body_bytes(&actual)
            .map_err(|error| ApiError::invalid_request(
                format!("cannot plan selected GGUF storage: {error:#}"), Some("artifact".into())
            ).into_response())?;
        Ok((self.repo, self.quant, path, bytes, self.request_model))
    }
}

async fn verify_local_gguf_cancellable(
    artifact: &super::local_artifacts::LocalGgufArtifact,
    cancellation: super::cancellation::CancellationSignal,
    supervisor: super::cancellation::PreparationSupervisor,
    permit: tokio::sync::OwnedSemaphorePermit,
) -> std::result::Result<std::path::PathBuf, Response> {
    let sha256 = artifact.sha256.as_deref().ok_or_else(|| {
        ApiError::invalid_request(
            "selected local artifact has no authenticated file digest",
            Some("artifact".into()),
        )
        .into_response()
    })?;
    let executable =
        std::env::current_exe().map_err(|_| ApiError::internal_error().into_response())?;
    let quant = artifact.quant.ok_or_else(|| {
        ApiError::invalid_request(
            "selected local artifact has no supported quant",
            Some("artifact".into()),
        )
        .into_response()
    })?;
    let mut command = tokio::process::Command::new(executable);
    command
        .arg("__verify-local-gguf")
        .arg("--root")
        .arg(&artifact.root)
        .arg("--artifact")
        .arg(&artifact.path)
        .arg("--bytes")
        .arg(artifact.bytes.to_string())
        .arg("--sha256")
        .arg(sha256)
        .arg("--quant")
        .arg(quant.as_str());
    let output = run_preparation_command(
        command,
        cancellation,
        supervisor,
        PreparationLimits::transfer_receipt(),
        Some(permit),
    )
    .await
    .map_err(|error| {
        ApiError::generation_error(format!("local GGUF verification failed: {error}"))
            .into_response()
    })?;
    if !output.status.success() {
        tracing::warn!(
            status = %output.status,
            stderr_bytes = output.stderr.len(),
            "local GGUF verification helper rejected selected artifact"
        );
        return Err(ApiError::invalid_request(
            "selected local GGUF no longer matches its hf2q receipt or cache authority",
            Some("artifact".into()),
        )
        .into_response());
    }
    let receipt: super::local_artifacts::LocalVerificationReceipt =
        serde_json::from_slice(&output.stdout).map_err(|_| {
            ApiError::generation_error("local GGUF verifier returned an invalid receipt")
                .into_response()
        })?;
    if receipt.path != artifact.path {
        return Err(ApiError::generation_error(
            "local GGUF verifier returned a different artifact",
        )
        .into_response());
    }
    Ok(receipt.path)
}

async fn fetch_hub_gguf_cancellable(
    artifact: &crate::input::hf_download::HubGgufArtifact,
    cancellation: super::cancellation::CancellationSignal,
    supervisor: super::cancellation::PreparationSupervisor,
    permit: tokio::sync::OwnedSemaphorePermit,
) -> std::result::Result<std::path::PathBuf, Response> {
    let executable =
        std::env::current_exe().map_err(|_| ApiError::internal_error().into_response())?;
    let quant = artifact.quant_hint.as_deref().ok_or_else(|| {
        ApiError::invalid_request("selected artifact has no quant", Some("artifact".into()))
            .into_response()
    })?;
    let mut command = tokio::process::Command::new(executable);
    command.args([
        "__fetch-hub-gguf",
        "--repository",
        &artifact.repository,
        "--revision",
        &artifact.revision,
        "--artifact",
        &artifact.filename,
        "--bytes",
        &artifact.bytes.to_string(),
        "--sha256",
        &artifact.sha256,
        "--quant",
        quant,
    ]);
    let output = run_preparation_command(
        command,
        cancellation,
        supervisor,
        PreparationLimits::transfer_receipt(),
        Some(permit),
    )
    .await
    .map_err(|error| {
        ApiError::generation_error(format!("hosted GGUF transfer failed: {error}")).into_response()
    })?;
    if !output.status.success() {
        tracing::warn!(
            status = %output.status,
            stderr_bytes = output.stderr.len(),
            "hosted GGUF transfer helper failed"
        );
        return Err(ApiError::invalid_request(
            format!(
                "selected GGUF transfer failed (helper exited {}); verify disk space, network access, repository access, and HF_TOKEN",
                output.status
            ),
            Some("artifact".into()),
        )
        .into_response());
    }
    let path = String::from_utf8(output.stdout).map_err(|_| {
        ApiError::generation_error("hosted GGUF helper returned non-UTF-8 output").into_response()
    })?;
    let path = path.trim();
    if path.is_empty() || path.lines().count() != 1 {
        return Err(ApiError::generation_error(
            "hosted GGUF helper returned an invalid path receipt",
        )
        .into_response());
    }
    Ok(std::path::PathBuf::from(path))
}

async fn resolve_activation_target(
    state: &AppState,
    requested_model: &str,
    candidate_id: Option<&str>,
) -> std::result::Result<ActivationTarget, Response> {
    let model = requested_model.trim();
    if model.is_empty() {
        return Err(
            ApiError::invalid_request("model must not be empty", Some("model".into()))
                .into_response(),
        );
    }
    let hub_repository = normalize_hub_repository(model)?;
    if let Some(candidate_id) = candidate_id {
        let artifact = state.artifact_catalog.resolve(candidate_id).map_err(|error| {
            let status = match error {
                CatalogError::Gone => StatusCode::GONE,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            };
            (
                status,
                Json(serde_json::json!({"error":{"message":error.to_string(),"type":"invalid_request_error","code":"artifact_selection_gone"}})),
            )
                .into_response()
        })?;
        return match artifact {
            StoredArtifact::Hosted(artifact) => {
                if hub_repository.as_deref() != Some(artifact.repository.as_str()) {
                    return Err(ApiError::invalid_request(
                        "artifact selection does not belong to requested model",
                        Some("candidate_id".into()),
                    )
                    .into_response());
                }
                let quant = QuantType::from_canonical_str(
                    artifact.quant_hint.as_deref().unwrap_or_default(),
                )
                .map_err(|error| {
                    ApiError::invalid_request(error, Some("candidate_id".into())).into_response()
                })?;
                Ok(ActivationTarget {
                    repo: artifact.request_model(),
                    quant,
                    bytes: artifact.bytes,
                    request_model: artifact.request_model(),
                    payload: ActivationPayload::Hosted(artifact),
                })
            }
            StoredArtifact::Local(artifact) => {
                if hub_repository.as_deref() != Some(artifact.repository.as_str()) {
                    return Err(ApiError::invalid_request(
                        "local artifact selection does not belong to requested model",
                        Some("candidate_id".into()),
                    )
                    .into_response());
                }
                let quant = artifact.quant.ok_or_else(|| {
                    ApiError::invalid_request(
                        "selected local artifact is unavailable",
                        Some("candidate_id".into()),
                    )
                    .into_response()
                })?;
                let request_model = format!(
                    "local://{}@{}/{}",
                    artifact.repository, artifact.revision, candidate_id
                );
                Ok(ActivationTarget {
                    repo: request_model.clone(),
                    quant,
                    bytes: crate::serve::qwen4_admission::ordinary_body_bytes(&artifact.path)
                        .map_err(|error| ApiError::invalid_request(
                            format!("cannot plan local GGUF storage: {error:#}"), Some("candidate_id".into())
                        ).into_response())?,
                    request_model,
                    payload: ActivationPayload::VerifiedLocal(artifact),
                })
            }
        };
    }

    // Diagnostic activation is intentionally conversion-free. A bare Hub id
    // must be resolved through the exact artifact catalog first.
    if hub_repository.is_some() {
        return Err(ApiError::invalid_request(
            "bare Hub model activation is disabled in diagnostic chat; select an exact hosted GGUF",
            Some("model".into()),
        )
        .into_response());
    }
    let requested = std::path::Path::new(model);
    // An explicit Flash document has the same authority as its first member
    // at startup. Never promote a catalog entry or re-resolve the public
    // descriptor after admission. Different generations reuse shard names.
    let bundle = crate::core::split_artifact::resolve_split_bundle(requested).map_err(|error| {
        ApiError::invalid_request(
            format!("cannot resolve local split GGUF: {error}"),
            Some("model".into()),
        )
        .into_response()
    })?;
    let gguf_path = bundle
        .as_ref()
        .map_or(requested, |b| b.first_shard_path())
        .to_owned();
    if !gguf_path.is_file()
        || !gguf_path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
    {
        return Err(ApiError::invalid_request(
            "diagnostic activation requires an existing local GGUF file or a hosted artifact selection",
            Some("model".into()),
        )
        .into_response());
    }
    let header = crate::inference::gguf_storage::open(&gguf_path).map_err(|error| {
        ApiError::invalid_request(
            format!("cannot open local GGUF header: {error}"),
            Some("model".into()),
        )
        .into_response()
    })?;
    if let Some(bundle) = &bundle {
        if bundle.manifest().text.architecture != "deepseek41"
            || header.metadata_string("general.architecture") != Some("deepseek41")
        {
            return Err(ApiError::invalid_request(
                "explicit split activation requires a deepseek41 generation",
                Some("model".into()),
            )
            .into_response());
        }
    }
    crate::serve::qwen4_admission::require_ordinary_arch(header.metadata_string("general.architecture"))
        .map_err(|error| ApiError::invalid_request(error.to_string(), Some("model".into())).into_response())?;
    let actual_file_type = header.metadata_u32("general.file_type");
    let quant = match actual_file_type.and_then(diagnostic_quant_from_file_type) {
        Some(quant) => quant,
        None => {
            return Err(ApiError::invalid_request(
                format!(
                    "local GGUF file type {actual_file_type:?} is not supported by diagnostic activation"
                ),
                Some("model".into()),
            )
            .into_response())
        }
    };
    let bytes = crate::inference::gguf_storage::body_bytes(&header).map_err(|error| {
        ApiError::invalid_request(
            format!("cannot plan local GGUF storage: {error:#}"), Some("model".into())
        ).into_response()
    })?;
    let repo = match bundle {
        Some(bundle) => format!("deepseek41-{}", bundle.manifest().text.identity_sha256),
        None => crate::serve::pool_key_for_path(&gguf_path),
    };
    Ok(ActivationTarget {
        request_model: repo.clone(),
        repo,
        quant,
        bytes,
        payload: ActivationPayload::ExplicitLocal(gguf_path),
    })
}

fn activation_conflict_response(
    requested_model: &str,
    repo: &str,
    quant: QuantType,
    bytes: u64,
    revision: u64,
    victims: &[LoadedSummary],
    projected_bytes: u64,
) -> Response {
    (
        StatusCode::CONFLICT,
        Json(serde_json::json!({
            "schema_version": HF2Q_ACTIVATION_SCHEMA,
            "status": "conflict",
            "candidate": activation_candidate_json(requested_model, repo, quant, bytes),
            "pool_revision": revision,
            "victims": victims.iter().map(loaded_summary_json).collect::<Vec<_>>(),
            "projected_bytes": projected_bytes,
            "requires_explicit_switch": true,
        })),
    )
        .into_response()
}

fn lifecycle_error_response(error: LifecycleError) -> Response {
    let (status, code, restart_required) = match error {
        LifecycleError::StalePlan { .. } | LifecycleError::VictimPlanChanged => {
            (StatusCode::CONFLICT, "stale_activation_plan", false)
        }
        LifecycleError::DrainTimeout { .. }
        | LifecycleError::PrepareFailed(_)
        | LifecycleError::ShutdownFailed(_)
        | LifecycleError::LoadFailed(_)
        | LifecycleError::PostCommitFailed(_) => {
            (StatusCode::SERVICE_UNAVAILABLE, "restart_required", true)
        }
        _ => (StatusCode::SERVICE_UNAVAILABLE, "activation_failed", false),
    };
    (
        status,
        Json(serde_json::json!({
            "schema_version": HF2Q_ACTIVATION_SCHEMA,
            "status": "error",
            "code": code,
            "message": error.to_string(),
            "restart_required": restart_required,
        })),
    )
        .into_response()
}

/// Non-evicting diagnostic activation, plus an explicit revision-bound switch
/// action. Ordinary OpenAI requests retain ADR-005 auto-swap semantics.
pub async fn activate_model(
    State(state): State<AppState>,
    Extension(cancellation): Extension<RequestCancellation>,
    Json(request): Json<ModelActivationRequest>,
) -> Response {
    state
        .metrics
        .requests_total
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    let normalized_hub = match normalize_hub_repository(&request.model) {
        Ok(repository) => repository,
        Err(response) => return response,
    };
    let resident_model = normalized_hub.as_deref().unwrap_or(request.model.trim());

    // A live model id, repo, or pool key is resident without touching disk.
    if request.candidate_id.is_none() {
        if let Ok(manager) = state.pool.read() {
            let hosted_prefix = format!("hf://{}@", resident_model);
            let local_prefix = format!("local://{}@", resident_model);
            let matches = manager
                .snapshot_engines()
                .into_iter()
                .filter(|engine| {
                    resident_model == engine.engine.model_id()
                        || resident_model == engine.repo
                        || resident_model == format!("{}@{}", engine.repo, engine.quant.as_str())
                        || engine.repo.starts_with(&hosted_prefix)
                        || engine.repo.starts_with(&local_prefix)
                })
                .collect::<Vec<_>>();
            if matches.len() > 1 {
                if request.action == ModelActivationAction::Probe {
                    return (
                        StatusCode::NOT_FOUND,
                        Json(serde_json::json!({
                            "schema_version": HF2Q_ACTIVATION_SCHEMA,
                            "status": "ambiguous_resident",
                            "message": "multiple resident artifacts match; select an exact hosted artifact",
                        })),
                    )
                        .into_response();
                }
                return ApiError::invalid_request(
                    "multiple resident artifacts match this repository; use --quant or --artifact",
                    Some("model".into()),
                )
                .into_response();
            }
            if let Some(engine) = matches.into_iter().next() {
                let stats = manager.pool_stats();
                return (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "schema_version": HF2Q_ACTIVATION_SCHEMA,
                        "status": "resident",
                        "pool_revision": stats.revision,
                        "request_model": engine.repo,
                        "candidate": activation_candidate_json(
                            &request.model,
                            &engine.repo,
                            engine.quant,
                            engine.bytes_resident,
                        ),
                    })),
                )
                    .into_response();
            }
        }
    }

    if request.action == ModelActivationAction::Probe {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "schema_version": HF2Q_ACTIVATION_SCHEMA,
                "status": "not_resident",
            })),
        )
            .into_response();
    }

    let target =
        match resolve_activation_target(&state, &request.model, request.candidate_id.as_deref())
            .await
        {
            Ok(target) => target,
            Err(response) => return response,
        };
    let repo = target.repo.clone();
    let quant = target.quant;
    let bytes = target.bytes;
    if let Some(local_path) = target.verified_local_path() {
        if let Ok(manager) = state.pool.read() {
            if let Some(engine) = manager
                .snapshot_engines()
                .into_iter()
                .find(|engine| engine.quant == quant && engine.gguf_path == local_path)
            {
                let revision = manager.pool_stats().revision;
                return (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "schema_version": HF2Q_ACTIVATION_SCHEMA,
                        "status": "resident",
                        "pool_revision": revision,
                        "request_model": engine.repo,
                    })),
                )
                    .into_response();
            }
        }
    }

    if let Ok(manager) = state.pool.read() {
        if let Some(engine) = manager
            .snapshot_engines()
            .into_iter()
            .find(|engine| engine.repo == repo && engine.quant == quant)
        {
            let revision = manager.pool_stats().revision;
            return (
                StatusCode::OK,
                Json(serde_json::json!({
                    "schema_version": HF2Q_ACTIVATION_SCHEMA,
                    "status": "resident",
                    "pool_revision": revision,
                    "request_model": engine.repo,
                    "candidate": activation_candidate_json(
                        &request.model, &repo, quant, engine.bytes_resident,
                    ),
                })),
            )
                .into_response();
        }
    }

    match request.action {
        ModelActivationAction::Load => {
            // Reject known conflict/impossible cases before transferring any
            // bytes, then release the lifecycle gate so resident generation
            // can continue while the exact artifact is prepared.
            {
                let _admission_guard = state.model_lifecycle.write_admission().await;
                let manager = match state.pool.read() {
                    Ok(manager) => manager,
                    Err(_) => return ApiError::internal_error().into_response(),
                };
                let plan = manager.admission_plan(&repo, quant, bytes);
                match &plan.outcome {
                    AdmissionOutcome::WouldEvict {
                        victims,
                        projected_bytes,
                    } => {
                        let victim_keys = victims
                            .iter()
                            .map(|victim| victim.repo_id.as_str())
                            .collect::<Vec<_>>();
                        let summaries = manager
                            .iter_loaded()
                            .filter(|entry| victim_keys.contains(&entry.pool_key.as_str()))
                            .collect::<Vec<_>>();
                        return activation_conflict_response(
                            &request.model,
                            &repo,
                            quant,
                            bytes,
                            plan.revision,
                            &summaries,
                            *projected_bytes,
                        );
                    }
                    AdmissionOutcome::Impossible { reason } => {
                        return (
                            StatusCode::UNPROCESSABLE_ENTITY,
                            Json(serde_json::json!({
                                "schema_version": HF2Q_ACTIVATION_SCHEMA,
                                "status": "impossible",
                                "candidate": activation_candidate_json(
                                    &request.model, &repo, quant, bytes
                                ),
                                "pool_revision": plan.revision,
                                "message": reason.to_string(),
                            })),
                        )
                            .into_response();
                    }
                    _ => plan,
                }
            };
            let (repo, quant, gguf_path, bytes, request_model) = match target
                .materialize(
                    cancellation.0.clone(),
                    state.preparations.clone(),
                    &state.artifact_catalog,
                )
                .await
            {
                Ok(materialized) => materialized,
                Err(response) => return response,
            };
            let engine_config = match activation_engine_config(&state, &gguf_path) {
                Ok(config) => config,
                Err(response) => return response,
            };
            // The pool may have changed during preparation. Re-plan under the
            // exclusive gate and publish only if admission is still
            // non-evicting.
            let admission_guard = state.model_lifecycle.write_admission().await;
            let plan = {
                let manager = match state.pool.read() {
                    Ok(manager) => manager,
                    Err(_) => return ApiError::internal_error().into_response(),
                };
                let plan = manager.admission_plan(&repo, quant, bytes);
                match &plan.outcome {
                    AdmissionOutcome::WouldEvict {
                        victims,
                        projected_bytes,
                    } => {
                        let victim_keys = victims
                            .iter()
                            .map(|victim| victim.repo_id.as_str())
                            .collect::<Vec<_>>();
                        let summaries = manager
                            .iter_loaded()
                            .filter(|entry| victim_keys.contains(&entry.pool_key.as_str()))
                            .collect::<Vec<_>>();
                        return activation_conflict_response(
                            &request.model,
                            &repo,
                            quant,
                            bytes,
                            plan.revision,
                            &summaries,
                            *projected_bytes,
                        );
                    }
                    AdmissionOutcome::Impossible { reason } => {
                        return (
                            StatusCode::UNPROCESSABLE_ENTITY,
                            Json(serde_json::json!({
                                "schema_version": HF2Q_ACTIVATION_SCHEMA,
                                "status": "impossible",
                                "candidate": activation_candidate_json(
                                    &request.model, &repo, quant, bytes
                                ),
                                "pool_revision": plan.revision,
                                "message": reason.to_string(),
                            })),
                        )
                            .into_response();
                    }
                    _ => plan,
                }
            };
            let pool = Arc::clone(&state.pool);
            let repo_for_load = repo.clone();
            let load = run_consistent_result_task(
                state.preparations.clone(),
                async move {
                    let _admission_guard = admission_guard;
                    tokio::task::spawn_blocking(move || {
                        let mut manager = pool.write().map_err(|error| {
                            HotSwapError::LoaderFailed(anyhow::anyhow!(
                                "pool rwlock poisoned: {error}"
                            ))
                        })?;
                        manager.load_or_get_non_evicting(
                            &repo_for_load,
                            quant,
                            &gguf_path,
                            &engine_config,
                        )
                    })
                    .await
                    .map_err(|error| {
                        HotSwapError::LoaderFailed(anyhow::anyhow!(
                            "model load task failed: {error}"
                        ))
                    })?
                },
                |_| false,
            )
            .await;
            match load {
                Ok(Ok(NonEvictingLoad::Resident(_))) => (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "schema_version": HF2Q_ACTIVATION_SCHEMA,
                        "status": "resident",
                        "pool_revision": plan.revision,
                        "request_model": request_model,
                    })),
                )
                    .into_response(),
                Ok(Ok(NonEvictingLoad::Loaded(_))) => {
                    let revision = state
                        .pool
                        .read()
                        .map(|manager| manager.pool_stats().revision)
                        .unwrap_or(plan.revision);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "schema_version": HF2Q_ACTIVATION_SCHEMA,
                            "status": "loaded",
                            "pool_revision": revision,
                            "request_model": request_model,
                            "candidate": activation_candidate_json(
                                &request.model, &repo, quant, bytes
                            ),
                        })),
                    )
                        .into_response()
                }
                Ok(Ok(NonEvictingLoad::Conflict(_))) => {
                    lifecycle_error_response(LifecycleError::VictimPlanChanged)
                }
                Ok(Err(error)) => map_hotswap_error_to_response(error),
                Err(error) => ApiError::generation_error(format!(
                    "model activation transaction failed: {error}"
                ))
                .into_response(),
            }
        }
        ModelActivationAction::Switch => {
            let Some(expected_revision) = request.expected_revision else {
                return ApiError::invalid_request(
                    "expected_revision is required for action=switch",
                    Some("expected_revision".into()),
                )
                .into_response();
            };
            if request.victims.is_empty() {
                return ApiError::invalid_request(
                    "victims is required for action=switch",
                    Some("victims".into()),
                )
                .into_response();
            }
            let confirmation = SwitchConfirmation {
                candidate_repo: repo.clone(),
                candidate_quant: quant,
                candidate_bytes: bytes,
                expected_revision,
                victims: request.victims.into_iter().map(Into::into).collect(),
            };
            // Validate the receipt before a potentially large transfer. The
            // switch revalidates after transfer before draining anything.
            {
                let _admission_guard = state.model_lifecycle.write_admission().await;
                if let Err(error) = state
                    .model_lifecycle
                    .validate_switch_confirmation(&state.pool, &confirmation)
                {
                    return lifecycle_error_response(error);
                }
            }
            let (repo, quant, gguf_path, bytes, request_model) = match target
                .materialize(
                    cancellation.0,
                    state.preparations.clone(),
                    &state.artifact_catalog,
                )
                .await
            {
                Ok(materialized) => materialized,
                Err(response) => return response,
            };
            let engine_config = match activation_engine_config(&state, &gguf_path) {
                Ok(config) => config,
                Err(response) => return response,
            };
            let confirmation = SwitchConfirmation {
                candidate_repo: repo.clone(),
                candidate_quant: quant,
                candidate_bytes: bytes,
                expected_revision,
                victims: confirmation.victims,
            };
            let target_repo = repo.clone();
            let lifecycle = Arc::clone(&state.model_lifecycle);
            let switch_pool = Arc::clone(&state.pool);
            let result = run_consistent_result_task(
                state.preparations.clone(),
                async move {
                    lifecycle
                        .switch(
                            switch_pool,
                            confirmation,
                            std::time::Duration::from_secs(60),
                            |loaded| async move { loaded.engine.shutdown().await },
                            move |pool| async move {
                                tokio::task::spawn_blocking(move || {
                                    let mut manager = pool.write().map_err(|error| {
                                        HotSwapError::LoaderFailed(anyhow::anyhow!(
                                            "pool rwlock poisoned: {error}"
                                        ))
                                    })?;
                                    manager.load_or_get_non_evicting(
                                        &target_repo,
                                        quant,
                                        &gguf_path,
                                        &engine_config,
                                    )
                                })
                                .await
                                .map_err(|error| {
                                    HotSwapError::LoaderFailed(anyhow::anyhow!(
                                        "replacement model load task failed: {error}"
                                    ))
                                })?
                            },
                        )
                        .await
                },
                LifecycleError::requires_restart,
            )
            .await;
            match result {
                Ok(Ok(NonEvictingLoad::Loaded(_))) | Ok(Ok(NonEvictingLoad::Resident(_))) => {
                    let revision = state
                        .pool
                        .read()
                        .map(|manager| manager.pool_stats().revision)
                        .unwrap_or(expected_revision);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "schema_version": HF2Q_ACTIVATION_SCHEMA,
                            "status": "switched",
                            "pool_revision": revision,
                            "request_model": request_model,
                            "candidate": activation_candidate_json(
                                &request.model, &repo, quant, bytes
                            ),
                        })),
                    )
                        .into_response()
                }
                Ok(Ok(NonEvictingLoad::Conflict(_))) => {
                    lifecycle_error_response(LifecycleError::VictimPlanChanged)
                }
                Ok(Err(error)) => lifecycle_error_response(error),
                Err(error) => {
                    ApiError::generation_error(format!("model switch transaction failed: {error}"))
                        .into_response()
                }
            }
        }
        ModelActivationAction::Probe => unreachable!("probe returns before target resolution"),
    }
}

#[cfg(test)]
mod tests {
    use axum::body::to_bytes;
    use axum::http::StatusCode;

    use super::*;

    #[test]
    fn canonical_hugging_face_base_url_normalizes_to_repository_id() {
        assert_eq!(
            normalize_hub_repository("https://huggingface.co/owner/model").unwrap(),
            Some("owner/model".to_owned())
        );
        assert!(normalize_hub_repository("https://huggingface.co/owner/model/tree/main").is_err());
    }

    #[test]
    fn diagnostic_hosted_quant_to_header_mapping_is_exact() {
        for (quant, file_type) in [
            (QuantType::Q3_K_M, 12),
            (QuantType::Q4_K_M, 15),
            (QuantType::Q5_K_M, 17),
            (QuantType::Q6_K, 18),
            (QuantType::Q8_0, 7),
        ] {
            assert_eq!(diagnostic_gguf_file_type(quant), file_type);
            assert_eq!(diagnostic_quant_from_file_type(file_type), Some(quant));
        }
        assert_eq!(diagnostic_quant_from_file_type(0), None);
    }

    #[tokio::test]
    async fn post_commit_load_failure_requires_restart() {
        let response = lifecycle_error_response(LifecycleError::LoadFailed(
            crate::serve::load_diagnostic::PublicLoadDiagnostic::LoaderRejected,
        ));
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["code"], "restart_required");
        assert_eq!(json["restart_required"], true);
    }

    #[tokio::test]
    async fn experimental_local_activation_refuses_before_confirmed_victim_switch() {
        use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
        use crate::serve::multi_model::{DefaultModelLoader, HotSwapManager, LoadedPool};

        for architecture in [
            crate::arch::entries::inkling2_loop::ENTRY.arch,
            crate::arch::entries::qwen4exp::ENTRY.arch,
        ] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("ordinary.gguf");
            let mut writer = GgufWriter::new(std::fs::File::create(&path).unwrap());
            writer.write_header(1, 2).unwrap();
            writer.write_metadata_kv(
                "general.architecture", &MetaValue::String(architecture.into()),
            ).unwrap();
            writer.write_metadata_kv("general.file_type", &MetaValue::U32(15)).unwrap();
            let tensor = writer.reserve_tensor_info(
                "body.weight", &[8], crate::quantize::ggml_quants::GgmlType::F32,
            ).unwrap();
            writer.pad_to_alignment().unwrap();
            writer.stream_tensor_payload(tensor, &[0; 32]).unwrap();
            writer.finalize().unwrap();
            drop(writer);
            let state = AppState::new(super::super::state::ServerConfig::default());
            let resident = {
                let mut manager = state.pool.write().unwrap();
                *manager = HotSwapManager::new(
                    LoadedPool::with_capacity_and_budget(1, 1 << 20),
                    Arc::new(DefaultModelLoader),
                );
                manager.admit_for_test(
                    "resident", QuantType::Q4_K_M, 1,
                    super::super::engine::make_synthetic_engine_for_test(
                        super::super::engine::LoadedArch::Qwen35,
                    ),
                ).unwrap()
            };
            let bytes = std::fs::metadata(&path).unwrap().len();
            let view = state.artifact_catalog.register_local(
                super::super::local_artifacts::LocalArtifactCatalog {
                    artifacts: vec![super::super::local_artifacts::LocalGgufArtifact {
                        repository: "owner/model".into(),
                        revision: "a".repeat(40),
                        filename: "ordinary.gguf".into(),
                        root: root.path().to_path_buf(),
                        path: path.clone(),
                        bytes,
                        sha256: Some(crate::core::sha256::compute_file_sha256(&path).unwrap()),
                        quant_hint: "Q4_K_M".into(),
                        quant: Some(QuantType::Q4_K_M),
                        selectable: true,
                        unavailable_reason: None,
                        provenance: super::super::local_artifacts::LocalArtifactProvenance::ConversionReceipt,
                        split_bundle: None,
                    }],
                    warnings: Vec::new(),
                },
            ).unwrap();
            let candidate_id = view.candidates[0].candidate_id.clone().unwrap();
            let (revision, victims) = {
                let manager = state.pool.read().unwrap();
                let header = crate::inference::gguf_storage::open(&path).unwrap();
                let body_bytes = crate::inference::gguf_storage::body_bytes(&header).unwrap();
                let plan = manager.admission_plan("replacement", QuantType::Q4_K_M, body_bytes);
                assert!(matches!(plan.outcome, AdmissionOutcome::WouldEvict { .. }));
                (plan.revision, manager.iter_loaded().map(|victim| ModelActivationVictim {
                    pool_key: victim.pool_key,
                    quant: victim.quant,
                    bytes_resident: victim.bytes_resident,
                    generation: victim.generation,
                }).collect::<Vec<_>>())
            };
            for verified in [false, true] {
                for action in [ModelActivationAction::Load, ModelActivationAction::Switch] {
                    let response = activate_model(
                        State(state.clone()),
                        Extension(RequestCancellation(Default::default())),
                        Json(ModelActivationRequest {
                            model: if verified { "owner/model".into() }
                                else { path.to_str().unwrap().into() },
                            candidate_id: verified.then(|| candidate_id.clone()),
                            action,
                            expected_revision: Some(revision),
                            victims: victims.clone(),
                        }),
                    ).await;
                    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                    let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                    let message = String::from_utf8(body.to_vec()).unwrap();
                    assert!(message.contains(if architecture == "inkling2_loop" {
                        "Inkling"
                    } else {
                        "Qwen4"
                    }), "{message}");
                    let manager = state.pool.read().unwrap();
                    assert_eq!(manager.pool_stats().revision, revision);
                    let remaining = manager.snapshot_engines();
                    assert_eq!(remaining.len(), 1);
                    assert!(Arc::ptr_eq(&remaining[0], &resident));
                }
            }
        }
    }

    #[tokio::test]
    async fn local_candidate_is_repository_bound_and_keeps_path_server_private() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model.gguf");
        let mut writer = crate::backends::gguf::writer::GgufWriter::new(
            std::fs::File::create(&path).unwrap(),
        );
        writer.write_header(0, 1).unwrap();
        writer.write_metadata_kv(
            "general.file_type", &crate::backends::gguf::types::MetaValue::U32(17),
        ).unwrap();
        writer.finalize().unwrap();
        drop(writer);
        let bytes = std::fs::metadata(&path).unwrap().len();
        let expected_digest = crate::core::sha256::compute_file_sha256(&path).unwrap();
        let state = AppState::new(super::super::state::ServerConfig::default());
        let view = state
            .artifact_catalog
            .register_local(super::super::local_artifacts::LocalArtifactCatalog {
                artifacts: vec![super::super::local_artifacts::LocalGgufArtifact {
                    repository: "owner/model".into(),
                    revision: "a".repeat(40),
                    filename: "model.gguf".into(),
                    root: root.path().to_path_buf(),
                    path: path.clone(),
                    bytes,
                    sha256: Some(expected_digest.clone()),
                    quant_hint: "Q4_K_M".into(),
                    quant: Some(QuantType::Q4_K_M),
                    selectable: true,
                    unavailable_reason: None,
                    provenance:
                        super::super::local_artifacts::LocalArtifactProvenance::ConversionReceipt,
                    split_bundle: None,
                }],
                warnings: Vec::new(),
            })
            .unwrap();
        let candidate_id = view.candidates[0].candidate_id.as_deref().unwrap();
        let target = resolve_activation_target(&state, "owner/model", Some(candidate_id))
            .await
            .unwrap();
        assert_eq!(target.verified_local_path(), Some(path.as_path()));
        assert!(!target.request_model.contains(&expected_digest));
        assert!(target.request_model.contains(candidate_id));

        let response =
            match resolve_activation_target(&state, "other/model", Some(candidate_id)).await {
                Ok(_) => panic!("candidate must be bound to its repository"),
                Err(response) => response,
            };
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}
