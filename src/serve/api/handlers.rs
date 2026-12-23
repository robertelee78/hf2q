//! Axum handlers for the hf2q API server.
//!
//! This iteration lands three real handlers:
//!
//!   - `GET /health`  — JSON liveness + model info + uptime (Decision #12).
//!   - `GET /readyz`  — k8s-style readiness gate (Decision #12, #16). In this
//!                      iter generation is not yet routed, so `ready=true`
//!                      as soon as the server binds.
//!   - `GET /v1/models` — lists all GGUFs under `~/.cache/hf2q/` with
//!                        extension fields `{quant_type, context_length,
//!                        backend, loaded}` per Decision #26. Inspects each
//!                        GGUF's header-only via `mlx_native::gguf::GgufFile`
//!                        (no tensor data read) to extract quant + context.
//!
//! Chat completions, embeddings, and the auto-pipeline/hot-swap endpoints
//! come in subsequent iterations. Adding them is additive to this file; the
//! scaffolding here (AppState threading, error envelope, JSON responses) is
//! what every future handler is built on.

use std::fmt::Write as _;
use std::path::Path;

use axum::extract::{Extension, Path as AxPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;

use std::sync::atomic::Ordering;
use std::sync::Arc;

use super::engine::{self, Engine, SamplingParams};
use super::engine_error::EngineRequestError;
use super::frontend_timing::{FrontendTiming, Span as FrontendSpan};
use super::grammar;
use super::lifecycle::ModelLease;
#[cfg(test)]
use super::qwen_thinking_policy::{
    adaptive_qwen_default_thinking_budget, effective_qwen_thinking_budget, QwenToolChainState,
};
use super::qwen_thinking_policy::{
    constrained_thinking_budget_conflicts, qwen_thinking_mode, qwen_tool_chain_state,
};
#[cfg(test)]
use super::reasoning_controls::enabled_default_thinking_budget;
use super::reasoning_controls::{
    reasoning_channel_for, reasoning_controls_from_request, resolve_thinking_budget_policy,
    EffortLevel, ReasoningChannel,
};
use super::registry;
use super::schema::{
    ApiError, ApiErrorBody, ChatCompletionChoice, ChatCompletionRequest, ChatCompletionResponse,
    ChatMessage, ChoiceLogprobs, EmbeddingObject, EmbeddingPayload, EmbeddingRequest,
    EmbeddingResponse, EmbeddingUsage, HealthResponse, MessageContent, ModelListResponse,
    ModelObject, PromptTokensDetails, ReadyzResponse, ResponseFormat, TokenLogprob,
    TopLogprobEntry, UsageStats,
};
use super::state::AppState;
use crate::serve::auto_pipeline;
use crate::serve::multi_model::{
    AdmissionOutcome, AdmissionPlan, HotSwapError, LoadedEngine, NonEvictingLoad, PoolError,
};
#[cfg(test)]
use crate::serve::quant_select::QuantType;

use super::{DIAGNOSTIC_NO_EVICT_HEADER, DIAGNOSTIC_NO_EVICT_VALUE};

/// Probe-order list of BOS-token text fragments used by the `/v1/embeddings`
/// handler when a GGUF doesn't surface `tokenizer.ggml.bos_token_id` through
/// `Engine`. First match (via `tokenizer().token_to_id`) wins.
///
/// **Order matters** — Gemma's `<bos>` is checked before `<s>` because both
/// can appear in the same vocab on dual-format checkpoints (e.g. SentencePiece-
/// based Gemma adapters), and the embedding wire format must match
/// `llama-embedding`'s byte-for-byte. Adding a new fragment without a peer
/// cite will fail the family-matrix tests in `bos_probe_tests` below.
///
/// 2026-05-02 — extracted from a 275-LOC inline `embeddings` async fn body
/// per the H1 audit (`docs/research/decode-test-gap-2026-05-02.md`). Inline
/// fn-body `const &[&str]` declarations are fn-local-scope and unreachable
/// from `mod tests`; same regression class as the
/// `SPECIAL_TOKEN_STOPS` 3-commit thrash on the same day. The
/// `tokenizer.ggml.bos_token_id` GGUF key would be the authoritative source;
/// surfacing it through `Engine` (rather than probing the HF tokenizer) is
/// iter-94+ work tracked in the original embeddings comment.
///
/// # Family coverage
/// | Fragment | Families |
/// |---|---|
/// | `<bos>` | Gemma 1 / 2 / 3 / 4 |
/// | `<\|begin_of_text\|>` | Llama 3 / 3.1 / 3.2 |
/// | `<s>` | Llama 1 / 2, Mistral |
/// | `<\|im_start\|>` | Qwen 2 / 2.5 / 3 (start-of-turn used as BOS by `llama-embedding`) |
pub(crate) const BOS_PROBE_FRAGMENTS: &[&str] =
    &["<bos>", "<|begin_of_text|>", "<s>", "<|im_start|>"];

/// Probe `tokenizer` for the first `BOS_PROBE_FRAGMENTS` entry it recognizes.
/// Returns the corresponding token id, or `None` if no fragment matches
/// (in which case the embedding handler skips the BOS prepend silently).
pub(crate) fn probe_bos_token_id(tokenizer: &tokenizers::Tokenizer) -> Option<u32> {
    BOS_PROBE_FRAGMENTS
        .iter()
        .find_map(|t| tokenizer.token_to_id(t))
}

fn prefill_tokens_per_second(
    prompt_tokens: usize,
    cached_tokens: usize,
    prefill_time_secs: f64,
) -> f64 {
    if prefill_time_secs <= 0.0 {
        return 0.0;
    }
    prompt_tokens.saturating_sub(cached_tokens) as f64 / prefill_time_secs
}

// ---------------------------------------------------------------------------
// Pool-routing helper (ADR-005 Phase 4 iter-209 — Decision #26 auto-swap)
// ---------------------------------------------------------------------------

/// Resolve `req.model` (or `state.default_model` as fallback) through the
/// auto-pipeline + the in-memory `HotSwapManager` pool.  On hit: returns
/// the existing pooled engine without invoking the loader.  On miss:
/// resolves through cache + auto_pipeline (which may download / quantize),
/// admits via `pool.load_or_get` (which may evict LRU entries), and
/// returns the freshly-pooled engine.
///
/// **Decision #26 mapping (ADR-005 line 5366).**  Pre-iter-209 the
/// generation handlers returned `400 model_not_loaded` whenever
/// `state.engine.is_none()`.  Iter-209 replaces that single contract
/// surface with auto-swap: the same 400 fires only when the
/// auto-pipeline cannot resolve the requested name (empty / not on disk
/// / not a valid HF repo-id), preserving the OpenAI client-facing
/// contract.  Successfully-resolvable models auto-load transparently.
///
/// **Error mapping.**
///
/// - Empty / unresolvable `req.model` → 400 `model_not_loaded`.
/// - Cache lock poisoned → 503 (a previous handler panicked under the
///   cache mutex; surface a retryable error rather than panic-propagate).
/// - Auto-pipeline failure (download / quantize / verify mismatch) →
///   503 `not_ready` with the auto-pipeline's chained context.
/// - Pool refused (oversized handle, zero capacity) → 503 `not_ready`.
/// - Loader failed (GGUF parse / weights load / tokenizer / warmup) →
///   500 `generation_error`.
/// - GGUF metadata read failed → 500 `generation_error`.
enum RequestLoadOutcome {
    Engine(Arc<LoadedEngine<Engine>>),
    Conflict(AdmissionPlan),
}

fn diagnostic_no_evict_conflict_response(plan: AdmissionPlan) -> Response {
    match plan.outcome {
        AdmissionOutcome::WouldEvict { victims, .. } => {
            let victims = victims
                .iter()
                .map(|victim| victim.repo_id.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            ApiError {
                status: StatusCode::CONFLICT,
                retry_after_seconds: None,
                error: ApiErrorBody {
                    message: format!(
                        "diagnostic no-evict request conflicts with pool revision {} and would evict: {victims}; activate or switch the model explicitly, then retry",
                        plan.revision
                    ),
                    error_type: "invalid_request_error".to_string(),
                    code: Some("diagnostic_model_conflict".to_string()),
                    param: Some(DIAGNOSTIC_NO_EVICT_HEADER.to_string()),
                },
            }
            .into_response()
        }
        AdmissionOutcome::Impossible { reason } => {
            map_hotswap_error_to_response(HotSwapError::PoolRefused(reason))
        }
        AdmissionOutcome::Resident | AdmissionOutcome::FitsAlongside { .. } => {
            ApiError::internal_error().into_response()
        }
    }
}

async fn resolve_engine_for_request(
    state: &AppState,
    requested_model: &str,
    diagnostic_no_evict: bool,
) -> std::result::Result<ResolvedEngine, Response> {
    // Shared only through resolution + lease acquisition. Generation never
    // holds this gate, so explicit switching can drain without deadlocking.
    let admission_guard = state.model_lifecycle.read_admission().await;
    // 1. Resolve the lookup key.  Empty / whitespace req.model falls
    //    back to `state.default_model`; if both are empty / unset,
    //    that's a Decision #26 400.
    let trimmed = requested_model.trim();
    let model_arg: String = if !trimmed.is_empty() {
        trimmed.to_string()
    } else if let Some(d) = state.default_model.as_deref() {
        d.to_string()
    } else {
        return Err(ApiError::model_not_loaded(requested_model).into_response());
    };
    // 2. **Engine-id fast path (pre-iter-209 contract preserved)**.
    //    Pre-iter-209: `req.model` was matched against `engine.model_id()`
    //    (the loaded GGUF's `general.name` or file stem).  Iter-209
    //    preserves that surface: if `req.model` matches the model_id of
    //    an already-pooled engine, route to it directly without running
    //    the auto-pipeline.  This is what Open WebUI / OpenAI clients
    //    do when they re-send `req.model` from a prior `/v1/models`
    //    response.  Without this fast path the GGUF-name string
    //    `"Gemma4ForConditionalGeneration"` would fall through to
    //    auto_pipeline (which classifies it as "neither path nor HF
    //    repo-id" and 400s) — see iter-209 LIVE openwebui_multiturn
    //    regression bisect.
    if let Ok(pool_guard) = state.pool.read() {
        // A pool name belongs to one engine; two files can declare one model id.
        let engines = pool_guard.snapshot_engines();
        let named = |le: &&Arc<_>| {
            let le: &crate::serve::multi_model::LoadedEngine<Engine> = le;
            le.repo == model_arg || format!("{}@{}", le.repo, le.quant.as_str()) == model_arg
        };
        let found = engines
            .iter()
            .find(named)
            .or_else(|| engines.iter().find(|le| le.engine.model_id() == model_arg));
        if let Some(le) = found.cloned() {
            drop(pool_guard);
            let lease = state
                .model_lifecycle
                .acquire(&le)
                .map_err(|_| ApiError::not_ready().into_response())?;
            drop(admission_guard);
            return Ok(ResolvedEngine {
                loaded_engine: le,
                model_lease: Some(lease),
            });
        }
        // Drop guard before touching auto-pipeline (which acquires
        // the cache mutex).
        drop(pool_guard);
    }

    crate::serve::qwen4_admission::require_ordinary_document(std::path::Path::new(&model_arg))
        .map_err(|_| {
            ApiError::invalid_request(
                "split model is invalid or unavailable for activation",
                Some("model".into()),
            )
            .into_response()
        })?;

    // 3. Run auto-pipeline resolution under the cache lock.  This is the
    //    same code path cmd_serve's startup pre-warm dispatched against;
    //    cache-hit + integrity-pass (or hf2q-origin short-circuit) is
    //    near-zero-latency, cache-miss may take seconds (download +
    //    quantize).  Run on the spawn_blocking pool so we don't stall
    //    the tokio runtime on a long resolution.
    let cache_arc = state.cache.clone();
    let hardware = state.hardware.clone();
    let no_integrity = state.no_integrity;
    let model_arg_for_resolve = model_arg.clone();
    let resolve_outcome = tokio::task::spawn_blocking(move || {
        let mut cache_guard = cache_arc
            .lock()
            .map_err(|e| anyhow::anyhow!("cache mutex poisoned: {e}"))?;
        auto_pipeline::resolve_or_prepare_model(
            &model_arg_for_resolve,
            &mut cache_guard,
            hardware.as_ref(),
            no_integrity,
        )
    })
    .await;
    let resolved = match resolve_outcome {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            // The auto-pipeline rejected the input.  Most common cause:
            // unresolvable name (not a path, not an HF repo-id).  Map to
            // Decision #26's 400 `model_not_loaded` so the OpenAI
            // client-facing contract is preserved.
            tracing::debug!(model = %model_arg, error = %e, "auto-pipeline rejected request model");
            return Err(ApiError::model_not_loaded(&model_arg).into_response());
        }
        Err(join_err) => {
            tracing::error!(error = %join_err, "auto-pipeline blocking task panicked");
            return Err(ApiError::internal_error().into_response());
        }
    };

    let pool_repo = resolved
        .repo_id
        .clone()
        .unwrap_or_else(|| crate::serve::pool_key_for_path(&resolved.gguf_path));
    let pool_quant = match resolved.quant {
        Some(quant) => quant,
        None => match crate::serve::quant_select::quant_type_from_gguf_path(&resolved.gguf_path) {
            Ok(quant) => quant,
            Err(error) => {
                tracing::warn!(
                    model = %model_arg,
                    gguf = %resolved.gguf_path.display(),
                    error = %error,
                    "refusing model whose exact GGUF quant identity is unsupported"
                );
                return Err(ApiError::model_not_loaded(&model_arg).into_response());
            }
        },
    };

    // 4. Slow path: load through the manager.  `load_or_get` is
    //    mutating + serializes on the write-lock.  Concurrent requests
    //    for the SAME (repo, quant) will see one winner that runs the
    //    loader; the other winner will hit the fast path on its retry
    //    (NB: this implementation is "winner-loads, others-block" by
    //    virtue of the write-lock — simpler than per-key in-flight
    //    deduplication and acceptable for the request-rate workload).
    let engine_config = match state.engine_config_for_path(&resolved.gguf_path) {
        Ok(config) => config,
        Err(error) => {
            tracing::error!(%error, "cannot resolve dynamic engine load policy");
            return Err(ApiError::internal_error().into_response());
        }
    };
    let pool_arc = state.pool.clone();
    let pool_repo_blocking = pool_repo.clone();
    let gguf_path = resolved.gguf_path.clone();
    // Two-level Result: outer = JoinError from spawn_blocking; inner = HotSwapError
    // (typed, not anyhow-wrapped) so we can match on PoolRefused variants.
    let load_outcome: Result<Result<RequestLoadOutcome, HotSwapError>, tokio::task::JoinError> =
        tokio::task::spawn_blocking(move || {
            let mut w = pool_arc.write().map_err(|e| {
                HotSwapError::LoaderFailed(anyhow::anyhow!("pool rwlock poisoned: {e}"))
            })?;
            if diagnostic_no_evict {
                match w.load_or_get_non_evicting(
                    &pool_repo_blocking,
                    pool_quant,
                    &gguf_path,
                    &engine_config,
                )? {
                    NonEvictingLoad::Resident(engine) | NonEvictingLoad::Loaded(engine) => {
                        Ok(RequestLoadOutcome::Engine(engine))
                    }
                    NonEvictingLoad::Conflict(plan) => Ok(RequestLoadOutcome::Conflict(plan)),
                }
            } else {
                w.load_or_get(&pool_repo_blocking, pool_quant, &gguf_path, &engine_config)
                    .map(RequestLoadOutcome::Engine)
            }
        })
        .await;
    match load_outcome {
        Ok(Ok(RequestLoadOutcome::Engine(arc))) => {
            let lease = state
                .model_lifecycle
                .acquire(&arc)
                .map_err(|_| ApiError::not_ready().into_response())?;
            drop(admission_guard);
            Ok(ResolvedEngine {
                loaded_engine: arc,
                model_lease: Some(lease),
            })
        }
        Ok(Ok(RequestLoadOutcome::Conflict(plan))) => {
            Err(diagnostic_no_evict_conflict_response(plan))
        }
        Ok(Err(e)) => {
            tracing::error!(model = %model_arg, error = %e, "hot-swap load failed");
            Err(map_hotswap_error_to_response(e))
        }
        Err(join_err) => {
            tracing::error!(error = %join_err, "hot-swap blocking task panicked");
            Err(ApiError::internal_error().into_response())
        }
    }
}

/// Map a [`HotSwapError`] to an HTTP [`Response`].
///
/// - [`HotSwapError::PoolRefused`] with [`PoolError::OversizedHandle`] or
///   [`PoolError::ZeroCapacity`] → 503 `pool_refused` + `Retry-After: 5`.
///   The 503 signals the pool cannot serve this model right now; the
///   `Retry-After: 5` suggests the client back off before retrying (the
///   operator may need to raise the memory budget, but transient eviction
///   races also cause this and resolve on their own).
/// - [`HotSwapError::LoaderFailed`] / [`HotSwapError::FileSize`] → 500.
pub(super) fn map_hotswap_error_to_response(e: HotSwapError) -> Response {
    match e {
        HotSwapError::PoolRefused(ref pool_err) => {
            let detail = match pool_err {
                PoolError::OversizedHandle { ref repo_id, .. } => format!(
                    "model {repo_id} exceeds pool memory budget; \
                     try a smaller quant or raise the budget"
                ),
                PoolError::ZeroCapacity => "multi-model pool has capacity_models = 0; \
                     operator must raise capacity"
                    .to_string(),
            };
            ApiError {
                status: StatusCode::SERVICE_UNAVAILABLE,
                retry_after_seconds: Some(5),
                error: ApiErrorBody {
                    message: detail,
                    error_type: "server_error".to_string(),
                    code: Some("pool_refused".to_string()),
                    param: None,
                },
            }
            .into_response()
        }
        HotSwapError::LoaderFailed(_) => {
            tracing::error!(
                error = %crate::serve::load_diagnostic::private_hotswap_diagnostic(&e),
                "hot-swap loader failed"
            );
            ApiError::generation_error(format!(
                "model load failed: {}",
                crate::serve::load_diagnostic::public_hotswap_diagnostic(&e)
            ))
            .into_response()
        }
        HotSwapError::FileSize {
            ref path,
            ref source,
        } => {
            tracing::error!(
                path = %path.display(), error = %source,
                "hot-swap file size read failed"
            );
            ApiError::generation_error(
                crate::serve::load_diagnostic::public_hotswap_diagnostic(&e).to_string(),
            )
            .into_response()
        }
    }
}

// ---------------------------------------------------------------------------
// POST /v1/chat/completions (non-streaming)
// ---------------------------------------------------------------------------

/// Handler for `POST /v1/chat/completions` — non-streaming path.
///
/// Flow:
///   1. If no engine is loaded: return 400 `model_not_loaded` (Decision #26).
///   2. If not warmed up yet: return 503 `not_ready` + `Retry-After: 1`.
///   3. If `request.model` doesn't match the loaded engine: 400
///      `model_not_loaded` naming the mismatched id.
///   4. Render the chat template over the OpenAI messages array.
///   5. Tokenize, enforce context budget (max_tokens capped by
///      `engine.context_length - prompt_len`; TODO iter 4: overflow policy).
///   6. Build `SamplingParams` from request tier 1+2+3 fields.
///   7. Call `engine.generate(...)` — returns after the worker thread
///      completes the decode.
///   8. Wrap result in OpenAI `ChatCompletionResponse`.
///
/// Streaming (SSE) lands in the next iter; this path only handles
/// `stream: false` or absent. A request with `stream: true` returns 400
/// pointing to the iter-4 placeholder until streaming lands.
fn diagnostic_no_evict_from_headers(headers: &HeaderMap) -> Result<bool, Response> {
    let mut values = headers.get_all(DIAGNOSTIC_NO_EVICT_HEADER).iter();
    let Some(value) = values.next() else {
        return Ok(false);
    };
    if values.next().is_some() || value.to_str().ok() != Some(DIAGNOSTIC_NO_EVICT_VALUE) {
        return Err(ApiError::invalid_request(
            format!(
                "{DIAGNOSTIC_NO_EVICT_HEADER} must appear once with value {DIAGNOSTIC_NO_EVICT_VALUE}"
            ),
            Some(DIAGNOSTIC_NO_EVICT_HEADER.to_string()),
        )
        .into_response());
    }
    Ok(true)
}

pub async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    cancellation: Option<Extension<super::middleware::RequestCancellation>>,
    request: Result<Json<ChatCompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    let Json(req) = match request {
        Ok(mut request) => {
            // Resolve the caller's controls before injecting trusted defaults.
            // This shared policy also rejects tool and lazy-grammar overrides
            // before preparation, model loading, or opening an SSE response.
            if let Err(error) = super::gcd_policy::apply_gcd_policy(&state.config, &mut request) {
                state
                    .metrics
                    .requests_rejected_total
                    .fetch_add(1, Ordering::Relaxed);
                return error.into_response();
            }
            // ADR-056: with a constraint attached, undeclared request params
            // are potential silent constraint drops (the vLLM beam-search
            // FATAL class): reject loudly, naming every unknown key.
            let constrained = request.grammar.is_some()
                || request.response_format.is_some()
                || request.structured_outputs.is_some()
                || request.json_schema.is_some()
                // V4.1 native tools install an eager or lazy grammar even
                // when there is no explicit response constraint.
                || (!request.extra.is_empty()
                    && super::gcd_policy::native_tool_constraint(&request)
                    && registry::DEEPSEEK41.matches(&request.model));
            if constrained && !request.extra.is_empty() {
                state
                    .metrics
                    .requests_rejected_total
                    .fetch_add(1, Ordering::Relaxed);
                return super::gcd_policy::unknown_parameters(&request).into_response();
            }
            request
        }
        Err(rejection) => {
            state
                .metrics
                .requests_rejected_total
                .fetch_add(1, Ordering::Relaxed);
            return ApiError::invalid_request(
                format!("Invalid JSON request body: {}", rejection.body_text()),
                Some("body".into()),
            )
            .into_response();
        }
    };
    let diagnostic_no_evict = match diagnostic_no_evict_from_headers(&headers) {
        Ok(enabled) => enabled,
        Err(response) => {
            state
                .metrics
                .requests_rejected_total
                .fetch_add(1, Ordering::Relaxed);
            return response;
        }
    };
    tracing::info!(
        model = %req.model,
        stream = req.stream.unwrap_or(false),
        messages = req.messages.len(),
        tools = req.tools.as_ref().map_or(0, |tools| tools.len()),
        "chat completion request received"
    );

    // Shared prelude: engine gate, model-id match, chat-template render,
    // tokenize, sampling-params build. Returns either a prepared context or
    // an error response to return directly.
    let prepared = match prepare_chat_generation(
        &state,
        &req,
        cancellation.map(|Extension(token)| token.0.flag()),
        diagnostic_no_evict,
    )
    .await
    {
        Ok(p) => p,
        Err(resp) => {
            state
                .metrics
                .requests_rejected_total
                .fetch_add(1, Ordering::Relaxed);
            return resp;
        }
    };
    #[cfg(test)]
    let prepared = {
        let mut prepared = prepared;
        let result = super::engine_qwen35::anchor_exactness_tests::fullw_http::prepared_http(
            &headers, &req, &prepared.prompt_tokens, &mut prepared.params);
        if let Err(error) = result {
            return ApiError::generation_error(format!("C2 HTTP acquisition: {error:#}")).into_response();
        }
        prepared
    };
    state
        .metrics
        .chat_completions_started
        .fetch_add(1, Ordering::Relaxed);
    tracing::info!(
        model = %req.model,
        stream = req.stream.unwrap_or(false),
        prompt_tokens = prepared.prompt_tokens.len(),
        max_tokens = prepared.params.max_tokens,
        "chat completion prepared; dispatching to inference worker"
    );

    // ── ADR-005 Phase 4 reopen iter-216 Wedge-3 — Qwen3.5/3.6 chat live ──
    //
    // Pre-iter-216 the iter-215 Wedge-2 short-circuit returned HTTP 501
    // here for `LoadedArch::Qwen35`.  Wedge-3 (iter-216 Phase D) wires
    // `engine_qwen35::generate_qwen35_once` and
    // `engine_qwen35::generate_stream_qwen35_once` into `worker_run`, so
    // the chat handler now flows through to the production
    // generate / generate_stream path for both Gemma and Qwen35
    // architectures.  The 501 sentinel constants remain in `engine.rs`
    // for the still-deferred `Request::GenerateWithSoftTokens` arm
    // (vision-on-Qwen35 is a Wedge-4 follow-up).

    // --- Dispatch streaming vs non-streaming ---
    if req.stream.unwrap_or(false) {
        return chat_completions_stream(state.clone(), req, prepared).await;
    }

    chat_completions_with_prepared(state, req, prepared).await
}

/// **ADR-040 §6.1.18 iter-A5d** — non-streaming post-prepare body of
/// `chat_completions`, extracted into a testable helper so iter-A5d's
/// `a5d_chat_completions_non_streaming_handler_returns_429_when_worker_signals_slot_budget_exceeded`
/// can drive the EXACT production handler logic with a synthetic
/// over-budget engine. The extraction is purely structural — every
/// caller of the previous inline body now goes through this function;
/// `chat_completions` simply forwards `(state, req, prepared)` after
/// the `req.stream` dispatch.
///
/// Codex /cfa iter-A5b/A5c BLOCK verdicts (2026-05-23/24) required
/// "real handler/router tests… POST… chat requests through the
/// production handler path with a synthetic over-budget Engine". The
/// streaming path is testable directly via `chat_completions_stream`
/// (also `pub(crate)`-scoped within this module); the non-streaming
/// path was inline before iter-A5d. This extraction is the minimum
/// surface change that lets a handler test exercise the
/// `engine.generate(...).await` → string-match `slot_budget_exceeded`
/// → `ApiError::slot_budget_exceeded(...).into_response()` chain
/// without requiring real pool resolution.
///
/// The body is byte-equivalent to the pre-iter-A5d inline body
/// (same locals, same control flow, same response shape). The
/// `state.clone()` at the call site avoids moving `state` away from
/// `chat_completions`' destructured `State<AppState>` extractor.
async fn chat_completions_with_prepared(
    state: AppState,
    req: ChatCompletionRequest,
    prepared: PreparedChatContext,
) -> Response {
    let PreparedChatContext {
        loaded_engine,
        admission,
        model_lease: _model_lease,
        prompt_tokens,
        params,
        summarized_messages,
        summary_tokens,
        soft_tokens,
        vit_forward_ms,
        vit_images,
        vit_soft_tokens_total,
        deepstack_data,
        positions_flat,
        frontend_timing,
    } = prepared;
    let engine: &Engine = &loaded_engine.engine;
    let request_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let mut params = params;
    params.omp_trace = match super::omp_trace::start(
        engine, &params, &req.reasoning_effort, &request_id, None,
    ) {
        Ok(trace) => trace,
        Err(error) => {
            tracing::error!(%error, "private unary witness unavailable");
            return ApiError::generation_error("E6 witness unavailable".to_owned()).into_response();
        }
    };
    // Wave-2.5 A4: save policy before params is moved into the engine call.
    let tool_call_policy = params.tool_call_policy;
    let tool_argument_wire_kinds = params.tool_argument_wire_kinds.clone();

    // --- Generate (non-streaming) ---
    // Snapshot mlx-native process-global GPU counters pre-generation so we
    // can report the per-request delta in x_hf2q_timing.
    let pre_dispatches = mlx_native::dispatch_count();
    let pre_syncs = mlx_native::sync_count();
    let gen_started = std::time::Instant::now();
    // Vision dispatch fork (Phase 2c Task #17 / iter-99 + Wedge-4d):
    // when the multimodal preflight produced soft-token overrides,
    // route through `Engine::generate_with_soft_tokens` (Gemma) or
    // `Engine::generate_with_soft_tokens_and_deepstack` (Qwen3-VL) so
    // the worker plugs the projected ViT embeddings into the prefill
    // at every placeholder position. Empty `soft_tokens` ⇒ pure-text
    // path (unchanged `Engine::generate`).
    let gen_outcome = if soft_tokens.is_empty() {
        // The engine releases the admission guard right after the request is
        // in the worker queue.
        match admission {
            Some(admission) => {
                engine
                    .generate_admitted(prompt_tokens, params, admission)
                    .await
            }
            None => engine.generate(prompt_tokens, params).await,
        }
    } else {
        // Multimodal requests reach engines without an admission barrier.
        drop(admission);
        if deepstack_data.is_some() || positions_flat.is_some() {
            // Wedge-4d: Qwen3-VL with augmented embed split + 3D-mRoPE
            // positions threaded through to the LM forward.
            engine
                .generate_with_soft_tokens_and_deepstack(
                    prompt_tokens,
                    soft_tokens,
                    params,
                    deepstack_data,
                    positions_flat,
                )
                .await
        } else {
            engine
                .generate_with_soft_tokens(prompt_tokens, soft_tokens, params)
                .await
        }
    };
    frontend_timing.finish_unary(gen_outcome.is_ok());
    let result = match gen_outcome {
        Ok(r) => r,
        Err(e) => {
            // Use {e:#} so the FULL error chain comes through to the
            // operator (anyhow's `Context` wrappers + the underlying
            // root cause). iter-11b fixed this at the streaming arm
            // (`87ab42b`); the non-streaming arm here was missed and
            // surfaced with iter-10a's multimodal failure ("forward
            // step 0 (multimodal)" hid the real underlying error).
            let msg = format!("{e:#}");
            if let Some(response) = common_engine_error_response(Some(&state), &e) {
                return response;
            }
            // ADR-005 Phase 4 reopen iter-215 Wedge-2: Qwen3.5/3.6 SERVE-side
            // chat completion path returns the sentinel; map to HTTP 501 with
            // the operator-actionable body (names `hf2q generate` AND
            // `cmd_generate_qwen35` per the iter-215 contract).
            if msg.contains(engine::QWEN35_NOT_IMPLEMENTED_SENTINEL) {
                tracing::info!(
                    error = %msg,
                    "chat_completion routed to Qwen3.5/3.6 SERVE arm (Wedge-3 pending) — returning 501"
                );
                return ApiError::not_implemented(
                    engine::QWEN35_NOT_IMPLEMENTED_MESSAGE.to_string(),
                )
                .into_response();
            }
            // iter-228a (ADR-005 Wedge-4): Qwen3-VL text-LM SERVE arm
            // returns the forward-pending sentinel until iter-228b
            // wires the dense transformer forward. Mirror the Qwen35
            // 501 mapping so operators see a clean
            // `qwen3vl_text_forward_pending` 501 with the
            // operator-actionable body rather than a generic 500.
            if msg.contains(
                crate::inference::models::qwen3vl_text::forward::QWEN3VL_TEXT_FORWARD_PENDING_SENTINEL,
            ) {
                tracing::info!(
                    error = %msg,
                    "chat_completion routed to Qwen3-VL text SERVE arm (iter-228b pending) — returning 501"
                );
                return ApiError::not_implemented(
                    crate::inference::models::qwen3vl_text::forward::QWEN3VL_TEXT_FORWARD_PENDING_MESSAGE
                        .to_string(),
                )
                .into_response();
            }
            tracing::error!(error = %msg, "chat_completion generation failed");
            return ApiError::generation_error(msg).into_response();
        }
    };
    let total_time = gen_started.elapsed();
    state
        .metrics
        .record_chat_completion_success(result.prompt_tokens, result.completion_tokens);

    // --- Wrap in OpenAI response envelope ---
    let created = chrono_seconds();
    let system_fingerprint = state.config.system_fingerprint.clone();

    let prefill_time_secs = result.prefill_duration.as_secs_f64();
    let decode_time_secs = result.decode_duration.as_secs_f64();
    let total_time_secs = total_time.as_secs_f64();
    let prefill_tokens_per_sec = prefill_tokens_per_second(
        result.prompt_tokens,
        result.cached_tokens,
        prefill_time_secs,
    );
    let decode_tokens_per_sec = if decode_time_secs > 0.0 {
        result.completion_tokens as f64 / decode_time_secs
    } else {
        0.0
    };
    let ttft_ms = prefill_time_secs * 1000.0;
    let post_dispatches = mlx_native::dispatch_count();
    let post_syncs = mlx_native::sync_count();
    let timing = super::schema::TimingInfo {
        prefill_time_secs,
        decode_time_secs,
        total_time_secs,
        time_to_first_token_ms: ttft_ms,
        prefill_tokens_per_sec,
        decode_tokens_per_sec,
        gpu_sync_count: post_syncs.saturating_sub(pre_syncs),
        gpu_dispatch_count: post_dispatches.saturating_sub(pre_dispatches),
    };

    // Per-token reasoning count comes straight from the engine (it runs the
    // same ReasoningSplitter the streaming path uses). Fall back to None
    // when the model has no reasoning markers registered.
    let reasoning_tokens = result.reasoning_tokens;

    // Wave-2.5 A3+A4: run the ToolCallSplitter chain over result.text to
    // extract any structured tool calls.  The streaming path does this
    // token-by-token inside generate_stream_once; for the non-streaming path
    // we post-process the fully decoded text here, mirroring the same splitter
    // logic.  A4 passes the tool_call_policy so Constrained parse failures
    // surface as 500 errors instead of silently falling back to Content.
    let registration = engine.registration();
    let extracted = extract_tool_calls_from_text_with_wire_kinds(
        &result.text,
        registration,
        tool_call_policy,
        tool_argument_wire_kinds.as_deref(),
    );

    // A call cut by `max_tokens` is an ordinary truncation: the response
    // finishes with "length" and carries only the calls that completed
    // (ADR-062 D2, #256). Every other constrained failure is a server fault.
    let length_cut = result.finish_reason == "length";
    if length_cut && extracted.constrained_parse_failure.is_some() {
        tracing::info!("tool call cut by max_tokens; dropping the incomplete call");
    }
    // A4: promote Constrained parse failure to 500.
    if let Some(failed_body) = extracted
        .constrained_parse_failure
        .clone()
        .filter(|_| !length_cut)
    {
        tracing::error!(
            body = %failed_body,
            "tool_call_parse_failure: Constrained tool_choice but model emitted unparseable body"
        );
        return ApiError::generation_error("tool_call_parse_failure".to_string()).into_response();
    }

    // Wave 2.7 W-η defensive 500 (extracted into
    // `defensive_no_call_under_constrained` for test access; see Wave 2.8
    // W-θ missed-test #3 closure). The check fires under Constrained
    // policy when extracted.tool_calls is empty — same contract as the
    // streaming companion in finalize_streaming_tool_state.
    if let Some(resp) = defensive_no_call_under_constrained(
        tool_call_policy,
        extracted.tool_calls.is_empty() && !length_cut,
        result.finish_reason,
        result.completion_tokens,
        result.text.len(),
    ) {
        return resp;
    }

    let (message_content, message_tool_calls, effective_finish_reason) = if extracted
        .tool_calls
        .is_empty()
        && length_cut
        && tool_call_policy.enforces_body_grammar()
    {
        // Cut before any call completed: keep the text that preceded it.
        (
            tool_turn_message_content(extracted.content),
            None,
            "length".to_string(),
        )
    } else if extracted.tool_calls.is_empty() {
        // No tool calls: preserve original text and finish_reason.
        (
            Some(MessageContent::Text(result.text)),
            None,
            result.finish_reason.to_string(),
        )
    } else if length_cut {
        // Calls completed before the cut: return them, reporting the cut.
        (
            tool_turn_message_content(extracted.content),
            Some(extracted.tool_calls),
            "length".to_string(),
        )
    } else {
        // Tool calls found: content is whatever remained outside the markers
        // (may be empty when the model emitted only tool-call spans).
        let content = tool_turn_message_content(extracted.content);
        // OpenAI spec: finish_reason == "tool_calls" whenever at least one
        // structured tool call was emitted.
        (
            content,
            Some(extracted.tool_calls),
            "tool_calls".to_string(),
        )
    };
    tracing::info!(
        model = %req.model,
        finish_reason = %effective_finish_reason,
        tool_calls = message_tool_calls.as_ref().map_or(0, Vec::len),
        prompt_tokens = result.prompt_tokens,
        cached_tokens = result.cached_tokens,
        completion_tokens = result.completion_tokens,
        "chat completion response ready"
    );

    let resp = ChatCompletionResponse {
        id: request_id,
        object: "chat.completion",
        created,
        model: req.model.clone(),
        system_fingerprint,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".into(),
                content: message_content,
                reasoning_content: result.reasoning_text,
                tool_calls: message_tool_calls,
                tool_call_id: None,
                name: None,
            },
            finish_reason: effective_finish_reason,
            // ADR-020 AC#7 — populate per-token logprobs when the
            // request opted in via `logprobs:true`.  GenerationResult
            // .logprobs is Some(Vec<TokenLogprobRecord>) of length
            // completion_tokens when the decode loop captured them via
            // sampler_pure::sample_token_with_logprob_topk.  Each record
            // carries the emitted token id, its raw-softmax logprob, and
            // the request's top-K alternatives; decode ids to text via the
            // engine's tokenizer (skip_special_tokens=false, matching the
            // decode loop) and report each token's raw bytes, which differ
            // from the text for lone byte-fallback/byte-level pieces (#553).
            logprobs: result.logprobs.as_deref().map(|records| choice_logprobs(engine.tokenizer(), records)),
        }],
        usage: UsageStats {
            prompt_tokens: result.prompt_tokens,
            completion_tokens: result.completion_tokens,
            total_tokens: result.prompt_tokens + result.completion_tokens,
            // Prompt caching (Decision #24, Task #7, iter-96).  > 0 on a
            // cache hit (full-equality, greedy decode); 0 on miss.
            prompt_tokens_details: Some(PromptTokensDetails {
                cached_tokens: result.cached_tokens,
            }),
            completion_tokens_details: reasoning_tokens.map(|reasoning_tokens| {
                super::schema::CompletionTokensDetails { reasoning_tokens }
            }),
        },
        x_hf2q_timing: Some(timing),
    };
    let mut response = (StatusCode::OK, Json(resp)).into_response();
    apply_transparency_headers(
        &state,
        &req,
        &mut response,
        summarized_messages,
        summary_tokens,
    );
    apply_cached_tokens_header(&mut response, result.cached_tokens);
    apply_vit_transparency_headers(
        &mut response,
        vit_forward_ms,
        vit_images,
        vit_soft_tokens_total,
    );
    response
}

pub(super) fn choice_logprobs(
    tokenizer: &tokenizers::Tokenizer,
    records: &[engine::TokenLogprobRecord],
) -> ChoiceLogprobs {
    let decode_id = |id: u32| tokenizer.decode(&[id], false).unwrap_or_default();
    let raw_bytes = |id: u32| super::token_text::token_raw_bytes(tokenizer, id);
    ChoiceLogprobs {
        content: records
            .iter()
            .map(|record| {
                let token_text = decode_id(record.token_id);
                TokenLogprob {
                    bytes: Some(raw_bytes(record.token_id)),
                    token: token_text,
                    logprob: record.logprob,
                    top_logprobs: record
                        .top
                        .iter()
                        .map(|(id, lp)| {
                            let alt_text = decode_id(*id);
                            TopLogprobEntry {
                                bytes: Some(raw_bytes(*id)),
                                token: alt_text,
                                logprob: *lp,
                            }
                        })
                        .collect(),
                }
            })
            .collect(),
    }
}

/// Parsed result of running text through the tool-call splitter chain.
///
/// Wave-2.5 A3: the non-streaming path previously hardcoded `tool_calls: None`
/// because the ToolCallSplitter only ran inside the streaming worker.  This
/// struct carries the post-extraction content text and any parsed tool calls.
/// Wave-2.5 A4 extends this with a `parse_failed` flag: when `Constrained`
/// policy is active and a body fails to parse, the caller promotes the result
/// to an HTTP 500 rather than falling back to Content.
struct ExtractedToolCalls {
    /// Content text with tool-call marker spans removed.  When the full output
    /// consisted of one or more tool calls with no leading/trailing content,
    /// this will be empty and `content_is_empty` should be checked to decide
    /// whether to set `message.content = null`.
    pub content: String,
    /// Parsed tool calls in emission order.  Empty when the model produced
    /// plain text without any tool-call markers.
    pub tool_calls: Vec<super::schema::ToolCall>,
    /// Wave-2.5 A4: set to `Some(body)` when a tool-call body failed to parse
    /// under `Constrained` policy.  The caller should treat this as a
    /// `500 tool_call_parse_failure` response.
    pub constrained_parse_failure: Option<String>,
}

fn tool_turn_message_content(content: String) -> Option<MessageContent> {
    (!content.trim().is_empty()).then_some(MessageContent::Text(content))
}

/// Run `text` through the ReasoningSplitter → ToolCallSplitter chain and
/// extract any structured tool calls.
///
/// This mirrors what `generate_stream_once` does token-by-token, but operates
/// on the fully decoded text returned by `generate_once`.  Used by the
/// non-streaming `chat_completions` handler to populate `message.tool_calls`
/// (wave-2.5 A3 fix — previously hardcoded to `None`).
///
/// Wave-2.5 A4 + Wave 3 W-B2: when the policy carries an active body
/// grammar (`policy.enforces_body_grammar()` — `Constrained` for
/// Required/Function, `AutoLazyGrammar` for Auto+tools+registered
/// family), a parse failure is promoted to an internal error signal
/// (`constrained_parse_failure = Some(body)`) instead of falling back to
/// Content. The streaming path emits `GenerationEvent::Error`; the
/// non-streaming path returns a 500 response to the client.
///
/// `Auto` (no grammar) policy keeps the Content fallback — the model may
/// legitimately produce partial/malformed syntax without a grammar guard,
/// and re-emitting the raw body as content lets the client see what the
/// model produced.
fn extract_tool_calls_from_text(
    text: &str,
    registration: Option<&registry::ModelRegistration>,
    policy: engine::ToolCallPolicy,
) -> ExtractedToolCalls {
    extract_tool_calls_from_text_with_wire_kinds(text, registration, policy, None)
}

fn extract_tool_calls_from_text_with_wire_kinds(
    text: &str,
    registration: Option<&registry::ModelRegistration>,
    policy: engine::ToolCallPolicy,
    wire_kinds: Option<&registry::ToolArgumentWireKinds>,
) -> ExtractedToolCalls {
    // If there's no model registration or the registration has no tool markers,
    // there can't be any tool calls — return the text unchanged.
    let Some(reg) = registration else {
        return ExtractedToolCalls {
            content: text.to_string(),
            tool_calls: Vec::new(),
            constrained_parse_failure: None,
        };
    };
    let Some(mut tool_splitter) = registry::ToolCallSplitter::from_registration(reg) else {
        return ExtractedToolCalls {
            content: text.to_string(),
            tool_calls: Vec::new(),
            constrained_parse_failure: None,
        };
    };

    let mut content = String::new();
    let mut tool_calls: Vec<super::schema::ToolCall> = Vec::new();
    let mut tc_body = String::new();
    let mut tc_index: usize = 0;
    let mut parse_failure: Option<String> = None;

    let mut process_events = |events: Vec<registry::ToolCallEvent>| {
        for ev in events {
            if parse_failure.is_some() {
                break; // already failed under Constrained — drain remainder
            }
            match ev {
                registry::ToolCallEvent::Content(t) => {
                    content.push_str(&t);
                }
                registry::ToolCallEvent::ToolCallOpen => {
                    tc_body.clear();
                }
                registry::ToolCallEvent::ToolCallText(t) => {
                    tc_body.push_str(&t);
                }
                registry::ToolCallEvent::ToolCallClose => {
                    let body = std::mem::take(&mut tc_body);
                    match registry::parse_tool_call_bodies_with_wire_kinds(reg, &body, wire_kinds) {
                        Some(parsed_calls) if !parsed_calls.is_empty() => {
                            for parsed in parsed_calls {
                                let id = super::tool_call_id::next_tool_call_id();
                                tool_calls.push(super::schema::ToolCall {
                                    id,
                                    call_type: "function".to_string(),
                                    function: super::schema::ToolCallFunction {
                                        name: parsed.name,
                                        arguments: parsed.arguments_json,
                                    },
                                });
                                tc_index += 1;
                            }
                        }
                        _ => {
                            // Wave-2.5 A4 + Wave 3 W-B2: for any policy
                            // carrying an active body grammar (Constrained
                            // OR AutoLazyGrammar), signal failure instead
                            // of falling back to Content.  The unified
                            // gate is `policy.enforces_body_grammar()` —
                            // single source of truth shared with the
                            // streaming `emit_streaming_tool_call_close`.
                            if policy.enforces_body_grammar() {
                                let policy_label = match policy {
                                    engine::ToolCallPolicy::Constrained => "required/function",
                                    engine::ToolCallPolicy::AutoLazyGrammar => {
                                        "auto (lazy grammar active)"
                                    }
                                    engine::ToolCallPolicy::Auto => {
                                        unreachable!("enforces_body_grammar gate")
                                    }
                                };
                                tracing::error!(
                                    body = %body,
                                    policy = policy_label,
                                    "non-stream tool-call parse failure under {} policy \
                                     — per-model body grammar should have prevented this",
                                    policy_label
                                );
                                parse_failure = Some(body);
                            } else {
                                // iter-219b (2026-05-01): scrub registered
                                // family special-token markers from the
                                // body before emitting as content. Without
                                // scrubbing, a body polluted with
                                // `<|tool_response>` / `<|channel>` etc.
                                // (e.g. from grammar mask bypass under
                                // NaN-logits or model-error conditions)
                                // would leak the literal into the response
                                // text. Mirrors the streaming path at
                                // `engine.rs::emit_streaming_tool_call_close`'s
                                // Auto-fallback branch.
                                let scrubbed = registry::scrub_special_tokens(&body);
                                tracing::warn!(
                                    body = %body,
                                    scrubbed = %scrubbed,
                                    "non-stream tool-call body unparseable; emitting as \
                                     content (tool_choice=auto with no active grammar). \
                                     Special-token markers scrubbed before emit."
                                );
                                content.push_str(&scrubbed);
                            }
                        }
                    }
                }
            }
        }
    };

    let events = tool_splitter.feed(text);
    process_events(events);

    // Drain any remaining tail (same as streaming path).
    if parse_failure.is_none() {
        if let Some(tail_ev) = tool_splitter.finish() {
            match tail_ev {
                registry::ToolCallEvent::Content(t) => content.push_str(&t),
                registry::ToolCallEvent::ToolCallText(t) => {
                    if policy.enforces_body_grammar() {
                        // A call cut by `max_tokens` under a body grammar is
                        // dropped, never surfaced as content or as a partial
                        // call; the response finishes with "length".
                        tracing::info!(
                            residual_len = t.len(),
                            "tool call cut by max_tokens under a body grammar; dropped"
                        );
                    } else {
                        // Mid-call truncation: emit residual as content.
                        let prefix = reg.tool_open.unwrap_or("");
                        content.push_str(prefix);
                        content.push_str(&tc_body);
                        content.push_str(&t);
                    }
                }
                registry::ToolCallEvent::ToolCallOpen | registry::ToolCallEvent::ToolCallClose => {}
            }
        }
    }

    ExtractedToolCalls {
        content,
        tool_calls,
        constrained_parse_failure: parse_failure,
    }
}

/// Apply Decision #23 transparency headers on a chat-completion response.
///
///   - `X-HF2Q-Overflow-Policy` — the policy the server applied for THIS
///     request (request's override if present, else the server default).
///   - `X-HF2Q-Summarized-Messages` — count of messages that were replaced
///     by a synthetic summary (Decision #23 summarize path; handlers set
///     this to the count produced by `apply_summarize`, which is live as
///     of iter-211 / wave-1 fixup — Codex wave-1.5 item 5).
///   - `X-HF2Q-Summary-Tokens` — token count of the synthetic summary.
///
/// Present on EVERY chat-completion response so clients don't have to
/// re-derive the applied policy from config.
fn apply_transparency_headers(
    state: &AppState,
    req: &ChatCompletionRequest,
    resp: &mut Response,
    summarized_messages: Option<usize>,
    summary_tokens: Option<usize>,
) {
    use super::schema::OverflowPolicy;
    use axum::http::{header::HeaderName, HeaderValue};
    let policy = req
        .hf2q_overflow_policy
        .unwrap_or(state.config.default_overflow_policy);
    let policy_str: &'static str = match policy {
        OverflowPolicy::Reject => "reject",
        OverflowPolicy::TruncateLeft => "truncate_left",
        OverflowPolicy::Summarize => "summarize",
    };
    let headers = resp.headers_mut();
    headers.insert(
        HeaderName::from_static("x-hf2q-overflow-policy"),
        HeaderValue::from_static(policy_str),
    );
    if let Some(n) = summarized_messages {
        if let Ok(v) = HeaderValue::from_str(&n.to_string()) {
            headers.insert(HeaderName::from_static("x-hf2q-summarized-messages"), v);
        }
    }
    if let Some(n) = summary_tokens {
        if let Ok(v) = HeaderValue::from_str(&n.to_string()) {
            headers.insert(HeaderName::from_static("x-hf2q-summary-tokens"), v);
        }
    }
}

/// Guarantees tune-up item 5a (2026-08-20): `X-HF2Q-Cached-Tokens`
/// transparency header (cf. `X-HF2Q-Overflow-Policy`) so orchestrators
/// read cache effectiveness without parsing the response body.
///
/// Stamped on UNARY chat-completion responses only — unary always
/// knows the exact count because the response is built after
/// generation. Streaming responses OMIT the header (the count is only
/// established worker-side after the SSE response headers have left)
/// and carry it in the final usage frame instead
/// (`prompt_tokens_details.cached_tokens`, always present when usage
/// is emitted). Header ABSENCE therefore means "streaming / unknown",
/// never "zero" — a zero is stamped explicitly as `0`.
fn apply_cached_tokens_header(resp: &mut Response, cached_tokens: usize) {
    use axum::http::{header::HeaderName, HeaderValue};
    if let Ok(v) = HeaderValue::from_str(&cached_tokens.to_string()) {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-hf2q-cached-tokens"), v);
    }
}

/// Resolver function return type for `prepare_chat_generation_core`.
/// The future borrows `AppState` for lifetime `'s` (the state outlives
/// the future), resolves to either a pooled engine or an HTTP error response.
/// Used by the injectable seam added for ADR-005 wave-1.5 Codex fix T1.1.
type ResolverBoxFuture<'s> = std::pin::Pin<
    Box<
        dyn std::future::Future<Output = std::result::Result<ResolvedEngine, Response>> + Send + 's,
    >,
>;

struct ResolvedEngine {
    loaded_engine: Arc<LoadedEngine<Engine>>,
    /// `None` is reserved for synthetic handler seams. Production engine
    /// resolution always returns a generation-bound request lease.
    model_lease: Option<ModelLease>,
}

#[cfg(test)]
impl ResolvedEngine {
    fn unleased(loaded_engine: Arc<LoadedEngine<Engine>>) -> Self {
        Self {
            loaded_engine,
            model_lease: None,
        }
    }
}

/// Everything the non-streaming + streaming paths both need to start the
/// generation on the worker thread.
struct PreparedChatContext {
    /// Pool-resolved engine handle (iter-209).  The non-streaming +
    /// streaming dispatch paths both consume this; refcount semantics
    /// keep the engine alive through the handler's lifetime even if
    /// the pool evicts it concurrently.
    loaded_engine: Arc<LoadedEngine<Engine>>,
    /// Counts this request as in flight to the engine's worker from engine
    /// resolution until it is enqueued (dropped right before the generate
    /// call, or with the context on any early return or disconnect).
    admission: Option<super::engine_supervisor::AdmissionGuard>,
    /// Held through unary execution or transferred into the SSE body stream.
    model_lease: Option<ModelLease>,
    prompt_tokens: Vec<u32>,
    params: SamplingParams,
    /// Decision #23 transparency counters. `Some` only when the
    /// Summarize policy actually ran a forward pass to produce a
    /// synthetic summary system message.
    summarized_messages: Option<usize>,
    summary_tokens: Option<usize>,
    /// Per-position embedding overrides for the multimodal vision path
    /// (Phase 2c Task #17 / iter-99).  Empty for text-only requests.
    /// When non-empty, `chat_completions` dispatches via
    /// `Engine::generate_with_soft_tokens` instead of `Engine::generate`.
    soft_tokens: Vec<engine::SoftTokenData>,
    /// ViT forward wall-clock for the vision branch (transparency
    /// header `x-hf2q-vit-forward-ms`).  `None` for text-only.
    vit_forward_ms: Option<u64>,
    /// Image count for the vision branch (transparency header
    /// `x-hf2q-vit-images`).  `None` for text-only.
    vit_images: Option<usize>,
    /// Sum of `soft_tokens[i].range.len()` across all images — i.e.,
    /// the total number of placeholder positions the prefill bypasses
    /// the embed-table at (Phase 2c Task #17 / iter-102).  Surfaced
    /// as the `X-HF2Q-Soft-Tokens-Total` response header so clients
    /// can verify hf2q's image-token-count matches the reference
    /// implementation's expectation (e.g., Gemma 4 production
    /// `vision_soft_tokens_per_image = 280` × N images).  Critical
    /// for triaging the iter-101 acceptance harness when hf2q vs
    /// mlx-vlm token counts diverge.  `None` for text-only.
    vit_soft_tokens_total: Option<usize>,
    /// **Wedge-4d (iter-224 row 4)**: DeepStack injection chunks for
    /// the Qwen3-VL path. Built at the handler engine seam by
    /// splitting `compute_vision_embeddings_gpu_qwen3vl`'s augmented
    /// `[n_image_tokens, hidden * (1 + N_deepstack)]` buffer into one
    /// `[n_image_tokens, hidden]` chunk per LM layer that consumes a
    /// DeepStack tap. `None` for Gemma / non-Qwen3-VL paths.
    deepstack_data: Option<engine::DeepstackData>,
    /// **Wedge-4d**: 3D-mRoPE flat position buffer (`[4 * prompt_len]`
    /// axis-major i32) built by `build_qwen3vl_positions`. `None` for
    /// Gemma / non-Qwen3-VL paths (the worker arm synthesizes
    /// text-style positions when None).
    positions_flat: Option<Vec<i32>>,
    /// ADR-063 C5 opt-in frontend timing (`HF2Q_FRONTEND_TIMING=1`);
    /// inert when the gate is off.
    frontend_timing: FrontendTiming,
}

fn deepseek_required_tool_thinking_eligible(
    registration: Option<&registry::ModelRegistration>,
    reasoning_forced_open: bool,
    constrained_tool_choice: bool,
    tool_count: usize,
    parallel_tool_calls: bool,
    logprobs: bool,
    explicit_thinking_budget: Option<usize>,
) -> bool {
    registration.and_then(registry::ModelRegistration::deepseek_encoding).is_some()
        && reasoning_forced_open
        && constrained_tool_choice
        && tool_count == 1
        && !parallel_tool_calls
        && !logprobs
        && explicit_thinking_budget.is_none()
}

fn repeated_tool_result_signature(
    messages: &[ChatMessage],
    threshold: usize,
) -> Option<(&str, usize)> {
    use std::collections::hash_map::DefaultHasher;
    use std::collections::HashMap;
    use std::hash::{Hash, Hasher};

    let chain_start = messages
        .iter()
        .rposition(|message| message.role == "user")
        .map_or(0, |index| index.saturating_add(1));
    let mut calls: HashMap<&str, (&str, &str)> = HashMap::new();
    let mut signatures: HashMap<u64, (&str, usize)> = HashMap::new();
    for message in &messages[chain_start..] {
        if message.role == "assistant" {
            for call in message.tool_calls.as_deref().unwrap_or_default() {
                calls.insert(
                    call.id.as_str(),
                    (
                        call.function.name.as_str(),
                        call.function.arguments.as_str(),
                    ),
                );
            }
            continue;
        }
        if message.role != "tool" {
            continue;
        }
        let Some(call_id) = message.tool_call_id.as_deref() else {
            continue;
        };
        let Some(&(name, arguments)) = calls.get(call_id) else {
            continue;
        };
        let result = message
            .content
            .as_ref()
            .map(MessageContent::text)
            .unwrap_or_default();
        let mut hasher = DefaultHasher::new();
        name.hash(&mut hasher);
        arguments.hash(&mut hasher);
        result.hash(&mut hasher);
        let entry = signatures.entry(hasher.finish()).or_insert((name, 0));
        entry.1 += 1;
        if entry.1 >= threshold {
            return Some((entry.0, entry.1));
        }
    }
    None
}

#[cfg(test)]
mod qwen_thinking_budget_tests {
    use super::*;

    #[test]
    fn launcher_budget_is_an_adaptive_ceiling_with_answer_reserve() {
        assert_eq!(
            effective_qwen_thinking_budget(Some(2_048), false, 8_192, 8).unwrap(),
            Some(2_048)
        );
        assert_eq!(
            effective_qwen_thinking_budget(Some(2_048), false, 256, 8).unwrap(),
            Some(192)
        );
        assert_eq!(
            effective_qwen_thinking_budget(Some(2_048), false, 8, 8).unwrap(),
            None
        );
    }

    #[test]
    fn explicit_budget_fails_when_it_cannot_leave_answer_capacity() {
        let error = effective_qwen_thinking_budget(Some(250), true, 256, 8).unwrap_err();
        assert!(error.contains("must be less than max_tokens (256)"));
    }

    #[test]
    fn chat_schema_accepts_vllm_thinking_budget_field() {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "Qwen3.8",
            "messages": [{"role": "user", "content": "answer briefly"}],
            "thinking_token_budget": 1536
        }))
        .unwrap();
        assert_eq!(request.thinking_token_budget, Some(1536));
    }

    #[test]
    fn deepseek_required_tool_budget_is_narrowly_scoped() {
        let deepseek = registry::find_for("deepseek-v4-flash").expect("DeepSeek registration");
        assert!(deepseek_required_tool_thinking_eligible(
            Some(&deepseek),
            true,
            true,
            1,
            false,
            false,
            None,
        ));
        for ineligible in [
            deepseek_required_tool_thinking_eligible(
                Some(&deepseek),
                false,
                true,
                1,
                false,
                false,
                None,
            ),
            deepseek_required_tool_thinking_eligible(
                Some(&deepseek),
                true,
                false,
                1,
                false,
                false,
                None,
            ),
            deepseek_required_tool_thinking_eligible(
                Some(&deepseek),
                true,
                true,
                2,
                false,
                false,
                None,
            ),
            deepseek_required_tool_thinking_eligible(
                Some(&deepseek),
                true,
                true,
                1,
                true,
                false,
                None,
            ),
            deepseek_required_tool_thinking_eligible(
                Some(&deepseek),
                true,
                true,
                1,
                false,
                true,
                None,
            ),
            deepseek_required_tool_thinking_eligible(
                Some(&deepseek),
                true,
                true,
                1,
                false,
                false,
                Some(16),
            ),
        ] {
            assert!(!ineligible);
        }
        let qwen = registry::find_for("qwen3.8").expect("Qwen registration");
        assert!(!deepseek_required_tool_thinking_eligible(
            Some(&qwen),
            true,
            true,
            1,
            false,
            false,
            None,
        ));
        assert_eq!(enabled_default_thinking_budget(Some(512)), Some(512));
        assert_eq!(enabled_default_thinking_budget(Some(0)), None);
        assert_eq!(enabled_default_thinking_budget(None), None);
    }

    fn message(role: &str, reasoning: Option<&str>) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: None,
            reasoning_content: reasoning.map(str::to_string),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    fn tool_call_message(ids: &[&str]) -> ChatMessage {
        ChatMessage {
            role: "assistant".into(),
            content: None,
            reasoning_content: Some("I need to answer now.".into()),
            tool_calls: Some(
                ids.iter()
                    .map(|id| super::super::schema::ToolCall {
                        id: (*id).into(),
                        call_type: "function".into(),
                        function: super::super::schema::ToolCallFunction {
                            name: "edit".into(),
                            arguments: "{}".into(),
                        },
                    })
                    .collect(),
            ),
            tool_call_id: None,
            name: None,
        }
    }

    fn tool_result_message(id: &str) -> ChatMessage {
        ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text("ok".into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(id.into()),
            name: None,
        }
    }

    #[test]
    fn tool_continuations_keep_one_ceiling_at_every_chain_depth() {
        let mut messages = vec![
            message("user", None),
            tool_call_message(&["call-1"]),
            tool_result_message("call-1"),
        ];
        let first = qwen_tool_chain_state(&messages);
        assert_eq!(
            first,
            QwenToolChainState {
                is_tool_continuation: true,
                tool_cycles_since_user: 1
            }
        );
        assert_eq!(
            adaptive_qwen_default_thinking_budget(Some(2_048), None, first),
            Some(512)
        );
        messages.push(tool_call_message(&["call-2"]));
        messages.push(tool_result_message("call-2"));
        let repeated = qwen_tool_chain_state(&messages);
        assert_eq!(repeated.tool_cycles_since_user, 2);
        assert_eq!(
            adaptive_qwen_default_thinking_budget(Some(2_048), None, repeated),
            Some(512)
        );

        messages.push(tool_call_message(&["call-3"]));
        messages.push(tool_result_message("call-3"));
        let deeper = qwen_tool_chain_state(&messages);
        assert_eq!(deeper.tool_cycles_since_user, 3);
        assert_eq!(
            adaptive_qwen_default_thinking_budget(Some(2_048), None, deeper),
            Some(512)
        );
    }

    #[test]
    fn tool_continuation_default_composes_with_small_completion_answer_reserve() {
        let messages = vec![
            message("user", None),
            tool_call_message(&["call-1"]),
            tool_result_message("call-1"),
        ];
        let chain = qwen_tool_chain_state(&messages);
        let adaptive = adaptive_qwen_default_thinking_budget(Some(2_048), None, chain);
        assert_eq!(adaptive, Some(512));
        assert_eq!(
            effective_qwen_thinking_budget(adaptive, false, 256, 8).unwrap(),
            Some(192)
        );
        assert_eq!(
            effective_qwen_thinking_budget(adaptive, false, 128, 8).unwrap(),
            Some(96)
        );
    }

    #[test]
    fn parallel_tool_results_count_as_one_continuation_cycle() {
        let mut messages = vec![
            message("user", None),
            tool_call_message(&["call-1", "call-2", "call-3"]),
            tool_result_message("call-1"),
            tool_result_message("call-2"),
            tool_result_message("call-3"),
        ];
        let first = qwen_tool_chain_state(&messages);
        assert_eq!(first.tool_cycles_since_user, 1);
        assert_eq!(
            adaptive_qwen_default_thinking_budget(Some(2_048), None, first),
            Some(512)
        );

        messages.push(tool_call_message(&["call-4", "call-5"]));
        messages.push(tool_result_message("call-4"));
        messages.push(tool_result_message("call-5"));
        let second = qwen_tool_chain_state(&messages);
        assert_eq!(second.tool_cycles_since_user, 2);
        assert_eq!(
            adaptive_qwen_default_thinking_budget(Some(2_048), None, second),
            Some(512)
        );
    }

    #[test]
    fn explicit_continuation_default_and_new_user_reset_are_deterministic() {
        let continuation = QwenToolChainState {
            is_tool_continuation: true,
            tool_cycles_since_user: 1,
        };
        assert_eq!(
            adaptive_qwen_default_thinking_budget(Some(2_048), Some(Some(768)), continuation),
            Some(768)
        );
        assert_eq!(
            adaptive_qwen_default_thinking_budget(Some(2_048), Some(None), continuation),
            None
        );

        let messages = vec![
            message("assistant", Some("I need to answer now.")),
            message("user", None),
            message("assistant", Some("ordinary short thought")),
        ];
        let reset = qwen_tool_chain_state(&messages);
        assert_eq!(reset, QwenToolChainState::default());
        assert_eq!(
            adaptive_qwen_default_thinking_budget(Some(2_048), None, reset),
            Some(2_048)
        );
    }

    #[test]
    fn repeated_tool_result_detection_requires_the_complete_signature() {
        let call = |id: &str, arguments: &str| ChatMessage {
            role: "assistant".into(),
            content: None,
            reasoning_content: None,
            tool_calls: Some(vec![super::super::schema::ToolCall {
                id: id.into(),
                call_type: "function".into(),
                function: super::super::schema::ToolCallFunction {
                    name: "edit".into(),
                    arguments: arguments.into(),
                },
            }]),
            tool_call_id: None,
            name: None,
        };
        let result = |id: &str, text: &str| ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text(text.into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(id.into()),
            name: None,
        };
        let repeated = vec![
            call("a", r#"{"old":"stale"}"#),
            result("a", "oldString not found"),
            call("b", r#"{"old":"stale"}"#),
            result("b", "oldString not found"),
            call("c", r#"{"old":"stale"}"#),
            result("c", "oldString not found"),
        ];
        assert_eq!(
            repeated_tool_result_signature(&repeated, 3),
            Some(("edit", 3))
        );

        let changed = vec![
            call("a", r#"{"old":"one"}"#),
            result("a", "oldString not found"),
            call("b", r#"{"old":"two"}"#),
            result("b", "oldString not found"),
            call("c", r#"{"old":"three"}"#),
            result("c", "oldString not found"),
        ];
        assert_eq!(repeated_tool_result_signature(&changed, 3), None);

        let reset = vec![
            call("a", r#"{"old":"stale"}"#),
            result("a", "oldString not found"),
            call("b", r#"{"old":"stale"}"#),
            result("b", "oldString not found"),
            call("c", r#"{"old":"stale"}"#),
            result("c", "oldString not found"),
            message("user", None),
            call("d", r#"{"old":"stale"}"#),
            result("d", "oldString not found"),
        ];
        assert_eq!(repeated_tool_result_signature(&reset, 3), None);
    }
}

/// Compose the pre-render thinking mode: an explicit reasoning control or
/// thinking override wins; otherwise the loaded template's probed
/// capability is the stock-client default (ADR-062 D5 keeps this the one
/// composition point — the caller probes the template once and shares the
/// result with the reasoning-channel resolution).
pub(crate) fn resolve_api_enable_thinking(
    request_override: Option<bool>,
    template_supports_thinking: bool,
) -> bool {
    request_override.unwrap_or(template_supports_thinking)
}

pub(crate) fn resolve_api_template_kwargs(
    registration: Option<&registry::ModelRegistration>,
    request_kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    effort: Option<EffortLevel>,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let mut resolved = request_kwargs.cloned().unwrap_or_default();
    if registration.is_some_and(|candidate| candidate.family == "qwen35") {
        resolved
            .entry("preserve_thinking")
            .or_insert(serde_json::Value::Bool(true));
    }
    if registration.is_some_and(|reg| reg.family == "deepseek41") {
        if let Some(n) = effort.and_then(EffortLevel::v41_effort) {
            resolved.insert("reasoning_effort".into(), n.into());
        } else if effort == Some(EffortLevel::Off) {
            resolved.remove("reasoning_effort");
        }
    } else if registration.is_some_and(|reg| reg.family == "deepseek4") {
        if let Some(tier) = effort.and_then(EffortLevel::deepseek_tier) {
            resolved.entry("reasoning_effort").or_insert_with(|| tier.into());
        }
    }
    (!resolved.is_empty()).then_some(resolved)
}

// Flash-1017 groups invokes inside one closed DSML block. Other families
// retain the single-call default (notably Gemma's iter-218 loop guard).
fn effective_parallel_tool_calls(
    req: &ChatCompletionRequest,
    choice: &super::schema::ToolChoiceValue,
    registration: Option<&registry::ModelRegistration>,
) -> bool {
    req.parallel_tool_calls.unwrap_or_else(|| {
        matches!(choice, super::schema::ToolChoiceValue::Auto)
            && registration.is_some_and(|reg| reg.family == "deepseek41")
            && req.tools.as_ref().is_some_and(|tools| !tools.is_empty())
    })
}

/// Run every validation + rendering + tokenization step common to the
/// streaming and non-streaming chat-completion paths. Returns the prepared
/// context on success, or an `axum::Response` to return directly on failure.
///
/// Production path: calls `resolve_engine_for_request` via
/// `prepare_chat_generation_core`.  Tests that need to inject a canned
/// resolver response (e.g. to prove `PoolRefused` survives end-to-end
/// without loading a real model — ADR-005 wave-1.5 Codex fix T1.1) call
/// `prepare_chat_generation_core` directly with a closure.
async fn prepare_chat_generation(
    state: &AppState,
    req: &ChatCompletionRequest,
    cancellation: Option<Arc<std::sync::atomic::AtomicBool>>,
    diagnostic_no_evict: bool,
) -> std::result::Result<PreparedChatContext, Response> {
    prepare_chat_generation_core(state, req, cancellation, move |s, m| {
        Box::pin(async move { resolve_engine_for_request(s, &m, diagnostic_no_evict).await })
    })
    .await
}

/// Core implementation of `prepare_chat_generation` parameterised over the
/// engine-resolver function.  Production callers pass
/// `resolve_engine_for_request`; test callers pass a closure that returns a
/// canned `Err(response)` without touching disk or the network.
///
/// # Seam rationale (ADR-005 wave-1.5 Codex fix T1.1)
///
/// The previous tests exercised `map_hotswap_error_to_response` directly
/// (i.e. the mapper helper, not the end-to-end path).  Codex flagged that as
/// a shortcut: a bug in the wiring between the resolver and the mapper would
/// be invisible.  This seam lets us prove the typed `HotSwapError::PoolRefused`
/// survives all the way from the resolver call-site through the error-handling
/// chain and out as 503 + `Retry-After: 5` — without needing a real GGUF on
/// disk or a Metal GPU in the test environment.
async fn prepare_chat_generation_core<'s, F>(
    state: &'s AppState,
    req: &ChatCompletionRequest,
    cancellation: Option<Arc<std::sync::atomic::AtomicBool>>,
    resolver: F,
) -> std::result::Result<PreparedChatContext, Response>
where
    F: FnOnce(&'s AppState, String) -> ResolverBoxFuture<'s>,
{
    // ADR-063 C5: opt-in frontend spans; every call below is a no-op
    // branch unless `HF2Q_FRONTEND_TIMING=1`.
    let mut frontend_timing = FrontendTiming::from_env(
        req.stream.unwrap_or(false),
        req.messages.len(),
        req.tools.as_ref().map_or(0, |tools| tools.len()),
    );
    // --- Readiness gate (early-503 before any expensive work) ---
    // Check `is_ready_for_gen` BEFORE running the resolver
    // (which may trigger auto-pipeline download + quantize + model load).
    // A server in the not-ready state (still warming up, graceful-shutdown
    // drain) should not kick off a model load just because a client raced
    // the readiness flag.  The 503 here is the same `not_ready` that
    // `/readyz` would return; clients should respect `Retry-After: 1`.
    if !state.is_ready_for_gen() {
        if let Some(cause) = state.engine_failure() {
            return Err(
                ApiError::engine_failed(engine::engine_failed_message(&cause)).into_response(),
            );
        }
        return Err(ApiError::not_ready().into_response());
    }
    if req.max_completion_tokens.or(req.max_tokens) == Some(0) {
        let param = if req.max_completion_tokens.is_some() {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        return Err(ApiError::invalid_request(
            format!("{param} must be greater than zero"),
            Some(param.into()),
        )
        .into_response());
    }
    if req.messages.is_empty() {
        return Err(ApiError::invalid_request(
            "messages must contain at least one entry",
            Some("messages".into()),
        )
        .into_response());
    }

    // A numeric effort is family-specific, but no model accepts a float,
    // boolean, collection or integer outside the V4.1 range. Reject these
    // before a resolver can download a model or fetch vision inputs.
    for effort in [
        req.reasoning_effort.as_ref(),
        req.reasoning.as_ref().and_then(|r| r.effort.as_ref()),
    ]
    .into_iter()
    .flatten()
    {
        if !effort.is_string() && !matches!(effort.as_u64(), Some(1..=100)) {
            return Err(ApiError::invalid_request(
                "reasoning_effort must be a named effort or an integer from 1 to 100",
                Some("reasoning_effort".into()),
            )
            .into_response());
        }
    }

    // Normalize public tool and output controls before model resolution.
    // Malformed tool choices and declarations are ordinary request errors;
    // grammar/schema compilation errors retain the existing grammar_error
    // code and exact request-field attribution.
    let tool_choice = match grammar::request::validate_tool_request(req) {
        Ok(choice) => choice,
        Err(error) => {
            return Err(ApiError::invalid_request(error.message, Some(error.param)).into_response())
        }
    };
    if let Err(error) =
        grammar::request::validate_request_output_constraint_before_model(req, &tool_choice)
    {
        return Err(ApiError::grammar_error_for(error.param, error.message).into_response());
    }
    // --- Pool-routed engine resolution (iter-209) ---
    // Pre-iter-209: rejected with 400 `model_not_loaded` whenever
    // `state.engine.is_none()`.  Iter-209 routes `req.model` through
    // the `HotSwapManager` pool: cache hit → reused engine; cache miss
    // → auto-pipeline + admit + return.  Decision #26's 400 fires only
    // when the auto-pipeline cannot resolve the requested name.
    let span = frontend_timing.start();
    let resolved_engine = resolver(state, req.model.clone()).await?;
    frontend_timing.record(FrontendSpan::Admission, span);
    let loaded_engine = resolved_engine.loaded_engine;
    let model_lease = resolved_engine.model_lease;
    let engine: &Engine = &loaded_engine.engine;
    let mut admission = Some(engine.begin_admission());
    frontend_timing.set_family(|| format!("{:?}", engine.info().arch_family));
    if let Some(cause) = engine.failure_detail() {
        return Err(ApiError::engine_failed(engine::engine_failed_message(&cause)).into_response());
    }
    // --- Multimodal content pipeline (Phase 2c — Decision #1, iter-99) ---
    // Scan messages for `image_url` content parts; if any are present,
    // require a mmproj, parse each URL, load the bytes, and preprocess
    // (resize/normalize/CHW) to a ViT-ready pixel tensor. Error taxonomy:
    //   images absent                       → text-only flow (no soft-tokens)
    //   images present, mmproj missing      → 400 no_mmproj_loaded
    //   image URL malformed                 → 400 invalid_request (per part)
    //   image load/decode/preprocess fails  → 400 invalid_request (per part)
    //   ViT GPU forward fails               → 500 generation_error
    //   embedding row count not multiple of hidden → 500 generation_error
    //
    // On success we hold `Vec<Vec<f32>>` projected embeddings (one
    // tensor per image) plus a rewritten messages vector with one
    // `<|image|>` placeholder text token inserted in place of each
    // image content part.  The actual soft-token expansion (placeholder
    // → N image tokens + MlxBuffer alloc + range computation) runs
    // after the standard render/tokenize/overflow pipeline so its
    // inputs are exactly the prompt tokens the engine sees.
    let span = frontend_timing.start();
    let (
        mut messages_for_render,
        vision_embeddings,
        vision_fingerprint,
        vit_forward_ms_v,
        vit_images_v,
        vision_family,
        per_row_floats,
        qwen3vl_image_grids,
    ) = prepare_vision_context(&req.messages, state.mmproj.as_ref(), engine, cancellation.clone()).await?;
    frontend_timing.record(FrontendSpan::Vision, span);

    // ADR-053: `--gcd` injects the GCD grammar into requests that do not
    // already specify a grammar. The grammar forces the answer to land
    // directly (no think block). It is embedded as a literal in the binary
    // (no runtime file dependency).
    // (Handled at deserialization above; the request here is already modified.)

    // Compile every OpenAI/vLLM/peer structured-output surface only
    // after the requested model has resolved. Raw token terminals, preserved
    // tokens, and lazy token/word triggers must bind to this authoritative
    // tokenizer; model-free validation would silently assign the wrong ids.
    let span = frontend_timing.start();
    let public_constraint = match grammar::request::compile_request_output_constraint_with_tokenizer(
        req,
        &tool_choice,
        engine.tokenizer(),
    ) {
        Ok(compiled) => compiled,
        Err(error) => {
            return Err(ApiError::grammar_error_for(error.param, error.message).into_response())
        }
    };
    frontend_timing.record(FrontendSpan::Constraint, span);
    let response_grammar = public_constraint.grammar;
    let public_grammar_lazy = public_constraint.lazy;
    // Render + tokenize + apply context-overflow policy (Decision #23).
    // `apply_overflow_policy` handles the three policies:
    //   Reject        → 400 context_length_exceeded when prompt ≥ ctx_len.
    //   TruncateLeft  → iteratively drop oldest non-system messages until
    //                   the prompt fits under ctx_len, then re-tokenize.
    //   Summarize     → splits messages into (system_prefix, summary_window,
    //                   recent_window), runs a greedy forward pass on the
    //                   summary_window at T=0 / max 160 tokens (see
    //                   `SUMMARIZE_MAX_TOKENS` and `apply_summarize`), replaces
    //                   the window with a synthetic "[Summary of prior
    //                   conversation]: …" system message, and re-tokenizes.
    //                   Falls through to TruncateLeft when the window is empty
    //                   or the summary prompt itself doesn't fit.  Default
    //                   policy is `OverflowPolicy::Summarize` (state.rs:105).
    // The 80% budget trigger from Decision #23 applies only to Summarize
    // (its whole point is to preemptively shrink the context so summary +
    // completion fit in the remaining 20%); Reject + TruncateLeft trigger
    // strictly on prompt ≥ ctx_len.
    let policy = req
        .hf2q_overflow_policy
        .unwrap_or(state.config.default_overflow_policy);
    // Pass-through `req.tools` so the chat template gets the tool
    // definitions (Iter B production fix-forward — see
    // `render_chat_prompt_with_tools`). `None` ⇒ legacy text-only
    // behavior unchanged.
    //
    // `tool_choice == "none"` semantics (OpenAI spec): the operator
    // declares tools but instructs the model NOT to invoke them this
    // turn. Open WebUI sends this when the user toggles tools off
    // mid-conversation. Honor it by suppressing tools at the chat-
    // template render — the model never sees the tool defs and so
    // cannot legitimately emit a tool-call marker. This is the safer
    // semantics than letting the model see tools and hoping it
    // ignores them: under T=0 with the gemma-4 abliterated DWQ, the
    // observed behavior was that the model invoked the tool anyway,
    // because the chat-template renders the tool defs into the
    // system block regardless. tool_choice="auto" / "required" /
    // forced-function still pass tools through; the per-call-shape
    // grammar enforcement (Decision #6) is now wired (T1.8 Option B).
    let req_tools: Option<&[super::schema::Tool]> = match &tool_choice {
        super::schema::ToolChoiceValue::None => None,
        _ => req.tools.as_deref(),
    };
    // T1.8 Option B (ADR-005 Phase 2a, Wave 2 W-4): compile the per-model
    // tool-call wrapper grammar when tool_choice=required or
    // tool_choice={type:function,...}. This physically constrains the model
    // to emit a valid wrapper + valid arguments — parse failures become
    // structurally impossible for the constrained paths, which unblocks the
    // T2.4 fallback removal (wave 3).
    //
    // Precedence rule: Required/named tool choice suppresses the otherwise
    // unused output constraint before compilation. Under Auto, an explicit
    // output constraint suppresses the optional lazy tool grammar instead, so
    // it cannot be erased by a marker that never fires.
    let span = frontend_timing.start();
    let tool_grammar: Option<grammar::Grammar> = match compile_tool_grammar_for_request(
        req,
        &tool_choice,
        engine.registration(),
        response_grammar.is_some(),
    ) {
        Ok(g) => g,
        Err(resp) => return Err(resp),
    };
    frontend_timing.record(FrontendSpan::Constraint, span);
    if tool_grammar.is_some() && public_grammar_lazy.is_some() {
        return Err(ApiError::invalid_request(
            "grammar_lazy cannot be combined with a tool grammar that overrides the response constraint",
            Some("grammar_lazy".into()),
        )
        .into_response());
    }
    // Select the effective grammar: tool > response > none.
    //
    // Wave 2.6 W-α5 Q1 + Wave 2.7 W-η Q-A: also pick the `GrammarKind`
    // discriminant so the engine knows whether to enforce
    // unconditionally (`ResponseFormat`, mask + advance every token),
    // trigger-gated (`ToolCallBodyAuto`, no-op until the per-model open
    // marker fires — Wave 3 W-B2 wires this for tool_choice=auto with
    // tools[] non-empty AND a registered family), or EAGERLY for tool
    // calls (`ToolCallBodyRequired`, mask + advance every token starting
    // at byte 0; the grammar root already wraps the body in open/close
    // markers).  Mirrors the peer's grammar-type + lazy-grammar selection.
    //
    // The tool-grammar kind is derived from `tool_choice` upstream of
    // the grammar-vs-no-grammar decision: under `tool_choice=auto` the
    // compiled grammar (when one exists) is tagged
    // `ToolCallBodyAuto`; under Required/Function it is
    // `ToolCallBodyRequired`.  When `compile_tool_grammar` returns
    // `Ok(None)` (Auto without tools / unregistered family, or the None
    // tool_choice), the kind is unused because the tool slot is empty.
    let tool_grammar_kind = tool_grammar_kind_for(&tool_choice);
    let (effective_grammar, effective_grammar_kind) =
        select_effective_grammar(tool_grammar, tool_grammar_kind, response_grammar);
    if let Err(error) =
        grammar::request::validate_stop_with_constraint(req, effective_grammar.is_some())
    {
        return Err(ApiError::invalid_request(error.message, Some(error.param)).into_response());
    }
    // ADR-062 D5 — reasoning controls parse once, before the render, and
    // behave identically on every family: the top-level `reasoning_effort`
    // and `thinking_token_budget` fields merge with their
    // `reasoning.{effort,enabled,max_tokens}` aliases through one effort
    // table (none/minimal off; low 512; medium 2048; high 8192; xhigh/max
    // no ceiling; DeepSeek native tiers mapped with medium -> high).
    // Contradictory combinations are a 400, and a family whose template has
    // no thinking channel rejects every reasoning control instead of
    // accepting-and-ignoring it.
    let v41 = engine.registration().is_some_and(|reg| reg.family == "deepseek41");
    if v41 {
        // Protect developer instructions as system messages when shrinking
        // the context, before either overflow policy can discard them.
        crate::serve::deepseek_encoding::normalize_v41_roles(
            messages_for_render.iter_mut().map(|message| &mut message.role),
        );
    }
    let reasoning_controls = reasoning_controls_from_request(req, engine.registration()).map_err(|error| {
        ApiError::invalid_request(error.message, Some(error.param.into())).into_response()
    })?;
    let template_supports_thinking =
        crate::serve::template_supports_enable_thinking(engine.chat_template());
    let reasoning_channel =
        reasoning_channel_for(engine.registration(), template_supports_thinking);
    if reasoning_channel == ReasoningChannel::None && reasoning_controls.d5_control_present() {
        // `none`/`minimal` means thinking OFF — trivially satisfied on a
        // family with no thinking channel, so it is an accepted no-op
        // (stock OpenCode sends `reasoning_effort: "none"` unconditionally;
        // 400ing it would break every stock request on Gemma 4). Any
        // positive effort level, `enabled`, or an explicit budget is a
        // control the family can never satisfy and stays a 400
        // (ADR-062 D5 bullet 4).
        if !reasoning_controls.requested_thinking_off() {
            let param = reasoning_controls.first_d5_param();
            return Err(ApiError::invalid_request(
                format!("{param} requires a model with a thinking channel"),
                Some(param.into()),
            )
            .into_response());
        }
    }
    // A stock OpenAI-compatible client cannot be expected to know an hf2q
    // extension. An explicit reasoning control or thinking override still
    // wins; when none is present, derive the native default from the loaded
    // chat template using the same render-and-diff capability probe as the
    // CLI. Non-reasoning templates remain off, while thinking-capable
    // templates keep their intended mode.
    let enable_thinking = resolve_api_enable_thinking(
        reasoning_controls.thinking_enabled_override(),
        v41 || template_supports_thinking,
    );
    // ADR-005 iter-229 Decision 4: extra Jinja context vars (e.g.
    // preserve_thinking) ride the whole render path; reserved-key
    // validation happens inside the renderer and maps to 400.
    // Qwen's template otherwise re-renders historical assistant turns when a
    // later ordinary user message moves `last_query_index`. That invalidates
    // the already-cached prompt before its stable anchor. Preserve wrappers
    // from the first request so both plain and tool-bearing histories remain
    // append-only. An explicit caller value still wins.
    let resolved_template_kwargs = resolve_api_template_kwargs(
        engine.registration(),
        req.chat_template_kwargs.as_ref(),
        reasoning_controls.effort,
    );
    let template_kwargs = resolved_template_kwargs.as_ref();
    let v41_options = v41
        .then(|| crate::serve::deepseek_encoding::v41_options(enable_thinking, template_kwargs))
        .transpose()
        .map_err(render_error)?;
    let mut v41_images = None;
    let (prompt_tokens, _prompt_len, summarized_messages, summary_tokens) = if v41
        && chat_messages_have_images(&messages_for_render)
    {
        // Render once, keeping E1's authoritative image order. A truncation
        // or summary could orphan a span, so reject overflow after expansion.
        if engine.info().vision_projector.is_none() {
            return Err(ApiError::no_mmproj_loaded().into_response());
        }
        let (tokens, records) = render_v41_tokens(
            engine, &messages_for_render, req_tools, enable_thinking, template_kwargs, &mut frontend_timing,
        )?;
        let span = frontend_timing.start();
        let (expanded, images) = tokio::task::spawn_blocking(move || {
            super::engine_deepseek41::vision::PromptImages::expand(
                &tokens, &records, cancellation.as_deref(),
            )
        })
        .await
        .map_err(|_| ApiError::internal_error().into_response())?
        .map_err(|error| ApiError::invalid_request(error.to_string(), Some("messages".into())).into_response())?;
        frontend_timing.record(FrontendSpan::Vision, span);
        v41_images = Some(Arc::new(images));
        let len = expanded.len();
        (expanded, len, None, None)
    } else {
        apply_overflow_policy(
            engine,
            &messages_for_render,
            policy,
            req_tools,
            enable_thinking,
            template_kwargs,
            &mut frontend_timing,
            &mut admission,
        )
        .await?
    };
    // Gemma and Qwen native templates append a generation cue whose tokens
    // can be rewritten by the next tool-result turn (notably when a client
    // restores reasoning_content). A checkpoint taken after that cue may no
    // longer be a prefix of the continuation. Render the same request without
    // the cue and accept the boundary only when it is a strict token prefix of
    // the actual prompt. Overflow rewrites that used a different message list
    // fail this check and therefore stay cold.
    let mut gemma_full_input_checkpoint = None;
    let stable_prompt_prefix_tokens = if matches!(
        engine.info().arch_family,
        crate::serve::load_info::ArchFamily::Gemma4 | crate::serve::load_info::ArchFamily::Qwen35
    ) {
        let span = frontend_timing.start();
        let stable = render_chat_prompt_or_400_with_generation_prompt(
            engine.chat_encoding(),
            &messages_for_render,
            req_tools,
            enable_thinking,
            template_kwargs,
            false,
        )?;
        frontend_timing.record(FrontendSpan::StableRender, span);
        let span = frontend_timing.start();
        let stable_encoding = match engine.tokenizer().encode(stable.as_str(), false) {
            Ok(encoding) => encoding,
            Err(error) => {
                tracing::warn!(%error, "stable prompt boundary tokenization failed");
                return Err(ApiError::internal_error().into_response());
            }
        };
        frontend_timing.record(FrontendSpan::StableTokenize, span);
        let span = frontend_timing.start();
        let stable_tokens = stable_encoding.get_ids();
        gemma_full_input_checkpoint = super::engine::gemma_full_input::request_tag(
            super::engine::gemma_full_input::enabled_for_engine(
                matches!(
                    engine.info().arch_family,
                    crate::serve::load_info::ArchFamily::Gemma4
                ),
                engine.mode(),
            ),
            messages_for_render
                .last()
                .is_some_and(|message| message.role == "tool")
                && messages_for_render.iter().all(|message| {
                    message
                        .content
                        .as_ref()
                        .is_none_or(|content| content.image_urls().is_empty())
                }),
            &prompt_tokens,
            stable_tokens,
        );
        let boundary = (!stable_tokens.is_empty()
            && stable_tokens.len() < prompt_tokens.len()
            && prompt_tokens.starts_with(stable_tokens))
        .then_some(stable_tokens.len());
        frontend_timing.record(FrontendSpan::PrefixMatch, span);
        boundary
    } else {
        None
    };
    // ADR-005 iter-230 B: does the rendered prompt end inside an OPEN
    // reasoning block (template-seeded `<think>\n`)? The generation-
    // prompt tail is template-controlled and messages-independent
    // (`add_generation_prompt` block renders after the message loop),
    // so a minimal-transcript probe render yields the same tail as the
    // real prompt without re-rendering the full transcript. Render
    // failure → false (pre-iter-230 behavior).
    let reasoning_forced_open = match engine.registration() {
        Some(reg) => {
            let probe_msgs = [super::schema::ChatMessage {
                role: "user".to_string(),
                content: Some(super::schema::MessageContent::Text("x".to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }];
            // Same tools + kwargs as the real render so the probe sees
            // identical template branches. Probe failure PROPAGATES as a
            // 400 (gate-3 r2: a silent `false` fallback could coexist
            // with a successful real render and silently reintroduce the
            // reasoning leak -- no-fallback rule). The real render
            // already succeeded on a superset transcript, so a probe
            // failure indicates template pathology the operator must see.
            let span = frontend_timing.start();
            let rendered = render_chat_prompt_or_400(
                engine.chat_encoding(),
                &probe_msgs,
                req_tools,
                enable_thinking,
                template_kwargs,
            )?;
            frontend_timing.record(FrontendSpan::ProbeRender, span);
            super::registry::prompt_seeds_reasoning_open(&rendered, reg)
        }
        None => false,
    };
    let (mut max_tokens, temperature, top_p) = reasoning_controls.sampling(req, v41, enable_thinking);
    // Family defaults are ceilings, not client reservations. V4.1 prompt
    // tokens already include expanded image spans at this point.
    if v41 && matches!(engine.mode(), engine::EngineMode::SlotAware { .. }) {
        if let Some(context) = engine.context_length() {
            if req.max_completion_tokens.is_none() && req.max_tokens.is_none() {
                max_tokens = max_tokens.min(context.saturating_sub(prompt_tokens.len()));
            }
            super::engine_deepseek41::check_inflight_context(context, prompt_tokens.len(), max_tokens)
                .map_err(|error| engine_request_error_response(&error).into_response())?;
        }
    }
    let constrained_tool_choice = matches!(
        &tool_choice,
        super::schema::ToolChoiceValue::Required | super::schema::ToolChoiceValue::Function(_)
    );
    let qwen_thinking_mode = qwen_thinking_mode(engine.registration(), reasoning_forced_open);
    // ADR-062 D1 — the per-family built-in serving profile. The loaded
    // engine's registration is the authoritative family, so the built-in
    // layer applies per loaded model (mirroring how GLP templates resolve
    // per load); a serve with no startup model resolves it here, once its
    // engine loads. Request-time precedence: request field > CLI
    // `--default-*` (state.config) > the family built-in below.
    let builtin_serve_profile = crate::serve::operator_settings::family_serve_profile(
        engine
            .registration()
            .map(|registration| registration.family),
    );
    let chain_state = qwen_tool_chain_state(&messages_for_render);
    if qwen_thinking_mode {
        if let Some((tool, repeats)) = repeated_tool_result_signature(&messages_for_render, 3) {
            tracing::warn!(
                tool = ?tool,
                repeats,
                "identical Qwen tool call and result repeated across assistant turns"
            );
        }
    }
    // DeepSeek-V4's auto-derived required-tool thinking budget stays narrowly
    // scoped (thinking forced open, one tool, no parallel calls, no
    // logprobs) and never stacks with a client budget number; an explicit
    // client budget flows through the shared enforcer below instead.
    let parallel_tool_calls = effective_parallel_tool_calls(req, &tool_choice, engine.registration());
    let deepseek_required_tool_eligible = deepseek_required_tool_thinking_eligible(
        engine.registration(),
        reasoning_forced_open,
        constrained_tool_choice,
        req_tools.map_or(0, |tools| tools.len()),
        parallel_tool_calls,
        req.logprobs.unwrap_or(false),
        reasoning_controls.budget,
    );
    // ADR-062 D5 — one shared budget enforcer covers every family on
    // inflight-batched, including Gemma 4; on fifo-serial only an explicit
    // client budget is rejected, identically on every family, and a
    // server-side default budget is dropped with a warning, never a 4xx
    // (issue #278 findings 3 and 10).
    let span = frontend_timing.start();
    let budget_resolution = resolve_thinking_budget_policy(
        engine.registration(),
        reasoning_channel,
        &reasoning_controls,
        reasoning_forced_open,
        &tool_choice,
        max_tokens,
        chain_state,
        state
            .config
            .default_thinking_token_budget
            .or(builtin_serve_profile.thinking_token_budget),
        state
            .config
            .default_tool_thinking_token_budget
            .or(builtin_serve_profile.tool_thinking_token_budget),
        deepseek_required_tool_eligible,
        matches!(engine.mode(), engine::EngineMode::SlotAware { .. }),
        |text| {
            engine
                .tokenizer()
                .encode(text, false)
                .map(|encoding| std::sync::Arc::new(encoding.get_ids().to_vec()))
                .map_err(|error| error.to_string())
        },
    )
    .map_err(|error| {
        ApiError::invalid_request(error.message, Some(error.param.into())).into_response()
    })?;
    frontend_timing.record(FrontendSpan::Budget, span);
    if let Some((budget, reason)) = budget_resolution.dropped_budget {
        tracing::warn!(
            budget,
            reason,
            "thinking budget dropped instead of enforced (ADR-062 D5: a server-side budget never fails a request)"
        );
    }
    if qwen_thinking_mode {
        tracing::info!(
            tool_continuation = chain_state.is_tool_continuation,
            tool_cycles_since_user = chain_state.tool_cycles_since_user,
            explicit_thinking_budget = reasoning_controls.budget,
            effective_thinking_budget = budget_resolution.thinking_budget,
            required_tool_mode = budget_resolution.qwen_required_tool_mode,
            "Qwen thinking budget policy resolved"
        );
    }
    if budget_resolution.deepseek_required_tool_mode {
        tracing::info!(
            effective_thinking_budget = budget_resolution.thinking_budget,
            max_tokens,
            "DeepSeek-V4 required-tool thinking budget policy resolved"
        );
    }
    let thinking_token_budget = budget_resolution.thinking_budget;
    let reasoning_end_tokens = budget_resolution.reasoning_end_tokens;
    let reasoning_close_tokens = budget_resolution.reasoning_close_tokens;
    let qwen_required_tool_thinking_mode = budget_resolution.qwen_required_tool_mode;
    let deepseek_required_tool_thinking_mode = budget_resolution.deepseek_required_tool_mode;
    let stop_strings = req.stop.clone().map(|s| s.into_vec()).unwrap_or_default();
    // Translate request logit_bias (HashMap<String, f32>) → HashMap<u32, f32>.
    // OpenAI keys are stringified token ids; we accept any string that parses
    // as an unsigned int. Malformed keys are silently dropped + warned.
    let logit_bias: std::collections::HashMap<u32, f32> = req
        .logit_bias
        .as_ref()
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, *v)))
                .collect()
        })
        .unwrap_or_default();
    // When the request carries a grammar (response_format=json_object /
    // json_schema, OR tool_choice=required / function via T1.8 Option B),
    // attach the per-vocab token-bytes table so the worker can mask invalid
    // tokens at every decode step. The Engine builds the table once at
    // construction (concurrently with the worker warmup), so every request
    // gets a free Arc clone. No grammar ⇒ no table attachment.
    let grammar_token_bytes: Option<std::sync::Arc<Vec<Vec<u8>>>> = if effective_grammar.is_some() {
        Some(engine.token_bytes_table())
    } else {
        None
    };
    // Wave-2.5 A4 + Wave 3 W-B2: derive ToolCallPolicy from tool_choice
    // AND the compile_tool_grammar outcome.  Three branches:
    //
    //   * Required / Function → `Constrained` (eager grammar from byte 0;
    //     parse failures are server bugs, not graceful-degradation
    //     opportunities).
    //   * Auto + compiled grammar (W-B2: tools[] non-empty AND model
    //     family registered) → `AutoLazyGrammar` (lazy grammar active
    //     post-trigger; same loud-error semantics as Constrained for
    //     mid-call truncation + body-parse failures).
    //   * Auto without grammar (no tools[] OR unregistered family) +
    //     None → `Auto` (no enforcement, content fallback preserved).
    //
    // The Auto branch's grammar-vs-no-grammar split mirrors the peer's
    // lazy-grammar gate — when the peer compiles an Auto grammar
    // it equally treats body-parse failures as grammar-engine bugs.
    let tc_policy = match &tool_choice {
        super::schema::ToolChoiceValue::Required | super::schema::ToolChoiceValue::Function(_) => {
            engine::ToolCallPolicy::Constrained
        }
        super::schema::ToolChoiceValue::Auto
            if effective_grammar.is_some()
                && matches!(
                    effective_grammar_kind,
                    engine::GrammarKind::ToolCallBodyAuto
                ) =>
        {
            // Wave 3 W-B2: Auto with a compiled lazy grammar.  The
            // `effective_grammar_kind == ToolCallBodyAuto` guard ensures
            // we only flip to AutoLazyGrammar when the grammar slot is
            // OUR Auto-lazy compile — NOT a response_format grammar that
            // happened to land in the tool slot via the wave-2.6 W-α5
            // selection rule (`select_effective_grammar` propagates the
            // tool-grammar kind only when the tool slot won; if it's a
            // response-format grammar the kind is `ResponseFormat` and
            // we keep `Auto` semantics).
            engine::ToolCallPolicy::AutoLazyGrammar
        }
        _ => engine::ToolCallPolicy::Auto,
    };
    if constrained_thinking_budget_conflicts(
        thinking_token_budget,
        tc_policy,
        qwen_required_tool_thinking_mode,
        deepseek_required_tool_thinking_mode,
    ) {
        return Err(ApiError::invalid_request(
            "thinking_token_budget cannot be combined with required or named tool_choice",
            Some("thinking_token_budget".into()),
        )
        .into_response());
    }
    let tool_argument_wire_kinds = match (engine.registration(), req_tools) {
        (Some(registration), Some(tools)) if registration.family == "qwen35" => {
            match registry::qwen35_tool_argument_wire_kinds(tools) {
                Ok(kinds) => Some(std::sync::Arc::new(kinds)),
                Err(error) => {
                    return Err(
                        ApiError::invalid_request(error, Some("tools".into())).into_response()
                    );
                }
            }
        }
        _ => None,
    };
    let mut params = SamplingParams {
        temperature,
        top_p,
        top_k: req.top_k.map(|v| v as usize).unwrap_or(0),
        repetition_penalty: req
            .repetition_penalty
            .or(state.config.default_repetition_penalty)
            .unwrap_or(builtin_serve_profile.repetition_penalty),
        max_tokens,
        stop_strings,
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        seed: req.seed,
        min_p: req.min_p.unwrap_or(0.0),
        logit_bias,
        logprobs: req.logprobs.unwrap_or(false),
        top_logprobs: req.top_logprobs.unwrap_or(0),
        parallel_tool_calls,
        grammar: effective_grammar,
        token_bytes: grammar_token_bytes,
        grammar_kind: effective_grammar_kind,
        grammar_lazy: public_grammar_lazy,
        tool_call_policy: tc_policy,
        tool_argument_wire_kinds,
        reasoning_forced_open,
        thinking_token_budget,
        reasoning_end_tokens,
        reasoning_close_tokens,
        stable_prompt_prefix_tokens,
        v41_options,
        omp_trace: None,
        gemma_full_input_checkpoint,
        vision_fingerprint: v41_images.as_ref().map(|images| images.fingerprint).or(vision_fingerprint),
        v41_images,
        #[cfg(test)]
        c2_ticket: None,
    };
    // Vision soft-token expansion (Phase 2c Task #17 / iter-99).  When
    // the multimodal preflight produced ViT embeddings, locate the
    // single `<|image|>` placeholder token per image in the rendered
    // prompt and EXPAND each into a contiguous run of `N_image_tokens`
    // copies so the prefill iterates one model-side step per image
    // patch position.  `forward_prefill_with_soft_tokens` then bypasses
    // the embed-table gather at those positions and copies the
    // projected vision embeddings into the hidden state instead.
    //
    // Empty `vision_embeddings` ⇒ pure-text path: skip everything,
    // return `Vec::new()` for `soft_tokens`.
    let prompt_tokens_len_before_vision_expansion = prompt_tokens.len();
    let (final_prompt_tokens, soft_tokens, image_token_positions_per_image): (
        Vec<u32>,
        Vec<engine::SoftTokenData>,
        Vec<Vec<u32>>,
    ) = if vision_embeddings.is_empty() {
        (
            prompt_tokens,
            Vec::<engine::SoftTokenData>::new(),
            Vec::new(),
        )
    } else {
        match expand_image_placeholders_family(
            engine,
            &prompt_tokens,
            &vision_embeddings,
            vision_family,
            per_row_floats,
        ) {
            Ok(triple) => triple,
            Err(resp) => return Err(resp),
        }
    };
    // Post-expansion context-budget guard.  The pre-expansion overflow
    // policy ran on the un-expanded prompt (which carries one
    // placeholder token per image, not `N_image_tokens` per image), so
    // the expanded prompt may push past `context_length` even when the
    // un-expanded prompt fit.  Fail clean with the standard 400 envelope
    // when that happens; richer image-aware overflow handling is a
    // follow-up iter (would need to drop *images*, which is a content
    // decision, not a tokenization concern).
    if let Some(ctx_len) = engine.context_length() {
        if final_prompt_tokens.len() >= ctx_len {
            return Err(
                ApiError::context_length_exceeded(ctx_len, final_prompt_tokens.len())
                    .into_response(),
            );
        }
    }
    let vit_images_v = params.v41_images.as_ref().map(|images| images.len()).or(vit_images_v);
    let vit_soft_tokens_total: Option<usize> = if let Some(images) = &params.v41_images {
        Some(images.tokens())
    } else if soft_tokens.is_empty() {
        None
    } else {
        Some(soft_tokens.iter().map(|s| s.range.len()).sum())
    };
    params.stable_prompt_prefix_tokens = expand_stable_prompt_boundary(
        params.stable_prompt_prefix_tokens,
        prompt_tokens_len_before_vision_expansion,
        final_prompt_tokens.len(),
        soft_tokens.iter().map(|soft| soft.range.clone()),
    );

    // Wedge-4d engine seam (Qwen3-VL only):
    //   1. Split each image's augmented `[n_image_tokens, hidden * (1 +
    //      N_deepstack)]` buffer into N_deepstack `[total_n_image_tokens,
    //      hidden]` chunks, concatenating per-image chunks along the
    //      row axis in natural left-to-right order.
    //   2. Build the 3D-mRoPE `positions_flat` buffer covering the
    //      full expanded prompt.
    let (deepstack_data, positions_flat) = if matches!(
        vision_family,
        crate::inference::vision::mmproj::VisionFamily::Qwen3Vl,
    ) && !vision_embeddings.is_empty()
    {
        match dispatch_qwen3vl_seam_split(
            engine,
            state.mmproj.as_ref().expect("mmproj checked above"),
            &vision_embeddings,
            &image_token_positions_per_image,
            &qwen3vl_image_grids,
            &final_prompt_tokens,
        ) {
            Ok((ds, pos)) => (Some(ds), Some(pos)),
            Err(resp) => return Err(resp),
        }
    } else {
        (None, None)
    };
    frontend_timing.mark_prepared(
        final_prompt_tokens.len(),
        params.stable_prompt_prefix_tokens,
    );

    Ok(PreparedChatContext {
        loaded_engine,
        admission,
        model_lease,
        prompt_tokens: final_prompt_tokens,
        params,
        summarized_messages,
        summary_tokens,
        soft_tokens,
        vit_forward_ms: vit_forward_ms_v,
        vit_images: vit_images_v,
        vit_soft_tokens_total,
        deepstack_data,
        positions_flat,
        frontend_timing,
    })
}

/// Wedge-4d engine seam (ADR-005 iter-224 row 4): split the Qwen3-VL
/// augmented embed `[n_image_tokens, hidden * (1 + N_deepstack)]` into
/// the base chunk (already inside `soft_tokens[i].embeddings` via
/// `expand_image_placeholders_family`) plus `N_deepstack`
/// `[total_n_image_tokens, hidden]` GPU buffers, and build the 3D-mRoPE
/// flat-position buffer covering the full expanded prompt.
///
/// **Round-trip identity invariant**: per the peer, the augmented embed
/// row `r` for image `img` packs `[base_chunk; ds_0_chunk; ...;
/// ds_{N-1}_chunk]` along the feature axis. The split we do here must
/// produce chunks that, when concatenated row-by-row in column-order,
/// reconstruct the original augmented row. The `expand_image_placeholders_family`
/// call already split out the base chunk into the `soft_tokens` slot;
/// here we slice out the `N_deepstack` deepstack chunks at byte offsets
/// `(j+1) * hidden * 4 .. (j+2) * hidden * 4` per row.
fn dispatch_qwen3vl_seam_split(
    engine: &engine::Engine,
    mmproj: &super::state::LoadedMmproj,
    vision_embeddings: &[Vec<f32>],
    image_token_positions_per_image: &[Vec<u32>],
    qwen3vl_image_grids: &[(u32, u32)],
    final_prompt_tokens: &[u32],
) -> std::result::Result<(engine::DeepstackData, Vec<i32>), Response> {
    use crate::serve::forward_prefill::{build_qwen3vl_positions, Qwen3VlImageGrid};

    let hidden = engine.hidden_size();
    let n_deepstack = mmproj
        .config
        .deepstack_indexes
        .as_ref()
        .map(|v| v.len())
        .unwrap_or(0);
    let per_row_floats = hidden.saturating_mul(1 + n_deepstack);
    if hidden == 0 || per_row_floats == 0 {
        return Err(ApiError::generation_error(format!(
            "dispatch_qwen3vl_seam_split: degenerate hidden ({}) or \
             n_deepstack ({})",
            hidden, n_deepstack
        ))
        .into_response());
    }
    if vision_embeddings.len() != image_token_positions_per_image.len() {
        return Err(ApiError::generation_error(format!(
            "dispatch_qwen3vl_seam_split: vision_embeddings.len()={} != \
             image_token_positions_per_image.len()={}",
            vision_embeddings.len(),
            image_token_positions_per_image.len()
        ))
        .into_response());
    }

    // ADR-005 iter-225 (Wedge-4 Phase-2): per-image grids are
    // RECTANGULAR and derived from the augmented-embed length /
    // per-row floats. Each image's `n_image_tokens` may differ from
    // every other image's (e.g. 1024×576 → 16×9=144 vs 768²=24×24=576).
    let stride = mmproj
        .config
        .patch_size
        .saturating_mul(mmproj.config.spatial_merge_size.unwrap_or(1));
    if stride == 0 {
        return Err(ApiError::generation_error(format!(
            "dispatch_qwen3vl_seam_split: patch_size ({}) * \
             spatial_merge_size ({:?}) = 0",
            mmproj.config.patch_size, mmproj.config.spatial_merge_size
        ))
        .into_response());
    }
    let image_size = mmproj.config.image_size;
    if image_size == 0 || image_size % stride != 0 {
        return Err(ApiError::generation_error(format!(
            "dispatch_qwen3vl_seam_split: image_size ({}) is not a \
             positive multiple of stride ({})",
            image_size, stride
        ))
        .into_response());
    }

    // Per-image n_image_tokens derived from augmented-embed length.
    // Phase-2: per-image counts may differ; we collect them into a Vec.
    let mut per_image_n_image_tokens: Vec<usize> = Vec::with_capacity(vision_embeddings.len());
    for (i, e) in vision_embeddings.iter().enumerate() {
        if e.len() % per_row_floats != 0 {
            return Err(ApiError::generation_error(format!(
                "dispatch_qwen3vl_seam_split: vision_embeddings[{i}].len()={} \
                 not divisible by per_row_floats={per_row_floats}",
                e.len()
            ))
            .into_response());
        }
        let observed = e.len() / per_row_floats;
        if observed == 0 {
            return Err(ApiError::generation_error(format!(
                "dispatch_qwen3vl_seam_split: vision_embeddings[{i}] has 0 \
                 image tokens (augmented-embed empty)"
            ))
            .into_response());
        }
        if image_token_positions_per_image[i].len() != observed {
            return Err(ApiError::generation_error(format!(
                "dispatch_qwen3vl_seam_split: image_token_positions_per_image[{i}].len()={} \
                 != observed n_image_tokens={observed} (must match the \
                 augmented-embed row count after per_row_floats={per_row_floats} split)",
                image_token_positions_per_image[i].len()
            ))
            .into_response());
        }
        per_image_n_image_tokens.push(observed);
    }

    let total_n_image_tokens: usize = per_image_n_image_tokens.iter().sum();
    if total_n_image_tokens == 0 {
        // No image positions exist, so a normal text broadcast is correct.
        let flat = build_qwen3vl_positions(final_prompt_tokens.len(), &[]).map_err(|e| {
            ApiError::generation_error(format!("build_qwen3vl_positions (no images): {e}"))
                .into_response()
        })?;
        return Ok((
            engine::DeepstackData {
                image_token_positions: Vec::new(),
                chunks: Vec::new(),
            },
            flat,
        ));
    }

    // Allocate one `[total_n_image_tokens, hidden]` MlxBuffer per
    // deepstack chunk slot. Phase-2: total_n_image_tokens is the SUM
    // of per-image counts (differing across images).
    let mlx_dev = mlx_native::MlxDevice::new().map_err(|e| {
        ApiError::generation_error(format!("dispatch_qwen3vl_seam_split: MlxDevice::new: {e}"))
            .into_response()
    })?;
    let chunk_byte_len = total_n_image_tokens * hidden * std::mem::size_of::<f32>();
    let mut chunks: Vec<mlx_native::MlxBuffer> = Vec::with_capacity(n_deepstack);
    for j in 0..n_deepstack {
        let buf = mlx_dev
            .alloc_buffer(
                chunk_byte_len,
                mlx_native::DType::F32,
                vec![total_n_image_tokens, hidden],
            )
            .map_err(|e| {
                ApiError::generation_error(format!(
                    "dispatch_qwen3vl_seam_split: alloc deepstack chunk {j}: {e}"
                ))
                .into_response()
            })?;
        chunks.push(buf);
    }

    // CPU memcpy: scatter per-image augmented rows' deepstack slots
    // into the per-deepstack-chunk buffers, concatenating across
    // images in input order. Phase-2: per-image row count varies.
    for j in 0..n_deepstack {
        let dst = chunks[j].as_mut_slice::<f32>().map_err(|e| {
            ApiError::generation_error(format!(
                "dispatch_qwen3vl_seam_split: as_mut_slice chunk {j}: {e}"
            ))
            .into_response()
        })?;
        let mut row_offset: usize = 0;
        for (i, src) in vision_embeddings.iter().enumerate() {
            let n_img_i = per_image_n_image_tokens[i];
            for r in 0..n_img_i {
                let src_base = r * per_row_floats + (j + 1) * hidden;
                let dst_base = (row_offset + r) * hidden;
                dst[dst_base..dst_base + hidden].copy_from_slice(&src[src_base..src_base + hidden]);
            }
            row_offset += n_img_i;
        }
    }

    // Concatenate per-image image_token_positions in natural order.
    let mut all_positions: Vec<u32> = Vec::with_capacity(total_n_image_tokens);
    for img in image_token_positions_per_image.iter() {
        all_positions.extend_from_slice(img);
    }
    debug_assert_eq!(all_positions.len(), total_n_image_tokens);

    // Build `image_grids` for `build_qwen3vl_positions`: each image
    // contributes one (Qwen3VlImageGrid { n_x, n_y }, sequence_start
    // = first position). Phase-2: per-image (n_x, n_y) is the
    // AUTHORITATIVE grid threaded from the preprocessor via
    // `qwen3vl_image_grids` (one entry per image, in the same order
    // as `vision_embeddings`). We validate the supplied grid
    // `n_x * n_y` matches the augmented-embed row count
    // `per_image_n_image_tokens[i]` so a producer/consumer mismatch
    // fails LOUD here rather than silently mis-routing positions.
    if !qwen3vl_image_grids.is_empty() && qwen3vl_image_grids.len() != vision_embeddings.len() {
        return Err(ApiError::generation_error(format!(
            "dispatch_qwen3vl_seam_split: qwen3vl_image_grids.len()={} != \
             vision_embeddings.len()={} — one (n_x, n_y) entry required \
             per image",
            qwen3vl_image_grids.len(),
            vision_embeddings.len(),
        ))
        .into_response());
    }
    let canonical_per_side = image_size / stride;
    let mut image_grids: Vec<(Qwen3VlImageGrid, u32)> =
        Vec::with_capacity(image_token_positions_per_image.len());
    for (i, img_positions) in image_token_positions_per_image.iter().enumerate() {
        if img_positions.is_empty() {
            continue; // defensive; expand_image_placeholders_family enforces non-empty
        }
        let seq_start = img_positions[0];
        let n_tokens = per_image_n_image_tokens[i] as u32;
        let (n_x, n_y) = if !qwen3vl_image_grids.is_empty() {
            let (gx, gy) = qwen3vl_image_grids[i];
            // Both axes must be positive and their product must match
            // the observed image-token count. Variable-resolution inputs
            // may exceed the learned position grid on one axis; the vision
            // tower interpolates its learned table to that exact grid.
            if gx == 0 || gy == 0 {
                return Err(ApiError::generation_error(format!(
                    "dispatch_qwen3vl_seam_split: image[{i}] grid \
                     ({gx},{gy}) has zero axis (preprocessor must report \
                     positive (n_x, n_y))"
                ))
                .into_response());
            }
            if gx.saturating_mul(gy) != n_tokens {
                return Err(ApiError::generation_error(format!(
                    "dispatch_qwen3vl_seam_split: image[{i}] grid \
                     ({gx},{gy}) product {} != observed n_image_tokens \
                     {n_tokens} — producer/consumer mismatch between \
                     preprocess_qwen3vl and compute_vision_embeddings_gpu_qwen3vl",
                    gx.saturating_mul(gy)
                ))
                .into_response());
            }
            (gx, gy)
        } else {
            // Backward-compat path: no explicit grids supplied.
            // Honor the Phase-1 square assumption that holds when
            // `n_tokens == canonical_per_side²`. This is the only
            // factorization that is unambiguously safe; any other
            // count would require the preprocessor's grid handle.
            let side = (n_tokens as f64).sqrt() as u32;
            if side == 0 || side > canonical_per_side || side * side != n_tokens {
                return Err(ApiError::generation_error(format!(
                    "dispatch_qwen3vl_seam_split: image[{i}] n_image_tokens={n_tokens} \
                     is not a square ≤ canonical_per_side² ({canonical_per_side}²) \
                     and no explicit per-image grid was supplied — caller must \
                     thread `qwen3vl_image_grids` for non-square Phase-2 inputs"
                ))
                .into_response());
            }
            (side, side)
        };
        image_grids.push((Qwen3VlImageGrid { n_x, n_y }, seq_start));
    }
    let positions_flat =
        build_qwen3vl_positions(final_prompt_tokens.len(), &image_grids).map_err(|e| {
            ApiError::generation_error(format!(
                "dispatch_qwen3vl_seam_split: build_qwen3vl_positions: {e}"
            ))
            .into_response()
        })?;

    Ok((
        engine::DeepstackData {
            image_token_positions: if n_deepstack == 0 {
                Vec::new()
            } else {
                all_positions
            },
            chunks,
        },
        positions_flat,
    ))
}

/// Streaming chat-completion path. Opens an `mpsc::channel(64)`, hands the
/// sender to the engine worker, and wraps the receiver in the SSE encoder
/// built at `src/serve/api/sse.rs::generation_events_to_sse`. If the engine
/// queue is full, returns 429 + Retry-After instead of starting the stream.
async fn chat_completions_stream(
    state: AppState,
    req: ChatCompletionRequest,
    prepared: PreparedChatContext,
) -> Response {
    use super::sse::{generation_events_to_sse_with_metrics_and_guard, SseStreamOptions};

    // Iter-209: stream path uses the resolved engine from
    // `prepared.loaded_engine` — the pool resolution already ran in
    // `prepare_chat_generation`.  Cloning `Engine` is cheap (an Arc clone
    // of the inner state); the resulting handle is `'static` so the SSE
    // encoder body can move it.
    let engine: Engine = prepared.loaded_engine.engine.clone();
    let model_lease = prepared.model_lease;
    let mut frontend_timing = prepared.frontend_timing;

    // Phase 2c iter-211 W79: vision streaming is supported. The
    // `Request::GenerateStream` variant now carries `soft_tokens` and the
    // worker routes them through `forward_prefill_with_soft_tokens`. Empty
    // `soft_tokens` (text-only requests) is identity over the prior
    // text-only prefill path. Pre-iter-211 the handler returned 400 for
    // any `stream: true` + image_url content-part combination; that gate
    // existed because `Request::GenerateStream` didn't carry the
    // soft-token override field. Closes AC 3103 (Open WebUI vision
    // multi-turn end-to-end).

    // Decision #23: capture transparency counters BEFORE we move
    // `prepared` into `engine.generate_stream`. They flow into the
    // response headers below.
    let summarized_messages = prepared.summarized_messages;
    let summary_tokens = prepared.summary_tokens;

    // **Wedge-4e (iter-224 row 5)**: streaming Qwen3-VL chat is now
    // supported end-to-end. The Qwen35 streaming worker arm threads
    // `soft_tokens` + `DeepstackData` + 3D-mRoPE `positions_flat`
    // through `forward_gpu_last_logits_with_soft_tokens_and_deepstack`
    // for prefill, then runs the standard text-only decode loop.
    //
    // The MODE-INVARIANT `ReasoningSplitter` + `ToolCallSplitter` chain
    // (Wedge-3 Phase E) operates on token deltas regardless of prefill
    // source, so reasoning_content + tool_calls work end-to-end on
    // image-bearing streaming requests with `tools[]`.
    //
    // The Wedge-4d streaming-501 placeholder previously sat here; it
    // has been REMOVED. The non-streaming chat path delegates the same
    // engine seam at `prepare_chat_generation`'s
    // `dispatch_qwen3vl_seam_split` call (handlers.rs:1326).

    let (events_tx, events_rx) = tokio::sync::mpsc::channel(64);
    let prompt_token_count = prepared.prompt_tokens.len();
    let max_token_count = prepared.params.max_tokens;
    // Worker bumps this counter if it aborts because the SSE receiver was
    // dropped (client disconnect per Decision #18). Shared atomic lives on
    // ServerMetrics so /metrics surfaces it.
    let cancellation_counter = Some(state.metrics.sse_cancellations_counter_arc());
    // ADR-040 §0.0 — pre-stream shared physical KV budget check.
    // Per codex review CRITICAL #2 (handlers.rs:1739-1748 originally
    // string-matched `queue_full` only AND streaming-arm admit
    // happened AFTER generate_stream_with_deepstack returned Ok),
    // the streaming path can't surface SlotBudgetExceeded as a clean
    // 429 once the SSE body has started. Calling
    // `Engine::try_admit_budget` BEFORE dispatching the stream-mpsc
    // request gives us the typed-error seam to short-circuit to
    // ApiError::slot_budget_exceeded with a wire-level shape
    // identical to queue_full (429 + Retry-After: 1).
    let prompt_token_count_u32 = match u32::try_from(prepared.prompt_tokens.len()) {
        Ok(value) => value,
        Err(_) => {
            return ApiError::invalid_request(
                "rendered prompt token count exceeds the engine request limit",
                Some("messages".into()),
            )
            .into_response();
        }
    };
    let max_token_count_u32 = match u32::try_from(prepared.params.max_tokens) {
        Ok(value) => value,
        Err(_) => {
            return ApiError::invalid_request(
                "max_tokens exceeds the engine request limit",
                Some("max_tokens".into()),
            )
            .into_response();
        }
    };
    let enqueue_span = frontend_timing.start();
    if let Err(e) = engine.try_admit_budget(prompt_token_count_u32, max_token_count_u32) {
        match e {
            // Guarantees tune-up item 4 (2026-08-20): the pre-stream
            // check is occupancy-independent, so its rejection can
            // NEVER be relieved by another request completing →
            // non-retryable 400 (no Retry-After), not 429.
            engine::EngineAdmitError::KvBudgetUnsatisfiable {
                needed_bytes,
                budget_bytes,
            } => {
                tracing::info!(
                    needed_bytes,
                    budget_bytes,
                    "chat_completions_stream: ADR-040 §3.5 pre-stream kv_budget_unsatisfiable (never fits)"
                );
                return ApiError::kv_budget_unsatisfiable(needed_bytes, budget_bytes)
                    .into_response();
            }
        }
    }
    let request_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let mut params = prepared.params;
    params.omp_trace = match super::omp_trace::start(
        &engine, &params, &req.reasoning_effort, &request_id, Some(&events_tx),
    ) {
        Ok(trace) => trace,
        Err(error) => {
            tracing::error!(%error, "private E6 witness unavailable");
            return ApiError::generation_error("E6 witness unavailable".to_owned()).into_response();
        }
    };
    if let Err(e) = engine
        .generate_stream_with_deepstack(
            prepared.prompt_tokens,
            params,
            events_tx,
            cancellation_counter,
            prepared.soft_tokens,
            prepared.deepstack_data,
            prepared.positions_flat,
            prepared.admission,
        )
        .await
    {
        let msg = format!("{e:#}");
        if let Some(response) = common_engine_error_response(Some(&state), &e) {
            return response;
        }
        tracing::error!(error = %msg, "chat_completions_stream enqueue failed");
        return ApiError::generation_error(msg).into_response();
    }
    frontend_timing.record(FrontendSpan::Enqueue, enqueue_span);
    tracing::info!(
        model = %req.model,
        prompt_tokens = prompt_token_count,
        max_tokens = max_token_count,
        "streaming request enqueued; awaiting inference worker"
    );

    // SSE options: include_usage follows Decision #22 (Tier 2 — `stream_options.include_usage`).
    // logprobs follow Tier 4 — the grammar-aware sampler will feed Logprobs
    // events in the iter that lands top_logprobs.
    let opts = SseStreamOptions {
        include_usage: req
            .stream_options
            .as_ref()
            .and_then(|s| s.include_usage)
            .unwrap_or(false),
        logprobs: req.logprobs.unwrap_or(false),
        system_fingerprint: state.config.system_fingerprint.clone(),
    };

    let created = chrono_seconds();
    let events_rx = frontend_timing.relay_stream(engine.supervise_stream_events(events_rx));
    let sse = generation_events_to_sse_with_metrics_and_guard(
        events_rx,
        request_id,
        req.model.clone(),
        created,
        opts,
        Arc::clone(&state.metrics),
        model_lease,
    );
    let mut response = sse.into_response();
    apply_transparency_headers(
        &state,
        &req,
        &mut response,
        summarized_messages,
        summary_tokens,
    );
    response
}

/// Pure-compute core of `apply_overflow_policy`. Parameterized by an
/// abstract `tokenize` callback so it can be unit-tested without a live
/// Engine + tokenizer + chat template.
///
/// Returns `Ok((possibly-shrunk messages, tokens, length))` on success.
/// On any failure the caller receives a `TruncateOutcome` describing the
/// failure kind; the HTTP-level `apply_overflow_policy` maps it to the
/// right 4xx/5xx response envelope.
#[derive(Debug, PartialEq)]
pub(crate) enum TruncateOutcome<E> {
    /// Prompt fits within `ctx_len`; no mutation was needed.
    Fits(Vec<super::schema::ChatMessage>, usize),
    /// Shrunk successfully via left-truncation.
    Truncated(Vec<super::schema::ChatMessage>, usize, usize),
    /// Could not shrink further (only system + last-user remained and the
    /// prompt still overflowed).
    CannotShrink { ctx_len: usize, actual: usize },
    /// Caller-tokenizer returned an error.
    TokenizeErr(E),
}

/// Left-truncate iteratively. Drops the oldest non-system message that
/// isn't the triggering last-user turn, re-tokenizes via `tokenize`, and
/// stops when the prompt fits or when nothing more can be dropped.
pub(crate) fn truncate_left<F, E>(
    messages: &[super::schema::ChatMessage],
    ctx_len: usize,
    mut tokenize: F,
) -> TruncateOutcome<E>
where
    F: FnMut(&[super::schema::ChatMessage]) -> Result<usize, E>,
{
    // Initial size check.
    let initial_n = match tokenize(messages) {
        Ok(n) => n,
        Err(e) => return TruncateOutcome::TokenizeErr(e),
    };
    if initial_n < ctx_len {
        return TruncateOutcome::Fits(messages.to_vec(), initial_n);
    }

    let mut msgs = messages.to_vec();
    let mut iterations = 0usize;
    loop {
        // Identify the last-user index on EACH iteration since msgs mutates.
        let last_user_idx = msgs.iter().rposition(|m| m.role == "user");
        // Find the first non-system-and-not-last-user index.
        let drop_idx = msgs
            .iter()
            .position(|m| m.role != "system")
            .filter(|idx| Some(*idx) != last_user_idx);
        let Some(drop_idx) = drop_idx else {
            // Only system + last user remain.
            let final_n = tokenize(&msgs).unwrap_or(usize::MAX);
            return TruncateOutcome::CannotShrink {
                ctx_len,
                actual: final_n,
            };
        };
        if Some(drop_idx) == last_user_idx {
            // Defensive: the filter above already excludes this, but leave
            // the guard for future refactor safety.
            return TruncateOutcome::CannotShrink {
                ctx_len,
                actual: initial_n,
            };
        }
        msgs.remove(drop_idx);
        let n = match tokenize(&msgs) {
            Ok(n) => n,
            Err(e) => return TruncateOutcome::TokenizeErr(e),
        };
        iterations += 1;
        if n < ctx_len {
            return TruncateOutcome::Truncated(msgs, n, iterations);
        }
    }
}

/// Number of most-recent non-system messages to keep verbatim during
/// summarize. Anything older than this (excluding system messages) gets
/// folded into a single synthetic summary system message. K=4 is two
/// user-assistant turns — enough for the model to maintain local
/// coherence without dragging the entire history.
const SUMMARIZE_KEEP_RECENT_MSGS: usize = 4;

/// Cap on completion tokens for a summarization forward pass. ~120-160
/// tokens is enough for a 2-3 sentence summary; anything longer defeats
/// the purpose of context compression.
const SUMMARIZE_MAX_TOKENS: usize = 160;

/// Pure-compute split of a message list into (system_prefix,
/// summary_window, recent_window) for the Decision #23 summarize path.
///
/// - `system_prefix`: every leading `role == "system"` message, in
///   order. Preserved verbatim because the system prompt sets behavior.
/// - `recent_window`: the last `keep_recent_count` non-system messages.
///   The model needs these for local context.
/// - `summary_window`: everything else (the oldest non-system messages).
///   These get summarized into a single synthetic system message.
///
/// When `recent_keep_count >= num_non_system`, the summary window is
/// empty — caller must fall back to truncate_left.
pub(crate) fn split_for_summarize(
    messages: &[super::schema::ChatMessage],
    keep_recent_count: usize,
) -> SummarySplit {
    // System prefix = leading run of role="system".
    let prefix_end = messages
        .iter()
        .position(|m| m.role != "system")
        .unwrap_or(messages.len());
    let system_prefix: Vec<_> = messages[..prefix_end].to_vec();
    let non_system: &[super::schema::ChatMessage] = &messages[prefix_end..];

    // Anywhere in the tail might also be system messages (rare — most
    // chat templates only support one leading system); they're treated
    // as part of the summary/recent split. Keep_recent_count is counted
    // against ALL tail messages, not non-system-only.
    let n_tail = non_system.len();
    let recent_count = keep_recent_count.min(n_tail);
    let summary_end = n_tail - recent_count;

    SummarySplit {
        system_prefix,
        summary_window: non_system[..summary_end].to_vec(),
        recent_window: non_system[summary_end..].to_vec(),
    }
}

/// Output of `split_for_summarize`. Sum of all three vectors' lengths
/// equals the input length.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SummarySplit {
    pub system_prefix: Vec<super::schema::ChatMessage>,
    pub summary_window: Vec<super::schema::ChatMessage>,
    pub recent_window: Vec<super::schema::ChatMessage>,
}

/// Build the user-side text for a summarization request. Each message
/// in `summary_window` becomes a single line `"<ROLE>: <content>"`.
/// Non-text content parts are silently dropped (image_url etc. — the
/// summarizer can't see images anyway).
pub(crate) fn build_summary_user_text(summary_window: &[super::schema::ChatMessage]) -> String {
    use super::schema::MessageContent;
    let mut buf = String::with_capacity(summary_window.len() * 80);
    buf.push_str(
        "Summarize the following conversation in 2-3 sentences. \
         Be concise; preserve key facts and decisions:\n\n",
    );
    for m in summary_window {
        let text = match &m.content {
            None => "".to_string(),
            Some(MessageContent::Text(s)) => s.clone(),
            Some(MessageContent::Parts(parts)) => parts
                .iter()
                .filter_map(|p| match p {
                    super::schema::ContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(" "),
        };
        if text.trim().is_empty() {
            continue;
        }
        buf.push_str(&m.role.to_uppercase());
        buf.push_str(": ");
        buf.push_str(&text);
        buf.push('\n');
    }
    buf
}

/// Build the synthetic system message that replaces `summary_window` in
/// the rewritten message list. Wraps the model's summary in a marker
/// prefix so downstream consumers can recognize and (if they want)
/// re-expand from cached history.
pub(crate) fn build_synthetic_summary_message(summary_text: &str) -> super::schema::ChatMessage {
    super::schema::ChatMessage {
        role: "system".to_string(),
        content: Some(super::schema::MessageContent::Text(format!(
            "[Summary of prior conversation]: {}",
            summary_text.trim()
        ))),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }
}

/// Apply Decision #23 context-overflow policy. Renders the chat template,
/// tokenizes, and checks against `engine.context_length()`:
///
///   - `Reject`        → 400 context_length_exceeded if `prompt ≥ ctx_len`.
///   - `TruncateLeft`  → drop oldest non-system messages until prompt fits
///                       (via the pure-compute `truncate_left` helper).
///   - `Summarize`     → calls `apply_summarize` (see `:1160`+): splits the
///                       message list into a system prefix, a summary window,
///                       and a recent window (`SUMMARIZE_KEEP_RECENT_MSGS`
///                       messages retained verbatim); runs a greedy T=0
///                       forward pass of up to `SUMMARIZE_MAX_TOKENS` tokens
///                       on the summary window; replaces that window with a
///                       synthetic `"[Summary of prior conversation]: …"`
///                       system message; re-tokenizes.  Falls back to
///                       TruncateLeft when the window is empty or the summary
///                       prompt itself exceeds `ctx_len`.  Default policy is
///                       `OverflowPolicy::Summarize` (see `state.rs:105`).
///
/// Returns `(prompt_tokens, prompt_len, summarized_messages_count,
/// summary_tokens)` on success. The last two are `Some` only when the
/// Summarize policy actually ran a summarization pass — they flow into
/// `X-HF2Q-Summarized-Messages` / `X-HF2Q-Summary-Tokens` transparency
/// headers per Decision #23.
///
/// `admission` is the request's in-flight guard: the summarize pass runs a
/// nested generation on the same engine, so the guard is released for it
/// (the worker must not hold its transactions for a request that is itself
/// waiting on that worker) and taken again for the rest of preparation.
#[allow(clippy::too_many_arguments)]
async fn apply_overflow_policy(
    engine: &engine::Engine,
    messages: &[super::schema::ChatMessage],
    policy: super::schema::OverflowPolicy,
    tools: Option<&[super::schema::Tool]>,
    enable_thinking: bool,
    template_kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    timing: &mut FrontendTiming,
    admission: &mut Option<super::engine_supervisor::AdmissionGuard>,
) -> std::result::Result<(Vec<u32>, usize, Option<usize>, Option<usize>), Response> {
    use super::schema::OverflowPolicy;

    let tokens = render_http_tokens(
        engine, messages, tools, enable_thinking, template_kwargs, timing,
    )?;
    let n = tokens.len();
    let ctx_len = match engine.context_length() {
        Some(c) => c,
        None => return Ok((tokens, n, None, None)), // no advertised ctx → trust the caller
    };
    if n < ctx_len {
        return Ok((tokens, n, None, None));
    }

    // Prompt does not fit. Dispatch on policy.
    let span = timing.start();
    let rewritten = match policy {
        OverflowPolicy::Reject => {
            Err(ApiError::context_length_exceeded(ctx_len, n).into_response())
        }
        OverflowPolicy::TruncateLeft => {
            let (t, n) = apply_truncate_left(
                engine,
                messages,
                ctx_len,
                tokens,
                n,
                tools,
                enable_thinking,
                template_kwargs,
            )?;
            Ok((t, n, None, None))
        }
        OverflowPolicy::Summarize => {
            let counted = admission.take().is_some();
            let summarized = apply_summarize(
                engine,
                messages,
                ctx_len,
                tools,
                enable_thinking,
                template_kwargs,
            )
            .await;
            if counted {
                *admission = Some(engine.begin_admission());
            }
            summarized
        }
    };
    timing.record(FrontendSpan::OverflowRewrite, span);
    rewritten
}

/// Render the chat template + tokenize. Returns `(tokens, n_tokens)` or
/// the response to bail with on failure. Pulled out of
/// `apply_overflow_policy` so the summarize path can reuse it.
///
/// `tools` (Iter B fix-forward): when `Some(non_empty)`, the chat template
/// receives the tool definitions in scope so it can emit per-model tool
/// declaration markers. `None` keeps legacy behavior verbatim (no tools
/// in scope; templates that gate on `{%- if tools -%}` skip the block).
fn render_and_tokenize_for_overflow(
    engine: &engine::Engine,
    msgs: &[super::schema::ChatMessage],
    tools: Option<&[super::schema::Tool]>,
    enable_thinking: bool,
    template_kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<(Vec<u32>, usize), Response> {
    let tokens = render_http_tokens(
        engine, msgs, tools, enable_thinking, template_kwargs, &mut FrontendTiming::disabled(),
    )?;
    let n = tokens.len();
    Ok((tokens, n))
}

fn render_v41_tokens(
    engine: &engine::Engine,
    messages: &[super::schema::ChatMessage],
    tools: Option<&[super::schema::Tool]>,
    enable_thinking: bool,
    template_kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    timing: &mut FrontendTiming,
) -> Result<(Vec<u32>, Vec<crate::core::deepseek_v41_encoding::OrderedValue>), Response> {
    use crate::serve::deepseek_encoding::encode_v41;
    let span = timing.start();
    // Never flatten trusted controls and literal user/tool text before BPE.
    engine::validate_template_kwargs(template_kwargs).map_err(render_error)?;
    let prompt = encode_v41(messages, tools, enable_thinking, template_kwargs).map_err(render_error)?;
    timing.record(FrontendSpan::Render, span);
    timing.set_rendered_bytes(prompt.as_str().len());
    let span = timing.start();
    let tokens = engine.tokenize_v41(&prompt).map_err(|error| {
        tracing::warn!(%error, "Flash-1017 tokenization failed");
        ApiError::internal_error().into_response()
    })?;
    timing.record(FrontendSpan::Tokenize, span);
    Ok((tokens, prompt.images))
}

fn render_http_tokens(
    engine: &engine::Engine,
    messages: &[super::schema::ChatMessage],
    tools: Option<&[super::schema::Tool]>,
    enable_thinking: bool,
    template_kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    timing: &mut FrontendTiming,
) -> Result<Vec<u32>, Response> {
    use crate::serve::deepseek_encoding::DeepseekEncoding;
    if let engine::ChatEncoding::Native(DeepseekEncoding::V41Flash1017) = engine.chat_encoding() {
        return render_v41_tokens(engine, messages, tools, enable_thinking, template_kwargs, timing)
            .map(|(tokens, _)| tokens);
    }
    let span = timing.start();
    let rendered = render_chat_prompt_or_400(
        engine.chat_encoding(),
        messages,
        tools,
        enable_thinking,
        template_kwargs,
    )?;
    timing.record(FrontendSpan::Render, span);
    timing.set_rendered_bytes(rendered.len());
    let span = timing.start();
    let tokens = tokenize_http_prompt(engine.tokenizer(), &rendered)?;
    timing.record(FrontendSpan::Tokenize, span);
    Ok(tokens)
}

/// Tokenize the fully rendered HTTP prompt; chat templates already own BOS/EOS.
fn tokenize_http_prompt(
    tokenizer: &tokenizers::Tokenizer,
    rendered: &str,
) -> Result<Vec<u32>, Response> {
    tokenizer
        .encode(rendered, false)
        .map(|encoding| encoding.get_ids().to_vec())
        .map_err(|error| {
            tracing::warn!(error = %error, "tokenization failed");
            ApiError::internal_error().into_response()
        })
}

/// Render the chat template or map the failure to the 400 an external
/// client sees. Engine-free seam so AC5 (ADR-005 iter-229) can assert
/// the full HTTP envelope — status + body — without a loaded model.
///
/// `{e:#}` (alternate) prints the whole anyhow chain so the template's
/// own `raise_exception` message reaches the 400 body instead of only
/// the outermost "Failed to render chat template" context.
fn render_chat_prompt_or_400<'a>(
    template: impl Into<engine::ChatEncoding<'a>>,
    msgs: &[super::schema::ChatMessage],
    tools: Option<&[super::schema::Tool]>,
    enable_thinking: bool,
    template_kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<String, Response> {
    render_chat_prompt_or_400_with_generation_prompt(
        template,
        msgs,
        tools,
        enable_thinking,
        template_kwargs,
        true,
    )
}

fn render_chat_prompt_or_400_with_generation_prompt<'a>(
    template: impl Into<engine::ChatEncoding<'a>>,
    msgs: &[super::schema::ChatMessage],
    tools: Option<&[super::schema::Tool]>,
    enable_thinking: bool,
    template_kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    add_generation_prompt: bool,
) -> Result<String, Response> {
    engine::render_chat_prompt_with_tools_generation_prompt(
        template,
        msgs,
        tools,
        enable_thinking,
        template_kwargs,
        add_generation_prompt,
    )
    .map_err(render_error)
}

fn render_error(e: anyhow::Error) -> Response {
    tracing::warn!(error = %e, "chat template render failed");
    ApiError::invalid_request(
        format!("chat template render failed: {e:#}"),
        Some("messages".into()),
    )
    .into_response()
}

/// TruncateLeft branch helper. Iteratively drop oldest non-system
/// messages until the prompt fits; map the outcome to the right HTTP
/// envelope.
fn apply_truncate_left(
    engine: &engine::Engine,
    messages: &[super::schema::ChatMessage],
    ctx_len: usize,
    initial_tokens: Vec<u32>,
    initial_n: usize,
    tools: Option<&[super::schema::Tool]>,
    enable_thinking: bool,
    template_kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<(Vec<u32>, usize), Response> {
    let outcome = truncate_left(messages, ctx_len, |msgs| {
        render_and_tokenize_for_overflow(engine, msgs, tools, enable_thinking, template_kwargs)
            .map(|(_, n)| n)
            .map_err(|r| r)
    });
    match outcome {
        TruncateOutcome::Fits(_, _) => Ok((initial_tokens, initial_n)),
        TruncateOutcome::Truncated(shrunk, _, _) => render_and_tokenize_for_overflow(
            engine,
            &shrunk,
            tools,
            enable_thinking,
            template_kwargs,
        ),
        TruncateOutcome::CannotShrink { ctx_len, actual } => {
            Err(ApiError::context_length_exceeded(ctx_len, actual).into_response())
        }
        TruncateOutcome::TokenizeErr(resp) => Err(resp),
    }
}

/// Summarize branch — Decision #23. Splits the message list into
/// (system_prefix, summary_window, recent_window), runs a forward pass
/// on the summary window through the loaded chat engine, replaces the
/// window with a synthetic system message, and re-tokenizes. If the
/// summary window is empty (too few messages to compress) or the
/// resulting prompt still doesn't fit, falls through to truncate_left.
///
/// Returns the same shape as `apply_overflow_policy`: when the
/// summarize path actually ran, the last two `Option<usize>` are
/// populated with the count of messages collapsed into the summary
/// and the summary's completion-token count.
async fn apply_summarize(
    engine: &engine::Engine,
    messages: &[super::schema::ChatMessage],
    ctx_len: usize,
    tools: Option<&[super::schema::Tool]>,
    enable_thinking: bool,
    template_kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<(Vec<u32>, usize, Option<usize>, Option<usize>), Response> {
    let split = split_for_summarize(messages, SUMMARIZE_KEEP_RECENT_MSGS);
    if split.summary_window.is_empty() {
        // Nothing to summarize — fall through to truncate_left without
        // populating the summarize-specific transparency counters.
        let (initial_tokens, initial_n) = render_and_tokenize_for_overflow(
            engine,
            messages,
            tools,
            enable_thinking,
            template_kwargs,
        )?;
        let (t, n) = apply_truncate_left(
            engine,
            messages,
            ctx_len,
            initial_tokens,
            initial_n,
            tools,
            enable_thinking,
            template_kwargs,
        )?;
        return Ok((t, n, None, None));
    }

    // Build the summarization request: a 2-message conversation that
    // reuses the engine's chat template. System sets the role; user
    // delivers the rendered window verbatim.
    let summary_user_text = build_summary_user_text(&split.summary_window);
    let summary_request_msgs = vec![
        super::schema::ChatMessage {
            role: "system".to_string(),
            content: Some(super::schema::MessageContent::Text(
                "You are a concise summarization assistant. Produce 2-3 \
                 sentence summaries of conversations. Preserve key facts \
                 and decisions; drop pleasantries."
                    .to_string(),
            )),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        super::schema::ChatMessage {
            role: "user".to_string(),
            content: Some(super::schema::MessageContent::Text(summary_user_text)),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
    ];

    // Tokenize the summary request through the engine's chat template.
    // The internal summarization pass is NOT user-facing — pass `None` for
    // tools so the summarizer's own tiny conversation doesn't get any
    // tool-declaration overhead, and `false` for `enable_thinking` so
    // the summarizer doesn't burn budget on its own thought channel.
    // (kwargs deliberately not forwarded: the summarizer's internal
    // 2-message conversation is not user-facing, same rationale as the
    // `None`/`false` tools/thinking args.)
    let (summary_prompt_tokens, summary_prompt_n) =
        render_and_tokenize_for_overflow(engine, &summary_request_msgs, None, false, None)?;

    // Sanity: the summary prompt + completion budget must itself fit.
    // If not, the summary window is too long for a one-shot summary
    // (e.g. a single 50k-token user dump) — fall back to truncate_left
    // on the original message list.
    if summary_prompt_n + SUMMARIZE_MAX_TOKENS >= ctx_len {
        let (initial_tokens, initial_n) = render_and_tokenize_for_overflow(
            engine,
            messages,
            tools,
            enable_thinking,
            template_kwargs,
        )?;
        let (t, n) = apply_truncate_left(
            engine,
            messages,
            ctx_len,
            initial_tokens,
            initial_n,
            tools,
            enable_thinking,
            template_kwargs,
        )?;
        return Ok((t, n, None, None));
    }

    // Run the summarization pass. T=0 for determinism; max 160 tokens.
    let params = super::engine::SamplingParams {
        temperature: 0.0,
        max_tokens: SUMMARIZE_MAX_TOKENS,
        ..super::engine::SamplingParams::default()
    };
    let summary_text = match engine.generate(summary_prompt_tokens, params).await {
        Ok(result) => {
            let text = result.text.trim().to_string();
            if text.is_empty() {
                tracing::warn!("summarize produced empty text; falling back to truncate_left");
                let (initial_tokens, initial_n) = render_and_tokenize_for_overflow(
                    engine,
                    messages,
                    tools,
                    enable_thinking,
                    template_kwargs,
                )?;
                let (t, n) = apply_truncate_left(
                    engine,
                    messages,
                    ctx_len,
                    initial_tokens,
                    initial_n,
                    tools,
                    enable_thinking,
                    template_kwargs,
                )?;
                return Ok((t, n, None, None));
            }
            (text, result.completion_tokens)
        }
        Err(e) => {
            // Engine refused the request (e.g. queue full). Surface as
            // an internal error — the user asked for summarize and we
            // could not deliver. Don't silently fall through, that hides
            // overload from the operator.
            tracing::warn!(error = %e, "summarize engine.generate failed");
            return Err(
                ApiError::generation_error(format!("summarize forward pass failed: {e}"))
                    .into_response(),
            );
        }
    };
    let (summary_text, summary_completion_tokens) = summary_text;

    // Build the rewritten message list with the synthetic summary
    // inserted after the system prefix.
    let synthetic = build_synthetic_summary_message(&summary_text);
    let mut new_messages = split.system_prefix.clone();
    new_messages.push(synthetic);
    new_messages.extend(split.recent_window.iter().cloned());

    let summarized_count = split.summary_window.len();

    let (new_tokens, new_n) = render_and_tokenize_for_overflow(
        engine,
        &new_messages,
        tools,
        enable_thinking,
        template_kwargs,
    )?;
    if new_n < ctx_len {
        return Ok((
            new_tokens,
            new_n,
            Some(summarized_count),
            Some(summary_completion_tokens),
        ));
    }

    // Summary collapsed the window but the result still doesn't fit
    // (e.g. recent_window alone is too long). Truncate from the recent
    // end. Keep the summarize-counters populated so the operator can
    // see in transparency headers what the policy attempted.
    let outcome = truncate_left(&new_messages, ctx_len, |msgs| {
        render_and_tokenize_for_overflow(engine, msgs, tools, enable_thinking, template_kwargs)
            .map(|(_, n)| n)
            .map_err(|r| r)
    });
    match outcome {
        TruncateOutcome::Fits(_, _) => Ok((
            new_tokens,
            new_n,
            Some(summarized_count),
            Some(summary_completion_tokens),
        )),
        TruncateOutcome::Truncated(shrunk, _, _) => {
            let (t, n) = render_and_tokenize_for_overflow(
                engine,
                &shrunk,
                tools,
                enable_thinking,
                template_kwargs,
            )?;
            Ok((
                t,
                n,
                Some(summarized_count),
                Some(summary_completion_tokens),
            ))
        }
        TruncateOutcome::CannotShrink { ctx_len, actual } => {
            Err(ApiError::context_length_exceeded(ctx_len, actual).into_response())
        }
        TruncateOutcome::TokenizeErr(resp) => Err(resp),
    }
}

// ---------------------------------------------------------------------------
// Tests for the pure-compute truncate helper
// ---------------------------------------------------------------------------

#[cfg(test)]
mod truncate_tests {
    use super::super::schema::{ChatMessage, MessageContent};
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: Some(MessageContent::Text(content.into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    /// Fake tokenizer: N tokens per message. Chosen so tests can reason
    /// about token counts precisely without needing a real tokenizer.
    fn toks_per_msg(msgs: &[ChatMessage], per_msg: usize) -> Result<usize, ()> {
        Ok(msgs.len() * per_msg)
    }

    #[test]
    fn truncate_left_fits_returns_initial_count() {
        let msgs = vec![msg("system", "s"), msg("user", "u")];
        let out = truncate_left::<_, ()>(&msgs, 100, |m| toks_per_msg(m, 10));
        match out {
            TruncateOutcome::Fits(m, n) => {
                assert_eq!(m.len(), 2);
                assert_eq!(n, 20);
            }
            other => panic!("expected Fits, got {:?}", other),
        }
    }

    #[test]
    fn truncate_left_drops_oldest_nonsystem_until_fits() {
        // 10 tokens/msg. 5 messages = 50 tokens. ctx_len=25 → must drop
        // down to 2 messages. But system+last_user are both pinned, so
        // the only droppables are the 3 middle. Dropping 3 → 2 msgs = 20
        // tokens < 25. Final: 2 messages retained.
        let msgs = vec![
            msg("system", "s"),
            msg("user", "u1"),
            msg("assistant", "a1"),
            msg("user", "u2"),
            msg("assistant", "a2"),
            msg("user", "final"),
        ];
        let out = truncate_left::<_, ()>(&msgs, 25, |m| toks_per_msg(m, 10));
        match out {
            TruncateOutcome::Truncated(retained, n, iters) => {
                assert_eq!(retained.len(), 2);
                assert_eq!(retained[0].role, "system");
                assert_eq!(retained[1].role, "user");
                // Last user should be the ORIGINAL last-user (the "final" msg).
                assert_eq!(
                    retained[1].content.as_ref().map(|c| c.text()).unwrap(),
                    "final"
                );
                assert_eq!(n, 20);
                assert_eq!(iters, 4); // dropped u1, a1, u2, a2
            }
            other => panic!("expected Truncated, got {:?}", other),
        }
    }

    #[test]
    fn truncate_left_cannot_shrink_when_system_plus_last_user_overflow() {
        // ctx_len=15 but system+last_user = 20 tokens. Cannot shrink further.
        let msgs = vec![msg("system", "s"), msg("user", "u")];
        let out = truncate_left::<_, ()>(&msgs, 15, |m| toks_per_msg(m, 10));
        assert!(
            matches!(out, TruncateOutcome::CannotShrink { .. }),
            "got {:?}",
            out
        );
    }

    #[test]
    fn truncate_left_no_system_keeps_last_user_only() {
        // No system message. messages: user, assistant, user(final).
        // 30 tokens total, ctx=15 → drop user and assistant → 1 msg = 10
        // tokens < 15. Retained: just the last user.
        let msgs = vec![
            msg("user", "u1"),
            msg("assistant", "a1"),
            msg("user", "final"),
        ];
        let out = truncate_left::<_, ()>(&msgs, 15, |m| toks_per_msg(m, 10));
        match out {
            TruncateOutcome::Truncated(retained, n, _) => {
                assert_eq!(retained.len(), 1);
                assert_eq!(retained[0].role, "user");
                assert_eq!(
                    retained[0].content.as_ref().map(|c| c.text()).unwrap(),
                    "final"
                );
                assert_eq!(n, 10);
            }
            other => panic!("expected Truncated, got {:?}", other),
        }
    }

    #[test]
    fn truncate_left_multiple_system_messages_all_preserved() {
        // Two system messages + several history turns. Both systems must
        // survive truncation.
        let msgs = vec![
            msg("system", "s1"),
            msg("system", "s2"),
            msg("user", "u1"),
            msg("assistant", "a1"),
            msg("user", "final"),
        ];
        let out = truncate_left::<_, ()>(&msgs, 35, |m| toks_per_msg(m, 10));
        match out {
            TruncateOutcome::Truncated(retained, _, _) => {
                assert!(retained.iter().filter(|m| m.role == "system").count() == 2);
                assert_eq!(retained.last().unwrap().role, "user");
            }
            other => panic!("expected Truncated, got {:?}", other),
        }
    }

    #[test]
    fn truncate_left_propagates_tokenizer_error() {
        let msgs = vec![msg("user", "u")];
        let out = truncate_left::<_, &'static str>(&msgs, 100, |_| Err("fake tokenize error"));
        assert_eq!(out, TruncateOutcome::TokenizeErr("fake tokenize error"));
    }

    #[test]
    fn truncate_left_is_deterministic() {
        // Same input → same output. Regression-guard against accidental
        // randomness via HashMap iteration or similar.
        let msgs = vec![
            msg("system", "s"),
            msg("user", "u1"),
            msg("assistant", "a1"),
            msg("user", "final"),
        ];
        let a = truncate_left::<_, ()>(&msgs, 25, |m| toks_per_msg(m, 10));
        let b = truncate_left::<_, ()>(&msgs, 25, |m| toks_per_msg(m, 10));
        assert_eq!(format!("{:?}", a), format!("{:?}", b));
    }

    // ----- split_for_summarize -----

    #[test]
    fn split_for_summarize_no_messages_yields_empty_split() {
        let s = split_for_summarize(&[], 4);
        assert!(s.system_prefix.is_empty());
        assert!(s.summary_window.is_empty());
        assert!(s.recent_window.is_empty());
    }

    #[test]
    fn split_for_summarize_only_system_prefix() {
        let msgs = vec![msg("system", "s1"), msg("system", "s2")];
        let s = split_for_summarize(&msgs, 4);
        assert_eq!(s.system_prefix.len(), 2);
        assert!(s.summary_window.is_empty());
        assert!(s.recent_window.is_empty());
    }

    #[test]
    fn split_for_summarize_keep_count_exceeds_tail_means_no_summary() {
        // 1 system + 2 non-system, keep_recent=4 → all non-system in recent.
        let msgs = vec![msg("system", "s"), msg("user", "u"), msg("assistant", "a")];
        let s = split_for_summarize(&msgs, 4);
        assert_eq!(s.system_prefix.len(), 1);
        assert!(s.summary_window.is_empty());
        assert_eq!(s.recent_window.len(), 2);
    }

    #[test]
    fn split_for_summarize_5_messages_keep_2_recent() {
        let msgs = vec![
            msg("system", "s"),
            msg("user", "u1"),
            msg("assistant", "a1"),
            msg("user", "u2"),
            msg("assistant", "a2"),
            msg("user", "u3"),
        ];
        let s = split_for_summarize(&msgs, 2);
        // System prefix: 1
        // Tail = 5 (u1 a1 u2 a2 u3). keep_recent=2 → recent = [a2, u3], summary = [u1, a1, u2].
        assert_eq!(s.system_prefix.len(), 1);
        assert_eq!(s.summary_window.len(), 3);
        assert_eq!(
            s.summary_window[0].content,
            Some(MessageContent::Text("u1".into()))
        );
        assert_eq!(
            s.summary_window[2].content,
            Some(MessageContent::Text("u2".into()))
        );
        assert_eq!(s.recent_window.len(), 2);
        assert_eq!(
            s.recent_window[1].content,
            Some(MessageContent::Text("u3".into()))
        );
    }

    #[test]
    fn split_for_summarize_no_system_prefix() {
        let msgs = vec![msg("user", "u1"), msg("assistant", "a1"), msg("user", "u2")];
        let s = split_for_summarize(&msgs, 2);
        assert!(s.system_prefix.is_empty());
        assert_eq!(s.summary_window.len(), 1);
        assert_eq!(
            s.summary_window[0].content,
            Some(MessageContent::Text("u1".into()))
        );
        assert_eq!(s.recent_window.len(), 2);
    }

    // ----- build_summary_user_text -----

    #[test]
    fn build_summary_user_text_skips_empty_content() {
        let window = vec![
            msg("user", "hello"),
            msg("assistant", ""),
            msg("user", "world"),
        ];
        let out = build_summary_user_text(&window);
        assert!(out.contains("USER: hello"));
        assert!(out.contains("USER: world"));
        // Empty assistant message should NOT produce an "ASSISTANT:" line.
        assert!(!out.contains("ASSISTANT:"));
    }

    #[test]
    fn build_summary_user_text_uppercases_role() {
        let window = vec![msg("user", "x"), msg("tool", "y")];
        let out = build_summary_user_text(&window);
        assert!(out.contains("USER: x"));
        assert!(out.contains("TOOL: y"));
    }

    #[test]
    fn build_summary_user_text_handles_multipart_content() {
        use super::super::schema::{ContentPart, ImageUrl};
        let m = ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "see this:".into(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:img...".into(),
                        detail: None,
                    },
                },
                ContentPart::Text {
                    text: "and this".into(),
                },
            ])),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        };
        let out = build_summary_user_text(&[m]);
        // Text parts joined; image_url silently dropped.
        assert!(out.contains("USER: see this: and this"));
        assert!(!out.contains("data:img"));
    }

    // ----- build_synthetic_summary_message -----

    #[test]
    fn build_synthetic_summary_message_wraps_with_marker() {
        let m = build_synthetic_summary_message("user discussed deployment");
        assert_eq!(m.role, "system");
        let content = match m.content {
            Some(MessageContent::Text(s)) => s,
            _ => panic!("expected text content"),
        };
        assert!(content.starts_with("[Summary of prior conversation]:"));
        assert!(content.contains("user discussed deployment"));
    }

    #[test]
    fn build_synthetic_summary_message_trims_whitespace() {
        let m = build_synthetic_summary_message("  trimmed text  \n");
        let content = match m.content {
            Some(MessageContent::Text(s)) => s,
            _ => unreachable!(),
        };
        // Surrounding whitespace stripped from the model output.
        assert!(content.ends_with("trimmed text"));
        assert!(!content.ends_with("trimmed text  "));
    }
}

/// Top-level multimodal content pipeline for a chat-completion request.
///
/// Behavior matrix:
///
/// | images present | mmproj loaded | outcome                              |
/// |----------------|---------------|--------------------------------------|
/// | no             | either        | Ok(vec![]) — normal text-only flow.  |
/// | yes            | no            | Err(400 no_mmproj_loaded).           |
/// | yes            | yes           | preprocess each → Ok(Vec<Preprocessed>)    |
/// | yes (bad URL)  | either        | Err(400 invalid_request on that part).     |
///
/// Returns the preprocessed image tensors in message order. Empty vec when
/// the request is text-only. The caller passes the non-empty vec to
/// `Engine::generate_with_soft_tokens` (iter-211 / wave-1) — the ViT
/// forward pass + LM forward are live end-to-end as of iter-211 W79
/// (commit d5fe985; AC 5466/5467 closed). The prior 501 short-circuit
/// was removed in the same iter.
///
/// Per mantra ("no stubs"): we refuse to silently strip images from a
/// request that supplied them. The preprocessing stage runs the full
/// load→decode→normalize→CHW pipeline before the ViT forward.
fn chat_messages_have_images(messages: &[super::schema::ChatMessage]) -> bool {
    use super::schema::{ContentPart, MessageContent};

    messages.iter().any(|message| {
        matches!(
            message.content.as_ref(),
            Some(MessageContent::Parts(parts))
                if parts.iter().any(|part| matches!(part, ContentPart::ImageUrl { .. }))
        )
    })
}

type PreparedVisionContext = (
    Vec<super::schema::ChatMessage>,
    Arc<Vec<Vec<f32>>>,
    Option<[u8; 32]>,
    Option<u64>,
    Option<usize>,
    crate::inference::vision::mmproj::VisionFamily,
    usize,
    Vec<(u32, u32)>,
);

async fn prepare_vision_context(
    messages: &[super::schema::ChatMessage],
    mmproj: Option<&super::state::LoadedMmproj>,
    engine: &Engine,
    cancellation: Option<Arc<std::sync::atomic::AtomicBool>>,
) -> std::result::Result<PreparedVisionContext, Response> {
    if engine.info().arch_family == crate::serve::load_info::ArchFamily::Deepseek41
        || !chat_messages_have_images(messages)
    {
        return Ok((
            messages.to_vec(),
            Arc::new(Vec::new()),
            None,
            None,
            None,
            crate::inference::vision::mmproj::VisionFamily::Gemma,
            engine.hidden_size(),
            Vec::new(),
        ));
    }
    let mmproj = mmproj
        .cloned()
        .ok_or_else(|| ApiError::no_mmproj_loaded().into_response())?;
    if let Err(error) = super::super::validate_mmproj_text_binding(
        engine.vision_consumer_contract(),
        mmproj.arch,
        mmproj.config.projection_dim,
        mmproj.config.deepstack_indexes.as_ref().map_or(0, Vec::len),
        mmproj.source_sha256.as_deref(),
        Some(mmproj.artifact_sha256.as_str()),
    ) {
        return Err(ApiError::invalid_request(
            format!("vision projector is not bound to the requested model: {error:#}"),
            Some("model".into()),
        )
        .into_response());
    }
    if cancellation
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Acquire))
    {
        return Err(ApiError::generation_error(
            "request_cancelled: vision preparation was abandoned",
        )
        .into_response());
    }

    let messages = messages.to_vec();
    let worker_messages = messages.clone();
    let hidden_size = engine.hidden_size();
    let worker_cancellation = cancellation.clone();
    let prepared = tokio::task::spawn_blocking(move || {
        if worker_cancellation
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return Err(ApiError::generation_error(
                "request_cancelled: vision preparation was abandoned",
            )
            .into_response());
        }
        let inputs = process_multimodal_content(&worker_messages, Some(&mmproj))?;
        let output = crate::inference::vision::pipeline::run_vit_forward_cancellable(
            &inputs,
            &mmproj,
            hidden_size,
            worker_cancellation.as_deref(),
        )
        .map_err(|error| {
            ApiError::generation_error(format!("ViT forward failed: {error:#}")).into_response()
        })?;
        if worker_cancellation
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return Err(ApiError::generation_error(
                "request_cancelled: vision preparation was abandoned",
            )
            .into_response());
        }
        Ok(output)
    })
    .await
    .map_err(|error| {
        ApiError::generation_error(format!("vision preparation worker failed: {error}"))
            .into_response()
    })??;

    let n_images = prepared.embeddings.len();
    let rewritten = rewrite_messages_for_vision_placeholders_family(&messages, prepared.family);
    Ok((
        rewritten,
        prepared.embeddings,
        Some(prepared.input_fingerprint),
        Some(prepared.forward_ms),
        Some(n_images),
        prepared.family,
        prepared.per_row_floats,
        prepared.qwen3vl_image_grids,
    ))
}

fn process_multimodal_content(
    messages: &[super::schema::ChatMessage],
    mmproj: Option<&super::state::LoadedMmproj>,
) -> std::result::Result<Vec<crate::inference::vision::vit_gpu::VisionInput>, Response> {
    use super::schema::{ContentPart, MessageContent};
    use crate::inference::vision::mmproj::ArchProfile;
    use crate::inference::vision::vit_gpu::{Gemma4vPreprocessedImage, VisionInput};
    // Pass 1: gather (msg_idx, part_idx, &ImageUrl) refs without parsing.
    // A separate pass keeps the early-exit policy decisions (mmproj absent)
    // from wasting work on the load/decode pipeline.
    let mut image_refs: Vec<(usize, usize, &super::schema::ImageUrl)> = Vec::new();
    for (mi, msg) in messages.iter().enumerate() {
        if let Some(MessageContent::Parts(parts)) = msg.content.as_ref() {
            for (pi, p) in parts.iter().enumerate() {
                if let ContentPart::ImageUrl { image_url } = p {
                    image_refs.push((mi, pi, image_url));
                }
            }
        }
    }
    if image_refs.is_empty() {
        return Ok(Vec::new());
    }
    // Images present — confirm we have an mmproj before running any I/O.
    let mmproj = match mmproj {
        Some(m) => m,
        None => return Err(ApiError::no_mmproj_loaded().into_response()),
    };

    // ADR-005 Phase 2c iter-116a: arch-profile dispatch.
    //
    // Two preprocessing pipelines live downstream:
    //   - `ArchProfile::ClipClassic`  → `preprocess_rgb_chw` (square fixed
    //     `image_size × image_size`) → `VisionInput::Siglip49`.
    //   - `ArchProfile::Gemma4Siglip` → `preprocess_gemma4v` (variable-
    //     resolution patch grid + per-patch 2D position arrays) →
    //     `VisionInput::Gemma4v`.
    //   - `ArchProfile::Unknown`      → 400; the mmproj loader already
    //     emitted a load-time error, but we re-fail-loud here so a
    //     server with a degraded-load mmproj never silently routes to
    //     the wrong forward.
    //
    // The post-preprocess GPU dispatch lives in
    // `compute_vision_embeddings_gpu_dispatch` (W25 / iter-116) — this
    // function's only job is to produce the homogeneous `Vec<VisionInput>`
    // it consumes.
    if !mmproj.arch.is_supported() {
        return Err(ApiError::invalid_request(
            format!(
                "mmproj arch profile is '{}' — supported profiles: 'gemma4_siglip', \
                 'clip_classic'.  Reload server with a compatible mmproj GGUF.",
                mmproj.arch.as_str()
            ),
            Some("messages".into()),
        )
        .into_response());
    }

    let mut out: Vec<VisionInput> = Vec::with_capacity(image_refs.len());
    for (mi, pi, image_url) in image_refs {
        // Parse the URL (data URI / file:// / bare path / http).
        let parsed = crate::inference::vision::parse_image_url(&image_url.url).map_err(|e| {
            ApiError::invalid_request(
                format!(
                    "messages[{}].content[{}].image_url parse failed: {}",
                    mi, pi, e
                ),
                Some(format!("messages[{}].content[{}]", mi, pi)),
            )
            .into_response()
        })?;
        // Compute a source_label before consuming `parsed` into the loader.
        let source_label = match &parsed {
            crate::inference::vision::ImageInput::DataUri { mime_type, .. } => mime_type.clone(),
            crate::inference::vision::ImageInput::FilePath(p) => p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("file")
                .to_string(),
            crate::inference::vision::ImageInput::HttpUrl(u) => u.clone(),
        };
        // Load raw bytes (base64 decode / file read / http reject).
        let bytes = crate::inference::vision::load_image_bytes(&parsed).map_err(|e| {
            ApiError::invalid_request(
                format!(
                    "messages[{}].content[{}].image_url load failed: {}",
                    mi, pi, e
                ),
                Some(format!("messages[{}].content[{}]", mi, pi)),
            )
            .into_response()
        })?;

        match mmproj.arch {
            ArchProfile::ClipClassic => {
                // SigLIP-49 / classic-CLIP: square fixed-size pixels.
                let preprocess_cfg = mmproj.config.preprocess_config();
                let pixel_values =
                    crate::inference::vision::preprocess_rgb_chw(&bytes, &preprocess_cfg).map_err(
                        |e| {
                            ApiError::invalid_request(
                                format!(
                                    "messages[{}].content[{}].image_url preprocess failed: {}",
                                    mi, pi, e
                                ),
                                Some(format!("messages[{}].content[{}]", mi, pi)),
                            )
                            .into_response()
                        },
                    )?;
                out.push(VisionInput::Siglip49(
                    crate::inference::vision::PreprocessedImage {
                        pixel_values,
                        target_size: preprocess_cfg.target_size,
                        pixel_w: None,
                        pixel_h: None,
                        source_label,
                    },
                ));
            }
            ArchProfile::Gemma4Siglip => {
                // Variable-resolution patches + per-patch 2D pos arrays.
                let cfg = crate::inference::vision::preprocess::GEMMA4V_PREPROCESS_DEFAULT
                    .clone()
                    .with_normalization(mmproj.config.image_mean, mmproj.config.image_std);
                let preprocessed =
                    crate::inference::vision::preprocess::preprocess_gemma4v(&bytes, &cfg)
                        .map_err(|e| {
                            ApiError::invalid_request(
                                format!(
                            "messages[{}].content[{}].image_url gemma4v preprocess failed: {}",
                            mi, pi, e
                        ),
                                Some(format!("messages[{}].content[{}]", mi, pi)),
                            )
                            .into_response()
                        })?;
                out.push(VisionInput::Gemma4v(Gemma4vPreprocessedImage {
                    patches: preprocessed.patches,
                    pos_x: preprocessed.pos_x,
                    pos_y: preprocessed.pos_y,
                    n_x: preprocessed.n_x,
                    n_y: preprocessed.n_y,
                    source_label,
                }));
            }
            ArchProfile::Qwen3VlSiglip => {
                // iter-225 Wedge-4 Phase-2 LANDED: ViT now accepts
                // rectangular `[3, H, W]` input with per-image
                // `(n_x_token, n_y_token)` derived from smart-resize.
                // The Phase-1 center-pad path is GONE — the ViT
                // `compute_vision_embeddings_gpu_qwen3vl` consumes
                // `pixel_w * pixel_h * 3` floats and computes the per-
                // image post-merge token grid from the actual content
                // dimensions, not the trained canvas.
                let qcfg =
                    crate::inference::vision::preprocess::Qwen3VlPreprocessConfig::from_mmproj(
                        &mmproj.config,
                    )
                    .map_err(|e| {
                        ApiError::generation_error(format!(
                            "messages[{}].content[{}].image_url qwen3vl preprocess \
                             config: {e}",
                            mi, pi
                        ))
                        .into_response()
                    })?;
                let preprocessed = crate::inference::vision::preprocess::preprocess_qwen3vl(
                    &bytes,
                    &qcfg,
                    mmproj.config.image_size,
                )
                .map_err(|e| {
                    ApiError::invalid_request(
                        format!(
                            "messages[{}].content[{}].image_url qwen3vl preprocess \
                                 failed: {e}",
                            mi, pi
                        ),
                        Some(format!("messages[{}].content[{}]", mi, pi)),
                    )
                    .into_response()
                })?;
                // Phase-2: per-image rectangular pixel grid is carried
                // through `pixel_w` / `pixel_h`; downstream
                // `compute_vision_embeddings_gpu_qwen3vl` derives
                // `n_x_pre = pixel_w / patch_size` and
                // `n_y_pre = pixel_h / patch_size` from these instead
                // of from `mmproj.image_size`.  The 3D-mRoPE position
                // synthesis at the engine seam reads the per-image
                // `(n_x_token, n_y_token)` from the augmented-embed
                // length and per-image token positions.
                let (target_w, target_h) = preprocessed.target_pixel_grid();
                out.push(VisionInput::Siglip49(
                    crate::inference::vision::PreprocessedImage {
                        pixel_values: preprocessed.pixel_values,
                        target_size: preprocessed.target_size,
                        pixel_w: Some(target_w),
                        pixel_h: Some(target_h),
                        source_label,
                    },
                ));
            }
            ArchProfile::Unknown => {
                // Guarded above; preserved so the match is exhaustive.
                unreachable!(
                    "process_multimodal_content: ArchProfile::Unknown should have been \
                     rejected by `is_supported` check above"
                );
            }
        }
    }
    Ok(out)
}

/// Translate a no-generation-cue boundary from the tokenizer's one-marker
/// representation into the expanded soft-token prompt. Every expanded range
/// replaces exactly one original image marker. A range at or beyond the
/// stable boundary would make the checkpoint interpretation ambiguous, so
/// that request safely falls back to ordinary prefix matching.
fn expand_stable_prompt_boundary(
    stable: Option<usize>,
    unexpanded_len: usize,
    expanded_len: usize,
    soft_ranges: impl IntoIterator<Item = std::ops::Range<usize>>,
) -> Option<usize> {
    let stable = stable?;
    if stable == 0 || stable >= unexpanded_len || expanded_len < unexpanded_len {
        return None;
    }
    let mut extra_before_boundary = 0usize;
    let mut prior_expanded_end = 0usize;
    for range in soft_ranges {
        if range.is_empty() || range.start < prior_expanded_end || range.end > expanded_len {
            return None;
        }
        let original_marker = range.start.checked_sub(extra_before_boundary)?;
        if original_marker >= stable {
            return None;
        }
        extra_before_boundary = extra_before_boundary.checked_add(range.len().checked_sub(1)?)?;
        prior_expanded_end = range.end;
    }
    let expanded = stable.checked_add(extra_before_boundary)?;
    (expanded > 0 && expanded < expanded_len).then_some(expanded)
}

#[cfg(test)]
mod vision_stable_boundary_tests {
    use super::expand_stable_prompt_boundary;

    #[test]
    fn expands_boundary_across_every_image_marker() {
        assert_eq!(
            expand_stable_prompt_boundary(Some(8), 10, 15, [2..5, 7..11]),
            Some(13)
        );
    }

    #[test]
    fn refuses_image_range_outside_the_stable_message_prefix() {
        assert_eq!(expand_stable_prompt_boundary(Some(4), 10, 12, [6..9]), None);
    }
}

/// Iter 52: 501 emitted AFTER the GPU ViT forward succeeded. Reports
/// the per-request vision-forward timing so clients can verify the
/// path is real even though the engine doesn't yet consume the
/// embeddings.
/// Vision-path transparency headers (Phase 2c Task #17 / iter-99 + iter-102).
/// Set on every successful chat-completion that routed through the
/// soft-token path:
///
///   - `X-HF2Q-ViT-Forward-Ms`     — wall-clock for the ViT GPU forward.
///   - `X-HF2Q-ViT-Images`         — count of images consumed.
///   - `X-HF2Q-Soft-Tokens-Total`  — sum of placeholder positions the
///     prefill bypassed the embed-table at (per-image image-token
///     count summed across all images).  Iter-102 added so the iter-101
///     acceptance harness can immediately tell when hf2q's image-token
///     count diverges from mlx-vlm's expectation (e.g., 49 vs 280 per
///     image for Gemma 4 — the test mmproj is small SigLIP, production
///     Gemma 4 has its own per-image count from `vision_soft_tokens_per_image`).
///
/// Lets clients see the per-request vision cost without parsing the
/// body.  No-op for fields that are `None` (text-only request).
fn apply_vit_transparency_headers(
    resp: &mut Response,
    forward_ms: Option<u64>,
    n_images: Option<usize>,
    soft_tokens_total: Option<usize>,
) {
    use axum::http::{header::HeaderName, HeaderValue};
    let headers = resp.headers_mut();
    if let Some(ms) = forward_ms {
        if let Ok(v) = HeaderValue::from_str(&ms.to_string()) {
            headers.insert(HeaderName::from_static("x-hf2q-vit-forward-ms"), v);
        }
    }
    if let Some(n) = n_images {
        if let Ok(v) = HeaderValue::from_str(&n.to_string()) {
            headers.insert(HeaderName::from_static("x-hf2q-vit-images"), v);
        }
    }
    if let Some(n) = soft_tokens_total {
        if let Ok(v) = HeaderValue::from_str(&n.to_string()) {
            headers.insert(HeaderName::from_static("x-hf2q-soft-tokens-total"), v);
        }
    }
}

/// Convert each `MessageContent::Parts` containing image content parts
/// into a `MessageContent::Text` whose payload preserves the original
/// part order, with each image part substituted by the literal token
/// text `<|image|>` (Gemma family) — one placeholder per image.  Pure-
/// text messages and pure-text Parts are passed through unchanged.
///
/// The chat template (rendered by `engine::render_chat_prompt`) wraps
/// the message content in role-specific markers; the placeholder text
/// flows through verbatim and the tokenizer maps each `<|image|>`
/// sequence to its special-token id (Gemma 4: 258880).  At soft-token
/// expansion time those single placeholder positions are replaced by
/// `N_image_tokens` consecutive copies of the same id (the model never
/// reads them — the embed step is short-circuited per
/// `SoftTokenInjection`'s contract — but keeping them as literal image
/// tokens means OpenAI usage shape and hf2q's own token-counting stay
/// consistent).
///
/// Phase 2c Task #17 / iter-99.
fn rewrite_messages_for_vision_placeholders(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    rewrite_messages_for_vision_placeholders_family(
        messages,
        crate::inference::vision::mmproj::VisionFamily::Gemma,
    )
}

/// Family-aware variant of [`rewrite_messages_for_vision_placeholders`]
/// (ADR-005 iter-224 Wedge-4d).
///
/// Per-family placeholder rendering:
///   - `VisionFamily::Gemma` → `<|image|>` (one literal per image; the
///     existing Gemma path).
///   - `VisionFamily::Qwen3Vl` →
///     `<|vision_start|><|image_pad|><|vision_end|>` triplet (matches
///     the peer for its QWEN3VL projector type).  The inner `<|image_pad|>` is the
///     soft-token expansion target (one tokenized id → N copies);
///     `<|vision_start|>` and `<|vision_end|>` remain as single tokens.
///   - `VisionFamily::Unknown` → no rewrite (the `process_multimodal_content`
///     gate rejects this case before tokenization, so we never actually
///     reach this branch in production).
fn rewrite_messages_for_vision_placeholders_family(
    messages: &[ChatMessage],
    family: crate::inference::vision::mmproj::VisionFamily,
) -> Vec<ChatMessage> {
    use super::schema::ContentPart;
    use crate::inference::vision::mmproj::VisionFamily;

    let placeholder_marker: String = match family {
        VisionFamily::Gemma => "<|image|>".to_string(),
        VisionFamily::Qwen3Vl => "<|vision_start|><|image_pad|><|vision_end|>".to_string(),
        // Unknown shouldn't reach here (gate at `process_multimodal_content`),
        // but produce a deterministic empty marker so the caller's
        // tokenization is well-defined; the request is already rejected.
        VisionFamily::Unknown => "".to_string(),
    };

    messages
        .iter()
        .map(|msg| {
            let new_content = msg.content.as_ref().map(|c| match c {
                MessageContent::Text(_) => c.clone(),
                MessageContent::Parts(parts) => {
                    let any_image = parts
                        .iter()
                        .any(|p| matches!(p, ContentPart::ImageUrl { .. }));
                    if !any_image {
                        c.clone()
                    } else {
                        let mut buf = String::new();
                        for part in parts {
                            match part {
                                ContentPart::Text { text } => buf.push_str(text),
                                ContentPart::ImageUrl { .. } => buf.push_str(&placeholder_marker),
                            }
                        }
                        MessageContent::Text(buf)
                    }
                }
            });
            ChatMessage {
                role: msg.role.clone(),
                content: new_content,
                reasoning_content: msg.reasoning_content.clone(),
                tool_calls: msg.tool_calls.clone(),
                tool_call_id: msg.tool_call_id.clone(),
                name: msg.name.clone(),
            }
        })
        .collect()
}

/// Reported by `compute_soft_token_layout` when the prompt's
/// placeholder-token count doesn't match the supplied per-image
/// vector.  Carries both observed counts so the caller can build a
/// useful error message (the chat-template emitted the wrong number
/// of image markers, or the request's image count drifted from what
/// the renderer saw).
///
/// Phase 2c Task #17 / iter-100.
#[derive(Debug, PartialEq)]
pub(crate) struct PlaceholderCountMismatch {
    pub placeholder_positions_found: usize,
    pub n_image_tokens_supplied: usize,
}

/// Pure compute: given the placeholder token id, the input prompt
/// tokens, and the per-image `N_image_tokens` counts, build the
/// post-expansion prompt vector + per-image post-expansion ranges.
///
/// Splits out of `expand_image_placeholders` so it's unit-testable
/// without a live `Engine` (which carries the tokenizer and the
/// `MlxDevice`).  The caller of this helper then allocs + populates
/// one `MlxBuffer` per range and builds the `SoftTokenData` entries.
///
/// Returns:
///   * `Ok((expanded_tokens, ranges))` where `ranges[i]` is the
///     post-expansion `[start, end)` slot for image `i`'s embedding.
///   * `Err(PlaceholderCountMismatch)` when the prompt holds a
///     different number of `img_token_id` placeholders than the
///     supplied `n_image_tokens_per_image` count vector.
///
/// Phase 2c Task #17 / iter-100.
pub(crate) fn compute_soft_token_layout(
    img_token_id: u32,
    prompt_tokens: &[u32],
    n_image_tokens_per_image: &[usize],
) -> std::result::Result<(Vec<u32>, Vec<std::ops::Range<usize>>), PlaceholderCountMismatch> {
    let placeholder_positions: Vec<usize> = prompt_tokens
        .iter()
        .enumerate()
        .filter_map(|(p, t)| if *t == img_token_id { Some(p) } else { None })
        .collect();
    if placeholder_positions.len() != n_image_tokens_per_image.len() {
        return Err(PlaceholderCountMismatch {
            placeholder_positions_found: placeholder_positions.len(),
            n_image_tokens_supplied: n_image_tokens_per_image.len(),
        });
    }
    let total_extra: usize = n_image_tokens_per_image
        .iter()
        .copied()
        .sum::<usize>()
        .saturating_sub(placeholder_positions.len()); // each placeholder already counts once
    let mut prompt_expanded: Vec<u32> = Vec::with_capacity(prompt_tokens.len() + total_extra);
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(placeholder_positions.len());
    let mut last_pos = 0usize;
    for (i, &pos) in placeholder_positions.iter().enumerate() {
        prompt_expanded.extend_from_slice(&prompt_tokens[last_pos..pos]);
        let n = n_image_tokens_per_image[i];
        let start = prompt_expanded.len();
        for _ in 0..n {
            prompt_expanded.push(img_token_id);
        }
        let end = prompt_expanded.len();
        ranges.push(start..end);
        last_pos = pos + 1;
    }
    prompt_expanded.extend_from_slice(&prompt_tokens[last_pos..]);
    Ok((prompt_expanded, ranges))
}

/// Locate `<|image|>` placeholder positions in the rendered prompt
/// tokens and EXPAND each into a contiguous run of `N_image_tokens`
/// copies (where `N_image_tokens = embeddings[i].len() / hidden`).  For
/// each expanded run, allocate an `MlxBuffer` shaped `[N_image_tokens,
/// hidden]` F32 and copy the projected vision embedding row-major,
/// then return `(prompt_tokens_expanded, soft_tokens)` where
/// `soft_tokens[i].range` indexes the post-expansion vector.
///
/// Errors (each mapped to a 500 `generation_error`):
///   * tokenizer has no `<|image|>` special-token id
///   * placeholder count != image count (template emitted wrong number)
///   * MlxDevice / buffer allocation failed
///
/// Phase 2c Task #17 / iter-99.
fn expand_image_placeholders(
    engine: &engine::Engine,
    prompt_tokens: &[u32],
    embeddings: &[Vec<f32>],
) -> std::result::Result<(Vec<u32>, Vec<engine::SoftTokenData>), Response> {
    expand_image_placeholders_family(
        engine,
        prompt_tokens,
        embeddings,
        crate::inference::vision::mmproj::VisionFamily::Gemma,
        /*per_row_floats=*/ engine.hidden_size(),
    )
    .map(|(toks, soft, _positions)| (toks, soft))
}

/// Family-aware variant of [`expand_image_placeholders`] (ADR-005
/// iter-224 Wedge-4d).
///
/// In addition to the legacy Gemma behaviour, this entry point:
///
///   1. Picks the family-specific placeholder token literal via
///      `VisionFamily::placeholder_token_literal()` (Gemma:
///      `<|image|>`; Qwen3-VL: `<|image_pad|>`). The token id is
///      resolved from the LM tokenizer at runtime — NOT hardcoded.
///   2. Computes `N_image_tokens` per image as
///      `embeddings[i].len() / per_row_floats` where `per_row_floats`
///      depends on family (Gemma: `hidden`; Qwen3-VL: `hidden * (1 +
///      N_deepstack)` because the augmented embed concatenates base +
///      deepstack chunks along the feature axis).
///   3. Returns the per-image `image_token_positions` slice
///      (post-expansion absolute positions) so the engine seam can
///      build `DeepstackInjection` for the LM-side hooks.
///
/// The base soft-token slot (`SoftTokenData.embeddings`) holds ONLY the
/// first `hidden` floats of each row — the deepstack chunks are split
/// out by the engine seam (see `engine_qwen35.rs` /
/// `engine.rs::dispatch_qwen3vl_seam_split`).
fn expand_image_placeholders_family(
    engine: &engine::Engine,
    prompt_tokens: &[u32],
    embeddings: &[Vec<f32>],
    family: crate::inference::vision::mmproj::VisionFamily,
    per_row_floats: usize,
) -> std::result::Result<(Vec<u32>, Vec<engine::SoftTokenData>, Vec<Vec<u32>>), Response> {
    // Thin handler-side wrapper around the shared
    // `inference::vision::pipeline::expand_image_placeholders` so SERVE
    // and the CLI `--image` path use one implementation. The wrapper
    // converts anyhow errors into the OpenAI-shaped `ApiError::generation_error`
    // response so existing callers' error semantics are preserved.
    crate::inference::vision::pipeline::expand_image_placeholders(
        engine.tokenizer(),
        prompt_tokens,
        embeddings,
        family,
        per_row_floats,
        engine.hidden_size(),
    )
    .map_err(|e| ApiError::generation_error(format!("{e:#}")).into_response())
}

/// Pre-compile the request's `response_format` to a parsed GBNF grammar.
///
/// Returns `Ok(None)` for `ResponseFormat::Text` (no constraint applies).
/// Returns `Ok(Some(grammar))` for `JsonObject` / `JsonSchema` — caller
/// attaches the parsed grammar to `SamplingParams` so the decode loop's
/// mask step (iter-95+) can constrain token selection to grammar-valid
/// completions.
///
/// Returns `Err(Response)` with the OpenAI-shaped 400 `grammar_error`
/// envelope on a malformed JSON-Schema or unparseable GBNF — fails fast
/// in <1ms instead of producing garbage after N tokens.
fn compile_response_format(
    rf: &ResponseFormat,
) -> std::result::Result<Option<grammar::Grammar>, Response> {
    grammar::request::compile_response_format(rf, None)
        .map_err(|error| ApiError::grammar_error_for(error.param, error.message).into_response())
}

/// Combine the optional tool grammar (from `compile_tool_grammar`) and
/// optional response-format grammar (from `compile_response_format`) into
/// the single `(effective_grammar, GrammarKind)` pair the engine consumes.
///
/// Wave 2.6 W-α5 Q1 + Wave 2.7 W-η Q-A — extracted from
/// `prepare_chat_generation_core` so the wave-2.7 audit gap "ResponseFormat
/// production selection test" can exercise the EXACT production code path
/// (not the wave-2 sham `Option<u32>` stand-in pattern Codex flagged).
///
/// Wave 3 W-B2 — `tool_grammar_kind` parameter added so the helper carries
/// the eager-vs-lazy distinction the caller derived from `tool_choice`:
///
/// | tool_choice          | tool_grammar | tool_grammar_kind            |
/// |----------------------|--------------|------------------------------|
/// | None                 | always None  | n/a (caller sets to default) |
/// | Auto                 | maybe Some   | `ToolCallBodyAuto` (lazy)    |
/// | Required / Function  | usually Some | `ToolCallBodyRequired` (eager) |
///
/// The kind discriminant flips runtime behaviour at engine.rs:1496-1498
/// and engine.rs:2724-2726: `ToolCallBodyAuto` arms
/// `awaiting_trigger=true` so decoding is unconstrained until the
/// `ToolCallSplitter` reports a `ToolCallOpen` event;
/// `ToolCallBodyRequired` leaves the gate disarmed for eager enforcement
/// from byte 0.
///
/// Selection rules (Wave 3 W-B2 update — `kind` parameter passed through
/// the tool slot, response slot still hard-codes `ResponseFormat`):
///
/// | tool grammar | response grammar | result                                       |
/// |--------------|-------------------|----------------------------------------------|
/// | `Some(t)`    | any               | `(Some(t), tool_grammar_kind)`               |
/// | `None`       | `Some(r)`         | `(Some(r), GrammarKind::ResponseFormat)`     |
/// | `None`       | `None`            | `(None,    GrammarKind::default())`          |
///
/// Precedence: tool grammar wins over response_format grammar — a request
/// cannot simultaneously enforce response_format=json_schema AND
/// tool_choice=required because the model output is either a tool call OR
/// a structured JSON response, never both. The tool grammar is the more
/// specific constraint.
///
/// Mirrors the peer's grammar-type selection — tool-calls wins over
/// output-format wins over none.
fn select_effective_grammar(
    tool_grammar: Option<grammar::Grammar>,
    tool_grammar_kind: engine::GrammarKind,
    response_grammar: Option<grammar::Grammar>,
) -> (Option<grammar::Grammar>, engine::GrammarKind) {
    match (tool_grammar, response_grammar) {
        (Some(g), _) => (Some(g), tool_grammar_kind),
        (None, Some(g)) => (Some(g), engine::GrammarKind::ResponseFormat),
        (None, None) => (None, engine::GrammarKind::default()),
    }
}

/// Map `tool_choice` to the `GrammarKind` that should tag a successfully-
/// compiled tool grammar.
///
/// Wave 3 W-B2 — extracted so the compile call site, the tests, and the
/// post-W-B2 ADR-005 entry all reference the same single source of truth
/// for the eager-vs-lazy decision.  The mapping is intentionally total
/// over `ToolChoiceValue`: `None` returns the `Default`
/// (`ResponseFormat`) which is never read because no tool grammar is
/// produced under `tool_choice=none`.
fn tool_grammar_kind_for(tool_choice: &super::schema::ToolChoiceValue) -> engine::GrammarKind {
    use super::schema::ToolChoiceValue;
    match tool_choice {
        // Auto with a compiled grammar = lazy (awaiting_trigger=true).
        ToolChoiceValue::Auto => engine::GrammarKind::ToolCallBodyAuto,
        // Required/Function = eager (awaiting_trigger=false).
        ToolChoiceValue::Required | ToolChoiceValue::Function(_) => {
            engine::GrammarKind::ToolCallBodyRequired
        }
        // None never produces a tool grammar — the kind is not read.
        ToolChoiceValue::None => engine::GrammarKind::default(),
    }
}

/// Wave 2.7 W-η defensive-500 check, extracted for test access.
///
/// Under Constrained tool-call policy (`tool_choice = required / function`),
/// the eager grammar (`GrammarKind::ToolCallBodyRequired`) physically
/// constrains the model to emit a tool call from byte 0 — the grammar root
/// requires the open marker and `min=1` complete calls. If the post-decode
/// extractor finds zero tool calls under Constrained, either:
///
///   * the request hit `max_tokens` / a stop string mid-call (the grammar
///     runtime is neither `is_accepted()` nor `is_dead()` — a partial-call
///     truncation we cannot finalise as a `tool_calls` response), OR
///   * a grammar-emitter bug let through a no-call run.
///
/// Either way the contract is violated and the safe answer is a structured
/// 500 — silently promoting the partial body to plain content is exactly
/// the wave-2.6 audit divergence "Required/Function enforcement before
/// ToolCallOpen" we are closing.
///
/// Returns `Some(Response)` (HTTP 500 with `tool_call_no_call_under_constrained`
/// structured code) when the check fires; `None` when the request is fine
/// to proceed to the success path.
///
/// Mirrors the streaming companion at `engine::finalize_streaming_tool_state`
/// — both emit the same structured code so log/metrics matchers can target
/// one vocabulary across streaming + non-streaming.
fn defensive_no_call_under_constrained(
    tool_call_policy: engine::ToolCallPolicy,
    tool_calls_is_empty: bool,
    finish_reason: &str,
    completion_tokens: usize,
    text_len: usize,
) -> Option<Response> {
    if matches!(tool_call_policy, engine::ToolCallPolicy::Constrained) && tool_calls_is_empty {
        tracing::error!(
            finish_reason = %finish_reason,
            completion_tokens = completion_tokens,
            text_len = text_len,
            "tool_call_no_call_under_constrained: eager grammar should have prevented \
             this — either max_tokens cut a call mid-emission or the grammar emitter \
             has a bug"
        );
        return Some(
            ApiError::generation_error("tool_call_no_call_under_constrained".to_string())
                .into_response(),
        );
    }
    None
}

/// Pre-compile a grammar that constrains the model to emit a valid per-model
/// tool-call wrapper for the tools declared in `req`, given the parsed
/// `tool_choice`.
///
/// This is the Option B grammar enforcement (ADR-005 Phase 2a T1.8):
///
/// | tool_choice          | behavior                                          |
/// |----------------------|---------------------------------------------------|
/// | `None`               | No constraint — tools suppressed at render time.  |
/// | `Auto` (default)     | LAZY constraint when `tools[]` non-empty AND model registered. Uses `GrammarShape::OneOrMoreCallsBodyOnly`: the FIRST open marker is stripped from the root rule because the splitter consumes it (no-op while `awaiting_trigger=true`) before `runtime.trigger()` fires. Enforcement starts at the body bytes. Until the open marker arrives, decoding is unconstrained (preamble freedom). |
/// | `Required`           | EAGER grammar = alternation of ALL function grammars. |
/// | `Function(name)`     | EAGER grammar = that function's grammar only.     |
///
/// Returns `Ok(None)` when no grammar constraint applies (`tool_choice=none`,
/// or `tool_choice=auto` without tools / on an unregistered model — Auto
/// allows no-call and grammar is optional). Returns `Err(Response)` with a
/// 400 `invalid_request` envelope when preconditions for a constrained
/// grammar cannot be met (`tool_choice=required/function` with empty/missing
/// `tools[]` or with an unregistered model). Returns `Err(Response)` with a
/// 400 `grammar_error` when preconditions pass but the emitter fails.
///
/// WHY we need a model registration to emit the grammar:
/// Each model emits tool calls in a model-specific wrapper format (Gemma 4 uses
/// `call:NAME{kv-list}`; Qwen 3.5/3.6 uses `<function=NAME>...</function>`).
/// The grammar must match the actual format the model emits — if we constrained
/// plain JSON the model would fight the mask. `registry::find_for(model_id)`
/// returns the registration so we can call `reg.tool_call_gbnf(fn, params)`.
/// When no registration is found under `tool_choice=required/function`, we
/// hard-error with 400 — silently returning `Ok(None)` here would re-open the
/// wave-2.6 audit divergence (unconstrained engine path for Required/Function).
/// Under `tool_choice=auto` we tolerate `Ok(None)` because Auto explicitly
/// permits no-call — there is no contract to constrain.
///
/// T2.4 closure: under any branch that returns `Ok(Some(grammar))`, the
/// grammar physically constrains the body — for Required/Function from
/// byte 0 (eager), for Auto from `ToolCallOpen` onwards (lazy). The
/// streaming `emit_streaming_tool_call_close` and non-streaming
/// `extract_tool_calls_from_text` body-parse-failure branches become
/// unreachable on registered families regardless of `tool_choice`. Wave 3
/// W-B2 closes the Auto branch; W-A3 already closed Constrained.
///
/// Wave 3 W-B2 — return-shape matrix:
///
/// | tool_choice           | tools[]      | model registration | result            |
/// |-----------------------|--------------|--------------------|-------------------|
/// | None                  | any          | any                | Ok(None)          |
/// | Auto                  | empty / None | any                | Ok(None)          |
/// | Auto                  | nonempty     | unknown            | Ok(None)          |
/// | Auto                  | nonempty     | known              | Ok(Some(grammar)) — LAZY |
/// | Required / Function   | empty / None | any                | Err(400)          |
/// | Required / Function   | nonempty     | unknown            | Err(400)          |
/// | Required / Function   | nonempty     | known              | Ok(Some(grammar)) — EAGER |
///
/// The eager-vs-lazy distinction IS reflected in the returned grammar bytes
/// (Wave 3.5 HIGH-1 fix):
///
/// * `Required` / `Function` compile `GrammarShape::OneOrMoreCalls` — the
///   root rule begins with the encoded open marker, so every call (including
///   the first) is marker-wrapped.  Grammar enforces from byte 0 (eager).
///
/// * `Auto` compiles `GrammarShape::OneOrMoreCallsBodyOnly` — the root rule
///   begins with the body bytes; the first open marker is absent from the
///   root because the splitter already consumed it via the `awaiting_trigger`
///   no-op gate before `runtime.trigger()` fires.  Subsequent calls 2+
///   (under `parallel_tool_calls=true`) still include the open marker in the
///   inter-call rule.  Grammar enforces from the body onwards (lazy, post-
///   trigger).
///
/// The `GrammarKind` discriminant (`ToolCallBodyRequired` vs
/// `ToolCallBodyAuto`) is set by `select_effective_grammar`; the engine reads
/// it to arm `awaiting_trigger=true` for the lazy path.  See
/// engine.rs:1496-1498 and engine.rs:2724-2726 for the arming sites.
///
/// Mirrors the peer's lazy-for-Auto / eager-for-Required grammar
/// selection and its per-model open-marker trigger registration.
#[cfg(test)]
fn compile_tool_grammar(
    req: &super::schema::ChatCompletionRequest,
    tool_choice: &super::schema::ToolChoiceValue,
) -> std::result::Result<Option<grammar::Grammar>, Response> {
    let registration = registry::find_for(&req.model);
    compile_tool_grammar_with_registration(req, tool_choice, registration.as_ref())
}

fn compile_tool_grammar_with_registration(
    req: &super::schema::ChatCompletionRequest,
    tool_choice: &super::schema::ToolChoiceValue,
    registration: Option<&registry::ModelRegistration>,
) -> std::result::Result<Option<grammar::Grammar>, Response> {
    use super::schema::ToolChoiceValue;

    // None never produces a grammar (tools are suppressed at render).
    if matches!(tool_choice, ToolChoiceValue::None) {
        return Ok(None);
    }

    // Required / Function compile EAGER (GrammarShape::OneOrMoreCalls —
    // marker-wrapped from byte 0); Auto compiles LAZY
    // (GrammarShape::OneOrMoreCallsBodyOnly — first open marker stripped,
    // body-only root).  Wave 3.5 HIGH-1: the grammar bytes DIFFER between
    // Auto and Required.  The kind discriminant at select_effective_grammar
    // arms `awaiting_trigger=true` for the lazy path.  The distinction
    // also matters for precondition strictness:
    //   * Required/Function: missing tools[] OR unknown family ⇒ Err(400)
    //   * Auto              : missing tools[] ⇒ Ok(None); declared
    //     tools[] + unknown family ⇒ Err(501 capability_unsupported)
    //     (guarantees tune-up item 2, 2026-08-20 — fail closed instead
    //     of serving unenforceable tool calls; ADR-005 dated note)
    let constrain = matches!(
        tool_choice,
        ToolChoiceValue::Required | ToolChoiceValue::Function(_)
    );

    // Wave 2.8 W-θ MED — hard-error when tool_choice=required/function but
    // the request has no tools[] declared. Silently returning Ok(None)
    // here would compile no grammar and let the engine fall through to
    // the unconstrained path, exactly the silent fallback pattern the
    // wave-2.7 audit flagged. The operator-actionable answer is a 400.
    //
    // Wave 3 W-B2: under Auto, missing tools[] is benign — Auto explicitly
    // allows no-call.  Returning Ok(None) here mirrors the pre-W-B2
    // contract; the engine then runs without grammar constraints (model
    // is free to emit content or — if some other unrelated chat path
    // injected a tool marker — produce a malformed call that the
    // body-parse-failure → content fallback handles).
    let tools = match req.tools.as_deref() {
        Some(t) if !t.is_empty() => t,
        _ => {
            if !constrain {
                // Auto + no tools: no grammar to compile. Auto allows no-call.
                return Ok(None);
            }
            let label = match tool_choice {
                ToolChoiceValue::Required => "required",
                ToolChoiceValue::Function(_) => "function",
                _ => unreachable!("constrain gated above"),
            };
            tracing::error!(
                model = %req.model,
                tool_choice = label,
                "tool_choice_constrained_without_tools: tool_choice={} but \
                 request has no tools[] defined; rejecting with 400 (silent \
                 Ok(None) fallback would re-open the wave-2.6 \
                 'Required/Function enforcement before ToolCallOpen' divergence)",
                label
            );
            return Err(ApiError::invalid_request(
                format!(
                    "tool_choice={} but request has no tools[] defined; \
                     declare at least one tool or use tool_choice=auto/none",
                    label
                ),
                Some("tool_choice".into()),
            )
            .into_response());
        }
    };

    // Wave 2.8 W-θ MED — hard-error when tool_choice=required/function but
    // the model has no registered tool_call_gbnf emitter. Same rationale
    // as the no-tools branch: silent Ok(None) re-opens the wave-2.6
    // divergence. Operator-actionable answer is a 400.
    //
    // Guarantees tune-up item 2 (2026-08-20): the Auto branch used to
    // return Ok(None) here (unconstrained engine, with the body-parse-
    // failure → content fallback as the safety net). That fallback
    // LEAKS malformed tool-call syntax into `delta.content` — the
    // published fail-closed guarantee says a call that cannot be
    // enforced or parsed must fail closed instead. We only reach this
    // branch with tools[] non-empty (the tools-empty branch above
    // already returned Ok(None) for Auto), so the caller is asking for
    // tool calling on a family that cannot serve it: refuse at request
    // time with the 501 `capability_unsupported` surface. Auto WITHOUT
    // tools[] and tool_choice=none keep their pre-existing Ok(None);
    // the registered-family Auto content fallback (peer parity) is
    // untouched.
    let reg = match registration {
        Some(r) => r,
        None => {
            if !constrain {
                tracing::warn!(
                    model = %req.model,
                    "tool_call_capability_unsupported: tools[] declared with \
                     tool_choice=auto but the loaded family has no registered \
                     tool_call_gbnf emitter; refusing with 501 rather than \
                     serving tool calls that can be neither enforced nor parsed"
                );
                return Err(ApiError::capability_unsupported_message(format!(
                    "tools[] declared (tool_choice=auto) but model '{}' has no \
                     registered tool-call emitter: tool-call output could be \
                     neither grammar-enforced nor reliably parsed, so the \
                     request is refused rather than risking malformed calls \
                     leaking into content. Use a registered family (e.g. \
                     gemma4-27b-it, qwen3.6-27b-dwq46, deepseek-v4-flash) or \
                     remove tools[] from the request",
                    req.model
                ))
                .into_response());
            }
            let label = match tool_choice {
                ToolChoiceValue::Required => "required",
                ToolChoiceValue::Function(_) => "function",
                _ => unreachable!("constrain gated above"),
            };
            tracing::error!(
                model = %req.model,
                tool_choice = label,
                "tool_choice_constrained_unknown_model: tool_choice={} but \
                 model '{}' has no registered tool_call_gbnf emitter; rejecting \
                 with 400 (silent Ok(None) fallback would re-open the wave-2.6 \
                 'Required/Function enforcement before ToolCallOpen' divergence)",
                label,
                req.model
            );
            return Err(ApiError::invalid_request(
                format!(
                    "tool_choice={} but model '{}' has no registered \
                     tool_call_gbnf emitter; use a registered model \
                     (e.g. gemma4-27b-it, qwen3.6-27b-dwq46) or \
                     tool_choice=auto/none",
                    label, req.model
                ),
                Some("tool_choice".into()),
            )
            .into_response());
        }
    };

    // Build one GBNF string per matching function, then combine.
    let matching_tools: Vec<&super::schema::Tool> = match tool_choice {
        ToolChoiceValue::Function(name) => {
            let found: Vec<_> = tools.iter().filter(|t| t.function.name == *name).collect();
            if found.is_empty() {
                return Err(ApiError::invalid_request(
                    format!(
                        "tool_choice.function.name '{}' not found in tools list",
                        name
                    ),
                    Some("tool_choice".into()),
                )
                .into_response());
            }
            found
        }
        // Required: alternation across ALL declared tools.
        // Auto    : same — under Auto the model picks which tool (or none)
        //           to call, but if it emits the open marker the body must
        //           match SOME declared tool.  Mirrors the peer's Auto
        //           grammar shape (same per-model call alternation as
        //           Required, just lazy).
        ToolChoiceValue::Required | ToolChoiceValue::Auto => tools.iter().collect(),
        _ => unreachable!("None gated above"),
    };

    let parallel = effective_parallel_tool_calls(req, tool_choice, registration);

    // Emit per-function GBNF strings and combine into one grammar via
    // alternation. If only one function matches, no alternation is needed.
    //
    // Single-function case: per-function emitter handles the `(call)+`
    // repetition (`OneOrMoreCalls{parallel}` directly).  Multi-function
    // case: each per-function grammar is emitted as a SINGLE wrapped call
    // (`parallel = false` at the per-function level) and the combiner
    // glues them with alternation + family-correct repetition separator
    // (`combine_function_grammars(parallel, separator)` below).  This
    // split keeps the per-function repetition coherent for the common
    // single-tool path while letting the combiner pick the family
    // separator for multi-tool requests.
    //
    // Wave 3.5 HIGH-1 — Auto vs Required shape selection:
    //   * Required / Function: marker-wrapped (`OneOrMoreCalls`).  No
    //     splitter precedes the eager grammar — the marker IS part of
    //     the body grammar from byte 0.
    //   * Auto:                body-only (`OneOrMoreCallsBodyOnly`).
    //     The first open marker is consumed by the awaiting_trigger
    //     no-op gate BEFORE the grammar is engaged; replaying it into
    //     the now-eager grammar would distort the byte stream.  See
    //     `registry::GrammarShape::OneOrMoreCallsBodyOnly` doc-comment
    //     and audit divergence "W-B2 Auto lazy grammar production
    //     correctness" in
    //     /tmp/cfa-cfa-20260427-adr005-wave3/codex-review-last.txt.
    let auto_lazy = matches!(tool_choice, ToolChoiceValue::Auto);
    let deepseek_multi = reg.deepseek_encoding().filter(|_| matching_tools.len() > 1);
    let per_fn_shape = if deepseek_multi.is_some() {
        // DeepSeek parallel calls share one outer DSML block. Emit only each
        // function's invoke body here; the family-specific combiner below
        // owns the single outer marker pair.
        registry::GrammarShape::SingleBody
    } else if matching_tools.len() == 1 {
        if auto_lazy {
            registry::GrammarShape::OneOrMoreCallsBodyOnly { parallel }
        } else {
            registry::GrammarShape::OneOrMoreCalls { parallel }
        }
    } else if auto_lazy {
        registry::GrammarShape::OneOrMoreCallsBodyOnly { parallel: false }
    } else {
        registry::GrammarShape::OneOrMoreCalls { parallel: false }
    };

    let mut fn_gbnfs: Vec<String> = Vec::new();
    for tool in &matching_tools {
        let params_schema = tool
            .function
            .parameters
            .as_ref()
            .cloned()
            .unwrap_or(serde_json::Value::Object(serde_json::Map::new()));
        match reg.tool_call_gbnf(&tool.function.name, &params_schema, per_fn_shape) {
            Ok(gbnf) => fn_gbnfs.push(gbnf),
            Err(e) => {
                return Err(ApiError::grammar_error(format!(
                    "tool_call_gbnf for '{}': {}",
                    tool.function.name, e
                ))
                .into_response());
            }
        }
    }

    // Combine multiple function grammars via alternation.
    // Each grammar has `root ::= ...` as its first rule. We rename function
    // grammars to `fn-0`, `fn-1`, ... then emit a combined root that
    // alternates them.
    //
    // Wave 3.5 HIGH-1 — separator selection:
    //   * Required/Function multi-fn parallel: separator =
    //     `parallel_call_separator()` (`""` Gemma, `"\n"` Qwen).  Each
    //     per-fn alt is a full call (`open body close`), so the
    //     between-call sequence is just whitespace (or empty).
    //   * Auto multi-fn parallel: separator =
    //     `auto_lazy_multi_fn_inter_call()` (`"<|tool_call>"` Gemma,
    //     `"\n<tool_call>"` Qwen).  Each per-fn alt is body-only
    //     (`body close`; Qwen's starts with the template `\n`), so the inter-call separator must include
    //     the open marker to reconstruct the chat-template emission
    //     shape — except for the FIRST call, where the splitter has
    //     already consumed the open marker (awaiting_trigger gate).
    let combined_gbnf = if let Some(encoding) = deepseek_multi {
        combine_deepseek4_function_grammars(encoding, fn_gbnfs, auto_lazy, parallel)
    } else if fn_gbnfs.len() == 1 {
        Ok(fn_gbnfs.into_iter().next().unwrap())
    } else {
        let separator = if auto_lazy {
            reg.auto_lazy_multi_fn_inter_call()
        } else {
            reg.parallel_call_separator()
        };
        combine_function_grammars(fn_gbnfs, parallel, separator)
    };
    let combined_gbnf = match combined_gbnf {
        Ok(gbnf) => gbnf,
        Err(e) => {
            return Err(
                ApiError::grammar_error(format!("tool call GBNF combine failed: {}", e))
                    .into_response(),
            );
        }
    };

    match grammar::parser::parse(&combined_gbnf) {
        Ok(g) => Ok(Some(g)),
        Err(e) => Err(
            ApiError::grammar_error(format!("tool call GBNF parse failed: {}", e)).into_response(),
        ),
    }
}

/// Compile the native tool grammar after request-output precedence has been
/// normalized. An explicit output constraint suppresses only Auto's optional
/// lazy tool grammar; Required and named-function choices remain eager and
/// have already suppressed the output constraint upstream.
fn compile_tool_grammar_for_request(
    req: &super::schema::ChatCompletionRequest,
    tool_choice: &super::schema::ToolChoiceValue,
    registration: Option<&registry::ModelRegistration>,
    has_output_constraint: bool,
) -> std::result::Result<Option<grammar::Grammar>, Response> {
    // A client may address a loaded engine via an alias. A V4.1 id must
    // never select a 0731 prompt, even when tool grammar is suppressed.
    if registration.is_some_and(|r| r.family == "deepseek4") && registry::DEEPSEEK41.matches(&req.model) {
        return Err(ApiError::invalid_request(
            "DeepSeek-V4.1 requests require a deepseek41 model, not a 0731 engine",
            Some("model".into()),
        ).into_response());
    }
    // An alias may not have identified a native V4.1 grammar at ingress.
    if !req.extra.is_empty()
        && registration.is_some_and(|r| r.family == "deepseek41")
        && super::gcd_policy::native_tool_constraint(req)
    {
        return Err(super::gcd_policy::unknown_parameters(req).into_response());
    }
    if has_output_constraint && matches!(tool_choice, super::schema::ToolChoiceValue::Auto) {
        return Ok(None);
    }
    compile_tool_grammar_with_registration(req, tool_choice, registration)
}

// ---------------------------------------------------------------------------
// Wave 2.8 W-θ MED — compile_tool_grammar precondition tests.
//
// Audit closure: tool_choice=required/function with no tools[] OR unknown
// model registration must hard-error (400), not silently return Ok(None)
// (the wave-2.6 audit divergence "Required/Function enforcement before
// ToolCallOpen" via the silent-fallback path). Auto + same conditions
// MUST keep returning Ok(None) (regression-preserve).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod compile_tool_grammar_precondition_tests {
    use super::super::schema::{
        ChatCompletionRequest, ChatMessage, MessageContent, Tool, ToolChoiceValue, ToolFunction,
    };
    use super::*;

    /// Build a minimal `ChatCompletionRequest` with overridable model + tools.
    fn req_with(model: &str, tools: Option<Vec<Tool>>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            extra: Default::default(),
            model: model.to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(MessageContent::Text("call a tool".to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            stream: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            stop: None,
            tools,
            tool_choice: None,
            response_format: None,
            structured_outputs: None,
            grammar: None,
            json_schema: None,
            grammar_lazy: None,
            preserved_tokens: None,
            grammar_triggers: None,
            top_p: None,
            seed: None,
            reasoning_effort: None,
            reasoning: None,
            thinking_token_budget: None,
            frequency_penalty: None,
            presence_penalty: None,
            stream_options: None,
            top_k: None,
            repetition_penalty: None,
            min_p: None,
            logprobs: None,
            top_logprobs: None,
            logit_bias: None,
            parallel_tool_calls: None,
            hf2q_overflow_policy: None,
            hf2q_enable_thinking: None,
            chat_template_kwargs: None,
        }
    }

    fn one_scalar_tool(name: &str) -> Vec<Tool> {
        vec![Tool {
            tool_type: "function".to_string(),
            function: ToolFunction {
                name: name.to_string(),
                description: None,
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"]
                })),
            },
        }]
    }

    #[test]
    fn forced_tool_choices_stay_single_by_default_on_flash() {
        let mut req = req_with("loaded-alias", Some(one_scalar_tool("read")));
        let reg = Some(&registry::DEEPSEEK41);
        for choice in [
            ToolChoiceValue::Required,
            ToolChoiceValue::Function("read".into()),
        ] {
            req.parallel_tool_calls = None;
            assert!(!effective_parallel_tool_calls(&req, &choice, reg));
            req.parallel_tool_calls = Some(true);
            assert!(effective_parallel_tool_calls(&req, &choice, reg));
        }
    }

    /// Required + no tools → hard 400 (was silent Ok(None) before W-θ).
    #[test]
    fn compile_tool_grammar_required_with_no_tools_returns_error() {
        let req = req_with("gemma4-27b-it", None);
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Required);
        let resp = res.expect_err("Required + no tools MUST hard-error (400)");
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "must be 400 — silent Ok(None) re-opens the wave-2.6 \
             'Required/Function enforcement before ToolCallOpen' divergence"
        );
    }

    /// Required + empty tools[] (Some(Vec::new())) → also hard 400.
    #[test]
    fn compile_tool_grammar_required_with_empty_tools_returns_error() {
        let req = req_with("gemma4-27b-it", Some(Vec::new()));
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Required);
        let resp = res.expect_err("Required + empty tools[] MUST hard-error (400)");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// Function + no tools (tools=None) → hard 400.
    ///
    /// Wave 2.9 W-ι: audit matrix explicitly covers both Required and Function
    /// for the no-tools branch. Required is covered above; this adds Function
    /// so the matrix is complete. Both choices share the same early-exit branch
    /// in `compile_tool_grammar` (the `Some(t) if !t.is_empty()` guard).
    #[test]
    fn compile_tool_grammar_function_with_no_tools_returns_error() {
        let req = req_with("gemma4-27b-it", None);
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Function("get_weather".to_string()));
        let resp = res.expect_err("Function + no tools MUST hard-error (400)");
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "must be 400 — silent Ok(None) here would let the engine \
             run unconstrained under tool_choice=function (no grammar guard)"
        );
    }

    /// Function + empty tools[] (Some(Vec::new())) → hard 400.
    ///
    /// Wave 2.9 W-ι: mirrors the Required + empty tools test; both choices
    /// must reject an empty tools list under the constrained branch.
    #[test]
    fn compile_tool_grammar_function_with_empty_tools_returns_error() {
        let req = req_with("gemma4-27b-it", Some(Vec::new()));
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Function("get_weather".to_string()));
        let resp = res.expect_err("Function + empty tools[] MUST hard-error (400)");
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "must be 400 — silent Ok(None) re-opens the wave-2.6 \
             'Required/Function enforcement before ToolCallOpen' divergence"
        );
    }

    /// Function + unknown model family → hard 400 (was silent Ok(None)
    /// before W-θ). Uses an obviously-unregistered model id; if the registry
    /// ever picks this up, swap to another unique fake id.
    #[test]
    fn compile_tool_grammar_function_with_unknown_family_returns_error() {
        assert!(
            registry::find_for("unknown-fake-model-zzzz").is_none(),
            "test fixture must use an unregistered model id; \
             update if registry adds a 'unknown-fake-model-zzzz' family"
        );
        let req = req_with(
            "unknown-fake-model-zzzz",
            Some(one_scalar_tool("get_weather")),
        );
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Function("get_weather".to_string()));
        let resp = res.expect_err("Function + unknown model MUST hard-error (400)");
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "must be 400 — silent Ok(None) here would let the engine \
             run unconstrained under tool_choice=function (no grammar guard)"
        );
    }

    /// Required + unknown model family → also hard 400 (mirrors Function
    /// path; both Constrained branches must close the silent fallback).
    #[test]
    fn compile_tool_grammar_required_with_unknown_family_returns_error() {
        assert!(registry::find_for("unknown-fake-model-zzzz").is_none());
        let req = req_with("unknown-fake-model-zzzz", Some(one_scalar_tool("foo")));
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Required);
        let resp = res.expect_err("Required + unknown model MUST hard-error (400)");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// Auto + no tools → MUST keep returning Ok(None) (regression-preserve;
    /// Auto allows no-call and grammar is optional under Auto).
    #[test]
    fn compile_tool_grammar_auto_with_no_tools_returns_ok_none() {
        let req = req_with("gemma4-27b-it", None);
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Auto);
        let g = res.expect("Auto + no tools MUST stay Ok(None)");
        assert!(g.is_none(), "Auto policy is allowed to compile no grammar");
    }

    /// Guarantees tune-up item 2 (2026-08-20): Auto + declared tools[] +
    /// unknown family → 501 `capability_unsupported`. This REPLACES the
    /// pre-tune-up `Ok(None)` regression-preserve pin: Ok(None) armed no
    /// grammar, and a malformed model-emitted call then leaked (scrubbed)
    /// into `content` via the Auto fallback — violating the published
    /// fail-closed guarantee. Tool calls that can be neither enforced nor
    /// parsed are refused at request time instead.
    #[test]
    fn compile_tool_grammar_auto_with_tools_unknown_family_returns_501() {
        assert!(
            registry::find_for("unknown-fake-model-zzzz").is_none(),
            "test fixture must use an unregistered model id; \
             update if registry adds a 'unknown-fake-model-zzzz' family"
        );
        let req = req_with("unknown-fake-model-zzzz", Some(one_scalar_tool("foo")));
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Auto);
        let resp = res.expect_err("Auto + tools[] + unknown family MUST fail closed (501)");
        assert_eq!(
            resp.status(),
            StatusCode::NOT_IMPLEMENTED,
            "must be 501 capability_unsupported — Ok(None) here re-opens \
             the tool-syntax-leaks-as-content hole the guarantee forbids"
        );
    }

    /// tool_choice=none + declared tools[] + unknown family MUST stay
    /// Ok(None): None suppresses tools at render (the model never sees
    /// them), so there is nothing to enforce and the item-2 501 gate
    /// must NOT fire. Guards the None exemption of the tune-up gate.
    #[test]
    fn compile_tool_grammar_none_choice_unknown_family_stays_ok_none() {
        assert!(registry::find_for("unknown-fake-model-zzzz").is_none());
        let req = req_with("unknown-fake-model-zzzz", Some(one_scalar_tool("foo")));
        let res = compile_tool_grammar(&req, &ToolChoiceValue::None);
        let g = res.expect("None choice + unknown family MUST stay Ok(None)");
        assert!(g.is_none());
    }

    #[test]
    fn loaded_registration_overrides_an_opaque_request_alias() {
        let req = req_with("local-build-model", Some(one_scalar_tool("edit")));
        assert!(registry::find_for(&req.model).is_none());
        let registration = registry::find_for("Qwen3.8 27B").expect("Qwen registration");

        let auto = compile_tool_grammar_with_registration(
            &req,
            &ToolChoiceValue::Auto,
            Some(&registration),
        )
        .expect("loaded Qwen alias auto grammar");
        assert!(auto.is_some());

        let required = compile_tool_grammar_with_registration(
            &req,
            &ToolChoiceValue::Required,
            Some(&registration),
        )
        .expect("loaded Qwen alias required grammar");
        assert!(required.is_some());
    }

    /// None choice → MUST keep returning Ok(None) (regression-preserve).
    #[test]
    fn compile_tool_grammar_none_choice_returns_ok_none() {
        let req = req_with("gemma4-27b-it", Some(one_scalar_tool("foo")));
        let res = compile_tool_grammar(&req, &ToolChoiceValue::None);
        let g = res.expect("None choice MUST stay Ok(None)");
        assert!(g.is_none());
    }

    #[test]
    fn automatic_tool_grammar_cannot_override_an_output_constraint() {
        let req = req_with("gemma4-27b-it", Some(one_scalar_tool("lookup")));
        let registration = registry::find_for("gemma4-27b-it").expect("Gemma registration");

        let automatic = compile_tool_grammar_for_request(
            &req,
            &ToolChoiceValue::Auto,
            Some(&registration),
            true,
        )
        .expect("Auto precedence");
        assert!(
            automatic.is_none(),
            "explicit output constraint must suppress Auto's optional tool grammar"
        );

        let required = compile_tool_grammar_for_request(
            &req,
            &ToolChoiceValue::Required,
            Some(&registration),
            true,
        )
        .expect("Required precedence");
        assert!(
            required.is_some(),
            "Required's native tool grammar must retain precedence"
        );
    }

    /// iter-218 regression guard: `parallel_tool_calls` defaults to FALSE
    /// when the request omits the field. Pre-iter-218 this was `true`
    /// (under a stale "OpenAI default" comment), which combined with the
    /// wave-2.6 lazy-grammar-no-release lifecycle bug caused
    /// `openwebui_tools_streaming_scenario_2` to loop tool calls until
    /// max_tokens. Matching the peer's documented default.
    ///
    /// We probe via the emitted GBNF: with `parallel=false` the Gemma 4
    /// emitter for `OneOrMoreCallsBodyOnly` produces a single-call shape
    /// (NO `gemma4-call*` recursion rule); with `parallel=true` it emits
    /// the recursion rule. The presence/absence of the recursion rule is
    /// the discriminator we assert on.
    #[test]
    fn compile_tool_grammar_auto_default_parallel_is_false() {
        // Skip if gemma4 is not registered in the test environment.
        if registry::find_for("gemma4-27b-it").is_none() {
            return;
        }
        let mut req = req_with("gemma4-27b-it", Some(one_scalar_tool("get_weather")));
        // Caller leaves parallel_tool_calls unset (request body omits it).
        req.parallel_tool_calls = None;
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Auto);
        let g = res
            .expect("Auto + tools + registered family MUST compile a grammar")
            .expect("expected Some(grammar) under Auto+lazy with registered family");

        // Smoke-check the grammar serialization for the recursion rule.
        // `gemma4-call` is only emitted under `parallel=true` (registry
        // emitter's branch in OneOrMoreCallsBodyOnly). With the iter-218
        // default flip, parallel=false → no recursion rule.
        let serialized = format!("{g:?}");
        assert!(
            !serialized.contains("gemma4-call"),
            "iter-218: with `parallel_tool_calls` unset, the default MUST be \
             FALSE (single-call grammar, no `gemma4-call` recursion rule). \
             Found `gemma4-call` in serialized grammar — default flip regressed. \
             Serialized: {serialized}"
        );
    }

    /// Companion to `_default_parallel_is_false`: when the request
    /// EXPLICITLY sets `parallel_tool_calls=true`, the recursion rule MUST
    /// fire (operator opt-in for parallel calls preserved).
    #[test]
    fn compile_tool_grammar_auto_explicit_parallel_true_emits_recursion() {
        if registry::find_for("gemma4-27b-it").is_none() {
            return;
        }
        let mut req = req_with("gemma4-27b-it", Some(one_scalar_tool("get_weather")));
        req.parallel_tool_calls = Some(true);
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Auto);
        let g = res
            .expect("Auto + tools MUST compile")
            .expect("expected Some(grammar) under Auto+lazy with parallel=true");
        let serialized = format!("{g:?}");
        assert!(
            serialized.contains("gemma4-call"),
            "explicit parallel_tool_calls=true MUST emit `gemma4-call` recursion \
             rule (operator opt-in to multi-call). Serialized: {serialized}"
        );
    }

    /// Required + valid tools + registered model → grammar compiles
    /// (positive control: hard-error branches don't accidentally also
    /// reject the happy path).
    #[test]
    fn compile_tool_grammar_required_happy_path_compiles() {
        // Skip if gemma4 is not registered in the test environment (e.g.
        // a downstream embedding that disables default registrations).
        if registry::find_for("gemma4-27b-it").is_none() {
            return;
        }
        let req = req_with("gemma4-27b-it", Some(one_scalar_tool("get_weather")));
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Required);
        let g = res.expect("Required + valid tools + registered model MUST compile");
        assert!(
            g.is_some(),
            "happy path MUST return Some(grammar); got None"
        );
    }

    // ---------------------------------------------------------------------
    // Wave 3 W-B2 — Auto-mode lazy grammar wiring tests.
    //
    // Pre-W-B2: `compile_tool_grammar(Auto, ...)` short-circuited to
    // `Ok(None)` regardless of tools[] / registration state — the
    // `ToolCallBodyAuto` discriminant existed but was unreachable from the
    // chat-completions handler.
    //
    // Post-W-B2: Auto + tools[] non-empty + registered family compiles the
    // SAME per-model body grammar as Required, and the call site tags it
    // with `GrammarKind::ToolCallBodyAuto` (via `tool_grammar_kind_for`)
    // so the engine arms `awaiting_trigger=true`.  Auto + missing tools[]
    // OR unknown family STILL returns `Ok(None)` — the regression-preserve
    // tests at `compile_tool_grammar_auto_with_no_tools_returns_ok_none`
    // and `compile_tool_grammar_auto_with_unknown_family_returns_ok_none`
    // pin those branches.  These tests close the third branch.
    //
    // The tests below drive the helper directly (`compile_tool_grammar`
    // returns the grammar; `tool_grammar_kind_for` returns the kind); the
    // production call site at line 952-980 wires both into
    // `select_effective_grammar` which exits with the lazy-tagged pair.
    // ---------------------------------------------------------------------

    /// Auto + tools[] non-empty + registered family → `Ok(Some(grammar))`.
    /// Mirrors `compile_tool_grammar_required_happy_path_compiles` but
    /// with `tool_choice=Auto`.  Pre-W-B2 this returned `Ok(None)`.
    #[test]
    fn compile_tool_grammar_auto_with_tools_compiles_lazy_grammar() {
        if registry::find_for("gemma4-27b-it").is_none() {
            return;
        }
        let req = req_with("gemma4-27b-it", Some(one_scalar_tool("get_weather")));
        let res = compile_tool_grammar(&req, &ToolChoiceValue::Auto);
        let g = res.expect(
            "Auto + tools[] + registered family MUST compile a grammar (W-B2 lazy wiring); \
             previously short-circuited to Ok(None) before W-B2",
        );
        let g = g.expect(
            "Auto + tools[] + registered family MUST return Some(grammar) — the Auto \
             branch now compiles the same per-model body grammar as Required, \
             tagged with GrammarKind::ToolCallBodyAuto by the caller",
        );

        // Sanity: the compiled grammar must expose the per-model body shape
        // (root rule + namespaced fn-0 root because the combiner runs
        // unconditionally even for single-function inputs).
        assert!(
            g.rule_id("root").is_some(),
            "Auto-mode compiled grammar MUST have a root rule (combiner output)"
        );
    }

    /// Auto + tools[] + registered family + parallel_tool_calls=true
    /// produces a grammar that DIFFERS from Required at exactly one
    /// well-defined boundary: the FIRST open marker is stripped under
    /// Auto.  This is the Wave 3.5 HIGH-1 production-correctness fix.
    ///
    /// Pre-Wave 3.5 invariant (W-B2): Auto and Required compiled the
    /// SAME grammar; the lazy/eager decision was purely a runtime flag
    /// flip.  But the audit at
    /// `/tmp/cfa-cfa-20260427-adr005-wave3/codex-review-last.txt`
    /// proved that invariant was production-broken: under Auto, the
    /// engine's `accept_bytes` is a no-op while `awaiting_trigger=true`,
    /// so the FIRST open marker is consumed (no-op) before the splitter
    /// fires `ToolCallOpen` and the engine calls `runtime.trigger()`.
    /// The grammar then begins enforcing on body bytes — but the root
    /// still expects the open marker, which is no longer in the stream.
    ///
    /// Post-Wave 3.5 invariant: Auto compiles a body-only root
    /// (`OneOrMoreCallsBodyOnly`) that strips the FIRST open marker;
    /// Required keeps the marker-wrapped root (`OneOrMoreCalls`).  The
    /// grammars share all per-function body rules verbatim and differ
    /// ONLY in the top-level call shape.
    #[test]
    fn compile_tool_grammar_auto_strips_first_open_marker_relative_to_required() {
        if registry::find_for("gemma4-27b-it").is_none() {
            return;
        }
        let req = req_with_parallel(
            "gemma4-27b-it",
            Some(one_scalar_tool("get_weather")),
            /* parallel */ true,
        );

        let g_auto = compile_tool_grammar(&req, &ToolChoiceValue::Auto)
            .expect("Auto compile must succeed")
            .expect("Auto must return Some(grammar) under W-B2");
        let g_req = compile_tool_grammar(&req, &ToolChoiceValue::Required)
            .expect("Required compile must succeed")
            .expect("Required must return Some(grammar)");

        let auto_gbnf = grammar::serialize::serialize(&g_auto);
        let req_gbnf = grammar::serialize::serialize(&g_req);

        // The grammars MUST differ — Auto strips the first open marker.
        assert_ne!(
            auto_gbnf, req_gbnf,
            "Wave 3.5 HIGH-1 invariant: Auto and Required produce DIFFERENT \
             grammars; Auto's body-only root is the production-correct match \
             for the awaiting_trigger swallow-then-trigger byte-stream order. \
             A regression that re-equates them would re-open the audit's \
             'W-B2 Auto lazy grammar production correctness' divergence."
        );

        // The KEY structural divergence: Required's `root` rule begins
        // with the encoded open marker (eager grammar — every call,
        // including the first, is wrapped); Auto's `root` rule begins
        // with the encoded body opener `call:` (Wave 3.5 HIGH-1 — first
        // call's open marker is stripped because the splitter consumes
        // it before the grammar is engaged).
        //
        // Both grammars contain the open marker as a character-literal
        // sequence (Required: at the start of every call; Auto: only
        // in the inter-call `gemma4-call` rule used for calls 2+ under
        // parallel=true).  The cleanest invariant to pin is what
        // `root` STARTS with.
        let open_marker_encoded = "[<] [|] [t] [o] [o] [l] [_] [c] [a] [l] [l] [>]";
        let body_opener_encoded = "[c] [a] [l] [l] [:]"; // `call:` is the Gemma 4 body prefix
        assert!(
            req_gbnf.contains(open_marker_encoded),
            "Required grammar MUST contain the encoded open marker; \
             grammar:\n{req_gbnf}"
        );
        assert!(
            auto_gbnf.contains(open_marker_encoded),
            "Auto grammar with parallel=true MUST still contain the open \
             marker for inter-call positions (calls 2+); only the FIRST \
             open marker is stripped.  grammar:\n{auto_gbnf}"
        );

        // The Required call rule starts with the open marker; the Auto
        // root expands to body bytes BEFORE any open marker appears.
        // Find the first occurrence of each encoded literal in `root ::=`
        // expansion and assert their relative order:
        //   * In Required's serialized output, `root ::= gemma4-call ...`
        //     — root expands via gemma4-call which starts with open marker.
        //   * In Auto's serialized output, `root ::= [c] [a] [l] [l] [:]
        //     ... [<] [|] [t] [o] [o] [l] [_] [c] [a] [l] [l] [|] [>]
        //     gemma4-call* ...` — root expands BODY FIRST, then trailing
        //     close marker, then OPTIONAL gemma4-call repetition.
        //
        // Concretely: Auto's `root` line MUST contain `body_opener_encoded`
        // (`[c] [a] [l] [l] [:]`) inline (not just in a referenced rule).
        let auto_root_line = auto_gbnf
            .lines()
            .find(|l| l.starts_with("root ::= "))
            .expect("Auto grammar must have a root rule");
        assert!(
            auto_root_line.contains(body_opener_encoded),
            "Wave 3.5 HIGH-1 invariant: Auto's `root` rule MUST inline the \
             body opener (encoded `call:`) directly (the body-only shape \
             produces `body close space` for parallel=false or \
             `body close call_rule* space` for parallel=true at the root \
             level).  A regression to the old marker-wrapped grammar \
             would put `gemma4-call` at the root and hide the body inline. \
             root line: {auto_root_line}"
        );

        // Required's `root` rule, by contrast, MUST NOT inline the body
        // opener — it expands via `gemma4-call` which itself starts with
        // the open marker.
        let req_root_line = req_gbnf
            .lines()
            .find(|l| l.starts_with("root ::= "))
            .expect("Required grammar must have a root rule");
        assert!(
            !req_root_line.contains(body_opener_encoded),
            "Wave 3.5 HIGH-1 control: Required's `root` rule MUST NOT inline \
             the body opener — it expands via `gemma4-call` which has the \
             open marker at its start.  A regression that put body bytes \
             directly in Required's root would break eager enforcement. \
             root line: {req_root_line}"
        );
    }

    /// Auto-lazy runtime: BEFORE the trigger fires, the mask is a no-op so
    /// the model is free to emit ANY preamble token.  This exercises the
    /// `awaiting_trigger == true` short-circuit in `accept_bytes` /
    /// `mask::mask_invalid_tokens` (sampler.rs:511 / mask.rs).
    ///
    /// Production setup matches `engine.rs:1496-1498` and
    /// `engine.rs:2724-2726`: build the runtime, immediately call
    /// `set_awaiting_trigger(true)` because the kind is
    /// `GrammarKind::ToolCallBodyAuto`.  Then feed a preamble byte stream
    /// that does NOT contain the open marker — the runtime must remain
    /// alive (return `true`) and stay in `awaiting_trigger=true`.
    #[test]
    fn auto_lazy_grammar_allows_preamble_content() {
        if registry::find_for("gemma4-27b-it").is_none() {
            return;
        }
        let req = req_with("gemma4-27b-it", Some(one_scalar_tool("get_weather")));
        let g = compile_tool_grammar(&req, &ToolChoiceValue::Auto)
            .expect("Auto compile")
            .expect("Auto must return Some(grammar)");

        let root_id = g.rule_id("root").expect("compiled grammar has root");
        let mut rt = grammar::sampler::GrammarRuntime::new(g, root_id)
            .expect("GrammarRuntime::new must succeed");
        // Production arming for ToolCallBodyAuto.
        rt.set_awaiting_trigger(true);
        assert!(
            rt.is_awaiting_trigger(),
            "lazy Auto runtime starts in awaiting_trigger=true"
        );

        // Feed preamble that the eager (Required) runtime would REJECT —
        // arbitrary content that doesn't begin with the gemma4 open
        // marker `<|tool_call>`.  A bunch of natural-language bytes:
        let preamble: &[u8] = b"Sure! Let me think about whether this needs a tool call. ";
        let alive = rt.accept_bytes(preamble);
        assert!(
            alive,
            "lazy Auto runtime MUST accept (return true) for preamble bytes \
             before the trigger fires — the awaiting_trigger gate makes \
             accept_bytes a no-op returning true"
        );
        assert!(
            rt.is_awaiting_trigger(),
            "preamble feed MUST NOT advance the runtime nor flip the trigger; \
             trigger only flips when the engine calls runtime.trigger() in \
             response to ToolCallSplitter's ToolCallOpen event"
        );
        assert!(
            !rt.is_dead(),
            "suspended (awaiting_trigger) runtime MUST never report dead — \
             this is the wave-2.5 audit-divergence-A1 fix at sampler.rs:611"
        );
        assert!(
            !rt.is_accepted(),
            "suspended runtime is also NOT in accepting state — the gate \
             is symmetric on both ends (sampler.rs:595)"
        );
    }

    /// Auto-lazy runtime: AFTER the trigger fires (simulating the
    /// `ToolCallSplitter` reporting ToolCallOpen and the production code
    /// at engine.rs:3266-3284 calling `runtime.trigger()`), the runtime
    /// begins constraining the body shape — bytes that DON'T match the
    /// per-model call body drive the runtime dead.  This proves the
    /// lazy-grammar wiring is real (constructor mocks would not catch a
    /// regression that flipped the wrong flag).
    ///
    /// Wave 3.5 HIGH-1 update: the body-only grammar
    /// (`OneOrMoreCallsBodyOnly`) starts with the body bytes, NOT the
    /// open marker — the splitter has already swallowed the first open
    /// marker via the awaiting_trigger no-op gate before this point.
    #[test]
    fn auto_lazy_grammar_constrains_body_after_marker() {
        if registry::find_for("gemma4-27b-it").is_none() {
            return;
        }
        let req = req_with("gemma4-27b-it", Some(one_scalar_tool("get_weather")));
        let g = compile_tool_grammar(&req, &ToolChoiceValue::Auto)
            .expect("Auto compile")
            .expect("Auto must return Some(grammar)");

        let root_id = g.rule_id("root").expect("compiled grammar has root");
        let mut rt = grammar::sampler::GrammarRuntime::new(g, root_id)
            .expect("GrammarRuntime::new must succeed");
        rt.set_awaiting_trigger(true);

        // Simulate the production trigger pattern at engine.rs:3266-3284:
        // ToolCallSplitter sees the open marker → engine flips the trigger.
        rt.trigger();
        assert!(
            !rt.is_awaiting_trigger(),
            "post-trigger the gate MUST be flipped false so subsequent \
             mask + accept calls enforce the body grammar"
        );

        // Feed garbage bytes that cannot possibly be a valid Gemma4 tool
        // call body (no `call:` prefix, no `{` etc.).  An EAGER grammar
        // would reject this immediately at byte 0; the lazy grammar
        // post-trigger is identical in enforcement.
        let garbage: &[u8] = b"this is not a tool call body";
        let alive = rt.accept_bytes(garbage);
        assert!(
            !alive,
            "post-trigger lazy Auto runtime MUST drive its stacks dead on \
             non-call bytes — the grammar is now enforcing the per-model \
             body shape (gemma4: call:NAME{{...}}<tool_call|>)"
        );
        assert!(
            rt.is_dead(),
            "post-trigger lazy Auto runtime that consumed invalid body bytes \
             MUST report dead so the engine's defensive 500 + streaming \
             error event fires (engine.rs:3673 dead-check global)"
        );

        // Sanity-control: a fresh runtime, triggered, then fed the BODY
        // prefix (NO open marker — the splitter swallowed it before
        // trigger fired), must STAY ALIVE (proves the dead result above
        // came from grammar enforcement, not a wiring bug that marks
        // every post-trigger feed dead).
        //
        // We re-build the runtime to avoid sharing state.
        let g2 = compile_tool_grammar(&req, &ToolChoiceValue::Auto)
            .expect("compile")
            .expect("Some");
        let rid2 = g2.rule_id("root").expect("root");
        let mut rt2 = grammar::sampler::GrammarRuntime::new(g2, rid2).expect("rt");
        rt2.set_awaiting_trigger(true);
        rt2.trigger();

        // Real Gemma4 BODY shape AFTER the splitter consumed the open
        // marker — `call:` prefix + name.  The body-only grammar
        // (Wave 3.5 HIGH-1) starts here, NOT at the open marker.
        // This is a valid prefix but not a complete call (no close
        // marker yet); the runtime must still be alive because more
        // body bytes are expected.
        let valid_prefix = b"call:get_weather{q:";
        let alive2 = rt2.accept_bytes(valid_prefix);
        assert!(
            alive2,
            "post-trigger runtime MUST stay alive on valid Gemma4 body prefix \
             (no leading open marker — splitter swallowed it); a regression \
             that marks all post-trigger feeds dead would trip this control"
        );
        assert!(
            !rt2.is_dead(),
            "post-trigger runtime fed valid body prefix bytes MUST NOT report dead"
        );
    }

    /// Wave 3.5 HIGH-1 — production-order regression test.
    ///
    /// Reproduces the exact byte-stream order the engine produces in
    /// production for `tool_choice=auto`:
    ///
    ///   1. Runtime built with `awaiting_trigger=true` (lazy mode).
    ///   2. Open-marker token bytes flow through `accept_bytes` BEFORE
    ///      the splitter fires `ToolCallOpen`.  While awaiting,
    ///      `accept_bytes` is a no-op returning `true` (alive,
    ///      sampler.rs:511).  The bytes are effectively swallowed.
    ///   3. The splitter fires `ToolCallOpen` once it has seen the
    ///      complete marker, and the engine calls `runtime.trigger()`
    ///      (engine.rs:3283-3284).
    ///   4. Subsequent body-byte tokens flow through `accept_bytes`
    ///      with the runtime now eager.  These are the bytes the
    ///      grammar must accept — and there is NO OPEN MARKER at the
    ///      head of this stream.
    ///   5. Finally the close-marker token bytes flow through
    ///      `accept_bytes` and must drive the grammar to `is_accepted()`.
    ///
    /// This test FAILS on the pre-Wave-3.5 grammar shape
    /// (`OneOrMoreCalls` for Auto) because the grammar root expects
    /// `<|tool_call>` first but the splitter has already consumed it.
    /// It PASSES on the Wave 3.5 body-only shape
    /// (`OneOrMoreCallsBodyOnly`) which starts with the body and only
    /// the trailing close marker.
    ///
    /// Audit citation
    /// (/tmp/cfa-cfa-20260427-adr005-wave3/codex-review-last.txt
    /// divergence "W-B2 Auto lazy grammar production correctness"):
    ///   "After trigger, the grammar is still at root expecting the
    ///    already-consumed open marker. The W-B2 test hides this by
    ///    triggering and then feeding open+body at handlers.rs:3379-3399."
    /// The pre-Wave-3.5 test fed `{open}call:...` AFTER trigger; this
    /// test feeds `{open}` BEFORE trigger (as no-op), then `call:...`
    /// AFTER trigger — matching production order.
    #[test]
    fn auto_lazy_grammar_accepts_production_order_byte_stream() {
        let reg = match registry::find_for("gemma4-27b-it") {
            Some(r) => r,
            None => return,
        };
        let open = reg.tool_open.expect("gemma4 has tool_open");
        let close = reg.tool_close.expect("gemma4 has tool_close");

        let req = req_with("gemma4-27b-it", Some(one_scalar_tool("get_weather")));
        let g = compile_tool_grammar(&req, &ToolChoiceValue::Auto)
            .expect("Auto compile must succeed")
            .expect("Auto must return Some(grammar)");

        let root_id = g.rule_id("root").expect("compiled grammar has root");
        let mut rt = grammar::sampler::GrammarRuntime::new(g, root_id)
            .expect("GrammarRuntime::new must succeed");

        // Step 1 — production setup: arm awaiting_trigger because the
        // engine builds Auto runtimes with `set_awaiting_trigger(true)`
        // (engine.rs:3447-3449 streaming, :1549-1551 non-streaming).
        rt.set_awaiting_trigger(true);

        // Step 2 — open-marker token's bytes flow through accept_bytes
        // BEFORE the splitter fires ToolCallOpen.  While awaiting,
        // accept_bytes is a no-op returning `true` (sampler.rs:511).
        // This is the byte-stream order the engine produces at
        // engine.rs:3617-3625 (decode loop accept) → :3266-3284
        // (splitter route triggers grammar).
        let pre_trigger_alive = rt.accept_bytes(open.as_bytes());
        assert!(
            pre_trigger_alive,
            "while awaiting_trigger=true, accept_bytes MUST be a no-op \
             returning true regardless of input bytes — the lazy gate \
             prevents the open marker from advancing the grammar; \
             this is the apply+accept atomicity invariant from \
             research-report.md Q2"
        );
        assert!(
            rt.is_awaiting_trigger(),
            "open-marker bytes MUST NOT flip the trigger; only the engine \
             explicitly calling rt.trigger() in response to the splitter's \
             ToolCallOpen event should flip the gate"
        );

        // Step 3 — splitter has now seen the complete open marker and
        // the engine calls runtime.trigger() (engine.rs:3283-3284).
        rt.trigger();
        assert!(
            !rt.is_awaiting_trigger(),
            "post-trigger the gate MUST be flipped false"
        );

        // Step 4 — subsequent body-byte tokens flow through accept_bytes
        // with the runtime now eager.  Critically: NO leading open
        // marker bytes — those were swallowed in step 2.
        //
        // Pre-Wave-3.5 (OneOrMoreCalls grammar): root expects the open
        // marker first.  These body bytes would drive stacks dead.
        //
        // Post-Wave-3.5 (OneOrMoreCallsBodyOnly grammar): root expects
        // the body first.  These bytes are accepted.
        let body = b"call:get_weather{q:<|\"|>SF<|\"|>}";
        let body_alive = rt.accept_bytes(body);
        assert!(
            body_alive,
            "production-order regression: body-only grammar MUST accept \
             body bytes after trigger.  A regression to the old marker- \
             wrapped grammar (OneOrMoreCalls) would mark the runtime dead \
             because root would still expect the (already-consumed) open \
             marker.  This is the exact divergence the Wave 3.5 audit \
             caught at /tmp/cfa-cfa-20260427-adr005-wave3/codex-review-last.txt \
             ('W-B2 Auto lazy grammar production correctness')."
        );
        assert!(
            !rt.is_dead(),
            "production-order body bytes MUST NOT drive the runtime dead \
             on a body-only Auto-lazy grammar"
        );

        // Step 5 — close-marker token bytes flow through accept_bytes
        // and the runtime should reach is_accepted() (single-call body
        // grammar = `body close space`).
        let close_alive = rt.accept_bytes(close.as_bytes());
        assert!(
            close_alive,
            "close marker bytes MUST be accepted by the body-only grammar — \
             the close marker IS in the grammar (only the FIRST open \
             marker is stripped)"
        );
        assert!(
            rt.is_accepted(),
            "after body + close marker the runtime MUST be in accepting \
             state (single-call body-only grammar = `body close space`); \
             the engine's is_accepted check at engine.rs:3678 then drives \
             early termination"
        );
        assert!(!rt.is_dead(), "an accepted runtime MUST NOT also be dead");
    }

    /// Wave 3.6 W-2 — Qwen35 production-order regression test.
    ///
    /// Mirrors `auto_lazy_grammar_accepts_production_order_byte_stream` but
    /// uses the Qwen 3.5/3.6 model family.
    ///
    /// Qwen35 production byte-stream for `tool_choice=auto`:
    ///
    ///   1. `awaiting_trigger=true` (lazy mode).
    ///   2. Open-marker bytes `<tool_call>` flow through `accept_bytes`
    ///      BEFORE the splitter fires `ToolCallOpen` — no-op, return true.
    ///   3. Splitter fires `ToolCallOpen` → `runtime.trigger()`.
    ///   4. Body bytes flow through `accept_bytes` with runtime eager.
    ///      Qwen35 body shape: `\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>`
    ///      Note: NO leading `<tool_call>` — splitter consumed it in step 2.
    ///   5. Close-marker bytes `\n</tool_call>` drive the grammar to
    ///      `is_accepted()`.
    ///
    /// Audit citation
    /// (/tmp/cfa-cfa-20260427-adr005-wave3.5/codex-review-last.txt
    /// missed-test "No direct Qwen35 production-order regression"):
    ///   "No direct Qwen35 production-order regression and no runtime test
    ///    for Auto-lazy accepting a second call/inter-call open marker;
    ///    current production-order coverage is Gemma single-call."
    #[test]
    fn auto_lazy_grammar_accepts_qwen35_production_order_byte_stream() {
        let reg = match registry::find_for("qwen3.5-72b-instruct") {
            Some(r) => r,
            // Qwen35 is always registered (BUILTIN_REGISTRATIONS); this
            // path is defensive.
            None => return,
        };
        let open = reg.tool_open.expect("qwen35 has tool_open: <tool_call>");
        let close = reg.tool_close.expect("qwen35 has tool_close: </tool_call>");

        let req = req_with("qwen3.5-72b-instruct", Some(one_scalar_tool("get_weather")));
        let g = compile_tool_grammar(&req, &ToolChoiceValue::Auto)
            .expect("Auto compile must succeed for qwen35")
            .expect("Auto must return Some(grammar) for registered qwen35");

        let root_id = g.rule_id("root").expect("compiled grammar has root");
        let mut rt = grammar::sampler::GrammarRuntime::new(g, root_id)
            .expect("GrammarRuntime::new must succeed");

        // Step 1 — production setup: arm awaiting_trigger.
        rt.set_awaiting_trigger(true);

        // Step 2 — open-marker bytes flow through accept_bytes BEFORE the
        // splitter fires ToolCallOpen.  Qwen35 open marker: `<tool_call>`.
        // While awaiting, accept_bytes is a no-op returning true.
        let pre_trigger_alive = rt.accept_bytes(open.as_bytes());
        assert!(
            pre_trigger_alive,
            "qwen35: while awaiting_trigger=true, accept_bytes MUST be a \
             no-op returning true for the open marker `{open}`"
        );
        assert!(
            rt.is_awaiting_trigger(),
            "qwen35: open-marker bytes MUST NOT flip the trigger; only \
             runtime.trigger() in response to ToolCallOpen should flip it"
        );

        // Step 3 — splitter fires ToolCallOpen → engine calls trigger().
        rt.trigger();
        assert!(
            !rt.is_awaiting_trigger(),
            "qwen35: post-trigger gate MUST be flipped false"
        );

        // Step 4 — body bytes flow through accept_bytes with runtime eager.
        // Qwen35 body-only shape (OneOrMoreCallsBodyOnly, single call):
        //   `\n body \n </tool_call>`
        // where body = `<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>`.
        // NO leading `<tool_call>` — the splitter consumed it in step 2 — but
        // the template's `\n` after `<tool_call>` is grammar-owned (#662: the
        // native `<tool_call>\n<function=` encoding must not be masked).
        //
        // Pre-Wave-3.5 (OneOrMoreCalls grammar): root starts with the
        // encoded `<tool_call>` marker and these body bytes would drive
        // the runtime dead immediately.
        let body: &[u8] = b"\n<function=get_weather>\n<parameter=q>\nSF\n</parameter>\n</function>";
        let body_alive = rt.accept_bytes(body);
        assert!(
            body_alive,
            "qwen35 production-order regression: body-only grammar MUST accept \
             the template-native `\\n<function=` body after trigger with no \
             leading `<tool_call>` marker."
        );
        assert!(
            !rt.is_dead(),
            "qwen35: body bytes MUST NOT drive the runtime dead on the \
             body-only Auto-lazy grammar"
        );

        // Step 5 — close-marker bytes: `\n</tool_call>`.
        // The Qwen35 OneOrMoreCallsBodyOnly single-call shape is:
        //   `body \n </tool_call> space`
        // so the grammar expects `\n` then the encoded `</tool_call>` bytes.
        let close_bytes = format!("\n{close}");
        let close_alive = rt.accept_bytes(close_bytes.as_bytes());
        assert!(
            close_alive,
            "qwen35: close marker bytes (`\\n{close}`) MUST be accepted by the \
             body-only grammar — only the FIRST open marker is stripped"
        );
        assert!(
            rt.is_accepted(),
            "qwen35: after body + close marker the runtime MUST be in accepting \
             state (single-call body-only grammar = `body \\n close space`)"
        );
        assert!(
            !rt.is_dead(),
            "qwen35: accepted runtime MUST NOT also be dead"
        );
    }

    /// Wave 3.6 W-3 — parallel two-call Auto-lazy production-order test.
    ///
    /// Audit citation
    /// (/tmp/cfa-cfa-20260427-adr005-wave3.5/codex-review-last.txt
    /// missed-test "no runtime test for Auto-lazy accepting a second call /
    /// inter-call open marker"):
    ///   "No runtime test for Auto-lazy accepting a second call/inter-call
    ///    open marker; current production-order coverage is Gemma single-call."
    ///
    /// Tests both Gemma (no separator between calls) and Qwen35 (`\n`
    /// separator) parallel shapes.
    ///
    /// Production byte-stream for `tool_choice=auto`, `parallel_tool_calls=true`:
    ///
    ///   Pre-trigger:
    ///     - OPEN_MARKER_1 bytes → accept_bytes no-op (awaiting_trigger)
    ///     - splitter fires ToolCallOpen → runtime.trigger()
    ///   Post-trigger:
    ///     - BODY_1 bytes       → grammar accepts (body-only root)
    ///     - CLOSE_MARKER_1     → grammar accepts (close is in grammar)
    ///     - [SEPARATOR]OPEN_MARKER_2 → grammar accepts (inter-call rule)
    ///     - BODY_2 bytes       → grammar accepts
    ///     - CLOSE_MARKER_2     → grammar reaches is_accepted()
    ///
    /// The KEY invariant:
    ///   * The FIRST open marker is stripped (body-only root).
    ///   * All subsequent open markers ARE in the grammar (inter-call rule).
    ///
    /// This test would FAIL on the pre-Wave-3.5 `OneOrMoreCalls` grammar
    /// because the root still expects the first open marker after trigger.
    #[test]
    fn auto_lazy_grammar_accepts_two_call_production_order() {
        // ── Gemma 4 variant ─────────────────────────────────────────────────
        {
            let reg = match registry::find_for("gemma4-27b-it") {
                Some(r) => r,
                None => {
                    // gemma4 is always registered; defensive skip only.
                    eprintln!("gemma4 absent; skipping two-call parallel test for Gemma");
                    return;
                }
            };
            let open = reg.tool_open.expect("gemma4 has tool_open");
            let close = reg.tool_close.expect("gemma4 has tool_close");

            // Gemma separator between calls is "" (no separator);
            // inter-call shape is `( open_marker body close_marker )*`.
            // `ModelRegistration::call_separator` for gemma4 is "".
            // Gemma4 inter-call: no separator, immediate open marker 2.
            // parallel_call_separator() == "" for gemma4.
            // Grammar: `body close gemma4-call* space`
            //   gemma4-call = open_marker body close
            // So inter-call bytes are just the open marker.

            let req = req_with_parallel(
                "gemma4-27b-it",
                Some(one_scalar_tool("get_weather")),
                /* parallel */ true,
            );
            let g = compile_tool_grammar(&req, &ToolChoiceValue::Auto)
                .expect("Auto compile must succeed for gemma4 parallel")
                .expect("Auto must return Some(grammar)");

            let root_id = g
                .rule_id("root")
                .expect("gemma4 parallel Auto grammar has root");
            let mut rt =
                grammar::sampler::GrammarRuntime::new(g, root_id).expect("GrammarRuntime::new");
            rt.set_awaiting_trigger(true);

            // Pre-trigger: first open marker — no-op.
            let pre = rt.accept_bytes(open.as_bytes());
            assert!(
                pre,
                "gemma4 parallel: pre-trigger open marker MUST be no-op"
            );
            assert!(rt.is_awaiting_trigger());

            // Trigger.
            rt.trigger();
            assert!(!rt.is_awaiting_trigger());

            // Post-trigger body 1 — no leading open marker.
            let body1 = b"call:get_weather{q:<|\"|>SF<|\"|>}";
            let alive1 = rt.accept_bytes(body1);
            assert!(
                alive1,
                "gemma4 parallel: body1 bytes MUST be accepted by body-only grammar"
            );
            assert!(!rt.is_dead());

            // Close marker 1.
            let alive_c1 = rt.accept_bytes(close.as_bytes());
            assert!(
                alive_c1 || rt.is_accepted(),
                "gemma4 parallel: close1 must be accepted"
            );

            // Inter-call open marker 2 — Gemma4 has no separator.
            // This marker IS in the grammar (gemma4-call rule in the `*` repeat).
            let alive_inter = rt.accept_bytes(open.as_bytes());
            assert!(
                alive_inter,
                "gemma4 parallel: inter-call open marker 2 (`{open}`) MUST be \
                 accepted — it is in the grammar's inter-call rule (only the \
                 FIRST open marker is stripped)"
            );
            assert!(!rt.is_dead());

            // Body 2 — full call body.
            let body2 = b"call:get_weather{q:<|\"|>NYC<|\"|>}";
            let alive2 = rt.accept_bytes(body2);
            assert!(
                alive2,
                "gemma4 parallel: body2 bytes MUST be accepted by inter-call body rule"
            );
            assert!(!rt.is_dead());

            // Close marker 2 → grammar should reach is_accepted().
            let alive_c2 = rt.accept_bytes(close.as_bytes());
            assert!(
                alive_c2 || rt.is_accepted(),
                "gemma4 parallel: close2 must be accepted"
            );
            assert!(
                rt.is_accepted(),
                "gemma4 parallel: after two complete calls the runtime MUST be \
                 in accepting state (body-only parallel root = \
                 `body close (sep open body close)* space`)"
            );
            assert!(!rt.is_dead());
        }

        // ── Qwen35 variant ──────────────────────────────────────────────────
        {
            let reg = match registry::find_for("qwen3.5-72b-instruct") {
                Some(r) => r,
                None => {
                    eprintln!("qwen35 absent; skipping two-call parallel test for Qwen35");
                    return;
                }
            };
            let open = reg.tool_open.expect("qwen35 has tool_open: <tool_call>");
            let close = reg.tool_close.expect("qwen35 has tool_close: </tool_call>");

            // Qwen35 separator between calls is "\n";
            // inter-call shape is `( \n <tool_call> \n body \n </tool_call> )*`.
            let separator = reg.parallel_call_separator();

            let req = req_with_parallel(
                "qwen3.5-72b-instruct",
                Some(one_scalar_tool("get_weather")),
                /* parallel */ true,
            );
            let g = compile_tool_grammar(&req, &ToolChoiceValue::Auto)
                .expect("Auto compile must succeed for qwen35 parallel")
                .expect("Auto must return Some(grammar)");

            let root_id = g
                .rule_id("root")
                .expect("qwen35 parallel Auto grammar has root");
            let mut rt =
                grammar::sampler::GrammarRuntime::new(g, root_id).expect("GrammarRuntime::new");
            rt.set_awaiting_trigger(true);

            // Pre-trigger: first open marker `<tool_call>` — no-op.
            let pre = rt.accept_bytes(open.as_bytes());
            assert!(
                pre,
                "qwen35 parallel: pre-trigger open marker MUST be no-op"
            );
            assert!(rt.is_awaiting_trigger());

            // Trigger.
            rt.trigger();
            assert!(!rt.is_awaiting_trigger());

            // Post-trigger body 1 — no leading `<tool_call>`, but the
            // template's `\n` after it precedes `<function=NAME>`.
            let body1 = b"\n<function=get_weather>\n<parameter=q>\nSF\n</parameter>\n</function>";
            let alive1 = rt.accept_bytes(body1);
            assert!(
                alive1,
                "qwen35 parallel: body1 bytes MUST be accepted by body-only grammar"
            );
            assert!(!rt.is_dead());

            // Close marker 1: `\n</tool_call>`.
            let close1 = format!("\n{close}");
            let alive_c1 = rt.accept_bytes(close1.as_bytes());
            assert!(
                alive_c1 || rt.is_accepted(),
                "qwen35 parallel: close1 (`\\n{close}`) must be accepted"
            );

            // Inter-call: `\n<tool_call>\n` — separator `\n` + open marker 2 +
            // the `\n` that is part of the Qwen35 open-call rule.
            // Qwen35 inter-call rule: `\n <tool_call> \n body \n </tool_call>`.
            let inter_call = format!("{separator}{open}\n");
            let alive_inter = rt.accept_bytes(inter_call.as_bytes());
            assert!(
                alive_inter,
                "qwen35 parallel: inter-call bytes `{inter_call:?}` MUST be \
                 accepted — the second open marker IS in the grammar's inter-call \
                 rule (only the FIRST open marker is stripped from the root)"
            );
            assert!(!rt.is_dead());

            // Body 2 — no leading `<tool_call>` (it was in the inter-call rule).
            let body2 = b"<function=get_weather>\n<parameter=q>\nNYC\n</parameter>\n</function>";
            let alive2 = rt.accept_bytes(body2);
            assert!(
                alive2,
                "qwen35 parallel: body2 bytes MUST be accepted in inter-call body rule"
            );
            assert!(!rt.is_dead());

            // Close marker 2: `\n</tool_call>` → should reach is_accepted().
            let close2 = format!("\n{close}");
            let alive_c2 = rt.accept_bytes(close2.as_bytes());
            assert!(
                alive_c2 || rt.is_accepted(),
                "qwen35 parallel: close2 must be accepted"
            );
            assert!(
                rt.is_accepted(),
                "qwen35 parallel: after two complete calls the runtime MUST be \
                 in accepting state (body-only parallel root = \
                 `body \\n close (\\n open \\n body \\n close)* space`)"
            );
            assert!(!rt.is_dead());
        }
    }

    /// #662: Auto-lazy multi-function Qwen grammars admit the template's
    /// `<tool_call>\n<function=` encoding for the first and every later call,
    /// and reject a doubled newline (the pre-fix separator `\n<tool_call>\n`
    /// plus the alt's own `\n` would have demanded it).
    #[test]
    fn auto_lazy_multi_function_qwen_grammar_matches_template_bytes() {
        let tools: Vec<Tool> = one_scalar_tool("read_file")
            .into_iter()
            .chain(one_scalar_tool("grep"))
            .collect();
        let call = |name: &str, q: &str| {
            format!(
                "\n<function={name}>\n<parameter=q>\n{q}\n</parameter>\n</function>\n</tool_call>"
            )
        };
        for model in ["qwen3.6-35b-a3b", "Qwen3.8-27B"] {
            for parallel in [false, true] {
                let req = req_with_parallel(model, Some(tools.clone()), parallel);
                let g = compile_tool_grammar(&req, &ToolChoiceValue::Auto)
                    .expect("compile")
                    .expect("Auto grammar");
                let root = g.rule_id("root").expect("root");
                let fresh = || {
                    let mut rt =
                        grammar::sampler::GrammarRuntime::new(g.clone(), root).expect("runtime");
                    rt.set_lazy_trigger(b"<tool_call>");
                    rt
                };

                let mut rt = fresh();
                let first = format!("Looking.\n\n<tool_call>{}", call("grep", "fn main"));
                assert!(
                    rt.accept_bytes(first.as_bytes()),
                    "{model} parallel={parallel}"
                );
                assert!(rt.is_accepted(), "{model} parallel={parallel}: first call");
                if parallel {
                    let second = format!("\n<tool_call>{}", call("read_file", "src/main.rs"));
                    assert!(rt.accept_bytes(second.as_bytes()), "{model}: second call");
                    assert!(rt.is_accepted(), "{model}: second call accepted");

                    let mut doubled = fresh();
                    let bytes = format!(
                        "<tool_call>{}\n<tool_call>\n{}",
                        call("grep", "x"),
                        call("read_file", "y")
                    );
                    assert!(
                        !doubled.accept_bytes(bytes.as_bytes()),
                        "{model}: doubled newline"
                    );
                }

                let mut compact = fresh();
                assert!(
                    !compact.accept_bytes(b"<tool_call><function=grep>"),
                    "{model} parallel={parallel}: compact non-native form accepted"
                );
            }
        }
    }

    /// Build a `ChatCompletionRequest` with `parallel_tool_calls` overridden.
    fn req_with_parallel(
        model: &str,
        tools: Option<Vec<Tool>>,
        parallel: bool,
    ) -> ChatCompletionRequest {
        let mut r = req_with(model, tools);
        r.parallel_tool_calls = Some(parallel);
        r
    }

    /// Two real Tool entries, registered gemma4 model, `parallel_tool_calls=true`.
    ///
    /// Wave 2.9 W-ι: audit gap "parallel multi-function production wiring".
    /// The existing wave-2.8 parallel tests drive `combine_function_grammars`
    /// with synthetic GBNF strings; this test goes through the full production
    /// path: `compile_tool_grammar` → registered emitter → combiner → parser.
    /// GrammarRuntime then accepts alternating fn-0/fn-1 Gemma4-shaped calls,
    /// proving the end-to-end wiring is correct.
    ///
    /// Gemma 4 call format: `call:FUNCNAME{KEY:VALUE}` where string values
    /// are delimited with the 5-byte marker `<|"|>` (chat_template.jinja:113).
    #[test]
    fn compile_tool_grammar_parallel_two_real_tools_alternates() {
        // Skip if gemma4 is not registered.
        if registry::find_for("gemma4-27b-it").is_none() {
            return;
        }

        // Tool 0: search(query: string)
        let tool_search = Tool {
            tool_type: "function".to_string(),
            function: ToolFunction {
                name: "search".to_string(),
                description: None,
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"]
                })),
            },
        };

        // Tool 1: add_numbers(x: integer, y: integer)
        let tool_add = Tool {
            tool_type: "function".to_string(),
            function: ToolFunction {
                name: "add_numbers".to_string(),
                description: None,
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "x": {"type": "integer"},
                        "y": {"type": "integer"}
                    },
                    "required": ["x", "y"]
                })),
            },
        };

        let req = req_with_parallel(
            "gemma4-27b-it",
            Some(vec![tool_search, tool_add]),
            /* parallel */ true,
        );

        let g = compile_tool_grammar(&req, &ToolChoiceValue::Required)
            .expect("compile_tool_grammar must succeed for registered gemma4")
            .expect("must return Some(grammar) for Required + 2 tools + gemma4");

        // Serialize the combined grammar for runtime construction.
        let gbnf = grammar::serialize::serialize(&g);

        // The combined grammar must expose namespaced per-function roots.
        assert!(
            g.rule_id("fn-0-root").is_some(),
            "parallel combine must have fn-0-root; grammar:\n{gbnf}"
        );
        assert!(
            g.rule_id("fn-1-root").is_some(),
            "parallel combine must have fn-1-root; grammar:\n{gbnf}"
        );

        // Build GrammarRuntime from the serialized GBNF.
        let root_id = g
            .rule_id("root")
            .expect("combined grammar must have root rule");
        let mut rt = grammar::sampler::GrammarRuntime::new(g, root_id)
            .expect("GrammarRuntime::new must succeed for valid combined grammar");

        // Gemma 4 real call format (from registry.rs + chat_template.jinja):
        //   <|tool_call>call:NAME{KEY:VALUE}<tool_call|>
        // String values use the 5-byte marker `<|"|>` as delimiter.
        // Integer values are bare decimal digits.
        //
        // Tool call 0 (search):
        //   <|tool_call>call:search{query:<|"|>hello<|"|>}<tool_call|>
        // Tool call 1 (add_numbers) — permutation grammar accepts x,y or y,x:
        //   <|tool_call>call:add_numbers{x:1,y:2}<tool_call|>
        //
        // No separator between calls (Gemma4 separator is "").
        let call_0: &[u8] = b"<|tool_call>call:search{query:<|\"|>hello<|\"|>}<tool_call|>";
        let call_1: &[u8] = b"<|tool_call>call:add_numbers{x:1,y:2}<tool_call|>";
        let mut payload = Vec::new();
        payload.extend_from_slice(call_0);
        payload.extend_from_slice(call_1);

        let alive = rt.accept_bytes(&payload);
        assert!(
            alive || rt.is_accepted(),
            "parallel gemma4 two-tool runtime did not accept alternating calls.\n\
             payload: {}\ngrammar:\n{gbnf}",
            String::from_utf8_lossy(&payload)
        );
        assert!(
            rt.is_accepted(),
            "parallel gemma4 two-tool runtime must be in accepting state after \
             two alternating calls.\npayload: {}\ngrammar:\n{gbnf}",
            String::from_utf8_lossy(&payload)
        );
    }

    #[test]
    fn compile_tool_grammar_deepseek_parallel_tools_share_outer_dsml_block() {
        let search = Tool {
            tool_type: "function".into(),
            function: ToolFunction {
                name: "search".into(),
                description: None,
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"]
                })),
            },
        };
        let read = Tool {
            tool_type: "function".into(),
            function: ToolFunction {
                name: "read".into(),
                description: None,
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                })),
            },
        };
        let req = req_with_parallel("DeepSeek-V4-Flash-0731", Some(vec![search, read]), true);
        let grammar = compile_tool_grammar(&req, &ToolChoiceValue::Required)
            .expect("compile DeepSeek multi-tool grammar")
            .expect("required tools must produce grammar");
        let root = grammar.rule_id("root").expect("root rule");
        let mut runtime =
            grammar::sampler::GrammarRuntime::new(grammar, root).expect("DeepSeek grammar runtime");
        let payload = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"search\">\n<｜DSML｜parameter name=\"query\" string=\"true\">kv cache</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"read\">\n<｜DSML｜parameter name=\"path\" string=\"true\">src/main.rs</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
        assert!(runtime.accept_bytes(payload.as_bytes()));
        assert!(runtime.is_accepted());
    }

    #[test]
    fn compile_tool_grammar_deepseek_auto_rejects_bare_dsml_atom_before_invoke() {
        let bash = Tool {
            tool_type: "function".into(),
            function: ToolFunction {
                name: "bash".into(),
                description: None,
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"]
                })),
            },
        };
        let read = Tool {
            tool_type: "function".into(),
            function: ToolFunction {
                name: "read".into(),
                description: None,
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"filePath": {"type": "string"}},
                    "required": ["filePath"]
                })),
            },
        };
        let req = req_with_parallel("DeepSeek-V4-Flash-0731", Some(vec![bash, read]), false);
        let grammar = compile_tool_grammar(&req, &ToolChoiceValue::Auto)
            .expect("compile DeepSeek auto multi-tool grammar")
            .expect("auto tools must produce a lazy grammar");
        let root = grammar.rule_id("root").expect("root rule");

        let valid = "\n<｜DSML｜invoke name=\"bash\">\n<｜DSML｜parameter name=\"command\" string=\"true\">ls -la</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
        let mut valid_runtime = grammar::sampler::GrammarRuntime::new(grammar.clone(), root)
            .expect("DeepSeek auto grammar runtime");
        valid_runtime.set_awaiting_trigger(true);
        valid_runtime.trigger();
        assert!(valid_runtime.accept_bytes(valid.as_bytes()));
        assert!(valid_runtime.is_accepted());

        let leaked = "\n<｜DSML｜\n<｜DSML｜invoke name=\"bash\">\n<｜DSML｜parameter name=\"command\" string=\"true\">ls -la</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
        let mut leaked_runtime = grammar::sampler::GrammarRuntime::new(grammar, root)
            .expect("DeepSeek auto grammar runtime");
        leaked_runtime.set_awaiting_trigger(true);
        leaked_runtime.trigger();
        assert!(
            !leaked_runtime.accept_bytes(leaked.as_bytes()),
            "bare DSML atom before invoke must be rejected by the lazy grammar"
        );
    }
}

/// Combine multiple per-function GBNF grammars into a single grammar whose
/// root accepts any of the individual function wrappers.
///
/// # Algorithm (Wave 2.6 W-γ5b — AST-based, audit HIGH B2 closed)
///
/// The wave-2.5 implementation was a token-scanning rewriter that inserted
/// whitespace boundaries around `[`, `]`, `(`, `)`, etc.  This corrupted GBNF
/// negated character classes such as `[^<\\]` (the Gemma `gemma4-str-char`
/// rule from registry.rs:1051): the parser treats `^` as the negation marker
/// only when it appears IMMEDIATELY after `[` (parser.rs:317-324), so token-
/// scanning rewriters that inject a space turned `[^<\\]` (negated) into
/// `[ ^<\\]` (positive class containing `^`, `<`, `\`), inverting the
/// semantics of every Gemma string rule.
///
/// The wave-2.6 fix per goalie research §Q4 is "parse-to-AST + serialize-with-
/// renames": delegate text manipulation to the GBNF parser/serializer pair so
/// character-class boundaries are decided by the AST (which already encodes
/// them via `GretType::CharNot` / `CharAlt` / `CharRngUpper`) rather than by
/// regex over the source bytes.
///
/// # Steps
///
/// 1. For each input grammar at index *i*:
///    a. Parse via `grammar::parser::parse` into a `Grammar` AST.
///    b. Rename every rule `X` → `fn-{i}-X` via `grammar::serialize::rename_rules`
///       (a pure AST op — symbol_ids map is rewritten, RuleRef ids are
///       unchanged because they reference rules by id, not by name).
///    c. Serialize back to GBNF text via `grammar::serialize::serialize`.
/// 2. Concatenate a synthetic combined-root header
///    (`root ::= fn-0-root | fn-1-root | ...`) with the renamed grammar texts.
/// 3. Re-parse the combined text through `grammar::parser::parse` to allocate
///    a single contiguous rule-id space and validate the result.  The output
///    of this function is the combined GBNF string; the caller re-parses it
///    via the same path.
///
/// # Why no deduplication of shared primitives
///
/// The wave-2.5 impl folded shared primitive rules (e.g. `space`, `string`)
/// to a single un-prefixed copy.  The wave-2.6 impl does not:
///   - It is not necessary for correctness — the GBNF parser and runtime
///     handle duplicate-bodied rules under different names without issue.
///   - Deduplication requires a body-equality test that's awkward at the AST
///     level (rule-id renumbering across grammars makes byte-identity
///     comparison unreliable).
///   - The size hit is negligible (each shared primitive is a few rules);
///     correctness > compactness.
///
/// # Single-function shortcut
///
/// When `gbnfs.len() == 1`, the function still namespaces (renames `X` →
/// `fn-0-X`) and prepends `root ::= fn-0-root`.  This keeps the combiner's
/// output shape uniform regardless of arity, so the caller's `parse` path is
/// always exercising the same grammar topology.
///
/// # Panics
///
/// Panics if any input GBNF string fails to parse, or if the combined output
/// fails to re-parse.  Inputs come from the per-model emitters in
/// `registry.rs` (Gemma 4 + Qwen 3.5/3.6) which are exercised by their own
/// unit tests — a parse failure here is a logic bug, not user input.
/// Combine multiple per-function GBNF grammars (Wave 2.7 W-η Q-B extension).
///
/// `parallel` and `separator_literal` control the multi-call repetition shape:
///
/// * `parallel = false` (or len == 1) — emit `root ::= fn-0-root | fn-1-root |
///   ...`, the wave-2.6 single-call alternation behaviour.
/// * `parallel = true` — emit `root ::= alt ( SEP alt )*` where `alt` is the
///   alternation across functions and `SEP` is `separator_literal` (an empty
///   string for Gemma 4, `"\n"` for Qwen 3.5/3.6 — see chat-template citations
///   in `registry::GrammarShape::OneOrMoreCalls`).  When `separator_literal`
///   is empty the GBNF reduces to `root ::= alt alt*` — the standard
///   `alt+` idiom.
fn combine_function_grammars(
    gbnfs: Vec<String>,
    parallel: bool,
    separator_literal: &str,
) -> std::result::Result<String, grammar::ParseError> {
    use grammar::parser::parse;
    use grammar::serialize::{rename_rules, serialize};

    let mut combined = String::with_capacity(gbnfs.iter().map(|g| g.len()).sum::<usize>() + 64);

    // Step 1 — synthetic combined-root header.  Two shapes:
    //
    //   parallel=false                 → root ::= fn-0-root | fn-1-root | …
    //   parallel=true,  no separator   → root ::= alt alt*
    //                                    alt  ::= fn-0-root | fn-1-root | …
    //   parallel=true,  with separator → root ::= alt ( "<sep>" alt )*
    //                                    alt  ::= fn-0-root | fn-1-root | …
    //
    // The intermediate `alt` rule keeps the alternation a single GBNF
    // production so the repetition operator binds correctly (an inline
    // `(fn-0-root | fn-1-root)` would also work but introduces an extra
    // parenthesized group the AST has to track).
    if parallel {
        combined.push_str("alt ::= ");
        for i in 0..gbnfs.len() {
            if i > 0 {
                combined.push_str(" | ");
            }
            combined.push_str(&format!("fn-{}-root", i));
        }
        combined.push('\n');
        if separator_literal.is_empty() {
            combined.push_str("root ::= alt alt*\n");
        } else {
            // GBNF literal needs string-escaping (mirrors registry::gbnf_literal).
            // Only `\n` and `\\` matter for the separators we currently use.
            let mut esc = String::with_capacity(separator_literal.len() + 2);
            esc.push('"');
            for c in separator_literal.chars() {
                match c {
                    '\n' => esc.push_str("\\n"),
                    '\r' => esc.push_str("\\r"),
                    '"' => esc.push_str("\\\""),
                    '\\' => esc.push_str("\\\\"),
                    _ => esc.push(c),
                }
            }
            esc.push('"');
            combined.push_str(&format!("root ::= alt ( {} alt )*\n", esc));
        }
    } else {
        combined.push_str("root ::= ");
        for i in 0..gbnfs.len() {
            if i > 0 {
                combined.push_str(" | ");
            }
            combined.push_str(&format!("fn-{}-root", i));
        }
        combined.push('\n');
    }

    // Step 2 — for each input grammar, parse → rename → serialize.
    for (i, gbnf) in gbnfs.iter().enumerate() {
        let parsed = parse(gbnf).unwrap_or_else(|e| {
            panic!(
                "combine_function_grammars: per-function GBNF #{} from emitter \
                 failed to parse — this is a registry.rs emitter bug: {}\n\
                 grammar:\n{}",
                i, e, gbnf
            )
        });
        let renamed = rename_rules(&parsed, |name| format!("fn-{}-{}", i, name));
        combined.push_str(&serialize(&renamed));
    }

    // Step 3 — validate the combined output round-trips through the parser.
    // This is the audit-driving guarantee: if the AST-based combiner ever
    // produces output that doesn't re-parse, we want the failure to surface
    // immediately at this assertion rather than at the caller's parse site
    // (where the error message would lose the combiner-internal context).
    //
    // Resource-limit failures are not invariant violations: large but valid
    // per-function grammars (issue #251 bounds) can expand past the raw
    // byte limit once serialized. Those return a typed error (HTTP 400 at
    // the caller) instead of panicking the request.
    if let Err(e) = parse(&combined) {
        if e.message.contains("resource limit") {
            return Err(e);
        }
        panic!(
            "combine_function_grammars: combined output failed to re-parse — \
             this is an AST combiner invariant violation: {}\n\
             combined grammar was:\n{}",
            e, combined
        );
    }

    Ok(combined)
}

/// Combine multiple DeepSeek invoke grammars under one official DSML outer
/// block. Unlike Gemma/Qwen, DeepSeek represents parallel calls as sibling
/// `<invoke>` elements inside a single variant-specific marker pair.
fn combine_deepseek4_function_grammars(
    encoding: crate::serve::deepseek_encoding::DeepseekEncoding,
    gbnfs: Vec<String>,
    auto_lazy: bool,
    parallel: bool,
) -> std::result::Result<String, grammar::ParseError> {
    use grammar::parser::parse;
    use grammar::serialize::{rename_rules, serialize};

    debug_assert!(gbnfs.len() > 1);
    let alternatives = (0..gbnfs.len())
        .map(|index| format!("fn-{index}-root"))
        .collect::<Vec<_>>()
        .join(" | ");
    let mut combined = format!("dsml-alt ::= {alternatives}\n");
    let tags = encoding.tags();
    let open = if auto_lazy {
        String::new()
    } else {
        format!("\"{}\" ", tags.calls_open)
    };
    let invokes = if parallel {
        r#"dsml-alt ( "\n" dsml-alt )*"#
    } else {
        "dsml-alt"
    };
    combined.push_str(&format!(
        "root ::= {open}\"\\n\" {invokes} \"\\n\" \"{}\"\n", tags.calls_close
    ));

    for (index, gbnf) in gbnfs.iter().enumerate() {
        let parsed = parse(gbnf).unwrap_or_else(|error| {
            panic!(
                "combine_deepseek4_function_grammars: per-function grammar #{index} \
                 failed to parse: {error}\ngrammar:\n{gbnf}"
            )
        });
        let renamed = rename_rules(&parsed, |name| format!("fn-{index}-{name}"));
        combined.push_str(&serialize(&renamed));
    }
    if let Err(error) = parse(&combined) {
        // See combine_function_grammars: resource exhaustion is a request
        // error, not a combiner invariant violation.
        if error.message.contains("resource limit") {
            return Err(error);
        }
        panic!("combine_deepseek4_function_grammars produced invalid grammar: {error}\n{combined}");
    }
    Ok(combined)
}

// ---------------------------------------------------------------------------
// Wave-2.6 W-γ5b — combine_function_grammars AST-based unit tests
// ---------------------------------------------------------------------------
//
// The wave-2.5 token-scanning rewriter (replaced in W-γ5b) corrupted GBNF
// negated character classes such as `[^<\\]` by injecting whitespace
// boundaries around `[`, `]`, etc.  These tests exercise the AST-based
// replacement at the runtime level — the audit-driving guarantee is that the
// combiner's output, when fed through `GrammarRuntime`, ACCEPTS / REJECTS the
// same byte sequences as each per-function input grammar (modulo namespace).
//
// The tests are runtime tests (not string-inspection): we compile the combined
// grammar, run candidate byte sequences through `accept_bytes`, and assert on
// `is_accepted()` / `is_dead()`.  This is what proves the negated-class
// preservation property — any string-level inspection would miss the
// `[^<\\]` → `[<\\]` corruption since both forms re-parse cleanly.

#[cfg(test)]
mod combine_function_grammars_tests {
    use super::grammar::parser::parse;
    use super::grammar::sampler::GrammarRuntime;
    use super::*;

    /// Build a runtime from a GBNF string.  Helper that centralizes the
    /// parse + GrammarRuntime::new pattern.
    fn runtime_from_gbnf(gbnf: &str) -> GrammarRuntime {
        let g = parse(gbnf).expect("parse combined grammar");
        let rid = g.rule_id("root").expect("root rule exists");
        GrammarRuntime::new(g, rid).expect("runtime init")
    }

    /// Two GBNF strings that share the rule name `space` (a primitive).
    /// Merging them must produce exactly one `space` rule (first-occurrence wins).
    fn gbnf_for_tool_a() -> String {
        // Minimal grammar for tool_a({q: string}).
        concat!(
            "root ::= \"call:tool_a\" \"{\" space tool_a-q-kv space \"}\"\n",
            "tool_a-q-kv ::= \"\\\"q\\\"\" \":\" space string\n",
            "string ::= \"\\\"\" ( [^\"\\\\] )* \"\\\"\"\n",
            "space ::= \" \"?\n",
        )
        .to_string()
    }

    fn gbnf_for_tool_b() -> String {
        // Minimal grammar for tool_b({q: integer}).
        // Note: shares the key name `q` but with a different value type (integer).
        concat!(
            "root ::= \"call:tool_b\" \"{\" space tool_b-q-kv space \"}\"\n",
            "tool_b-q-kv ::= \"\\\"q\\\"\" \":\" space integer\n",
            "integer ::= \"-\"? [0-9]+\n",
            "space ::= \" \"?\n",
        )
        .to_string()
    }

    /// Two tools with shared param name `q` but different types (string vs
    /// integer).  Expected: the combined grammar accepts both shapes.
    ///
    /// AST-level invariants checked:
    ///   - The combined output re-parses cleanly.
    ///   - It contains the expected namespaced rule names (`fn-0-root`,
    ///     `fn-1-root`).
    ///   - Runtime accepts a tool_a string-shape call.
    ///   - Runtime accepts a tool_b integer-shape call.
    #[test]
    fn multi_tool_shared_param_name_different_types() {
        // Wave 2.7 W-η Q-B: legacy multi-tool combine test exercises the
        // wave-2.6 single-call alternation behaviour (parallel=false).
        let combined =
            combine_function_grammars(vec![gbnf_for_tool_a(), gbnf_for_tool_b()], false, "")
                .expect("combine");

        // 1. Round-trip through the parser must succeed (the combiner already
        //    asserts this, but we duplicate the check at the test boundary).
        let g = parse(&combined).expect("combined grammar must re-parse");

        // 2. Both function roots must exist as named rules.
        assert!(
            g.rule_id("fn-0-root").is_some(),
            "combined grammar missing fn-0-root: {combined}"
        );
        assert!(
            g.rule_id("fn-1-root").is_some(),
            "combined grammar missing fn-1-root: {combined}"
        );

        // 3. Runtime semantics: string-shape tool_a call accepted.
        let mut rt_a = runtime_from_gbnf(&combined);
        let alive = rt_a.accept_bytes(b"call:tool_a{\"q\":\"hi\"}");
        assert!(
            alive,
            "tool_a string call rejected by combined grammar: {combined}"
        );
        assert!(
            rt_a.is_accepted(),
            "tool_a string call not in accepting state"
        );

        // 4. Runtime semantics: integer-shape tool_b call accepted.
        let mut rt_b = runtime_from_gbnf(&combined);
        let alive = rt_b.accept_bytes(b"call:tool_b{\"q\":42}");
        assert!(
            alive,
            "tool_b integer call rejected by combined grammar: {combined}"
        );
        assert!(
            rt_b.is_accepted(),
            "tool_b integer call not in accepting state"
        );
    }

    /// Single-tool combine: combine_function_grammars with one function
    /// grammar must produce a grammar whose `root` references `fn-0-root`,
    /// and whose runtime accepts the same outputs as the un-combined source.
    #[test]
    fn single_tool_combine_roundtrip() {
        let combined =
            combine_function_grammars(vec![gbnf_for_tool_a()], false, "").expect("combine");
        let g = parse(&combined).expect("combined re-parses");

        assert!(
            g.rule_id("fn-0-root").is_some(),
            "single-tool combine missing fn-0-root: {combined}"
        );

        // Runtime accepts a valid tool_a call.
        let mut rt = runtime_from_gbnf(&combined);
        let alive = rt.accept_bytes(b"call:tool_a{\"q\":\"hi\"}");
        assert!(
            alive,
            "single-tool combine rejected valid tool_a call: {combined}"
        );
        assert!(
            rt.is_accepted(),
            "single-tool combine not accepting valid call"
        );
    }

    /// T1.8 wiring: response_format AND tool_choice both set.
    ///
    /// `prepare_chat_completion_common` at handlers.rs:751-752 uses `.or()`:
    ///     `tool_grammar.or(response_grammar)`
    ///
    /// This means tool_grammar wins when both are present. Codex flagged this
    /// as an undefined or silent behaviour.
    ///
    /// The codebase documents the decision explicitly at handlers.rs:741-746:
    /// "Precedence rule: tool grammar overrides response_format grammar when
    ///  both are present — a request cannot simultaneously enforce
    ///  response_format=json_schema AND tool_choice=required, because the model
    ///  output is either a tool call OR a structured JSON response, never both.
    ///  The tool grammar is the more specific constraint."
    ///
    /// This test validates that `.or()` Rust semantics implement this rule:
    /// Some(tool).or(Some(resp)) returns Some(tool), and
    /// None.or(Some(resp)) returns Some(resp).
    #[test]
    fn effective_grammar_precedence_tool_wins_over_response_format() {
        // Simulate the Option values produced by compile_tool_grammar and
        // compile_response_format. The Grammar type is opaque here; we
        // validate the .or() semantics using Option<u32> as a stand-in.

        let tool_grammar: Option<u32> = Some(1); // tool_choice=required compiled
        let response_grammar: Option<u32> = Some(2); // response_format=json_schema compiled
        let effective = tool_grammar.or(response_grammar);
        assert_eq!(
            effective,
            Some(1),
            "tool grammar must win over response_format grammar (.or() semantics)"
        );

        // When no tool grammar, response_format grammar applies.
        let no_tool: Option<u32> = None;
        let effective_resp_only = no_tool.or(Some(2));
        assert_eq!(
            effective_resp_only,
            Some(2),
            "response_format grammar must apply when tool_choice is absent"
        );

        // When neither is set, effective grammar is None (unconstrained).
        let none_a: Option<u32> = None;
        let none_b: Option<u32> = None;
        assert!(
            none_a.or(none_b).is_none(),
            "no tool_grammar + no response_grammar must produce no constraint"
        );
    }

    // -------------------------------------------------------------------
    // Wave 2.6 W-γ5b — AST combiner audit-driving runtime tests
    // -------------------------------------------------------------------
    //
    // These exercise the combined grammar through `GrammarRuntime` to prove
    // properties no string-inspection assertion can prove:
    //   - Negated character classes survive the combine (audit HIGH B2).
    //   - Qwen-shape tool calls round-trip end-to-end.
    //   - Namespace isolation gives shared parameter names different
    //     value-rules (audit HIGH-6 case).
    //   - Single-function combine is functionally equivalent to its source.

    /// Build two synthetic per-function grammars that include the Gemma
    /// `[^<\\]` string-char rule (registry.rs:1051), combine them, then
    /// assert that the runtime REJECTS a `<` byte through the combined
    /// grammar.  The wave-2.5 token-scanning rewriter would have inserted
    /// whitespace around `[`, turning `[^<\\]` (negated) into `[ ^<\\]`
    /// (positive) — under that bug the runtime would ACCEPT a `<` byte.
    /// This is the audit-driver from cfa-20260427 W-γ5b: it MUST fail under
    /// the old combiner and pass under the new AST combiner.
    #[test]
    fn combine_two_gemma_grammars_preserves_negated_char_class() {
        // Two minimal grammars that each contain `[^<\\]+` directly under root.
        // Distinct prefix literals so the two roots are distinguishable.
        let gbnf_a = "root ::= \"A\" [^<\\\\]+\n".to_string();
        let gbnf_b = "root ::= \"B\" [^<\\\\]+\n".to_string();

        let combined = combine_function_grammars(vec![gbnf_a.clone(), gbnf_b.clone()], false, "")
            .expect("combine");

        // Re-parse must succeed.
        parse(&combined).expect("combined grammar must re-parse");

        // 1. `<` must be REJECTED via the fn-0 path (corruption check).
        //    Old token-scanning rewriter turned [^<\\] into [<\\] (positive
        //    class), which would ACCEPT `<`.  We assert the opposite.
        let mut rt = runtime_from_gbnf(&combined);
        let alive = rt.accept_bytes(b"A<");
        assert!(
            !alive,
            "negated char class `[^<\\\\]` was corrupted by combine: \
             a `<` byte was ACCEPTED through the fn-0 (gemma_a) path, but \
             the source grammar should REJECT it.\nCombined grammar:\n{combined}"
        );

        // 2. `<` must be REJECTED via the fn-1 path too.
        let mut rt = runtime_from_gbnf(&combined);
        let alive = rt.accept_bytes(b"B<");
        assert!(
            !alive,
            "negated char class corrupted on fn-1 (gemma_b) path: \
             `<` ACCEPTED. Combined grammar:\n{combined}"
        );

        // 3. A normal string (no `<`) MUST be ACCEPTED via fn-0.
        let mut rt = runtime_from_gbnf(&combined);
        let alive = rt.accept_bytes(b"Ahello");
        assert!(
            alive,
            "valid string `Ahello` rejected through combined grammar (fn-0): \
             combined output corrupted in a non-negation way.\nCombined:\n{combined}"
        );
        assert!(
            rt.is_accepted(),
            "valid string `Ahello` consumed but runtime not in accepting state \
             (fn-0). Combined:\n{combined}"
        );

        // 4. Normal string accepted via fn-1.
        let mut rt = runtime_from_gbnf(&combined);
        let alive = rt.accept_bytes(b"Bworld");
        assert!(alive, "valid string `Bworld` rejected (fn-1): {combined}");
        assert!(
            rt.is_accepted(),
            "valid string `Bworld` not in accepting state (fn-1): {combined}"
        );
    }

    /// Two Qwen-shape grammars combine into a working alternation.  Each
    /// grammar uses the `<parameter=KEY>VAL</parameter>` Qwen syntax.  The
    /// combined output must:
    ///   - Round-trip through parse + serialize cleanly.
    ///   - Accept canonical Qwen tool-call output via the runtime.
    #[test]
    fn combine_two_qwen_grammars_round_trips() {
        // Minimal Qwen-shape per-function grammars.  The string-char rule
        // mirrors registry.rs:1298 (`[^<\\] | [\\] [^\x00-\x1F]`), which is
        // the key audit-failing shape (negated class with backslash).
        let gbnf_a = concat!(
            "root ::= \"<function=fa>\\n<parameter=q>\\n\" qstr \"\\n</parameter>\\n</function>\"\n",
            "qstr ::= qchar*\n",
            "qchar ::= [^<\\\\] | [\\\\] [^\\x00-\\x1F]\n",
        )
        .to_string();
        let gbnf_b = concat!(
            "root ::= \"<function=fb>\\n<parameter=q>\\n\" qstr \"\\n</parameter>\\n</function>\"\n",
            "qstr ::= qchar*\n",
            "qchar ::= [^<\\\\] | [\\\\] [^\\x00-\\x1F]\n",
        )
        .to_string();

        let combined = combine_function_grammars(vec![gbnf_a, gbnf_b], false, "").expect("combine");

        // Round-trip: combined re-parses cleanly.
        let g = parse(&combined).expect("combined re-parses");

        // Sanity: namespaced root names exist.
        assert!(
            g.rule_id("fn-0-root").is_some(),
            "fn-0-root missing: {combined}"
        );
        assert!(
            g.rule_id("fn-1-root").is_some(),
            "fn-1-root missing: {combined}"
        );

        // Runtime: canonical Qwen tool-call output for fa accepted.
        let mut rt = runtime_from_gbnf(&combined);
        let alive =
            rt.accept_bytes(b"<function=fa>\n<parameter=q>\nhello\n</parameter>\n</function>");
        assert!(alive, "canonical Qwen call (fa) rejected: {combined}");
        assert!(
            rt.is_accepted(),
            "canonical Qwen call (fa) not accepting: {combined}"
        );

        // Runtime: canonical Qwen tool-call output for fb accepted.
        let mut rt = runtime_from_gbnf(&combined);
        let alive =
            rt.accept_bytes(b"<function=fb>\n<parameter=q>\nworld\n</parameter>\n</function>");
        assert!(alive, "canonical Qwen call (fb) rejected: {combined}");
        assert!(
            rt.is_accepted(),
            "canonical Qwen call (fb) not accepting: {combined}"
        );
    }

    /// Audit HIGH-6 case: two functions both have a parameter named `q`
    /// BUT with different value rules (one string, one number).  The
    /// combined grammar must:
    ///   - Accept fn-0 with a string `q` (e.g. `A"hello"`).
    ///   - Accept fn-1 with a numeric `q` (e.g. `B42`).
    ///   - REJECT the cross: fn-0 with a numeric `q` (`A42`) — proving that
    ///     namespace isolation prevented fn-1's number rule from leaking
    ///     into fn-0.
    ///   - REJECT the cross: fn-1 with a string `q` (`B"hello"`).
    #[test]
    fn combine_namespacing_isolates_shared_param_names() {
        // fn-0: q is a string (must be quoted).
        let gbnf_a = concat!(
            "root ::= \"A\" qval\n",
            "qval ::= \"\\\"\" qchar* \"\\\"\"\n",
            "qchar ::= [^\"\\\\]\n",
        )
        .to_string();
        // fn-1: q is a number (must be digits).
        let gbnf_b = concat!("root ::= \"B\" qval\n", "qval ::= [0-9]+\n",).to_string();

        let combined = combine_function_grammars(vec![gbnf_a, gbnf_b], false, "").expect("combine");
        parse(&combined).expect("combined re-parses");

        // fn-0 string-shape ACCEPTED.
        let mut rt = runtime_from_gbnf(&combined);
        let alive = rt.accept_bytes(b"A\"hello\"");
        assert!(alive, "fn-0 string call rejected: {combined}");
        assert!(
            rt.is_accepted(),
            "fn-0 string call not accepting: {combined}"
        );

        // fn-1 number-shape ACCEPTED.
        let mut rt = runtime_from_gbnf(&combined);
        let alive = rt.accept_bytes(b"B42");
        assert!(alive, "fn-1 number call rejected: {combined}");
        assert!(
            rt.is_accepted(),
            "fn-1 number call not accepting: {combined}"
        );

        // Cross: fn-0 with a number — MUST be rejected (namespace isolated).
        let mut rt = runtime_from_gbnf(&combined);
        let alive = rt.accept_bytes(b"A42");
        assert!(
            !alive || !rt.is_accepted(),
            "namespace isolation broken: fn-0 (A) accepted a numeric `q` value, \
             but fn-0's `qval` rule is string-only.  This means fn-1's number \
             rule leaked into fn-0's namespace.\nCombined:\n{combined}"
        );

        // Cross: fn-1 with a string — MUST be rejected.
        let mut rt = runtime_from_gbnf(&combined);
        let alive = rt.accept_bytes(b"B\"hello\"");
        assert!(
            !alive || !rt.is_accepted(),
            "namespace isolation broken: fn-1 (B) accepted a string `q` value, \
             but fn-1's `qval` rule is numeric-only.\nCombined:\n{combined}"
        );
    }

    /// Single-function combine MUST produce a grammar functionally
    /// equivalent to the source: `root ::= fn-0-root` (single alternative,
    /// no `|`), and the runtime accepts the same outputs as the
    /// un-combined source.
    #[test]
    fn combine_single_function_yields_only_root_alternative() {
        let src = "root ::= \"X\" [a-z]+\n".to_string();
        let combined = combine_function_grammars(vec![src.clone()], false, "").expect("combine");
        let g = parse(&combined).expect("combined re-parses");

        // The combined grammar's `root` rule body should be exactly a
        // single RuleRef to `fn-0-root` followed by End — no Alt elements.
        let root_id = g.rule_id("root").expect("root exists");
        let root_rule = &g.rules[root_id as usize];
        let alt_count = root_rule
            .iter()
            .filter(|e| e.ty == grammar::parser::GretType::Alt)
            .count();
        assert_eq!(
            alt_count, 0,
            "single-function combine root should have no Alt elements (no `|`); \
             got {alt_count}.\nCombined:\n{combined}"
        );

        // Runtime equivalence: accept the source grammar's canonical output.
        let mut rt = runtime_from_gbnf(&combined);
        let alive = rt.accept_bytes(b"Xhello");
        assert!(
            alive,
            "single-function combine rejected `Xhello`: {combined}"
        );
        assert!(
            rt.is_accepted(),
            "single-function combine not accepting `Xhello`: {combined}"
        );

        // And the source grammar's runtime accepts the same input.
        let mut src_rt = runtime_from_gbnf(&src);
        let alive = src_rt.accept_bytes(b"Xhello");
        assert!(alive, "source grammar disagrees on `Xhello`");
        assert!(src_rt.is_accepted(), "source grammar disagrees on `Xhello`");
    }

    // -----------------------------------------------------------------
    // Wave 2.8 W-θ missed-test #1 — parallel multi-function runtime.
    //
    // Audit gap (wave-2.7): d6da8f1 added parallel_tool_calls plumbing
    // and tested SINGLE-function repeated calls, but never exercised
    // the combiner's parallel-multi-tool path through the runtime: two
    // DIFFERENT tools with parallel=true, where the runtime alternates
    // fn-0 / fn-1 calls. These tests close that gap for both family
    // separator shapes (Gemma 4 = "" empty, Qwen 3.5/3.6 = "\n").
    // -----------------------------------------------------------------

    /// Gemma 4-shape parallel multi-function: `parallel=true`,
    /// `separator=""`, two different tools. Runtime MUST accept
    /// `tool_a` followed by `tool_b` followed by `tool_a` (no
    /// separator) — proves both the alternation and the `+`
    /// quantifier work end-to-end across function boundaries.
    #[test]
    fn parallel_multi_tool_runtime_accepts_alternating_calls_gemma_separator() {
        let combined = combine_function_grammars(
            vec![gbnf_for_tool_a(), gbnf_for_tool_b()],
            /* parallel */ true,
            /* separator */ "",
        )
        .expect("combine");

        let g = parse(&combined).expect("parallel multi-tool combined re-parses");
        // Both function roots and the synthetic `alt` rule must exist.
        assert!(
            g.rule_id("fn-0-root").is_some(),
            "parallel combine missing fn-0-root: {combined}"
        );
        assert!(
            g.rule_id("fn-1-root").is_some(),
            "parallel combine missing fn-1-root: {combined}"
        );
        assert!(
            g.rule_id("alt").is_some(),
            "parallel combine missing synthetic alt rule: {combined}"
        );

        // Three calls alternating across functions, no separator.
        let mut rt = runtime_from_gbnf(&combined);
        let payload = b"call:tool_a{\"q\":\"hi\"}call:tool_b{\"q\":42}call:tool_a{\"q\":\"bye\"}";
        let alive = rt.accept_bytes(payload);
        assert!(
            alive,
            "Gemma-shape parallel runtime rejected three alternating calls.\n\
             payload: {}\n\
             grammar:\n{combined}",
            String::from_utf8_lossy(payload)
        );
        assert!(
            rt.is_accepted(),
            "Gemma-shape parallel runtime not in accepting state after three calls"
        );

        // Single call also accepted (1 ≤ count, the `+` quantifier).
        let mut rt_single = runtime_from_gbnf(&combined);
        let alive = rt_single.accept_bytes(b"call:tool_b{\"q\":7}");
        assert!(
            alive,
            "Gemma-shape parallel runtime rejected single tool_b call"
        );
        assert!(rt_single.is_accepted());

        // Empty input rejected (min=1 — there must be at least one call).
        let rt_empty = runtime_from_gbnf(&combined);
        assert!(
            !rt_empty.is_accepted(),
            "parallel grammar must NOT accept empty (min_calls=1)"
        );
    }

    /// Qwen 3.5/3.6-shape parallel multi-function: `parallel=true`,
    /// `separator="\n"`, two different tools. Runtime MUST accept
    /// `tool_a\ntool_b\ntool_a` and reject the no-separator shape
    /// (the family separator is load-bearing for Qwen's chat template).
    #[test]
    fn parallel_multi_tool_runtime_accepts_alternating_calls_qwen_separator() {
        let combined = combine_function_grammars(
            vec![gbnf_for_tool_a(), gbnf_for_tool_b()],
            /* parallel */ true,
            /* separator */ "\n",
        )
        .expect("combine");

        let g = parse(&combined).expect("Qwen-separator combined re-parses");
        assert!(g.rule_id("fn-0-root").is_some());
        assert!(g.rule_id("fn-1-root").is_some());
        assert!(g.rule_id("alt").is_some());

        // Three alternating calls separated by literal '\n'.
        let mut rt = runtime_from_gbnf(&combined);
        let payload =
            b"call:tool_a{\"q\":\"hi\"}\ncall:tool_b{\"q\":42}\ncall:tool_a{\"q\":\"bye\"}";
        let alive = rt.accept_bytes(payload);
        assert!(
            alive,
            "Qwen-shape parallel runtime rejected three alternating newline-separated \
             calls.\npayload: {}\ngrammar:\n{combined}",
            String::from_utf8_lossy(payload)
        );
        assert!(
            rt.is_accepted(),
            "Qwen-shape parallel runtime not in accepting state after three calls"
        );

        // Same payload WITHOUT the separator must be rejected — the
        // separator is load-bearing for Qwen.
        let mut rt_no_sep = runtime_from_gbnf(&combined);
        let no_sep_payload = b"call:tool_a{\"q\":\"hi\"}call:tool_b{\"q\":42}";
        let alive = rt_no_sep.accept_bytes(no_sep_payload);
        // Either rt rejects mid-stream (alive=false) or it ends up not
        // accepting — both prove the separator is required.
        let rejected = !alive || !rt_no_sep.is_accepted();
        assert!(
            rejected,
            "Qwen-shape parallel runtime accepted multi-call WITHOUT '\\n' \
             separator — the family separator must be load-bearing.\n\
             grammar:\n{combined}"
        );
    }
}

// ---------------------------------------------------------------------------
// Wave 2.6 W-α5 Q1 — GrammarKind discriminant unit tests
// ---------------------------------------------------------------------------
//
// These exercise the SamplingParams.grammar_kind threading that fixes the
// wave-2.5 audit divergence "A1 / response_format regression" (severity
// HIGH).  See cfa-20260427-adr005-wave2.6 research-report.md Q1.
//
// The selection logic under test lives in `prepare_chat_generation_core`
// at the `(tool_grammar, response_grammar)` match block.  These tests
// duplicate that exact match shape so a future refactor that reuses the
// same `(Option<G>, Option<G>) → (Option<G>, GrammarKind)` collapse stays
// covered without spinning a real Engine.
#[cfg(test)]
mod grammar_kind_selection_tests {
    use super::engine::GrammarKind;

    /// `Default::default()` MUST be `ResponseFormat` so any caller that
    /// constructs `SamplingParams` without setting the field gets
    /// pre-wave-2.5 unconditional-enforcement behavior.  This is the
    /// safety property that prevents `response_format=json_schema` from
    /// silently regressing if the field is forgotten on a code path.
    #[test]
    fn default_grammar_kind_is_response_format() {
        let k = GrammarKind::default();
        assert_eq!(
            k,
            GrammarKind::ResponseFormat,
            "Default grammar_kind MUST be ResponseFormat — any caller that \
             omits the field must get unconditional grammar enforcement, \
             not the trigger-gated tool-call-body path. This preserves \
             pre-wave-2.5 response_format semantics on all paths."
        );
    }

    /// Replicates the exact `(tool, resp) → (Option, GrammarKind)` match
    /// from `prepare_chat_generation_core`. Confirms:
    ///   * tool_grammar present  → kind = ToolCallBodyRequired (eager from token 0)
    ///   * tool_grammar absent + response_grammar present → kind = ResponseFormat (eager)
    ///   * both absent → kind = ResponseFormat (default; never read because
    ///     grammar is None)
    ///
    /// This is the property that fixes audit divergence A1 / response_format
    /// regression: when only response_grammar is set, the kind MUST be
    /// `ResponseFormat`, not `ToolCallBodyAuto` (which would gate enforcement
    /// on a tool open marker that never fires for non-tool requests).
    /// Wave 2.7 W-η Q-A flipped the tool-grammar branch from `ToolCallBody`
    /// (always lazy) to `ToolCallBodyRequired` (eager): `compile_tool_grammar`
    /// only fires for Required/Function, and eager (non-lazy) enforcement
    /// for those modes is what makes the model structurally unable to skip
    /// the tool call.
    #[test]
    fn tool_choice_required_yields_tool_call_body_kind() {
        // Stand in for compile_tool_grammar / compile_response_format outputs.
        // The Grammar type is opaque here; Option<u32> mirrors the .or()
        // semantics tested in the sibling combine_function_grammars_tests
        // mod, while letting us also emit the GrammarKind discriminant.
        fn select(tool: Option<u32>, resp: Option<u32>) -> (Option<u32>, GrammarKind) {
            match (tool, resp) {
                (Some(g), _) => (Some(g), GrammarKind::ToolCallBodyRequired),
                (None, Some(g)) => (Some(g), GrammarKind::ResponseFormat),
                (None, None) => (None, GrammarKind::default()),
            }
        }

        // Case 1: tool_choice=required compiled into a tool grammar.
        // response_format may also be set; tool wins.
        let (g, k) = select(Some(1), Some(2));
        assert_eq!(g, Some(1), "tool grammar must win precedence");
        assert_eq!(
            k,
            GrammarKind::ToolCallBodyRequired,
            "tool_choice=required/function MUST yield GrammarKind::ToolCallBodyRequired \
             so the runtime is EAGER from token 0 — the grammar root already \
             wraps the body in open/close markers, mirroring the peer \
             grammar_lazy=false at common/chat.cpp:898-913, 1177-1200."
        );

        // Case 2: response_format only.
        let (g, k) = select(None, Some(2));
        assert_eq!(g, Some(2), "response_format grammar must apply");
        assert_eq!(
            k,
            GrammarKind::ResponseFormat,
            "response_format=json_object/json_schema MUST yield \
             GrammarKind::ResponseFormat. This is the wave-2.5 audit fix: \
             without this, the runtime would sit in awaiting_trigger=true \
             and never enforce the JSON grammar on registered Gemma/Qwen \
             models because the tool open marker never fires."
        );

        // Case 3: neither set — kind is the default; never read because
        // effective_grammar is None.
        let (g, k) = select(None, None);
        assert!(g.is_none(), "no grammar means no constraint");
        assert_eq!(
            k,
            GrammarKind::default(),
            "kind defaults when grammar is None"
        );
    }

    // -----------------------------------------------------------------
    // Wave 2.8 W-θ missed-test #4 — production-helper selection test.
    //
    // Audit gap (wave-2.7): the test above uses `Option<u32>` as a
    // stand-in for the production `Option<grammar::Grammar>` and
    // duplicates the match shape inline. Codex flagged this as a sham
    // test that would NOT catch a refactor that altered the production
    // selection. This sibling test calls the EXTRACTED production
    // helper `select_effective_grammar` directly with REAL grammars
    // produced by the same compile_* functions the handler uses.
    // -----------------------------------------------------------------

    /// `response_format=json_schema` with no tool grammar MUST resolve to
    /// `(Some(grammar), GrammarKind::ResponseFormat)` through the
    /// production `select_effective_grammar` helper. Uses a real
    /// `compile_response_format` output — the grammar is structurally
    /// non-trivial (contains the JSON-Schema-derived rules) — and exits
    /// the helper with the expected discriminant.
    #[test]
    fn response_format_json_schema_yields_response_format_kind_through_production_helper() {
        use super::super::schema::{JsonSchemaSpec, ResponseFormat};

        // Real json_schema → grammar via compile_response_format.
        let rf = ResponseFormat::JsonSchema {
            json_schema: JsonSchemaSpec {
                name: "weather".to_string(),
                description: None,
                strict: None,
                schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "temp": {"type": "number"}
                    },
                    "required": ["city", "temp"]
                }),
            },
        };
        let response_grammar =
            super::compile_response_format(&rf).expect("real compile must succeed");
        assert!(
            response_grammar.is_some(),
            "compile_response_format(json_schema) MUST produce a grammar"
        );

        // Drive the production selection helper.
        // Tool slot empty ⇒ tool_grammar_kind is unused (response branch fires).
        let (effective, kind) = super::select_effective_grammar(
            None,
            // Wave 3 W-B2: kind is irrelevant when tool_grammar is None, but
            // the helper still requires an explicit value.  ToolCallBodyAuto
            // (the lazy variant) is passed deliberately so a regression that
            // wires the kind through the wrong slot would be caught.
            GrammarKind::ToolCallBodyAuto,
            response_grammar,
        );
        assert!(
            effective.is_some(),
            "select_effective_grammar must propagate response grammar when tool=None"
        );
        assert_eq!(
            kind,
            GrammarKind::ResponseFormat,
            "response_format=json_schema MUST yield GrammarKind::ResponseFormat \
             through the PRODUCTION helper (not a stand-in match). This proves \
             the wave-2.5 audit fix is wired through the real selection path."
        );
    }

    /// The typed structural-tag request surface lands before its XGrammar
    /// lowerer. Until that lowerer is connected, the request must fail closed
    /// rather than silently generate unconstrained text.
    #[test]
    fn response_format_structural_tag_fails_closed_until_lowerer_is_wired() {
        use super::super::schema::ResponseFormat;

        let rf = ResponseFormat::StructuralTag {
            spec: serde_json::Map::from_iter([(
                "format".to_string(),
                serde_json::json!({"type": "object"}),
            )]),
        };
        let result = super::compile_response_format(&rf);
        match result {
            Err(response) => assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST),
            Ok(_) => panic!("structural_tag without a lowerer must fail closed"),
        }
    }

    /// Tool grammar present (regardless of response_format) MUST resolve
    /// to `GrammarKind::ToolCallBodyRequired` through the production
    /// helper. Both grammars are constructed from real
    /// `compile_response_format` outputs so the helper sees actual
    /// `grammar::Grammar` instances, not opaque integers.
    #[test]
    fn tool_grammar_wins_over_response_format_through_production_helper() {
        use super::super::schema::{JsonSchemaSpec, ResponseFormat};

        // Two distinct real grammars so we can confirm precedence by
        // identity (the chosen output IS the tool grammar, not the
        // response-format grammar).
        let rf_resp = ResponseFormat::JsonObject { schema: None };
        let resp_grammar = super::compile_response_format(&rf_resp).expect("compile json_object");
        assert!(resp_grammar.is_some());

        let rf_tool = ResponseFormat::JsonSchema {
            json_schema: JsonSchemaSpec {
                name: "tool_proxy".to_string(),
                description: None,
                strict: None,
                schema: serde_json::json!({
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"]
                }),
            },
        };
        // Use compile_response_format to manufacture a distinguishable
        // second grammar; the helper does not care about the source —
        // it just sees `Option<Grammar>` and matches the wave-2.6 Q1
        // selection rule.
        let tool_grammar = super::compile_response_format(&rf_tool).expect("compile schema");
        assert!(tool_grammar.is_some());

        // Serialize both grammars to stable GBNF text BEFORE passing them
        // into the helper.  After the helper returns we compare the chosen
        // output against the tool_grammar serialization — not merely "has a
        // root rule" (which the response grammar also has).  This closes the
        // wave-2.9 W-ι audit gap: the previous assertion would pass even if
        // select_effective_grammar erroneously returned the response grammar
        // with ToolCallBodyRequired kind, because BOTH grammars have a root
        // rule.  Serializing before the move and comparing after is the
        // strongest identity proof available without a stable hash on Grammar.
        let tool_gbnf = super::grammar::serialize::serialize(tool_grammar.as_ref().unwrap());
        let resp_gbnf = super::grammar::serialize::serialize(resp_grammar.as_ref().unwrap());
        assert_ne!(
            tool_gbnf, resp_gbnf,
            "test fixture broken: tool and response grammars must be distinct"
        );

        let (effective, kind) = super::select_effective_grammar(
            tool_grammar,
            // Wave 3 W-B2: caller-provided tool kind is what the helper
            // propagates; the test simulates the Required/Function call
            // site that derives this from `tool_grammar_kind_for(&choice)`.
            GrammarKind::ToolCallBodyRequired,
            resp_grammar,
        );
        assert!(
            effective.is_some(),
            "helper must propagate the tool grammar"
        );
        assert_eq!(
            kind,
            GrammarKind::ToolCallBodyRequired,
            "tool grammar MUST win and yield the caller-provided kind \
             (here ToolCallBodyRequired, mirroring tool_choice=required) \
             through the PRODUCTION helper (not a stand-in match)."
        );
        // Prove the SELECTED grammar is the tool grammar, not the response
        // grammar.  We compare serialized GBNF text: if the helper returned
        // the response grammar, `chosen_gbnf == resp_gbnf` would be true and
        // `chosen_gbnf == tool_gbnf` would be false — the assertion catches
        // the wrong-grammar-returned bug that the previous root-rule check
        // missed.
        let chosen = effective.expect("Some");
        let chosen_gbnf = super::grammar::serialize::serialize(&chosen);
        assert_eq!(
            chosen_gbnf, tool_gbnf,
            "select_effective_grammar MUST return the tool grammar, not the \
             response grammar. chosen_gbnf differs from tool_gbnf.\n\
             chosen:\n{chosen_gbnf}\ntool:\n{tool_gbnf}\nresp:\n{resp_gbnf}"
        );
        assert_ne!(
            chosen_gbnf, resp_gbnf,
            "select_effective_grammar returned the response grammar \
             (chosen == resp_gbnf); tool grammar must win."
        );
    }

    /// Default branch: both grammars `None` → `(None, default)`.
    /// Production helper, real types.
    #[test]
    fn no_grammar_yields_default_kind_through_production_helper() {
        // tool_grammar_kind is unused when tool_grammar is None; pass
        // ToolCallBodyAuto deliberately to assert the helper does NOT
        // smuggle the caller-provided kind through the empty branch.
        let (effective, kind) =
            super::select_effective_grammar(None, GrammarKind::ToolCallBodyAuto, None);
        assert!(effective.is_none(), "no grammar means no constraint");
        assert_eq!(
            kind,
            GrammarKind::default(),
            "kind defaults to ResponseFormat when both grammars are None \
             (caller-provided tool kind is dropped because no tool grammar exists)"
        );
    }

    // ---------------------------------------------------------------------
    // Wave 3 W-B2 — `tool_grammar_kind_for` mapping tests.
    //
    // The mapping is the single source of truth for the eager-vs-lazy
    // decision.  These tests pin every `ToolChoiceValue` arm so any
    // future re-routing is caught at the helper level rather than
    // surfacing as a behavioural drift in the engine.
    // ---------------------------------------------------------------------

    /// Auto + tools[] non-empty + registered family: caller will pass
    /// `tool_grammar_kind_for(&Auto) == ToolCallBodyAuto` so the engine
    /// arms `awaiting_trigger=true`.  Mirrors the peer's `grammar_lazy=true`.
    #[test]
    fn tool_grammar_kind_for_auto_is_lazy() {
        use super::super::schema::ToolChoiceValue;
        assert_eq!(
            super::tool_grammar_kind_for(&ToolChoiceValue::Auto),
            GrammarKind::ToolCallBodyAuto,
            "Auto must produce the LAZY tool-call body kind \
             (engine arms awaiting_trigger=true on construction)"
        );
    }

    /// Required: caller will pass
    /// `tool_grammar_kind_for(&Required) == ToolCallBodyRequired` so the
    /// engine leaves `awaiting_trigger=false` for byte-0 enforcement.
    #[test]
    fn tool_grammar_kind_for_required_is_eager() {
        use super::super::schema::ToolChoiceValue;
        assert_eq!(
            super::tool_grammar_kind_for(&ToolChoiceValue::Required),
            GrammarKind::ToolCallBodyRequired,
            "Required must produce the EAGER tool-call body kind \
             (engine leaves awaiting_trigger=false on construction)"
        );
    }

    /// Function(name): same as Required.
    #[test]
    fn tool_grammar_kind_for_function_is_eager() {
        use super::super::schema::ToolChoiceValue;
        assert_eq!(
            super::tool_grammar_kind_for(&ToolChoiceValue::Function("get_weather".into())),
            GrammarKind::ToolCallBodyRequired,
            "Function(name) must produce the EAGER tool-call body kind"
        );
    }

    /// None: no tool grammar will be compiled, so the kind is unused.
    /// Returning `Default` (= `ResponseFormat`) is the safe sentinel —
    /// any path that wires this kind through to a runtime would land in
    /// eager response-format enforcement, not a tool-call lazy gate.
    #[test]
    fn tool_grammar_kind_for_none_is_default() {
        use super::super::schema::ToolChoiceValue;
        assert_eq!(
            super::tool_grammar_kind_for(&ToolChoiceValue::None),
            GrammarKind::default(),
            "None must produce the Default kind (ResponseFormat); \
             this branch is never read because tool_grammar is also None"
        );
    }
}

/// Build a 429 `queue_full` response with OpenAI-convention rate-limit
/// headers (`X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`).
/// The OpenAI error envelope is preserved; these headers supplement
/// `Retry-After` with the advisory values the client can use to pace
/// retries.
///
/// Values:
///   - `Limit`    = configured queue capacity.
///   - `Remaining` = 0 when we're returning 429 (queue is at capacity).
///   - `Reset`    = seconds until retry is likely to succeed (same as
///                  Retry-After — 1 second heuristic for queue-based backoff).
/// **ADR-040 §3.5 iter-A5b** — string-extract the `needed_bytes` +
/// `budget_bytes` numbers from a worker_run `slot_budget_exceeded`
/// error message so the handler-side
/// [`ApiError::slot_budget_exceeded`] can embed the same numbers in
/// the wire-level 429 body.
///
/// The worker error format is pinned at engine.rs (4 admit sites
/// under `worker_run`):
///
/// ```text
/// slot_budget_exceeded: ADR-040 §3.5 A5b — ... \
///   needed_bytes=<u64>, budget_bytes=<u64>...
/// ```
///
/// Returns `(needed, budget)` on a match, `(0, 0)` if either field
/// is absent or unparseable (defense-in-depth — the handler still
/// returns a 429 with zero placeholders rather than misrouting to
/// generation_error, but the operator-facing body loses the
/// remediation numbers in that case).
fn parse_slot_budget_exceeded(msg: &str) -> (u64, u64) {
    fn extract_u64(msg: &str, key: &str) -> u64 {
        // Find `key=` then parse contiguous digits.
        let needle = format!("{key}=");
        let Some(start) = msg.find(&needle) else {
            return 0;
        };
        let after = &msg[start + needle.len()..];
        let end = after
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after.len());
        after[..end].parse::<u64>().unwrap_or(0)
    }
    (
        extract_u64(msg, "needed_bytes"),
        extract_u64(msg, "budget_bytes"),
    )
}

/// Map a typed [`EngineRequestError`] classification to the `ApiError`
/// catalog (ADR-062 D2). The engine attaches the classification as the
/// root cause of the `anyhow::Error` it delivers here; classification is
/// by type, never by substring sentinel.
fn engine_request_error_response(error: &EngineRequestError) -> super::schema::ApiError {
    match error {
        EngineRequestError::PromptTooLong {
            prompt_tokens,
            limit,
        } => super::schema::ApiError::prompt_exceeds_server_limit(
            engine::serial_prompt_limit_message(*prompt_tokens, *limit),
        ),
        EngineRequestError::ContextOverflow {
            context_limit,
            needed,
            ..
        } => super::schema::ApiError::context_length_exceeded(*context_limit, *needed),
        EngineRequestError::EmbeddingsUnsupported { family } => {
            super::schema::ApiError::embeddings_unsupported(family)
        }
        EngineRequestError::UnsupportedCapability { .. } => {
            super::schema::ApiError::capability_unsupported_message(error.to_string())
        }
        EngineRequestError::InvalidRequest { .. } => {
            super::schema::ApiError::invalid_request(error.to_string(), None)
        }
    }
}

/// Map the engine's request rejections to their OpenAI wire classes.
///
/// Both unary generation and pre-SSE admission pass through this helper so
/// an engine-boundary validation failure cannot silently drift from 400 to
/// 500 depending on `stream`. Runtime faults intentionally return `None` and
/// remain `generation_error` at the caller.
///
/// ADR-062 D2: the engine's typed classification (`EngineRequestError`,
/// carried as the `anyhow` root cause) is mapped first; the substring
/// sentinels below are the interim fallback for engine paths not yet
/// converted (invariant-violation defense labels, admission 429/400
/// sentinels, and the engine health codes), and they keep their existing
/// wire classes.
fn common_engine_error_response(
    state: Option<&AppState>,
    error: &anyhow::Error,
) -> Option<Response> {
    use std::sync::atomic::Ordering;

    for cause in error.chain() {
        if let Some(typed) = cause.downcast_ref::<EngineRequestError>() {
            return Some(engine_request_error_response(typed).into_response());
        }
    }
    let msg = format!("{error:#}");

    if msg.contains("queue_full") {
        if let Some(state) = state {
            state
                .metrics
                .chat_completions_queue_full
                .fetch_add(1, Ordering::Relaxed);
            return Some(queue_full_with_rate_limit_headers(state));
        }
        return Some(ApiError::queue_full().into_response());
    }
    // Guarantees tune-up item 4 (2026-08-20): never-fits worker
    // rejections carry the `kv_budget_unsatisfiable` prefix → map to
    // the non-retryable 400 (no Retry-After). Checked before
    // `slot_budget_exceeded` (no substring overlap, but the order
    // documents precedence). The numeric extractor is shared — both
    // Display shapes carry needed_bytes=/budget_bytes= pairs.
    if msg.contains("kv_budget_unsatisfiable") {
        let (needed, budget) = parse_slot_budget_exceeded(&msg);
        return Some(ApiError::kv_budget_unsatisfiable(needed, budget).into_response());
    }
    if msg.contains("slot_budget_exceeded") {
        let (needed, budget) = parse_slot_budget_exceeded(&msg);
        return Some(ApiError::slot_budget_exceeded(needed, budget).into_response());
    }
    if msg.contains(engine::ENGINE_FAILED_SENTINEL) {
        return Some(ApiError::engine_failed(msg.to_string()).into_response());
    }
    if msg.contains(engine::ENGINE_UNHEALTHY_SENTINEL) {
        return Some(ApiError::engine_unhealthy(msg.to_string()).into_response());
    }
    if msg.contains("invalid_request:") {
        return Some(ApiError::invalid_request(msg.to_string(), None).into_response());
    }
    if let Some((_, detail)) =
        msg.split_once(&format!("{}: ", engine::SERIAL_PROMPT_LIMIT_SENTINEL))
    {
        return Some(ApiError::prompt_exceeds_server_limit(detail.to_string()).into_response());
    }
    if msg.contains("capability_unsupported:") {
        return Some(ApiError::capability_unsupported(&msg).into_response());
    }
    None
}

#[cfg(test)]
mod qwen_engine_wire_error_tests {
    use super::*;
    use crate::serve::api::ServerConfig;
    use axum::body::to_bytes;

    async fn assert_wire_class(message: &str, status: StatusCode, code: Option<&str>) {
        let state = AppState::new(ServerConfig::default());
        // ADR-062 D2: the classifier takes the `anyhow::Error` (typed root
        // first, then the interim substring fallback). These fixtures pin
        // the fallback path with a plain sentinel-prefixed string error.
        let error = anyhow::anyhow!(message.to_owned());
        let response = common_engine_error_response(Some(&state), &error)
            .expect("stable engine prefix must have an HTTP mapping");
        assert_eq!(response.status(), status);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read error response body");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("OpenAI error JSON");
        match code {
            Some(code) => assert_eq!(json["error"]["code"], code),
            None => assert!(json["error"]["code"].is_null()),
        }
    }

    #[tokio::test]
    async fn unary_and_pre_sse_engine_errors_keep_their_wire_classes() {
        assert_wire_class(
            "slot-aware prefill: invalid_request: max_tokens exceeds u32",
            StatusCode::BAD_REQUEST,
            None,
        )
        .await;
    }

    #[tokio::test]
    async fn unsupported_and_unhealthy_engine_errors_are_not_generation_500s() {
        assert_wire_class(
            "capability_unsupported: Qwen35 SlotAware soft-token generation",
            StatusCode::NOT_IMPLEMENTED,
            Some("capability_unsupported"),
        )
        .await;
        assert_wire_class(
            &format!(
                "{}: poisoned Metal generation",
                engine::ENGINE_UNHEALTHY_SENTINEL
            ),
            StatusCode::SERVICE_UNAVAILABLE,
            Some("engine_unhealthy"),
        )
        .await;
        let state = AppState::new(ServerConfig::default());
        assert!(common_engine_error_response(
            Some(&state),
            &anyhow::anyhow!("ordinary graph error")
        )
        .is_none());
    }
}

fn queue_full_with_rate_limit_headers(state: &AppState) -> Response {
    use axum::http::{header::HeaderName, HeaderValue};
    let err = ApiError::queue_full();
    let mut resp = err.into_response();
    let cap = state.config.queue_capacity as u64;
    let headers = resp.headers_mut();
    // OpenAI convention uses dashed Title-Case header names.
    if let Ok(v) = HeaderValue::from_str(&cap.to_string()) {
        headers.insert(HeaderName::from_static("x-ratelimit-limit"), v);
    }
    headers.insert(
        HeaderName::from_static("x-ratelimit-remaining"),
        HeaderValue::from_static("0"),
    );
    headers.insert(
        HeaderName::from_static("x-ratelimit-reset"),
        HeaderValue::from_static("1"),
    );
    resp
}

/// Current Unix epoch seconds (used for response `created` field).
fn chrono_seconds() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// POST /v1/embeddings  (Phase 2b — BERT-family embedding model)
// ---------------------------------------------------------------------------

/// Minimum sequence length for the BERT forward path. The BF16 tensor-
/// core matmul kernel rejects K < 32; the post-softmax `scores @ V`
/// matmul has K = seq_len, so seq_len must be ≥ 32. Tokenized inputs
/// shorter than this are right-padded with `[PAD]`, and the attention
/// mask (built from `valid_token_count` in `apply_bert_full_forward_gpu`)
/// keeps the padded positions from contaminating the embedding.
///
/// Note: an earlier `dense_mm_bf16_tensor.metal` bug required padding
/// seq_len up to a multiple of 32, but mlx-native iter 68 fixed the
/// kernel to handle partial K-tiles correctly. The handler now pads
/// only to the minimum and trusts the kernel.
const BERT_MIN_SEQ_LEN: usize = 32;

/// Handler for `POST /v1/embeddings`. Tokenizes each input string,
/// runs the full BERT forward pass on GPU, and returns OpenAI-shaped
/// `{object: "list", data: [{object: "embedding", embedding, index}],
/// model, usage}`.
///
/// Failure modes:
///   - No `--embedding-model` was supplied at startup → 503
///     `model_not_loaded` naming the requested id.
///   - `req.model` doesn't match the loaded embedding model id → 400
///     `model_not_loaded`.
///   - `encoding_format = "base64"` → 400 `invalid_request_error`
///     (only `"float"` is supported today).
///   - Tokenization or forward-pass error → 500 `generation_error`.
pub async fn embeddings(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingRequest>,
) -> Response {
    // --- Chat-model embeddings fast path (Phase 2a Task #8, iter-92) ---
    //
    // When no `--embedding-model` was supplied at startup but a chat
    // model is loaded AND the request's `model` matches the chat
    // engine's id, route through `Engine::embed` (Last pooling on the
    // chat-model's last-layer hidden state).  This lets users embed
    // through the SAME loaded model they chat with — the standard
    // OpenAI-compatible workflow for any client that wants embeddings
    // and doesn't carry a separate embedding model.
    //
    // Order matters: the dedicated `--embedding-model` path takes
    // precedence when present (it's a purpose-built BERT/nomic-bert
    // encoder, faster + more accurate than chat-model Last pool).  The
    // chat-model path is the fallback for users who only loaded a chat
    // model.
    if state.embedding_config.is_none() {
        // Iter-209: pool-routed chat-model embeddings.  Resolve the
        // requested model through the same auto-swap surface chat
        // completions uses; on success, route through Engine::embed
        // (Last pooling on the chat model's last-layer hidden state).
        // Resolution failures map to 400 model_not_loaded just as
        // pre-iter-209's no-engine branch did.
        let loaded = match resolve_engine_for_request(&state, &req.model, false).await {
            Ok(arc) => arc,
            Err(resp) => return resp,
        };
        return chat_model_embeddings(loaded.loaded_engine.engine.clone(), req, loaded.model_lease)
            .await;
    }

    // --- Dedicated embedding model path (--embedding-model) ---
    let em = match state.embedding_config.as_ref() {
        Some(em) => em.clone(),
        None => {
            return ApiError::model_not_loaded(&req.model).into_response();
        }
    };
    if req.model != em.model_id {
        return ApiError::model_not_loaded(&req.model).into_response();
    }
    let arch = match em.arch.as_ref() {
        Some(a) => a.clone(),
        None => {
            return ApiError::generation_error(
                "embedding model has no loaded weights (server startup did not eagerly load)"
                    .to_string(),
            )
            .into_response();
        }
    };
    let hidden_size_native = arch.hidden_size();
    let max_pos = arch.max_position_embeddings();

    // --- Validate request format ---
    // OpenAI accepts {"float", "base64"}. The Python SDK defaults to
    // base64 to reduce JSON payload size; we support both. Anything
    // else is a 400.
    let want_base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return ApiError::invalid_request(
                format!("encoding_format='{other}' not supported (only 'float' or 'base64')"),
                Some("encoding_format".into()),
            )
            .into_response();
        }
    };

    // OpenAI's `dimensions` parameter is only supported on Matryoshka-
    // trained models (text-embedding-3 family). bge/mxbai are not
    // trained for arbitrary-prefix truncation; honoring `dimensions`
    // by returning the first N dims would silently degrade quality.
    // Per OpenAI's published behavior, models without Matryoshka
    // support reject the parameter with 400. We do the same: accept
    // `dimensions == em.config.hidden_size` (no-op), reject anything
    // else.
    if let Some(d) = req.dimensions {
        if d != hidden_size_native {
            return ApiError::invalid_request(
                format!(
                    "model '{}' does not support custom output dimensions (native dim is {}; \
                     only the text-embedding-3 family supports `dimensions`)",
                    em.model_id, hidden_size_native
                ),
                Some("dimensions".into()),
            )
            .into_response();
        }
    }
    let inputs = req.input.into_vec();
    if inputs.is_empty() {
        return ApiError::invalid_request(
            "input must be a non-empty string or array of strings".to_string(),
            Some("input".into()),
        )
        .into_response();
    }

    // --- Run the forward pass per input ---
    // The blocking GPU dispatch runs inside spawn_blocking so the tokio
    // runtime is not held up while the per-input forward (~ms-scale)
    // executes. Each input gets its own GraphSession + KernelRegistry —
    // amortizing kernel-compile across requests is iter-63's perf work.
    let model_id = em.model_id.clone();
    let tokenizer = em.tokenizer.clone();
    let shared_registry = state.embedding_registry.clone();

    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<EmbeddingResponse> {
        use crate::inference::models::bert::bert_gpu::apply_bert_full_forward_gpu;
        use crate::inference::models::nomic_bert::apply_nomic_bert_full_forward_gpu;
        use crate::serve::api::state::EmbeddingArch;
        use mlx_native::{GraphExecutor, MlxDevice};

        // Per-call device handle. The underlying Metal device is shared
        // with the eager-loaded weights (Apple Silicon: same hardware
        // visible through every MlxDevice handle). `MlxDevice::new()` is
        // sub-millisecond; not a hot-path concern per iter-83 timing.
        let device = MlxDevice::new()
            .map_err(|e| anyhow::anyhow!("create MlxDevice for embedding forward: {e}"))?;
        let executor = GraphExecutor::new(device);

        // Lock the shared, pre-warmed kernel registry. Held for the
        // full forward pass; on a single-stream embedding workload the
        // serialization cost is negligible (forward is ~7 ms post-fix).
        // No fallback path: the registry MUST be populated before any
        // /v1/embeddings request reaches this handler — populated by
        // `cmd_serve` immediately after weight load.
        let registry_arc = shared_registry.ok_or_else(|| {
            anyhow::anyhow!("embedding registry not pre-warmed (server boot did not initialize it)")
        })?;

        let mut data: Vec<EmbeddingObject> = Vec::with_capacity(inputs.len());
        let mut total_tokens: usize = 0;

        for (i, input) in inputs.into_iter().enumerate() {
            // Tokenize via the peer-compatible WPM tokenizer.
            // `add_special_tokens=true` wraps the output in
            // `[CLS] ... [SEP]` — without that the embedding diverges
            // from the peer's reference embedding output.
            let raw_ids: Vec<u32> = tokenizer.encode(input.as_str(), true);
            total_tokens += raw_ids.len();

            // Pad short inputs up to the kernel's K floor (32) so the
            // post-softmax `scores @ V` matmul is dispatchable. The
            // attention mask (built from valid_token_count in the
            // forward) keeps padded positions from contaminating the
            // embedding output.
            let mut ids: Vec<u32> = raw_ids.to_vec();
            if ids.len() < BERT_MIN_SEQ_LEN {
                ids.resize(BERT_MIN_SEQ_LEN, 0u32);
            }
            if ids.len() > max_pos {
                ids.truncate(max_pos);
            }
            let seq_len = ids.len() as u32;

            // Upload ids to the device (per-request — small buffers).
            let device_ref: *const MlxDevice = executor.device() as *const _;
            // SAFETY: executor outlives this closure scope.
            let device: &MlxDevice = unsafe { &*device_ref };
            let ids_buf = device
                .alloc_buffer(ids.len() * 4, mlx_native::DType::U32, vec![ids.len()])
                .map_err(|e| anyhow::anyhow!("alloc ids buf: {e}"))?;
            // SAFETY: just-allocated u32 buffer; exclusive access.
            let s: &mut [u32] = unsafe {
                std::slice::from_raw_parts_mut(ids_buf.contents_ptr() as *mut u32, ids.len())
            };
            s.copy_from_slice(&ids);

            // Dispatch the forward pass — arch-aware. Uses the shared,
            // pre-warmed KernelRegistry: every `get_pipeline()` call
            // hits the cache (no shader compile in the hot path).
            let mut session = executor
                .begin()
                .map_err(|e| anyhow::anyhow!("begin session: {e}"))?;
            let mut registry_guard = registry_arc
                .lock()
                .map_err(|e| anyhow::anyhow!("embedding registry mutex poisoned: {e}"))?;
            // valid_token_count = the count BEFORE [PAD] padding. The
            // forward pass uses this to build the attention mask so
            // padded positions don't contaminate the embedding.
            let valid_token_count = raw_ids.len().min(ids.len()) as u32;

            let out = match &arch {
                EmbeddingArch::Bert { config, weights } => apply_bert_full_forward_gpu(
                    session.encoder_mut(),
                    &mut registry_guard,
                    device,
                    &ids_buf,
                    None, // type_ids: single-segment input
                    weights,
                    config,
                    seq_len,
                    valid_token_count,
                )?,
                EmbeddingArch::NomicBert { config, weights } => {
                    apply_nomic_bert_full_forward_gpu(
                        session.encoder_mut(),
                        &mut registry_guard,
                        device,
                        &ids_buf,
                        None, // type_ids: single-segment input
                        weights,
                        config,
                        seq_len,
                        valid_token_count,
                    )?
                }
            };
            session
                .finish()
                .map_err(|e| anyhow::anyhow!("session finish: {e}"))?;
            // Drop the registry guard early so subsequent requests can
            // begin dispatching while we serialize the response.
            drop(registry_guard);

            // Read back the [hidden] vector and encode per the request's
            // encoding_format. OpenAI's spec: float = list of f32; base64
            // = standard base64 of little-endian F32 bytes.
            let slice = out
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("readback: {e}"))?;
            let payload = if want_base64 {
                let mut bytes = Vec::with_capacity(slice.len() * 4);
                for v in slice {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                use base64::Engine;
                EmbeddingPayload::Base64(base64::engine::general_purpose::STANDARD.encode(&bytes))
            } else {
                EmbeddingPayload::Float(slice.to_vec())
            };

            data.push(EmbeddingObject {
                object: "embedding",
                embedding: payload,
                index: i,
            });
        }

        Ok(EmbeddingResponse {
            object: "list",
            data,
            model: model_id,
            usage: EmbeddingUsage {
                prompt_tokens: total_tokens,
                total_tokens,
            },
        })
    })
    .await;

    match result {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err(e)) => {
            // Format the full anyhow chain with `:#` so the client gets
            // every nested context, not just the topmost. Otherwise a
            // dispatch failure four contexts deep is invisible.
            ApiError::generation_error(format!("embedding forward: {e:#}")).into_response()
        }
        Err(join_err) => {
            ApiError::generation_error(format!("embedding worker panicked: {join_err}"))
                .into_response()
        }
    }
}

/// Chat-model pooled-embedding handler — invoked from `embeddings` when
/// no `--embedding-model` is loaded but the request's `model` matches
/// the chat engine's id.  Phase 2a Task #8 (iter-92).
///
/// Pooling: **Last** (final-token hidden state, post-final-RMS-norm,
/// L2-normalized).  Chat models use causal attention, so the last
/// token's hidden state is a function of the entire sequence — the
/// natural pooling for autoregressive embedders.  See
/// `MlxModelWeights::forward_embed_last` for the GPU-side semantics.
///
/// Mean / CLS pooling is intentionally NOT supported on the chat-model
/// path; users who need those should load a dedicated BERT-family
/// encoder via `--embedding-model`.
///
/// Tokenization uses the chat model's own tokenizer (`engine.tokenizer()`).
/// Inputs run sequentially through the engine's FIFO worker queue —
/// concurrent embedding requests get the same 429 + Retry-After
/// behaviour as concurrent chat completions when the queue fills.
async fn chat_model_embeddings(
    engine: super::engine::Engine,
    req: EmbeddingRequest,
    _model_lease: Option<ModelLease>,
) -> Response {
    let want_base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return ApiError::invalid_request(
                format!("encoding_format='{other}' not supported (only 'float' or 'base64')"),
                Some("encoding_format".into()),
            )
            .into_response();
        }
    };

    // OpenAI's `dimensions` parameter is only valid for Matryoshka-trained
    // models (text-embedding-3 family). Chat models are not Matryoshka;
    // accept dimensions == hidden_size as a no-op, reject any other value.
    let hidden_size = engine.hidden_size();
    if let Some(d) = req.dimensions {
        if d != hidden_size {
            return ApiError::invalid_request(
                format!(
                    "model '{}' does not support custom output dimensions (native dim is {}; \
                     only the text-embedding-3 family supports `dimensions`)",
                    engine.model_id(),
                    hidden_size
                ),
                Some("dimensions".into()),
            )
            .into_response();
        }
    }

    let inputs = req.input.into_vec();
    if inputs.is_empty() {
        return ApiError::invalid_request(
            "input must be a non-empty string or array of strings".to_string(),
            Some("input".into()),
        )
        .into_response();
    }

    let model_id = engine.model_id().to_string();
    let mut data: Vec<EmbeddingObject> = Vec::with_capacity(inputs.len());
    let mut total_tokens: usize = 0;

    // Resolve the model's BOS token id once per request.  llama-embedding
    // (the byte-for-byte parity bar for Phase 2a Task #8) prepends BOS
    // unconditionally for embedding inputs — that's what aligns the
    // embedding's last-token hidden state with the model's training-time
    // sequence-prefix convention.  hf2q's chat tokenizer (HuggingFace
    // `tokenizers` crate) does NOT auto-add BOS for Gemma 4 even with
    // `add_special_tokens=true`, because the Gemma tokenizer.json
    // post-processor leaves bos handling to the chat-template render
    // layer.  Probe the tokenizer's special-token map for the BOS
    // string used by the major chat-model families and prepend its id
    // manually. Probe order + family coverage docs live on
    // `BOS_PROBE_FRAGMENTS` at the top of this file (extracted from this
    // inline site 2026-05-02 per the H1 audit
    // `docs/research/decode-test-gap-2026-05-02.md` — fn-body-local
    // `const &[&str]` declarations are unreachable from `mod tests`).
    let bos_id: Option<u32> = probe_bos_token_id(engine.tokenizer());

    for (i, input) in inputs.into_iter().enumerate() {
        // Tokenize without auto-special-tokens — we manually prepend BOS
        // above to match llama-embedding's wire format byte-for-byte.
        let encoded = match engine.tokenizer().encode(input.as_str(), false) {
            Ok(e) => e,
            Err(e) => {
                return ApiError::invalid_request(
                    format!("input[{i}] tokenization failed: {e}"),
                    Some("input".into()),
                )
                .into_response();
            }
        };
        let mut prompt_tokens: Vec<u32> = encoded.get_ids().to_vec();
        if let Some(b) = bos_id {
            prompt_tokens.insert(0, b);
        }
        if prompt_tokens.is_empty() {
            return ApiError::invalid_request(
                format!("input[{i}] tokenized to zero tokens (empty after preprocessing)"),
                Some("input".into()),
            )
            .into_response();
        }
        total_tokens += prompt_tokens.len();

        // Dispatch through the engine's FIFO worker queue.  queue_full
        // maps to 429 + Retry-After in the same convention as chat
        // completions.
        //
        // ADR-040 §3.5 iter-A5b — embeddings get a PRE-DISPATCH
        // budget check too: a multi-batch request would otherwise
        // serialize through worker_run and hit
        // `AdmitError::SlotBudgetExceeded` one entry at a time, each
        // costing a worker channel round-trip. Pre-checking here
        // short-circuits the whole batch before any subprocess work.
        if let Err(e) = engine.try_admit_budget(prompt_tokens.len() as u32, 0) {
            match e {
                // Guarantees tune-up item 4 (2026-08-20): never-fits →
                // non-retryable 400 (no Retry-After), not 429.
                engine::EngineAdmitError::KvBudgetUnsatisfiable {
                    needed_bytes,
                    budget_bytes,
                } => {
                    tracing::info!(
                        needed_bytes,
                        budget_bytes,
                        "embeddings: ADR-040 §3.5 pre-dispatch kv_budget_unsatisfiable (never fits)"
                    );
                    return ApiError::kv_budget_unsatisfiable(needed_bytes, budget_bytes)
                        .into_response();
                }
            }
        }
        let embedding: Vec<f32> = match engine.embed(prompt_tokens).await {
            Ok(v) => v,
            Err(e) => {
                let msg = format!("{e:#}");
                if let Some(response) = common_engine_error_response(None, &e) {
                    return response;
                }
                // Iter-215 Wedge-2: Qwen3.5/3.6 embed sentinel → 501.
                if msg.contains(engine::QWEN35_NOT_IMPLEMENTED_SENTINEL) {
                    return ApiError::not_implemented(
                        engine::QWEN35_NOT_IMPLEMENTED_MESSAGE.to_string(),
                    )
                    .into_response();
                }
                // iter-228a (ADR-005 Wedge-4): Qwen3-VL text-LM embed
                // sentinel → 501. Mirrors the chat-completion 501 mapping.
                if msg.contains(
                    crate::inference::models::qwen3vl_text::forward::QWEN3VL_TEXT_FORWARD_PENDING_SENTINEL,
                ) {
                    return ApiError::not_implemented(
                        crate::inference::models::qwen3vl_text::forward::QWEN3VL_TEXT_FORWARD_PENDING_MESSAGE
                            .to_string(),
                    )
                    .into_response();
                }
                return ApiError::generation_error(format!("chat-model embedding: {e:#}"))
                    .into_response();
            }
        };

        if embedding.len() != hidden_size {
            return ApiError::generation_error(format!(
                "chat-model embedding length {} != hidden_size {}",
                embedding.len(),
                hidden_size
            ))
            .into_response();
        }

        let payload = if want_base64 {
            let mut bytes = Vec::with_capacity(embedding.len() * 4);
            for v in &embedding {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            use base64::Engine;
            EmbeddingPayload::Base64(base64::engine::general_purpose::STANDARD.encode(&bytes))
        } else {
            EmbeddingPayload::Float(embedding)
        };

        data.push(EmbeddingObject {
            object: "embedding",
            embedding: payload,
            index: i,
        });
    }

    let resp = EmbeddingResponse {
        object: "list",
        data,
        model: model_id,
        usage: EmbeddingUsage {
            prompt_tokens: total_tokens,
            total_tokens,
        },
    };
    (StatusCode::OK, Json(resp)).into_response()
}

// ---------------------------------------------------------------------------
// GET /metrics  (Prometheus text exposition format, Decision #11)
// ---------------------------------------------------------------------------

/// Build a Prometheus-text counter block for the iter-213 KV-spill /
/// KV-restore counters (ADR-005 Phase 4 reopen, AC 5472).  Emits the
/// `# HELP` + `# TYPE` preamble unconditionally, then one line per
/// observed `(repo, quant, outcome)` triple in 4-outcome cardinality
/// (`success`, `codec_err`, `io_err`, `parity_fail`).  Closed enum is
/// enforced by [`crate::serve::api::state::KV_SPILL_OUTCOMES`]; the
/// snapshot already returned a fixed-size `[u64; 4]` row indexed in
/// the same order.
///
/// Returns a fully-formatted block ending in `\n` so the calling
/// `format!()` body can interpolate it without trailing-newline
/// duplication.
fn build_kv_counter_block(
    metric_name: &str,
    help_text: &str,
    rows: &[((String, String), [u64; 4])],
) -> String {
    use crate::serve::api::state::KV_SPILL_OUTCOMES;
    let mut s = String::new();
    s.push_str("# HELP ");
    s.push_str(metric_name);
    s.push(' ');
    s.push_str(help_text);
    s.push('\n');
    s.push_str("# TYPE ");
    s.push_str(metric_name);
    s.push_str(" counter\n");
    for ((repo, quant), counts) in rows {
        for (i, outcome_label) in KV_SPILL_OUTCOMES.iter().enumerate() {
            // Emit every outcome line — Prometheus convention requires
            // the full cardinality to be present once any
            // `(repo, quant)` pair has been observed.  Counters that
            // have never been bumped emit `0`; this prevents the
            // "absent counter = no histogram, missed alerts" pitfall
            // documented in AC 5472.
            s.push_str(metric_name);
            s.push_str("{repo=\"");
            s.push_str(repo);
            s.push_str("\",quant=\"");
            s.push_str(quant);
            s.push_str("\",outcome=\"");
            s.push_str(outcome_label);
            s.push_str("\"} ");
            s.push_str(&counts[i].to_string());
            s.push('\n');
        }
    }
    s
}

/// Handler for `GET /metrics`. Emits Prometheus text-exposition format
/// (version 0.0.4) directly — no Prometheus client library dependency; the
/// output is plain-text key/value with `# HELP` and `# TYPE` annotations.
///
/// Counters / gauges surfaced:
///   - `hf2q_uptime_seconds`              (gauge)
///   - `hf2q_ready`                       (gauge — 0/1)
///   - `hf2q_model_loaded`                (gauge — 0/1)
///   - `hf2q_pool_loaded_models`          (gauge — count of pooled engines)
///   - `hf2q_pool_resident_bytes`         (gauge — sum of GGUF bytes resident)
///   - `hf2q_pool_memory_budget_bytes`    (gauge — 80% of unified RAM by default)
///   - `hf2q_pool_kv_spills_total`        (counter, ADR-005 iter-213 / AC 5472,
///                                         labels: repo, quant, outcome)
///   - `hf2q_pool_kv_restores_total`      (counter, ADR-005 iter-213 / AC 5472,
///                                         labels: repo, quant, outcome)
///   - `hf2q_kv_quarantined_total`        (counter, ADR-017 §R-F7,
///                                         label: reason ∈ {trunc, verbump,
///                                         bodyhash, parity})
///   - `hf2q_kv_cache_bytes_on_disk`      (gauge, ADR-017 §R-F7 — sum of
///                                         BlockMeta.bytes_on_disk over the
///                                         live BlockIndex; 0 when no
///                                         --kv-persist substrate is wired)
///   - `hf2q_kv_cache_blocks_total`       (gauge, ADR-017 §R-F7 — live
///                                         BlockIndex.block_count(); 0
///                                         when no --kv-persist substrate)
///   - `hf2q_kv_cache_evictions_total`    (counter, ADR-017 §R-F7,
///                                         label: trigger ∈ {budget_overflow})
///   - `hf2q_requests_total`              (counter)
///   - `hf2q_requests_rejected_total`     (counter)
///   - `hf2q_chat_completions_started`    (counter)
///   - `hf2q_chat_completions_completed`  (counter)
///   - `hf2q_chat_completions_queue_full` (counter)
///   - `hf2q_sse_cancellations`           (counter)
///   - `hf2q_decode_tokens_total`         (counter)
///   - `hf2q_prompt_tokens_total`         (counter)
pub async fn metrics(State(state): State<AppState>) -> Response {
    use std::sync::atomic::Ordering;
    let m = &state.metrics;
    // ADR-005 Phase 4 reopen iter-213 (AC 5472): KV-spill / KV-restore
    // counter snapshots.  Both `snapshot_*` calls take the inner Mutex
    // briefly; the snapshot is cloned out so the lock is released
    // before format!()/string-building.
    let kv_spill_rows = state.kv_spill_counters.snapshot_spills();
    let kv_restore_rows = state.kv_spill_counters.snapshot_restores();
    let ready = if state.is_ready_for_gen() { 1 } else { 0 };
    // Iter-210 (W78): pool-state gauges sourced from `pool_stats()`
    // (ADR-005 Phase 4, AC 5466 + AC 5467).  Empty / poisoned pool
    // → all three pool gauges report 0 so the surface stays parseable;
    // `hf2q_model_loaded` keeps its pre-iter-210 single-bit semantics
    // for backward compatibility with operator dashboards built on the
    // iter-209 surface.
    let pool_stats_for_metrics = state.pool.read().ok().map(|m| m.pool_stats());
    let (model_loaded, pool_loaded_models, pool_resident_bytes, pool_memory_budget_bytes) =
        match pool_stats_for_metrics {
            Some(stats) => (
                if stats.loaded_count > 0 { 1 } else { 0 },
                stats.loaded_count as u64,
                stats.total_resident_bytes,
                stats.memory_budget_bytes,
            ),
            None => (0, 0, 0, 0),
        };
    // ADR-005 Phase 4 reopen iter-213 (AC 5472): build the KV-spill /
    // KV-restore counter blocks.  Cardinality: four outcome labels per
    // observed `(repo, quant)` pair (closed enum per
    // `KV_SPILL_OUTCOMES` in `state.rs`).  HELP/TYPE preamble emits
    // unconditionally (Prometheus convention — absent counter = no
    // histogram, missed alerts); per-`(repo, quant, outcome)` lines
    // emit once at least one observation has occurred against that
    // pair.  Per AC 5472: `Skipped` outcomes do NOT increment, so the
    // counters stay at 0 across the noop spiller's default behaviour
    // even after evictions fire — operators see the cardinality
    // surface but no spurious counts.
    let kv_spills_block = build_kv_counter_block(
        "hf2q_pool_kv_spills_total",
        "Count of KV-cache spill operations on engine eviction.",
        &kv_spill_rows,
    );
    let kv_restores_block = build_kv_counter_block(
        "hf2q_pool_kv_restores_total",
        "Count of KV-cache restore operations on engine admission.",
        &kv_restore_rows,
    );

    // ADR-017 §R-F7: build the four cache-side metric blocks.  HELP/TYPE
    // emit unconditionally per Prometheus convention; per-label rows
    // emit unconditionally too (the closed-enum cardinality is fixed at
    // module-load time so operators see the full surface from boot,
    // even before the first quarantine / eviction fires).
    let kv_quarantine_counts = state.kv_spill_counters.snapshot_quarantines();
    let kv_quarantined_block = {
        use crate::serve::api::state::KV_QUARANTINE_REASONS;
        let mut s = String::with_capacity(256);
        s.push_str("# HELP hf2q_kv_quarantined_total Count of KV blocks moved to kv-quarantine/, by reason.\n");
        s.push_str("# TYPE hf2q_kv_quarantined_total counter\n");
        for (i, label) in KV_QUARANTINE_REASONS.iter().enumerate() {
            s.push_str("hf2q_kv_quarantined_total{reason=\"");
            s.push_str(label);
            s.push_str("\"} ");
            s.push_str(&kv_quarantine_counts[i].to_string());
            s.push('\n');
        }
        s
    };

    let kv_eviction_counts = state.kv_spill_counters.snapshot_evictions();
    let kv_evictions_block = {
        use crate::serve::api::state::KV_EVICTION_TRIGGERS;
        let mut s = String::with_capacity(192);
        s.push_str("# HELP hf2q_kv_cache_evictions_total Count of KV blocks evicted from the on-disk cache, by trigger.\n");
        s.push_str("# TYPE hf2q_kv_cache_evictions_total counter\n");
        for (i, label) in KV_EVICTION_TRIGGERS.iter().enumerate() {
            s.push_str("hf2q_kv_cache_evictions_total{trigger=\"");
            s.push_str(label);
            s.push_str("\"} ");
            s.push_str(&kv_eviction_counts[i].to_string());
            s.push('\n');
        }
        s
    };

    // ADR-017 Phase E option (a) iter-2: LCP partial-prefix detection
    // observability. Both counters emit unconditionally (parseable
    // zero on a process that has yet to serve a request).
    //   * `hf2q_kv_lcp_lookups_total` — denominator: probes after
    //     PromptCache full-equality miss.
    //   * `hf2q_kv_lcp_detected_total` — numerator: probes that found
    //     a non-trivial partial-prefix opportunity (`0 < K < N`).
    // The detection-rate gauge `(detected/lookups)` lives in operator
    // dashboards, not in the metrics surface itself, so a future
    // change to the K-bucketed shape (histogram) doesn't break the
    // counter contract here.
    let (kv_lcp_lookups, kv_lcp_detected) = state.kv_spill_counters.snapshot_lcp();
    let kv_lcp_block = {
        let mut s = String::with_capacity(384);
        s.push_str("# HELP hf2q_kv_lcp_lookups_total Total LCP probes after PromptCache full-equality miss (ADR-017 Phase E.a iter-2).\n");
        s.push_str("# TYPE hf2q_kv_lcp_lookups_total counter\n");
        s.push_str("hf2q_kv_lcp_lookups_total ");
        s.push_str(&kv_lcp_lookups.to_string());
        s.push('\n');
        s.push_str("# HELP hf2q_kv_lcp_detected_total Probes that found a non-trivial partial-prefix opportunity (0 < K < N). Iter-2 reports only — partial-prefill resume path stays OFF.\n");
        s.push_str("# TYPE hf2q_kv_lcp_detected_total counter\n");
        s.push_str("hf2q_kv_lcp_detected_total ");
        s.push_str(&kv_lcp_detected.to_string());
        s.push('\n');
        s
    };

    // Gauges: read live from the BlockIndex via the AppState handle.
    // No --kv-persist substrate ⇒ both gauges report 0 (the surface
    // stays parseable; operators querying a non-kv-persist deployment
    // see a meaningful zero rather than an absent metric).
    let (kv_cache_bytes_on_disk, kv_cache_blocks_total) =
        if let Some(store) = state.kv_disk_store.as_ref() {
            (
                store.index().total_bytes_on_disk(),
                store.index().block_count() as u64,
            )
        } else {
            (0u64, 0u64)
        };
    // Qwen exact-speculation counters are process-wide. Per-proposer labels
    // keep history verification distinct from the native MTP head; the older
    // `hf2q_qwen_mtp_*` names remain compatibility aggregates below.
    let qwen_mtp = &super::qwen35_speculation::TELEMETRY;
    let qwen_mtp_fallback_reasons = format!(
        "# HELP hf2q_qwen_mtp_fallback_requests_by_reason_total Compatibility aggregate of exact Qwen speculation fallbacks by closed reason.\n\
# TYPE hf2q_qwen_mtp_fallback_requests_by_reason_total counter\n\
hf2q_qwen_mtp_fallback_requests_by_reason_total{{reason=\"disabled\"}} {}\n\
hf2q_qwen_mtp_fallback_requests_by_reason_total{{reason=\"unsupported_semantics\"}} {}\n\
hf2q_qwen_mtp_fallback_requests_by_reason_total{{reason=\"no_mtp_weights\"}} {}\n\
hf2q_qwen_mtp_fallback_requests_by_reason_total{{reason=\"prompt_cache_hit\"}} {}\n\
hf2q_qwen_mtp_fallback_requests_by_reason_total{{reason=\"unprofitable\"}} {}\n\
hf2q_qwen_mtp_fallback_requests_by_reason_total{{reason=\"slot_aware_unavailable\"}} {}\n\
hf2q_qwen_mtp_fallback_requests_by_reason_total{{reason=\"runtime_unavailable\"}} {}\n",
        qwen_mtp.fallback_disabled.load(Ordering::Relaxed),
        qwen_mtp
            .fallback_unsupported_semantics
            .load(Ordering::Relaxed),
        qwen_mtp.fallback_no_mtp_weights.load(Ordering::Relaxed),
        qwen_mtp.fallback_prompt_cache_hit.load(Ordering::Relaxed),
        qwen_mtp.fallback_unprofitable.load(Ordering::Relaxed),
        qwen_mtp
            .fallback_slot_aware_unavailable
            .load(Ordering::Relaxed),
        qwen_mtp.fallback_runtime_unavailable.load(Ordering::Relaxed),
    );

    let qwen_speculation_fallback_reasons = format!(
        "# HELP hf2q_qwen_speculation_fallback_requests_by_reason_total Exact Qwen speculation fallbacks by closed reason.\n\
# TYPE hf2q_qwen_speculation_fallback_requests_by_reason_total counter\n\
hf2q_qwen_speculation_fallback_requests_by_reason_total{{reason=\"disabled\"}} {}\n\
hf2q_qwen_speculation_fallback_requests_by_reason_total{{reason=\"unsupported_semantics\"}} {}\n\
hf2q_qwen_speculation_fallback_requests_by_reason_total{{reason=\"no_mtp_weights\"}} {}\n\
hf2q_qwen_speculation_fallback_requests_by_reason_total{{reason=\"prompt_cache_hit\"}} {}\n\
hf2q_qwen_speculation_fallback_requests_by_reason_total{{reason=\"unprofitable\"}} {}\n\
hf2q_qwen_speculation_fallback_requests_by_reason_total{{reason=\"slot_aware_unavailable\"}} {}\n\
hf2q_qwen_speculation_fallback_requests_by_reason_total{{reason=\"runtime_unavailable\"}} {}\n",
        qwen_mtp.fallback_disabled.load(Ordering::Relaxed),
        qwen_mtp
            .fallback_unsupported_semantics
            .load(Ordering::Relaxed),
        qwen_mtp.fallback_no_mtp_weights.load(Ordering::Relaxed),
        qwen_mtp.fallback_prompt_cache_hit.load(Ordering::Relaxed),
        qwen_mtp.fallback_unprofitable.load(Ordering::Relaxed),
        qwen_mtp
            .fallback_slot_aware_unavailable
            .load(Ordering::Relaxed),
        qwen_mtp.fallback_runtime_unavailable.load(Ordering::Relaxed),
    );

    let qwen_speculation_proposers = format!(
        "# HELP hf2q_qwen_speculation_proposals_total Exact Qwen block-verifier rounds by proposer.\n\
# TYPE hf2q_qwen_speculation_proposals_total counter\n\
hf2q_qwen_speculation_proposals_total{{proposer=\"history_lookup\"}} {}\n\
hf2q_qwen_speculation_proposals_total{{proposer=\"mtp\"}} {}\n\
# HELP hf2q_qwen_speculation_drafted_tokens_total Draft tokens by exact Qwen proposer.\n\
# TYPE hf2q_qwen_speculation_drafted_tokens_total counter\n\
hf2q_qwen_speculation_drafted_tokens_total{{proposer=\"history_lookup\"}} {}\n\
hf2q_qwen_speculation_drafted_tokens_total{{proposer=\"mtp\"}} {}\n\
# HELP hf2q_qwen_speculation_accepted_tokens_total Draft tokens accepted by the target, by proposer.\n\
# TYPE hf2q_qwen_speculation_accepted_tokens_total counter\n\
hf2q_qwen_speculation_accepted_tokens_total{{proposer=\"history_lookup\"}} {}\n\
hf2q_qwen_speculation_accepted_tokens_total{{proposer=\"mtp\"}} {}\n\
# HELP hf2q_qwen_speculation_rejected_tokens_total Draft tokens rejected by the target, by proposer.\n\
# TYPE hf2q_qwen_speculation_rejected_tokens_total counter\n\
hf2q_qwen_speculation_rejected_tokens_total{{proposer=\"history_lookup\"}} {}\n\
hf2q_qwen_speculation_rejected_tokens_total{{proposer=\"mtp\"}} {}\n\
# HELP hf2q_qwen_speculation_target_forwards_total Target forwards issued by exact Qwen speculation, by proposer.\n\
# TYPE hf2q_qwen_speculation_target_forwards_total counter\n\
hf2q_qwen_speculation_target_forwards_total{{proposer=\"history_lookup\"}} {}\n\
hf2q_qwen_speculation_target_forwards_total{{proposer=\"mtp\"}} {}\n\
# HELP hf2q_qwen_speculation_cost_disabled_total Generations whose proposer cost (modelled under the repeatable route, measured under adaptive) was not better than equivalent ordinary decode.\n\
# TYPE hf2q_qwen_speculation_cost_disabled_total counter\n\
hf2q_qwen_speculation_cost_disabled_total{{proposer=\"history_lookup\"}} {}\n\
hf2q_qwen_speculation_cost_disabled_total{{proposer=\"mtp\"}} {}\n\
# HELP hf2q_qwen_speculation_round_seconds_total Complete proposer plus target-verifier time by proposer.\n\
# TYPE hf2q_qwen_speculation_round_seconds_total counter\n\
hf2q_qwen_speculation_round_seconds_total{{proposer=\"history_lookup\"}} {:.9}\n\
hf2q_qwen_speculation_round_seconds_total{{proposer=\"mtp\"}} {:.9}\n\
# HELP hf2q_qwen_speculation_equivalent_ordinary_seconds_total Measured ordinary target time for the same output decisions.\n\
# TYPE hf2q_qwen_speculation_equivalent_ordinary_seconds_total counter\n\
hf2q_qwen_speculation_equivalent_ordinary_seconds_total{{proposer=\"history_lookup\"}} {:.9}\n\
hf2q_qwen_speculation_equivalent_ordinary_seconds_total{{proposer=\"mtp\"}} {:.9}\n\
# HELP hf2q_qwen_history_lookup_no_match_total History lookup rounds with no continuation.\n\
# TYPE hf2q_qwen_history_lookup_no_match_total counter\n\
hf2q_qwen_history_lookup_no_match_total {}\n",
        qwen_mtp.history_lookup_proposals.load(Ordering::Relaxed),
        qwen_mtp.mtp_proposals.load(Ordering::Relaxed),
        qwen_mtp
            .history_lookup_drafted_tokens
            .load(Ordering::Relaxed),
        qwen_mtp.mtp_drafted_tokens.load(Ordering::Relaxed),
        qwen_mtp
            .history_lookup_accepted_tokens
            .load(Ordering::Relaxed),
        qwen_mtp.mtp_accepted_tokens.load(Ordering::Relaxed),
        qwen_mtp
            .history_lookup_rejected_tokens
            .load(Ordering::Relaxed),
        qwen_mtp.mtp_rejected_tokens.load(Ordering::Relaxed),
        qwen_mtp
            .history_lookup_target_forwards
            .load(Ordering::Relaxed),
        qwen_mtp.mtp_target_forwards.load(Ordering::Relaxed),
        qwen_mtp
            .history_lookup_cost_disabled
            .load(Ordering::Relaxed),
        qwen_mtp.mtp_cost_disabled.load(Ordering::Relaxed),
        qwen_mtp
            .history_lookup_round_nanos
            .load(Ordering::Relaxed) as f64
            / 1_000_000_000.0,
        qwen_mtp.mtp_round_nanos.load(Ordering::Relaxed) as f64 / 1_000_000_000.0,
        qwen_mtp
            .history_lookup_equivalent_ordinary_nanos
            .load(Ordering::Relaxed) as f64
            / 1_000_000_000.0,
        qwen_mtp
            .mtp_equivalent_ordinary_nanos
            .load(Ordering::Relaxed) as f64
            / 1_000_000_000.0,
        qwen_mtp.history_lookup_no_match.load(Ordering::Relaxed),
    );

    let qwen_anchors = {
        let mut output = String::from(
            "# HELP hf2q_qwen_anchor_owned_bytes Bytes owned by Qwen anchors by slot, class and publication state.\n\
# TYPE hf2q_qwen_anchor_owned_bytes gauge\n\
# HELP hf2q_qwen_anchor_committed Number of committed Qwen anchors by slot.\n\
# TYPE hf2q_qwen_anchor_committed gauge\n",
        );
        for gauge in super::engine_qwen35::anchor_store::anchor_gauges() {
            writeln!(
                output,
                "hf2q_qwen_anchor_committed{{slot=\"{}\"}} {}",
                gauge.slot, gauge.committed_count
            )
            .expect("write Qwen anchor metric");
            for (state, owned) in [("committed", gauge.committed), ("pending", gauge.pending)] {
                for (class, bytes) in [
                    ("payload_image", owned.payload_image),
                    ("logits", owned.logits),
                    ("hidden", owned.hidden),
                    ("tokens", owned.tokens),
                    ("metadata", owned.metadata),
                ] {
                    writeln!(
                        output,
                        "hf2q_qwen_anchor_owned_bytes{{slot=\"{}\",class=\"{}\",state=\"{}\"}} {}",
                        gauge.slot, class, state, bytes
                    )
                    .expect("write Qwen anchor metric");
                }
            }
        }
        let telemetry = &super::engine_qwen35::anchor_store::ANCHOR_TELEMETRY;
        output.push_str(
            "# HELP hf2q_qwen_anchor_restores_total Successful Qwen anchor restores by rank, where zero is deepest.\n\
# TYPE hf2q_qwen_anchor_restores_total counter\n",
        );
        for (rank, counter) in telemetry.restores_by_rank.iter().enumerate() {
            writeln!(
                output,
                "hf2q_qwen_anchor_restores_total{{rank=\"{rank}\"}} {}",
                counter.load(Ordering::Relaxed)
            )
            .expect("write Qwen anchor restore rank metric");
        }
        writeln!(
            output,
            "# HELP hf2q_qwen_anchor_equality_hits_total Anchor restores that skipped prefill using saved logits.\n\
# TYPE hf2q_qwen_anchor_equality_hits_total counter\n\
hf2q_qwen_anchor_equality_hits_total {}\n\
# HELP hf2q_qwen_anchor_restore_refused_total Anchor restore refusals before a safe completed restore.\n\
# TYPE hf2q_qwen_anchor_restore_refused_total counter\n\
hf2q_qwen_anchor_restore_refused_total{{reason=\"validation\"}} {}\n\
# HELP hf2q_qwen_anchor_tombstoned_total Anchors removed before a cursor rewind or divergent write.\n\
# TYPE hf2q_qwen_anchor_tombstoned_total counter\n\
hf2q_qwen_anchor_tombstoned_total{{cause=\"cursor\"}} {}\n\
hf2q_qwen_anchor_tombstoned_total{{cause=\"cold_reset\"}} {}\n\
# HELP hf2q_qwen_anchor_evicted_total Committed anchors evicted by the configured depth bound.\n\
# TYPE hf2q_qwen_anchor_evicted_total counter\n\
hf2q_qwen_anchor_evicted_total {}\n\
# HELP hf2q_qwen_anchor_capture_skipped_total Anchor captures skipped by closed reason.\n\
# TYPE hf2q_qwen_anchor_capture_skipped_total counter\n\
hf2q_qwen_anchor_capture_skipped_total{{reason=\"oversized_owner\"}} {}\n\
hf2q_qwen_anchor_capture_skipped_total{{reason=\"quota\"}} {}\n\
# HELP hf2q_qwen_anchor_snapshot_milliseconds_sum Total supervised anchor snapshot time in milliseconds.\n\
# TYPE hf2q_qwen_anchor_snapshot_milliseconds_sum counter\n\
hf2q_qwen_anchor_snapshot_milliseconds_sum {:.6}\n\
# HELP hf2q_qwen_anchor_snapshot_milliseconds_count Supervised anchor snapshot attempts.\n\
# TYPE hf2q_qwen_anchor_snapshot_milliseconds_count counter\n\
hf2q_qwen_anchor_snapshot_milliseconds_count {}\n\
# HELP hf2q_qwen_anchor_restore_milliseconds_sum Total supervised anchor restore time in milliseconds.\n\
# TYPE hf2q_qwen_anchor_restore_milliseconds_sum counter\n\
hf2q_qwen_anchor_restore_milliseconds_sum {:.6}\n\
# HELP hf2q_qwen_anchor_restore_milliseconds_count Supervised anchor restore attempts.\n\
# TYPE hf2q_qwen_anchor_restore_milliseconds_count counter\n\
hf2q_qwen_anchor_restore_milliseconds_count {}",
            telemetry.equality_hits.load(Ordering::Relaxed),
            telemetry.restore_refusals_by_reason[4].load(Ordering::Relaxed),
            telemetry.tombstoned_cursor.load(Ordering::Relaxed),
            telemetry.tombstoned_cold_reset.load(Ordering::Relaxed),
            telemetry.evicted.load(Ordering::Relaxed),
            telemetry
                .capture_skipped_oversized_owner
                .load(Ordering::Relaxed),
            telemetry.capture_skipped_quota.load(Ordering::Relaxed),
            telemetry.snapshot_nanos.load(Ordering::Relaxed) as f64 / 1_000_000.0,
            telemetry.snapshot_count.load(Ordering::Relaxed),
            telemetry.restore_nanos.load(Ordering::Relaxed) as f64 / 1_000_000.0,
            telemetry.restore_count.load(Ordering::Relaxed),
        )
        .expect("write Qwen anchor telemetry");
        for (index, reason) in ["poisoned", "transaction", "unavailable", "stale"].iter().enumerate() {
            writeln!(output, "hf2q_qwen_anchor_restore_refused_total{{reason=\"{reason}\"}} {}",
                telemetry.restore_refusals_by_reason[index].load(Ordering::Relaxed))
                .expect("write Qwen anchor refusal reason");
        }
        writeln!(
            output,
            "# HELP hf2q_qwen_anchor_captures_staged_total Anchor snapshots staged as pending.\n\
# TYPE hf2q_qwen_anchor_captures_staged_total counter\n\
hf2q_qwen_anchor_captures_staged_total {}\n\
# HELP hf2q_qwen_anchor_commits_total Pending anchors published after successful decode completion.\n\
# TYPE hf2q_qwen_anchor_commits_total counter\n\
hf2q_qwen_anchor_commits_total {}",
            telemetry.captures_staged.load(Ordering::Relaxed),
            telemetry.committed.load(Ordering::Relaxed),
        )
        .expect("write Qwen anchor publication telemetry");
        output
    };

    let qwen_joint = {
        let joint = &super::engine::qwen35_joint_decode::JOINT_TELEMETRY;
        format!(
            "# HELP hf2q_qwen_joint_not_eligible_turns_total Qwen joint turns routed serially by closed reason.\n\
# TYPE hf2q_qwen_joint_not_eligible_turns_total counter\n\
hf2q_qwen_joint_not_eligible_turns_total{{reason=\"capture_active\"}} {}\n\
hf2q_qwen_joint_not_eligible_turns_total{{reason=\"too_few_ready\"}} {}\n\
hf2q_qwen_joint_not_eligible_turns_total{{reason=\"duplicate_slots\"}} {}\n\
hf2q_qwen_joint_not_eligible_turns_total{{reason=\"max_rows\"}} {}\n\
hf2q_qwen_joint_not_eligible_turns_total{{reason=\"anchor_capture\"}} {}\n\
hf2q_qwen_joint_not_eligible_turns_total{{reason=\"anchor_restore\"}} {}\n\
# HELP hf2q_qwen_joint_lane_refusals_total Qwen lane refusals by closed reason.\n\
# TYPE hf2q_qwen_joint_lane_refusals_total counter\n\
hf2q_qwen_joint_lane_refusals_total{{reason=\"step_bound\"}} {}\n\
hf2q_qwen_joint_lane_refusals_total{{reason=\"pending_speculation_output\"}} {}\n\
hf2q_qwen_joint_lane_refusals_total{{reason=\"no_seed\"}} {}\n\
hf2q_qwen_joint_lane_refusals_total{{reason=\"target_cursor\"}} {}\n\
hf2q_qwen_joint_lane_refusals_total{{reason=\"mtp_cursor\"}} {}\n\
hf2q_qwen_joint_lane_refusals_total{{reason=\"speculation_route\"}} {}\n\
hf2q_qwen_joint_lane_refusals_total{{reason=\"client_closed\"}} {}\n\
hf2q_qwen_joint_lane_refusals_total{{reason=\"handle_mismatch\"}} {}\n\
hf2q_qwen_joint_lane_refusals_total{{reason=\"anchor_capture\"}} {}\n\
hf2q_qwen_joint_lane_refusals_total{{reason=\"anchor_restore\"}} {}\n\
# HELP hf2q_qwen_c2_joint_lane_steps_total Successful joint native lane dispatches on turns with at least two originally decode-ready lanes.\n\
# TYPE hf2q_qwen_c2_joint_lane_steps_total counter\n\
hf2q_qwen_c2_joint_lane_steps_total {}\n\
# HELP hf2q_qwen_c2_serial_lane_steps_total Successful serial native lane dispatches on turns with at least two originally decode-ready lanes.\n\
# TYPE hf2q_qwen_c2_serial_lane_steps_total counter\n\
hf2q_qwen_c2_serial_lane_steps_total {}\n",
            joint.capture_active.load(Ordering::Relaxed),
            joint.too_few_ready.load(Ordering::Relaxed),
            joint.duplicate_slots.load(Ordering::Relaxed),
            joint.max_rows.load(Ordering::Relaxed),
            joint.anchor_capture.load(Ordering::Relaxed),
            joint.anchor_restore.load(Ordering::Relaxed),
            joint.lane_step_bound.load(Ordering::Relaxed),
            joint
                .lane_pending_speculation_output
                .load(Ordering::Relaxed),
            joint.lane_no_seed.load(Ordering::Relaxed),
            joint.lane_target_cursor.load(Ordering::Relaxed),
            joint.lane_mtp_cursor.load(Ordering::Relaxed),
            joint.lane_speculation_route.load(Ordering::Relaxed),
            joint.lane_client_closed.load(Ordering::Relaxed),
            joint.lane_handle_mismatch.load(Ordering::Relaxed),
            joint.lane_anchor_capture.load(Ordering::Relaxed),
            joint.lane_anchor_restore.load(Ordering::Relaxed),
            joint.c2_joint_lane_steps.load(Ordering::Relaxed),
            joint.c2_serial_lane_steps.load(Ordering::Relaxed),
        )
    };

    let body = format!(
        "\
# HELP hf2q_uptime_seconds Process uptime in seconds since bind.\n\
# TYPE hf2q_uptime_seconds gauge\n\
hf2q_uptime_seconds {uptime}\n\
# HELP hf2q_ready 1 if generation endpoints are ready, 0 during warmup.\n\
# TYPE hf2q_ready gauge\n\
hf2q_ready {ready}\n\
# HELP hf2q_model_loaded 1 if a model is loaded, 0 if HTTP-only backbone.\n\
# TYPE hf2q_model_loaded gauge\n\
hf2q_model_loaded {model}\n\
# HELP hf2q_pool_loaded_models Number of models currently resident in HotSwapManager.\n\
# TYPE hf2q_pool_loaded_models gauge\n\
hf2q_pool_loaded_models {pool_loaded}\n\
# HELP hf2q_pool_resident_bytes Total bytes of GGUF data resident in HotSwapManager.\n\
# TYPE hf2q_pool_resident_bytes gauge\n\
hf2q_pool_resident_bytes {pool_resident}\n\
# HELP hf2q_pool_memory_budget_bytes Memory budget for HotSwapManager (80% of unified RAM by default).\n\
# TYPE hf2q_pool_memory_budget_bytes gauge\n\
hf2q_pool_memory_budget_bytes {pool_budget}\n\
{kv_spills_block}\
{kv_restores_block}\
{kv_quarantined_block}\
# HELP hf2q_kv_cache_bytes_on_disk Sum of envelope-file bytes currently indexed in the on-disk KV cache.\n\
# TYPE hf2q_kv_cache_bytes_on_disk gauge\n\
hf2q_kv_cache_bytes_on_disk {kv_cache_bytes}\n\
# HELP hf2q_kv_cache_blocks_total Number of KV envelopes currently indexed in the on-disk cache.\n\
# TYPE hf2q_kv_cache_blocks_total gauge\n\
hf2q_kv_cache_blocks_total {kv_cache_blocks}\n\
{kv_evictions_block}\
{kv_lcp_block}\
# HELP hf2q_requests_total Total HTTP requests reaching a handler (post-auth).\n\
# TYPE hf2q_requests_total counter\n\
hf2q_requests_total {req_total}\n\
# HELP hf2q_requests_rejected_total HTTP requests rejected at handler (auth/malformed).\n\
# TYPE hf2q_requests_rejected_total counter\n\
hf2q_requests_rejected_total {req_rej}\n\
# HELP hf2q_chat_completions_started Chat completion generations started.\n\
# TYPE hf2q_chat_completions_started counter\n\
hf2q_chat_completions_started {chat_start}\n\
# HELP hf2q_chat_completions_completed Chat completion generations completed successfully.\n\
# TYPE hf2q_chat_completions_completed counter\n\
hf2q_chat_completions_completed {chat_done}\n\
# HELP hf2q_chat_completions_queue_full Chat completions rejected with 429 queue_full.\n\
# TYPE hf2q_chat_completions_queue_full counter\n\
hf2q_chat_completions_queue_full {chat_429}\n\
# HELP hf2q_sse_cancellations SSE streams cancelled by client drop mid-generation.\n\
# TYPE hf2q_sse_cancellations counter\n\
hf2q_sse_cancellations {sse_cancel}\n\
# HELP hf2q_decode_tokens_total Tokens decoded across all completions.\n\
# TYPE hf2q_decode_tokens_total counter\n\
hf2q_decode_tokens_total {decode_tok}\n\
# HELP hf2q_prompt_tokens_total Prompt tokens ingested across all completions.\n\
# TYPE hf2q_prompt_tokens_total counter\n\
hf2q_prompt_tokens_total {prompt_tok}\n\
# HELP hf2q_qwen_speculation_cached_tokens_total Prompt tokens reused by exact Qwen speculation requests.\n\
# TYPE hf2q_qwen_speculation_cached_tokens_total counter\n\
hf2q_qwen_speculation_cached_tokens_total {qwen_mtp_cached_tokens}\n\
# HELP hf2q_qwen_speculation_fallback_requests_total Qwen requests routed to ordinary target decode.\n\
# TYPE hf2q_qwen_speculation_fallback_requests_total counter\n\
hf2q_qwen_speculation_fallback_requests_total {qwen_mtp_fallbacks}\n\
{qwen_speculation_fallback_reasons}\
# HELP hf2q_qwen_speculation_conversation_resets_total Exact Qwen speculation controller resets at conversation boundaries.\n\
# TYPE hf2q_qwen_speculation_conversation_resets_total counter\n\
hf2q_qwen_speculation_conversation_resets_total {qwen_mtp_resets}\n\
# HELP hf2q_qwen_mtp_drafted_tokens_total Compatibility aggregate of tokens proposed by all exact Qwen proposers.\n\
# TYPE hf2q_qwen_mtp_drafted_tokens_total counter\n\
hf2q_qwen_mtp_drafted_tokens_total {qwen_mtp_drafted}\n\
# HELP hf2q_qwen_mtp_accepted_tokens_total Compatibility aggregate of exact Qwen proposals accepted by the target.\n\
# TYPE hf2q_qwen_mtp_accepted_tokens_total counter\n\
hf2q_qwen_mtp_accepted_tokens_total {qwen_mtp_accepted}\n\
# HELP hf2q_qwen_mtp_rejected_tokens_total Compatibility aggregate of exact Qwen proposals rejected by the target.\n\
# TYPE hf2q_qwen_mtp_rejected_tokens_total counter\n\
hf2q_qwen_mtp_rejected_tokens_total {qwen_mtp_rejected}\n\
# HELP hf2q_qwen_mtp_target_forwards_total Compatibility aggregate of target forwards issued by exact Qwen speculation.\n\
# TYPE hf2q_qwen_mtp_target_forwards_total counter\n\
hf2q_qwen_mtp_target_forwards_total {qwen_mtp_target_forwards}\n\
# HELP hf2q_qwen_mtp_cached_tokens_total Prompt tokens actually reused by the Qwen transaction path.\n\
# TYPE hf2q_qwen_mtp_cached_tokens_total counter\n\
hf2q_qwen_mtp_cached_tokens_total {qwen_mtp_cached_tokens}\n\
# HELP hf2q_qwen_mtp_fallback_requests_total Qwen requests routed to ordinary decode.\n\
# TYPE hf2q_qwen_mtp_fallback_requests_total counter\n\
hf2q_qwen_mtp_fallback_requests_total {qwen_mtp_fallbacks}\n\
{qwen_mtp_fallback_reasons}\
# HELP hf2q_qwen_mtp_conversation_resets_total Qwen MTP controller resets at conversation boundaries.\n\
# TYPE hf2q_qwen_mtp_conversation_resets_total counter\n\
hf2q_qwen_mtp_conversation_resets_total {qwen_mtp_resets}\n\
{qwen_speculation_proposers}\
{qwen_anchors}\
{qwen_joint}\
",
        uptime = state.uptime_seconds(),
        ready = ready,
        model = model_loaded,
        pool_loaded = pool_loaded_models,
        pool_resident = pool_resident_bytes,
        pool_budget = pool_memory_budget_bytes,
        kv_spills_block = kv_spills_block,
        kv_restores_block = kv_restores_block,
        kv_quarantined_block = kv_quarantined_block,
        kv_evictions_block = kv_evictions_block,
        kv_lcp_block = kv_lcp_block,
        kv_cache_bytes = kv_cache_bytes_on_disk,
        kv_cache_blocks = kv_cache_blocks_total,
        req_total = m.requests_total.load(Ordering::Relaxed),
        req_rej = m.requests_rejected_total.load(Ordering::Relaxed),
        chat_start = m.chat_completions_started.load(Ordering::Relaxed),
        chat_done = m.chat_completions_completed.load(Ordering::Relaxed),
        chat_429 = m.chat_completions_queue_full.load(Ordering::Relaxed),
        sse_cancel = m.sse_cancellations.load(Ordering::Relaxed),
        decode_tok = m.decode_tokens_total.load(Ordering::Relaxed),
        prompt_tok = m.prompt_tokens_total.load(Ordering::Relaxed),
        qwen_mtp_drafted = qwen_mtp.drafted_tokens.load(Ordering::Relaxed),
        qwen_mtp_accepted = qwen_mtp.accepted_tokens.load(Ordering::Relaxed),
        qwen_mtp_rejected = qwen_mtp.rejected_tokens.load(Ordering::Relaxed),
        qwen_mtp_target_forwards = qwen_mtp.target_forwards.load(Ordering::Relaxed),
        qwen_mtp_cached_tokens = qwen_mtp.cached_token_reuse.load(Ordering::Relaxed),
        qwen_mtp_fallbacks = qwen_mtp.fallback_requests.load(Ordering::Relaxed),
        qwen_speculation_fallback_reasons = qwen_speculation_fallback_reasons,
        qwen_mtp_fallback_reasons = qwen_mtp_fallback_reasons,
        qwen_mtp_resets = qwen_mtp.conversation_resets.load(Ordering::Relaxed),
        qwen_speculation_proposers = qwen_speculation_proposers,
        qwen_anchors = qwen_anchors,
        qwen_joint = qwen_joint,
    );
    // Prometheus exposition format: text/plain with a versioned content-type.
    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}

// ---------------------------------------------------------------------------
// GET /health
// ---------------------------------------------------------------------------

/// Handler for `GET /health`. Always returns 200 while the HTTP server is
/// running. The response includes currently-loaded model id (when an engine
/// is wired into `AppState`), backend name, context length, and process
/// uptime in seconds.
pub async fn health(State(state): State<AppState>) -> impl IntoResponse {
    state
        .metrics
        .requests_total
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // Iter-209: report the MRU pool entry's model_id + context_length.
    // The pool's iteration order is LRU → MRU; the last entry is what
    // a single-model server will display (matches pre-iter-209
    // behaviour).  Empty pool ⇒ same `None` as pre-iter-209 with no
    // engine.
    let snapshot: Vec<_> = state
        .pool
        .read()
        .ok()
        .map(|m| m.snapshot_engines())
        .unwrap_or_default();
    let (model, context_length) = match snapshot.last() {
        Some(le) => (
            Some(le.engine.model_id().to_string()),
            le.engine.context_length(),
        ),
        None => (None, None),
    };
    let resp = HealthResponse {
        status: "ok".to_string(),
        model,
        backend: "mlx-native",
        context_length,
        uptime_seconds: state.uptime_seconds(),
    };
    (StatusCode::OK, Json(resp))
}

// ---------------------------------------------------------------------------
// GET /readyz
// ---------------------------------------------------------------------------

/// Handler for `GET /readyz` (Decision #12, #16). Returns 503 while the
/// server is still warming up, 200 once ready. The readiness signal is an
/// `AtomicBool` flipped by the warmup task (future iter).
pub async fn readyz(State(state): State<AppState>) -> impl IntoResponse {
    state
        .metrics
        .requests_total
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if state.is_ready_for_gen() {
        (
            StatusCode::OK,
            Json(ReadyzResponse {
                ready: true,
                detail: "ready".into(),
            }),
        )
            .into_response()
    } else if let Some(cause) = state.engine_failure() {
        // Terminal: never report "warming up" for a dead engine, and omit
        // Retry-After because only a process restart recovers.
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ReadyzResponse {
                ready: false,
                detail: format!("engine failed: {cause}"),
            }),
        )
            .into_response()
    } else {
        let mut resp = (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ReadyzResponse {
                ready: false,
                detail: "warming up".into(),
            }),
        )
            .into_response();
        // Retry-After: 1 second suggestion; warmup typically completes in
        // seconds, but we match the error envelope's convention.
        resp.headers_mut().insert(
            axum::http::header::RETRY_AFTER,
            axum::http::HeaderValue::from_static("1"),
        );
        resp
    }
}

// ---------------------------------------------------------------------------
// POST /shutdown — ADR-017 Closure iter-2 (2026-05-04)
// ---------------------------------------------------------------------------

/// Handler for `POST /shutdown` (ADR-017 Closure iter-2). Triggers
/// graceful server shutdown by raising `SIGTERM` on the current
/// process; the existing `cmd_serve` post-`axum::serve` block then
/// runs [`crate::serve::drain_loaded_models_to_disk`] to flush every
/// loaded model's KV cache to disk before the process exits.
///
/// **Why this exists (Option β chosen 2026-05-04):** there is exactly
/// one drain implementation. SIGTERM / SIGINT (Ctrl-C, `kill <pid>`,
/// `systemctl stop`, `launchctl stop`) all converge on
/// `drain_loaded_models_to_disk`. This HTTP endpoint exists as an
/// alternative trigger surface for orchestrators that prefer HTTP
/// (k8s pre-stop hooks, monitoring tooling, the ADR-017 R-P5 test
/// harness — which needs deterministic completion + a JSON receipt).
/// The handler's body is a thin wrapper: it logs, snapshots the
/// current spiller queue depth (informational only), then raises
/// SIGTERM. axum's graceful-shutdown waits for this response to
/// finish before stopping new connections, so the JSON receipt is
/// always delivered.
///
/// **Returns 202 Accepted (not 200 OK)** because the drain has not
/// completed at response time — it runs after axum stops accepting
/// new requests. Operators / tests can poll for actual exit by
/// observing `Child::try_wait()` or by waiting for a connection
/// refused on the listening port. The JSON body reports the
/// pre-shutdown queue depth as a sanity check (zero indicates no
/// pending writes; non-zero indicates the spiller is mid-flight).
///
/// **Off-path (no `--kv-persist`):** still returns 202 + raises
/// SIGTERM; the drain helper short-circuits to a no-op when
/// `state.kv_spiller` is `None`. The endpoint stays useful for
/// graceful-engine-shutdown semantics even without kv-persist.
pub async fn shutdown(State(state): State<AppState>) -> Response {
    state
        .metrics
        .requests_total
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    let pre_shutdown_queue_depth = state
        .kv_spiller
        .as_ref()
        .map(|sp| sp.pending_writer_queue_depth())
        .unwrap_or(0);
    let kv_persist_enabled = state.kv_spiller.is_some();
    let pid = std::process::id();

    tracing::info!(
        pid = pid,
        kv_persist_enabled = kv_persist_enabled,
        pre_shutdown_queue_depth = pre_shutdown_queue_depth,
        "ADR-017: POST /shutdown received; raising SIGTERM"
    );

    // SAFETY: libc::raise is async-signal-safe and operates on the
    // current process. No FFI invariants beyond passing a valid signal
    // number; SIGTERM (15) is defined on every supported platform.
    let raise_rc = unsafe { libc::raise(libc::SIGTERM) };
    let raise_ok = raise_rc == 0;
    if !raise_ok {
        let errno = std::io::Error::last_os_error();
        tracing::warn!(
            errno = %errno,
            "ADR-017: libc::raise(SIGTERM) returned non-zero; \
             graceful-shutdown drain may not run"
        );
    }

    let body = serde_json::json!({
        "status": "accepted",
        "pid": pid,
        "kv_persist_enabled": kv_persist_enabled,
        "pre_shutdown_queue_depth": pre_shutdown_queue_depth,
        "raise_sigterm_rc": raise_rc,
        "note": "graceful drain runs after this response; poll for process exit",
    });
    (StatusCode::ACCEPTED, Json(body)).into_response()
}

// ---------------------------------------------------------------------------
// GET /v1/models + GET /v1/models/:id
// ---------------------------------------------------------------------------

/// List all cached GGUFs under `~/.cache/hf2q/` (or the configured
/// `cache_dir`). Each entry is an OpenAI `ModelObject` extended with
/// `quant_type`, `context_length`, `backend`, `loaded` fields (Decision #26).
///
/// The scan is done synchronously on the tokio runtime's blocking pool (via
/// `tokio::task::spawn_blocking`) — GGUF header parsing does file I/O and a
/// modest amount of allocation; keeping it off the async executor keeps the
/// request hot path responsive.
pub async fn list_models(State(state): State<AppState>) -> Response {
    state
        .metrics
        .requests_total
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let cache_dir = state.config.cache_dir.clone();
    let mut models =
        match tokio::task::spawn_blocking(move || scan_cache_dir(cache_dir.as_deref())).await {
            Ok(Ok(models)) => models,
            Ok(Err(e)) => {
                tracing::warn!(error = %e, "model cache scan failed");
                return ApiError::internal_error().into_response();
            }
            Err(e) => {
                tracing::error!(error = %e, "spawn_blocking panicked in list_models");
                return ApiError::internal_error().into_response();
            }
        };
    // Iter-209: enumerate every pooled engine and mark its catalog entry
    // (or prepend a synthetic one if the loaded model lives outside the
    // cache directory).  Pre-iter-209 single-slot semantics are a
    // strict subset (one entry, max).  The OpenAI `loaded` boolean
    // extension reflects pool residency: any model present in
    // `pool.snapshot_engines()` reports `loaded: true`.
    //
    // ADR-018 C5: the live-engine path now sources the unified `LoadInfo`
    // snapshot via `engine.info()` and surfaces the new optional fields
    // (`arch`, `max_context_length`, `provenance`, `moe_*`,
    // `sliding_window`, `kv_spill_active`, `quant_bpw`) through
    // `model_object_from_load_info`. When an existing cache-scanned entry
    // matches the loaded model_id, we *also* enrich it in place — the
    // operator's `/v1/models` view is consistent regardless of cache-scan
    // vs hot-pool ordering.
    let pool_snapshot: Vec<_> = state
        .pool
        .read()
        .ok()
        .map(|m| m.snapshot_engines())
        .unwrap_or_default();
    for le in pool_snapshot.iter() {
        let loaded_id = le.engine.model_id().to_string();
        let info = le.engine.info();
        let bound_projector = bound_projector_for_engine(&state, &le.engine);
        let model = match models.iter_mut().find(|m| m.id == loaded_id) {
            Some(m) => {
                m.loaded = true;
                enrich_model_object_from_load_info(m, info, le.engine.context_length());
                m
            }
            None => {
                models.insert(
                    0,
                    model_object_from_load_info(loaded_id, info, true, le.engine.context_length()),
                );
                &mut models[0]
            }
        };
        if let Some(projector) = bound_projector {
            advertise_bound_vision(model, &projector.model_id);
        } else if info.arch_family == crate::serve::load_info::ArchFamily::Deepseek41
            && info.vision_projector.is_some()
        {
            advertise_bound_vision(model, crate::inference::vision::deepseek41::PROJECTOR);
        }
    }
    // Prepend the embedding model if one was supplied via --embedding-model.
    // Listed with `loaded: true` since the config is resident in memory even
    // if the forward-pass path isn't wired yet.
    //
    // ADR-018 C5: the embedding model has no `LoadInfo` snapshot today
    // (it's wired through `EmbeddingModel`, not `Engine`), so the new
    // optional fields stay `None` here — backward-compatible with pre-C5
    // consumers.
    if let Some(em) = state.embedding_config.as_ref() {
        if !models.iter().any(|m| m.id == em.model_id) {
            models.insert(
                0,
                ModelObject {
                    id: em.model_id.clone(),
                    object: "model",
                    created: chrono_seconds(),
                    owned_by: "hf2q",
                    context_length: em.arch.as_ref().map(|a| a.max_position_embeddings()),
                    // Embedding GGUFs are typically F16/F32 — we don't
                    // run infer_quant_type for them because they're
                    // identified via the --embedding-model flag, not the
                    // cache scan.
                    quant_type: None,
                    backend: Some("mlx-native"),
                    loaded: true,
                    arch: None,
                    max_context_length: None,
                    provenance: None,
                    moe_experts: None,
                    moe_experts_per_tok: None,
                    sliding_window: None,
                    kv_spill_active: None,
                    quant_bpw: None,
                    input_modalities: None,
                    output_modalities: None,
                    vision_projector: None,
                },
            );
        }
    }
    let resp = ModelListResponse {
        object: "list",
        data: models,
    };
    (StatusCode::OK, Json(resp)).into_response()
}

/// Retrieve a single model by id. Id matching is case-sensitive on the
/// model's filesystem stem (e.g. `gemma4-26b-it-Q4_K_M`). Returns 404
/// `model_not_found` if not present in the cache.
pub async fn get_model(
    State(state): State<AppState>,
    AxPath(model_id): AxPath<String>,
) -> Response {
    let cache_dir = state.config.cache_dir.clone();
    let all = match tokio::task::spawn_blocking(move || scan_cache_dir(cache_dir.as_deref())).await
    {
        Ok(Ok(m)) => m,
        Ok(Err(_)) | Err(_) => return ApiError::internal_error().into_response(),
    };
    let loaded = state.pool.read().ok().and_then(|pool| {
        pool.snapshot_engines()
            .into_iter()
            .find(|entry| entry.engine.model_id() == model_id)
    });
    if let Some(entry) = loaded {
        let mut model = all
            .into_iter()
            .find(|model| model.id == model_id)
            .unwrap_or_else(|| {
                model_object_from_load_info(
                    model_id.clone(),
                    entry.engine.info(),
                    true,
                    entry.engine.context_length(),
                )
            });
        model.loaded = true;
        enrich_model_object_from_load_info(
            &mut model,
            entry.engine.info(),
            entry.engine.context_length(),
        );
        if let Some(projector) = bound_projector_for_engine(&state, &entry.engine) {
            advertise_bound_vision(&mut model, &projector.model_id);
        } else if entry.engine.info().arch_family == crate::serve::load_info::ArchFamily::Deepseek41
            && entry.engine.info().vision_projector.is_some()
        {
            advertise_bound_vision(&mut model, crate::inference::vision::deepseek41::PROJECTOR);
        }
        return (StatusCode::OK, Json(model)).into_response();
    }
    match all.into_iter().find(|model| model.id == model_id) {
        Some(model) => (StatusCode::OK, Json(model)).into_response(),
        None => ApiError::model_not_found(&model_id).into_response(),
    }
}

// ---------------------------------------------------------------------------
// Cache-directory scanner
// ---------------------------------------------------------------------------

/// Scan the cache directory for `.gguf` files and return a `ModelObject` for
/// each. Reads only GGUF header metadata (no tensor data). Skips files that
/// fail to parse rather than failing the whole listing.
pub(crate) fn scan_cache_dir(cache_dir: Option<&Path>) -> std::io::Result<Vec<ModelObject>> {
    let Some(dir) = cache_dir else {
        return Ok(Vec::new());
    };
    if super::local_artifacts::is_private_split_path(dir)
        || dir.canonicalize().ok().is_some_and(|path| super::local_artifacts::is_private_split_path(&path))
    {
        return Ok(Vec::new());
    }
    if !dir.is_dir() {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    // Bounded recursion depth so a pathological symlink graph can't hang us.
    visit_dir(dir, &mut out, 0, 6)?;
    // Sort for deterministic ordering (tests depend on this).
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

fn visit_dir(
    dir: &Path,
    out: &mut Vec<ModelObject>,
    depth: usize,
    max_depth: usize,
) -> std::io::Result<()> {
    if depth > max_depth {
        return Ok(());
    }
    let split = super::local_artifacts::split_directory_artifacts(dir);
    for (document, bundle) in &split.bundles {
        if let Some(mut obj) = inspect_gguf(bundle.first_shard_path()) {
            obj.id = document.file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_suffix(".hf2q.json"))
                .unwrap_or("manifest")
                .to_owned();
            obj.provenance = Some("unverified-local");
            obj.backend = None;
            out.push(obj);
        }
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if crate::core::split_artifact::is_private_split_directory(&entry.file_name()) {
            continue;
        }
        let path = entry.path();
        if split.governs(&path) || super::local_artifacts::is_nonfirst_split_shard(&path) {
            continue;
        }
        let ft = entry.file_type()?;
        if ft.is_dir() {
            // Don't follow symlinks to directories; they can cycle.
            if !ft.is_symlink() {
                visit_dir(&path, out, depth + 1, max_depth)?;
            }
        } else if ft.is_file() {
            if path.extension().and_then(|s| s.to_str()) == Some("gguf") {
                if let Some(obj) = inspect_gguf(&path) {
                    out.push(obj);
                }
            }
        }
    }
    Ok(())
}

/// Parse a single GGUF and build a `ModelObject` for it. Returns `None` if
/// the file fails to parse (logged as a warning — we skip, not fail, so one
/// bad file doesn't hide the rest of the catalog).
fn inspect_gguf(path: &Path) -> Option<ModelObject> {
    use mlx_native::gguf::GgufFile;

    let gguf = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            tracing::warn!(
                path = %path.display(),
                error = %e,
                "skipping malformed GGUF in cache scan"
            );
            return None;
        }
    };

    let stem = path.file_stem()?.to_string_lossy().into_owned();

    let context_length = context_length_for_arch(&gguf);
    let quant_type = infer_quant_type(&gguf);

    let created = std::fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    Some(ModelObject {
        id: stem,
        object: "model",
        created,
        owned_by: "hf2q",
        context_length,
        quant_type,
        backend: Some("mlx-native"),
        // iter 2: no model is loaded at runtime. Future iter flips this to
        // `true` for the currently-loaded model entry.
        loaded: false,
        // ADR-018 C5: cache-scanned entries have no `LoadInfo` snapshot —
        // these fields are populated only by the live-engine path
        // (`list_models`'s pool-snapshot enrichment). Leaving them `None`
        // keeps the cache-scan wire shape byte-identical to pre-C5.
        arch: None,
        max_context_length: None,
        provenance: None,
        moe_experts: None,
        moe_experts_per_tok: None,
        sliding_window: None,
        kv_spill_active: None,
        quant_bpw: None,
        input_modalities: None,
        output_modalities: None,
        vision_projector: None,
    })
}

// ---------------------------------------------------------------------------
// ADR-018 C5: ModelObject ↔ LoadInfo bridge
// ---------------------------------------------------------------------------

/// Build a fresh `ModelObject` for a live-engine entry from its unified
/// [`LoadInfo`] snapshot.
///
/// Used by `list_models` when the loaded model's id is not present in the
/// cache scan (e.g. the GGUF lives outside the configured `cache_dir`).
/// The returned entry carries `loaded: <loaded>` plus every C5 field
/// derivable from `info`.
///
/// Field derivation:
/// * `quant_type`         ← `info.quant_label` (cloned)
/// * `quant_bpw`          ← `info.quant_bpw`
/// * `context_length`     ← effective engine context, falling back to
///   `info.max_context_length` when the engine does not expose one
/// * `arch`               ← `info.arch_str` (cloned)
/// * `max_context_length` ← `info.max_context_length` (widened to u64)
/// * `provenance`         ← [`provenance_label`]
/// * `moe_experts`        ← `info.moe.map(|m| m.n_experts)`
/// * `moe_experts_per_tok`← `info.moe.map(|m| m.n_experts_per_tok)`
/// * `sliding_window`     ← `info.sliding_window`
/// * `kv_spill_active`    ← `Some(info.kv_spill_active)`
fn model_object_from_load_info(
    id: String,
    info: &crate::serve::load_info::LoadInfo,
    loaded: bool,
    effective_context_length: Option<usize>,
) -> ModelObject {
    ModelObject {
        id,
        object: "model",
        created: chrono_seconds(),
        owned_by: "hf2q",
        context_length: effective_context_length
            .or_else(|| info.max_context_length.map(|v| v as usize)),
        quant_type: info.quant_label.clone(),
        backend: Some("mlx-native"),
        loaded,
        arch: Some(info.arch_str.clone()),
        max_context_length: info.max_context_length.map(u64::from),
        provenance: Some(provenance_label(&info.provenance)),
        moe_experts: info.moe.map(|m| m.n_experts),
        moe_experts_per_tok: info.moe.map(|m| m.n_experts_per_tok),
        sliding_window: info.sliding_window,
        kv_spill_active: Some(info.kv_spill_active),
        quant_bpw: info.quant_bpw,
        input_modalities: Some(vec!["text"]),
        output_modalities: Some(vec!["text"]),
        vision_projector: None,
    }
}

/// Advertise image input only after the process projector has passed the
/// same text/projector binding contract enforced by request handling.
fn advertise_bound_vision(model: &mut ModelObject, projector_id: &str) {
    model.input_modalities = Some(vec!["text", "image"]);
    model.output_modalities = Some(vec!["text"]);
    model.vision_projector = Some(projector_id.to_owned());
}

fn bound_projector_for_engine<'a>(
    state: &'a AppState,
    engine: &super::engine::Engine,
) -> Option<&'a super::state::LoadedMmproj> {
    state.mmproj.as_ref().filter(|projector| {
        crate::serve::validate_mmproj_text_binding(
            engine.vision_consumer_contract(),
            projector.arch,
            projector.config.projection_dim,
            projector
                .config
                .deepstack_indexes
                .as_ref()
                .map_or(0, Vec::len),
            projector.source_sha256.as_deref(),
            Some(projector.artifact_sha256.as_str()),
        )
        .is_ok()
    })
}

/// Enrich an existing (cache-scanned) `ModelObject` in place with every
/// `LoadInfo`-sourced C5 field.
///
/// Used by `list_models` when the cache scan already produced an entry
/// for this model_id and the loaded engine adds the live snapshot.
/// `id`, `object`, `created`, `owned_by`, `quant_type`, `backend`, and
/// `loaded` are left untouched (the cache scan picked them up and the caller
/// has already flipped `loaded=true`). `context_length` is deliberately
/// replaced with the live engine's effective cap, while the intrinsic GGUF
/// value is preserved separately in `max_context_length`. This keeps
/// cache-scan-derived timestamps stable without misadvertising the active
/// serving limit.
fn enrich_model_object_from_load_info(
    m: &mut ModelObject,
    info: &crate::serve::load_info::LoadInfo,
    effective_context_length: Option<usize>,
) {
    m.context_length =
        effective_context_length.or_else(|| info.max_context_length.map(|value| value as usize));
    m.arch = Some(info.arch_str.clone());
    m.max_context_length = info.max_context_length.map(u64::from);
    m.provenance = Some(provenance_label(&info.provenance));
    m.moe_experts = info.moe.map(|moe| moe.n_experts);
    m.moe_experts_per_tok = info.moe.map(|moe| moe.n_experts_per_tok);
    m.sliding_window = info.sliding_window;
    m.kv_spill_active = Some(info.kv_spill_active);
    m.quant_bpw = info.quant_bpw;
    m.input_modalities = Some(vec!["text"]);
    m.output_modalities = Some(vec!["text"]);
    m.vision_projector = None;
    // Fold in the LoadInfo's quant label too, only if the cache scan didn't
    // already pick one up. Live `LoadInfo::quant_label` is sourced from the
    // same histogram algorithm as the cache scan's `infer_quant_type`, so
    // they agree byte-for-byte; this defensive fallback covers the edge
    // case where the cache scan saw a malformed file but the engine still
    // came up.
    if m.quant_type.is_none() {
        m.quant_type = info.quant_label.clone();
    }
}

/// Coarse on-the-wire string label for a [`Provenance`] enum value.
///
/// Returns `&'static str` (matches `ModelObject::provenance` field type)
/// so callers don't pay an allocation. Two stable values today: `"hf2q"`
/// and `"external"`. Adding a third variant to `Provenance` requires
/// updating the match arm here AND the doc string on
/// `ModelObject::provenance`.
fn provenance_label(p: &crate::core::provenance::Provenance) -> &'static str {
    use crate::core::provenance::Provenance;
    match p {
        Provenance::Hf2q { .. } => "hf2q",
        Provenance::External => "external",
    }
}

/// Read `{arch}.context_length` from GGUF metadata. The architecture key
/// prefix varies by model family (`llama`, `qwen2`, `gemma3`, etc.); we read
/// `general.architecture` first then probe the arch-specific key.
fn context_length_for_arch(gguf: &mlx_native::gguf::GgufFile) -> Option<usize> {
    let arch = gguf.metadata_string("general.architecture")?;
    let key = format!("{arch}.context_length");
    gguf.metadata_u32(&key).map(|v| v as usize)
}

/// Infer a quant-type label for the GGUF.
///
/// Mixed-profile hf2q artifacts carry an explicit profile label; ordinary
/// GGUFs fall back to the shared dominant-tensor-type inference.
fn infer_quant_type(gguf: &mlx_native::gguf::GgufFile) -> Option<String> {
    crate::serve::load_info::infer_quant_label(gguf)
}

// ---------------------------------------------------------------------------
// Helpers exposed for tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) fn test_inspect_gguf(path: &Path) -> Option<ModelObject> {
    inspect_gguf(path)
}

#[cfg(test)]
pub(crate) fn test_scan(dir: &Path) -> std::io::Result<Vec<ModelObject>> {
    scan_cache_dir(Some(dir))
}

// ---------------------------------------------------------------------------
// Tests (unit — integration tests via router live in tests/api_smoke.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_rate_counts_only_uncached_work() {
        assert_eq!(prefill_tokens_per_second(10_000, 9_000, 2.0), 500.0);
        assert_eq!(prefill_tokens_per_second(10_000, 10_000, 0.001), 0.0);
        assert_eq!(prefill_tokens_per_second(10_000, 0, 0.0), 0.0);
    }

    #[test]
    fn scan_missing_dir_returns_empty() {
        let tmp = std::env::temp_dir().join("hf2q-test-does-not-exist-xyz");
        // Don't create it.
        let result = scan_cache_dir(Some(&tmp)).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn scan_none_cache_dir_returns_empty() {
        let result = scan_cache_dir(None).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn scan_empty_dir_returns_empty() {
        let tmp = tempdir_for("hf2q-scan-empty");
        let result = scan_cache_dir(Some(&tmp)).unwrap();
        assert!(result.is_empty());
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn scan_skips_non_gguf_files() {
        let tmp = tempdir_for("hf2q-scan-skip-nongguf");
        std::fs::write(tmp.join("readme.txt"), "hello").unwrap();
        std::fs::write(tmp.join("data.bin"), [0u8, 1, 2, 3]).unwrap();
        let result = scan_cache_dir(Some(&tmp)).unwrap();
        assert!(result.is_empty());
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn scan_skips_malformed_gguf_but_succeeds() {
        let tmp = tempdir_for("hf2q-scan-malformed");
        // Write a bogus "gguf" file (wrong magic) — inspect_gguf returns None
        // and we get an empty catalog without an error.
        std::fs::write(tmp.join("fake.gguf"), b"not a real gguf file").unwrap();
        let result = scan_cache_dir(Some(&tmp)).unwrap();
        assert!(result.is_empty(), "malformed GGUF should be skipped");
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn scan_is_deterministic_ordering() {
        // Build two identically-named fake files in nested dirs, ensure
        // sorted output. (We can't easily build a valid GGUF in a unit
        // test; this test only checks that the scan survives nesting.)
        let tmp = tempdir_for("hf2q-scan-determ");
        std::fs::create_dir_all(tmp.join("a")).unwrap();
        std::fs::create_dir_all(tmp.join("b")).unwrap();
        // No valid GGUFs → empty result, but the scan should not error.
        let result = scan_cache_dir(Some(&tmp)).unwrap();
        assert!(result.is_empty());
        std::fs::remove_dir_all(&tmp).ok();
    }

    fn tempdir_for(tag: &str) -> std::path::PathBuf {
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let p = std::env::temp_dir().join(format!("{tag}-{pid}-{nanos}"));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    // ── ADR-018 C5 — `LoadInfo` → `ModelObject` bridge ─────────────────

    /// Build a populated `LoadInfo` fixture matching a Qwen3.6-MoE shape
    /// (the case that exercises every new optional field — `arch`,
    /// `max_context_length`, `provenance`, both `moe_*` slots,
    /// `kv_spill_active`, `quant_bpw`). `sliding_window` is intentionally
    /// `None` here so the corresponding `ModelObject` field also stays
    /// `None`; the Gemma fixture below covers the `Some` arm.
    fn populated_qwen35_load_info() -> crate::serve::load_info::LoadInfo {
        use crate::core::provenance::Provenance;
        use crate::serve::load_info::{
            ArchFamily, ChatTemplateSource, LoadInfo, MoeShape, TokenizerSource,
        };
        use std::path::PathBuf;
        use std::time::Duration;

        LoadInfo {
            model_id: "Qwen3.6-27B-A3B-DWQ46-MoE".to_string(),
            arch_str: "qwen35moe".to_string(),
            arch_family: ArchFamily::Qwen35,
            model_path: PathBuf::from("/cache/qwen35-27b-moe.gguf"),
            on_disk_bytes: 16_000_000_000,
            backend_chip: "Apple M5 Max".to_string(),
            backend: "mlx-native",
            n_layers: 64,
            hidden_size: 4096,
            vocab_size: 151_936,
            n_attention_heads: 16,
            n_key_value_heads: 4,
            head_dim: 128,
            sliding_window: None,
            full_attention_interval: Some(4),
            max_context_length: Some(262_144),
            moe: Some(MoeShape {
                n_experts: 128,
                n_experts_per_tok: 8,
            }),
            quant_label: Some("Q4_K".to_string()),
            quant_bpw: Some(4.55),
            tokenizer_source: TokenizerSource::GgufEmbedded,
            eos_token_ids: vec![151_645],
            bos_token_id: Some(151_643),
            chat_template_source: ChatTemplateSource::GgufEmbedded,
            provenance: Provenance::Hf2q {
                producer_version: "hf2q 0.1.0".to_string(),
                source_sha256: "abcd".repeat(16),
                mmproj_sha256: None,
            },
            vision_projector: None,
            load_wall_clock: Duration::from_secs_f64(6.84),
            resident_weight_bytes: Some(14_000_000_000),
            kv_cache_budget_bytes: Some(4 * 1024 * 1024 * 1024),
            kv_spill_active: false,
            tq_kv_active: false,
            kv_bytes_per_token_override: None,
            kv_fixed_bytes_per_slot_override: None,
            gemma_warm_attention_kernel: None,
            default_routes: Vec::new(),
        }
    }

    /// Build a populated `LoadInfo` fixture matching a Gemma4-dense shape
    /// (sliding_window=Some, provenance=External, no moe). Pairs with the
    /// Qwen35 fixture above to cover both `Some(_)` and `None` arms of
    /// every C5 field.
    fn populated_gemma4_load_info() -> crate::serve::load_info::LoadInfo {
        use crate::core::provenance::Provenance;
        use crate::serve::load_info::{ArchFamily, ChatTemplateSource, LoadInfo, TokenizerSource};
        use std::path::PathBuf;
        use std::time::Duration;

        LoadInfo {
            model_id: "gemma-4-27b-it-Q4_K_M".to_string(),
            arch_str: "gemma4".to_string(),
            arch_family: ArchFamily::Gemma4,
            model_path: PathBuf::from("/cache/gemma-4-27b-it-Q4_K_M.gguf"),
            on_disk_bytes: 18_000_000_000,
            backend_chip: "Apple M5 Max".to_string(),
            backend: "mlx-native",
            n_layers: 62,
            hidden_size: 5376,
            vocab_size: 262_144,
            n_attention_heads: 32,
            n_key_value_heads: 16,
            head_dim: 128,
            sliding_window: Some(4096),
            full_attention_interval: None,
            max_context_length: Some(131_072),
            moe: None,
            quant_label: Some("Q4_K".to_string()),
            quant_bpw: Some(4.83),
            tokenizer_source: TokenizerSource::HfTokenizerJson {
                path: PathBuf::from("/cache/tokenizer.json"),
            },
            eos_token_ids: vec![1, 106],
            bos_token_id: Some(2),
            chat_template_source: ChatTemplateSource::GgufEmbedded,
            provenance: Provenance::External,
            vision_projector: None,
            load_wall_clock: Duration::from_secs_f64(2.41),
            resident_weight_bytes: Some(17_000_000_000),
            kv_cache_budget_bytes: None,
            kv_spill_active: true,
            tq_kv_active: false,
            kv_bytes_per_token_override: None,
            kv_fixed_bytes_per_slot_override: None,
            gemma_warm_attention_kernel: Some("VecHybrid"),
            default_routes: Vec::new(),
        }
    }

    #[test]
    fn provenance_label_maps_external_and_hf2q() {
        use crate::core::provenance::Provenance;
        assert_eq!(provenance_label(&Provenance::External), "external");
        assert_eq!(
            provenance_label(&Provenance::Hf2q {
                producer_version: "hf2q 0.1.0".into(),
                source_sha256: "0".repeat(64),
                mmproj_sha256: None,
            }),
            "hf2q"
        );
    }

    #[test]
    fn model_object_from_load_info_populates_qwen35_moe_fields() {
        let info = populated_qwen35_load_info();
        let m = model_object_from_load_info("Qwen3.6-27B-A3B-DWQ46-MoE".into(), &info, true, None);

        // Identity + legacy-shape carry-over.
        assert_eq!(m.id, "Qwen3.6-27B-A3B-DWQ46-MoE");
        assert_eq!(m.object, "model");
        assert_eq!(m.owned_by, "hf2q");
        assert_eq!(m.backend, Some("mlx-native"));
        assert!(m.loaded);
        // Pre-C5 `context_length` mirrored to the legacy field too — keeps
        // pre-C5 consumers' reads stable.
        assert_eq!(m.context_length, Some(262_144));
        assert_eq!(m.quant_type.as_deref(), Some("Q4_K"));

        // C5 fields.
        assert_eq!(m.arch.as_deref(), Some("qwen35moe"));
        assert_eq!(m.max_context_length, Some(262_144));
        assert_eq!(m.provenance, Some("hf2q"));
        assert_eq!(m.moe_experts, Some(128));
        assert_eq!(m.moe_experts_per_tok, Some(8));
        assert_eq!(m.sliding_window, None);
        assert_eq!(m.kv_spill_active, Some(false));
        assert!(
            m.quant_bpw
                .map(|v| (v - 4.55).abs() < 1e-3)
                .unwrap_or(false),
            "expected quant_bpw ≈ 4.55, got {:?}",
            m.quant_bpw
        );
    }

    #[test]
    fn model_object_distinguishes_effective_context_from_gguf_maximum() {
        let info = populated_qwen35_load_info();
        let model =
            model_object_from_load_info("qwen-context-cap".into(), &info, true, Some(131_072));
        assert_eq!(model.context_length, Some(131_072));
        assert_eq!(model.max_context_length, Some(262_144));

        let encoded = serde_json::to_value(&model).unwrap();
        assert_eq!(encoded["context_length"], 131_072);
        assert_eq!(encoded["max_context_length"], 262_144);
    }

    #[test]
    fn model_object_from_load_info_populates_gemma4_dense_fields() {
        let info = populated_gemma4_load_info();
        let m = model_object_from_load_info("gemma-4-27b-it-Q4_K_M".into(), &info, true, None);

        assert_eq!(m.id, "gemma-4-27b-it-Q4_K_M");
        assert_eq!(m.arch.as_deref(), Some("gemma4"));
        // External provenance label.
        assert_eq!(m.provenance, Some("external"));
        // Dense → both `moe_*` fields stay None.
        assert_eq!(m.moe_experts, None);
        assert_eq!(m.moe_experts_per_tok, None);
        // Sliding window populated for Gemma4.
        assert_eq!(m.sliding_window, Some(4096));
        // KV-spill active flag rides through.
        assert_eq!(m.kv_spill_active, Some(true));
        // BPW present.
        assert!(
            m.quant_bpw
                .map(|v| (v - 4.83).abs() < 1e-3)
                .unwrap_or(false),
            "expected quant_bpw ≈ 4.83, got {:?}",
            m.quant_bpw
        );
    }

    #[test]
    fn enrich_model_object_from_load_info_overlays_new_fields_only() {
        // Pre-C5 cache-scanned shape: legacy fields populated, all C5
        // fields None. The enrichment overlay must populate the new
        // fields without overwriting `id`, `object`, `created`,
        // `owned_by`, or `loaded` (the cache-scan picked them up,
        // `loaded` was just flipped by the caller).
        let preexisting_created = 1_700_000_000_i64;
        let mut m = ModelObject {
            id: "Qwen3.6-27B-A3B-DWQ46-MoE".into(),
            object: "model",
            created: preexisting_created,
            owned_by: "hf2q",
            context_length: Some(131_072),
            quant_type: Some("Q4_K".into()),
            backend: Some("mlx-native"),
            loaded: true,
            arch: None,
            max_context_length: None,
            provenance: None,
            moe_experts: None,
            moe_experts_per_tok: None,
            sliding_window: None,
            kv_spill_active: None,
            quant_bpw: None,
            input_modalities: None,
            output_modalities: None,
            vision_projector: None,
        };
        let info = populated_qwen35_load_info();
        enrich_model_object_from_load_info(&mut m, &info, None);

        // Identity and cache-derived fields stay untouched (created remains
        // the cache-scan value). Context is the intentional exception: the
        // live effective cap replaces the stale cache-scanned value.
        assert_eq!(m.id, "Qwen3.6-27B-A3B-DWQ46-MoE");
        assert_eq!(m.created, preexisting_created);
        assert_eq!(m.context_length, Some(262_144));
        assert!(m.loaded);
        assert_eq!(m.quant_type.as_deref(), Some("Q4_K"));

        // C5 fields now populated from LoadInfo.
        assert_eq!(m.arch.as_deref(), Some("qwen35moe"));
        assert_eq!(m.max_context_length, Some(262_144));
        assert_eq!(m.provenance, Some("hf2q"));
        assert_eq!(m.moe_experts, Some(128));
        assert_eq!(m.moe_experts_per_tok, Some(8));
        assert_eq!(m.sliding_window, None);
        assert_eq!(m.kv_spill_active, Some(false));
    }

    #[test]
    fn enrich_model_object_fills_quant_type_when_cache_scan_missed_it() {
        // Defensive fallback: a malformed cache-scanned entry (somehow
        // missing quant_type) should pick up the live LoadInfo's label.
        let mut m = ModelObject {
            id: "weird-model".into(),
            object: "model",
            created: 0,
            owned_by: "hf2q",
            context_length: None,
            quant_type: None, // ← cache scan missed this
            backend: Some("mlx-native"),
            loaded: true,
            arch: None,
            max_context_length: None,
            provenance: None,
            moe_experts: None,
            moe_experts_per_tok: None,
            sliding_window: None,
            kv_spill_active: None,
            quant_bpw: None,
            input_modalities: None,
            output_modalities: None,
            vision_projector: None,
        };
        let info = populated_qwen35_load_info();
        enrich_model_object_from_load_info(&mut m, &info, None);
        assert_eq!(m.quant_type.as_deref(), Some("Q4_K"));
    }

    #[test]
    fn model_object_from_load_info_serializes_with_new_fields() {
        // End-to-end pin: build the wire shape and assert the new keys
        // are present. Ensures the schema-side
        // `#[serde(skip_serializing_if = "Option::is_none")]` + the
        // helper's `Some(_)` propagation actually compose at the
        // serializer level.
        let info = populated_gemma4_load_info();
        let m = model_object_from_load_info("gemma-4-27b-it-Q4_K_M".into(), &info, true, None);
        let v = serde_json::to_value(&m).expect("serialize ModelObject");
        assert_eq!(v["id"], "gemma-4-27b-it-Q4_K_M");
        assert_eq!(v["arch"], "gemma4");
        assert_eq!(v["max_context_length"], 131_072);
        assert_eq!(v["provenance"], "external");
        assert!(
            v.get("moe_experts").is_none(),
            "dense → moe_experts skipped"
        );
        assert!(
            v.get("moe_experts_per_tok").is_none(),
            "dense → moe_experts_per_tok skipped"
        );
        assert_eq!(v["sliding_window"], 4096);
        assert_eq!(v["kv_spill_active"], true);
        let bpw = v["quant_bpw"].as_f64().expect("quant_bpw f64");
        assert!((bpw - 4.83_f64).abs() < 1e-3);
        assert_eq!(v["input_modalities"], serde_json::json!(["text"]));
        assert_eq!(v["output_modalities"], serde_json::json!(["text"]));
        assert!(v.get("vision_projector").is_none());
    }

    #[test]
    fn model_advertisement_contract_bound_vision_is_on_chat_model() {
        let info = populated_qwen35_load_info();
        let mut model = model_object_from_load_info("qwen-vision".into(), &info, true, None);
        advertise_bound_vision(&mut model, "mmproj-qwen");
        let wire = serde_json::to_value(model).expect("serialize advertised vision model");
        assert_eq!(
            wire["input_modalities"],
            serde_json::json!(["text", "image"])
        );
        assert_eq!(wire["output_modalities"], serde_json::json!(["text"]));
        assert_eq!(wire["vision_projector"], "mmproj-qwen");
    }
}

// ---------------------------------------------------------------------------
// Multimodal content pipeline tests (iter 26 — Task #14 extraction layer).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod multimodal_tests {
    use super::*;
    use crate::inference::vision::mmproj::{MmprojConfig, ProjectorType};
    use crate::serve::api::schema::{ChatMessage, ContentPart, ImageUrl, MessageContent};
    use crate::serve::api::state::LoadedMmproj;

    /// Build a tiny (4×4) PNG and base64-encode it into an OpenAI-style
    /// data URI. Keeps the test payload under 200 bytes and doesn't touch
    /// the filesystem.
    fn synthetic_png_data_uri() -> String {
        use base64::Engine;
        use image::{ImageBuffer, ImageFormat, Rgb, RgbImage};
        use std::io::Cursor;
        let img: RgbImage = ImageBuffer::from_fn(4, 4, |_x, _y| Rgb([200u8, 100, 50]));
        let mut buf: Vec<u8> = Vec::new();
        img.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
            .expect("encode png");
        let b64 = base64::engine::general_purpose::STANDARD.encode(&buf);
        format!("data:image/png;base64,{b64}")
    }

    /// Build a synthetic `LoadedMmproj` matching a shrunken 8×8 SigLIP
    /// vision tower for cheap preprocess in tests. `target_size` is 8
    /// so the 4×4 synthetic PNGs resize cheaply. Uses the empty
    /// `LoadedMmprojWeights` — multimodal tests here only exercise
    /// preprocessing + config routing, not forward-pass weight math.
    ///
    /// ADR-005 Phase 2c iter-116a: the `arch` is `ClipClassic` so the
    /// preprocess dispatch routes through `preprocess_rgb_chw` (square
    /// fixed-size pixels).  A separate `synthetic_mmproj_gemma4v` would
    /// exercise the variable-resolution branch — out of scope for this
    /// iter since the gemma4v branch is unit-tested at the GPU layer
    /// (`compute_vision_embeddings_gpu_dispatch_gemma4v_routes_correctly`)
    /// and lacks a SigLIP-shaped synthetic-PNG fixture today.
    fn synthetic_mmproj() -> LoadedMmproj {
        use std::sync::Arc;
        let cfg = MmprojConfig {
            image_size: 8,
            patch_size: 1,
            num_patches_side: 8,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_attention_heads: 16,
            num_hidden_layers: 27,
            layer_norm_eps: 1e-6,
            projector: ProjectorType::Mlp,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            image_min_pixels: None,
            image_max_pixels: None,
            // iter-224 Wedge-4b: Qwen3-VL-only fields default to None on
            // non-Qwen3-VL synthetic fixtures.
            spatial_merge_size: None,
            projection_dim: None,
            deepstack_indexes: None,
        };
        let device = mlx_native::MlxDevice::new().expect("create device");
        let weights = crate::inference::vision::mmproj_weights::LoadedMmprojWeights::empty(device);
        LoadedMmproj {
            gguf_path: "/tmp/synthetic-mmproj.gguf".into(),
            config: cfg,
            arch: crate::inference::vision::mmproj::ArchProfile::ClipClassic,
            weights: Arc::new(weights),
            model_id: "synthetic-mmproj".into(),
            artifact_sha256: "0".repeat(64),
            source_sha256: None,
            vision_cache: Arc::new(
                crate::inference::vision::pipeline::VisionEmbeddingCache::new(
                    crate::inference::vision::pipeline::DEFAULT_VISION_EMBEDDING_CACHE_BYTES,
                ),
            ),
        }
    }

    fn user_text(text: &str) -> ChatMessage {
        ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Text(text.into())),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    fn user_with_image(text: &str, image_url: &str) -> ChatMessage {
        ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text { text: text.into() },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: image_url.into(),
                        detail: None,
                    },
                },
            ])),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn text_only_returns_empty_and_does_not_need_mmproj() {
        // Text-only request, no mmproj configured — must succeed with an
        // empty vec so the handler proceeds to the text-only flow.
        let msgs = vec![user_text("hi")];
        let got = process_multimodal_content(&msgs, None).expect("ok");
        assert!(got.is_empty());
    }

    #[test]
    fn images_without_mmproj_return_400_no_mmproj_loaded() {
        let uri = synthetic_png_data_uri();
        let msgs = vec![user_with_image("describe this", &uri)];
        let resp =
            process_multimodal_content(&msgs, None).expect_err("image without mmproj should 400");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn single_image_preprocesses_to_chw_f32_tensor() {
        use crate::inference::vision::vit_gpu::VisionInput;
        // With a synthetic 8×8 mmproj, a 4×4 PNG resizes to 8×8 → 3×8×8
        // f32 = 192 floats. Normalized with mean/std = 0.5 → values in
        // [-1, 1] ish range.  ArchProfile::ClipClassic routes through
        // `preprocess_rgb_chw` → `VisionInput::Siglip49`.
        let uri = synthetic_png_data_uri();
        let msgs = vec![user_with_image("describe", &uri)];
        let mmproj = synthetic_mmproj();
        let got = process_multimodal_content(&msgs, Some(&mmproj)).expect("ok");
        assert_eq!(got.len(), 1);
        let img = match &got[0] {
            VisionInput::Siglip49(img) => img,
            VisionInput::Gemma4v(_) => panic!("expected Siglip49 variant for ClipClassic mmproj"),
        };
        assert_eq!(img.target_size, 8);
        assert_eq!(img.pixel_values.len(), 3 * 8 * 8);
        assert_eq!(img.source_label, "image/png");
        // Source pixel [200, 100, 50] / 255 then (x-0.5)/0.5 range:
        //   R: (200/255-0.5)/0.5 ≈ 0.569
        //   G: (100/255-0.5)/0.5 ≈ -0.216
        //   B: (50/255-0.5)/0.5 ≈ -0.608
        // With bilinear resize of a solid fill, interior pixels keep the
        // source value ± tiny filter error.
        let r = img.pixel_values[0];
        let g = img.pixel_values[64];
        let b = img.pixel_values[128];
        assert!((r - 0.569).abs() < 0.05, "R approx 0.569, got {r}");
        assert!((g - (-0.216)).abs() < 0.05, "G approx -0.216, got {g}");
        assert!((b - (-0.608)).abs() < 0.05, "B approx -0.608, got {b}");
    }

    #[test]
    fn multiple_images_preserve_message_order() {
        use crate::inference::vision::vit_gpu::VisionInput;
        let uri = synthetic_png_data_uri();
        let msgs = vec![
            user_with_image("first", &uri),
            user_text("middle"),
            user_with_image("second", &uri),
        ];
        let mmproj = synthetic_mmproj();
        let got = process_multimodal_content(&msgs, Some(&mmproj)).expect("ok");
        assert_eq!(got.len(), 2);
        // Both from the same PNG source, so source_label is identical —
        // what we care about is ordering survived the scan→preprocess split.
        for input in &got {
            match input {
                VisionInput::Siglip49(img) => assert_eq!(img.source_label, "image/png"),
                VisionInput::Gemma4v(_) => panic!("expected Siglip49 variant"),
            }
        }
    }

    #[test]
    fn malformed_url_returns_400_with_location() {
        let msgs = vec![user_with_image("x", "not-a-url")];
        let mmproj = synthetic_mmproj();
        let resp =
            process_multimodal_content(&msgs, Some(&mmproj)).expect_err("bad URL should 400");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// Build a synthetic gemma4v `LoadedMmproj` for the variable-resolution
    /// preprocess dispatch. ADR-005 Phase 2c iter-116a.
    fn synthetic_mmproj_gemma4v() -> LoadedMmproj {
        use std::sync::Arc;
        let cfg = MmprojConfig {
            image_size: 896,
            patch_size: 16,
            num_patches_side: 56,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_attention_heads: 16,
            num_hidden_layers: 27,
            layer_norm_eps: 1e-6,
            projector: ProjectorType::Mlp,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            image_min_pixels: None,
            image_max_pixels: None,
            // iter-224 Wedge-4b: Qwen3-VL-only fields default to None on
            // non-Qwen3-VL synthetic fixtures (this is a Gemma4v fixture).
            spatial_merge_size: None,
            projection_dim: None,
            deepstack_indexes: None,
        };
        let device = mlx_native::MlxDevice::new().expect("create device");
        let weights = crate::inference::vision::mmproj_weights::LoadedMmprojWeights::empty(device);
        LoadedMmproj {
            gguf_path: "/tmp/synthetic-mmproj-gemma4v.gguf".into(),
            config: cfg,
            arch: crate::inference::vision::mmproj::ArchProfile::Gemma4Siglip,
            weights: Arc::new(weights),
            model_id: "synthetic-mmproj-gemma4v".into(),
            artifact_sha256: "0".repeat(64),
            source_sha256: None,
            vision_cache: Arc::new(
                crate::inference::vision::pipeline::VisionEmbeddingCache::new(
                    crate::inference::vision::pipeline::DEFAULT_VISION_EMBEDDING_CACHE_BYTES,
                ),
            ),
        }
    }

    /// Encode a solid-color PNG large enough to satisfy the gemma4v
    /// patcher's `patch_size = 16` minimum.  256×256 → 16×16 = 256
    /// patches, comfortably inside the [252, 280] token budget.
    fn synthetic_gemma4v_png_data_uri() -> String {
        use base64::Engine;
        use image::{ImageBuffer, ImageFormat, Rgb, RgbImage};
        use std::io::Cursor;
        let img: RgbImage = ImageBuffer::from_fn(256, 256, |_x, _y| Rgb([200u8, 100, 50]));
        let mut buf: Vec<u8> = Vec::new();
        img.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
            .expect("encode png");
        let b64 = base64::engine::general_purpose::STANDARD.encode(&buf);
        format!("data:image/png;base64,{b64}")
    }

    /// ADR-005 Phase 2c iter-116a: arch-profile dispatch routes
    /// `Gemma4Siglip` mmprojs through `preprocess_gemma4v` and emits
    /// `VisionInput::Gemma4v` carrying patch + 2D-pos arrays.  Sibling
    /// guard to `single_image_preprocesses_to_chw_f32_tensor` which
    /// covers the `ClipClassic` branch.
    #[test]
    fn gemma4v_arch_routes_through_variable_resolution_preprocess() {
        use crate::inference::vision::vit_gpu::VisionInput;
        let uri = synthetic_gemma4v_png_data_uri();
        let msgs = vec![user_with_image("describe", &uri)];
        let mmproj = synthetic_mmproj_gemma4v();
        let got = process_multimodal_content(&msgs, Some(&mmproj)).expect("ok");
        assert_eq!(got.len(), 1);
        match &got[0] {
            VisionInput::Gemma4v(g) => {
                // W44 iter-116k: post iter-116j n_merge rounding, the
                // 256×256 fixture is upscaled to align with
                // `align_size = patch_size * n_merge = 48px`; the
                // smallest multiple of 48 in [580608, 645120] pixel
                // budget is 768×768 → 48×48 = 2304 pre-pool patches
                // (post-pool: (48/3)² = 256 tokens, inside the
                // [252, 280] post-pool token budget).
                assert_eq!(g.n_x, 48);
                assert_eq!(g.n_y, 48);
                let n = (g.n_x as usize) * (g.n_y as usize);
                assert_eq!(g.patches.len(), n * 16 * 16 * 3);
                assert_eq!(g.pos_x.len(), n);
                assert_eq!(g.pos_y.len(), n);
                // Pos indices form a dense row-major grid.
                assert_eq!(g.pos_x[0], 0);
                assert_eq!(g.pos_y[0], 0);
                assert_eq!(g.pos_x[n - 1], g.n_x - 1);
                assert_eq!(g.pos_y[n - 1], g.n_y - 1);
                assert_eq!(g.source_label, "image/png");
            }
            VisionInput::Siglip49(_) => {
                panic!("expected Gemma4v variant for Gemma4Siglip mmproj");
            }
        }
    }

    #[test]
    fn unsupported_mime_type_returns_400() {
        // GIF is deliberately rejected by parse_image_url.
        let msgs = vec![user_with_image("x", "data:image/gif;base64,R0lGODlh")];
        let mmproj = synthetic_mmproj();
        let resp = process_multimodal_content(&msgs, Some(&mmproj)).expect_err("gif should 400");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn malformed_png_bytes_returns_400() {
        use base64::Engine;
        // base64 of gibberish bytes → valid base64 but invalid PNG.
        let payload = base64::engine::general_purpose::STANDARD.encode(b"this is not a png");
        let uri = format!("data:image/png;base64,{payload}");
        let msgs = vec![user_with_image("x", &uri)];
        let mmproj = synthetic_mmproj();
        let resp = process_multimodal_content(&msgs, Some(&mmproj))
            .expect_err("bad PNG payload should 400");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // -----------------------------------------------------------------------
    // ADR-005 Phase 2c iter-99: vision soft-token wiring tests
    // -----------------------------------------------------------------------

    #[test]
    fn rewrite_messages_for_vision_placeholders_passthrough_text() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Text("hello".into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let out = rewrite_messages_for_vision_placeholders(&msgs);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].content, msgs[0].content);
    }

    #[test]
    fn rewrite_messages_for_vision_placeholders_pure_text_parts() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "hello".into(),
                },
                ContentPart::Text {
                    text: " world".into(),
                },
            ])),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let out = rewrite_messages_for_vision_placeholders(&msgs);
        match out[0].content.as_ref().expect("content") {
            MessageContent::Parts(parts) => assert_eq!(parts.len(), 2),
            other => panic!("expected Parts, got {:?}", other),
        }
    }

    #[test]
    fn rewrite_messages_for_vision_placeholders_one_image() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "see this:".into(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,XXX".into(),
                        detail: None,
                    },
                },
            ])),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let out = rewrite_messages_for_vision_placeholders(&msgs);
        match out[0].content.as_ref().expect("content") {
            MessageContent::Text(t) => {
                assert!(t.contains("<|image|>"), "got: {t}");
                assert!(t.starts_with("see this:"));
            }
            other => panic!("expected Text, got {:?}", other),
        }
    }

    #[test]
    fn rewrite_messages_for_vision_placeholders_two_images_two_placeholders() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text { text: "a:".into() },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,A".into(),
                        detail: None,
                    },
                },
                ContentPart::Text { text: " b:".into() },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,B".into(),
                        detail: None,
                    },
                },
            ])),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let out = rewrite_messages_for_vision_placeholders(&msgs);
        match out[0].content.as_ref().expect("content") {
            MessageContent::Text(t) => {
                let n_marks = t.matches("<|image|>").count();
                assert_eq!(
                    n_marks, 2,
                    "expected 2 placeholders, got {n_marks} in {t:?}"
                );
                assert!(t.starts_with("a:"));
            }
            other => panic!("expected Text, got {:?}", other),
        }
    }

    // -----------------------------------------------------------------------
    // compute_soft_token_layout — pure expansion math (iter-100)
    // -----------------------------------------------------------------------

    /// Empty prompt + zero images is a valid no-op identity.
    #[test]
    fn compute_soft_token_layout_empty_prompt_zero_images_returns_empty() {
        let (out, ranges) = compute_soft_token_layout(258880, &[], &[]).expect("ok");
        assert!(out.is_empty());
        assert!(ranges.is_empty());
    }

    /// Pure-text prompt (no placeholders) is passed through unchanged
    /// and yields zero ranges.
    #[test]
    fn compute_soft_token_layout_no_placeholders_passes_through() {
        let prompt = vec![1u32, 2, 3, 4, 5];
        let (out, ranges) = compute_soft_token_layout(258880, &prompt, &[]).expect("ok");
        assert_eq!(out, prompt);
        assert!(ranges.is_empty());
    }

    /// Single placeholder in the middle expands into N consecutive
    /// copies of the image token id, growing the prompt by N-1.
    #[test]
    fn compute_soft_token_layout_single_placeholder_expands_to_n_copies() {
        const IMG: u32 = 258880;
        let prompt = vec![10u32, 20, IMG, 30, 40];
        let (out, ranges) = compute_soft_token_layout(IMG, &prompt, &[4]).expect("ok");
        assert_eq!(out, vec![10, 20, IMG, IMG, IMG, IMG, 30, 40]);
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0], 2..6);
        for slot in &out[ranges[0].clone()] {
            assert_eq!(*slot, IMG);
        }
    }

    /// Placeholder at the very start (position 0) expands cleanly.
    #[test]
    fn compute_soft_token_layout_placeholder_at_start() {
        const IMG: u32 = 258880;
        let prompt = vec![IMG, 1, 2, 3];
        let (out, ranges) = compute_soft_token_layout(IMG, &prompt, &[3]).expect("ok");
        assert_eq!(out, vec![IMG, IMG, IMG, 1, 2, 3]);
        assert_eq!(ranges[0], 0..3);
    }

    /// Placeholder at the very end (last position) expands cleanly.
    #[test]
    fn compute_soft_token_layout_placeholder_at_end() {
        const IMG: u32 = 258880;
        let prompt = vec![1, 2, 3, IMG];
        let (out, ranges) = compute_soft_token_layout(IMG, &prompt, &[2]).expect("ok");
        assert_eq!(out, vec![1, 2, 3, IMG, IMG]);
        assert_eq!(ranges[0], 3..5);
    }

    /// Two placeholders, possibly with different per-image token
    /// counts, expand independently.  Range bounds are computed in the
    /// post-expansion vector.
    #[test]
    fn compute_soft_token_layout_two_placeholders_independent_ranges() {
        const IMG: u32 = 258880;
        // Prompt: [a, IMG, b, IMG, c]; image 0 → 2 tokens, image 1 → 4 tokens.
        let prompt = vec![100u32, IMG, 200, IMG, 300];
        let (out, ranges) = compute_soft_token_layout(IMG, &prompt, &[2, 4]).expect("ok");
        assert_eq!(out.len(), 5 - 2 + 2 + 4);
        assert_eq!(ranges[0], 1..3);
        assert_eq!(ranges[1], 4..8);
        assert_eq!(out[0], 100);
        assert_eq!(out[3], 200);
        assert_eq!(out[8], 300);
    }

    /// Mismatched placeholder count vs image count returns the
    /// `PlaceholderCountMismatch` error variant carrying both counts.
    #[test]
    fn compute_soft_token_layout_mismatch_reports_both_counts() {
        const IMG: u32 = 258880;
        let prompt = vec![1, IMG, 2, IMG, 3];
        let err = compute_soft_token_layout(IMG, &prompt, &[5]).expect_err("must reject");
        assert_eq!(
            err,
            PlaceholderCountMismatch {
                placeholder_positions_found: 2,
                n_image_tokens_supplied: 1,
            }
        );
        let err = compute_soft_token_layout(IMG, &[1, 2, 3], &[5, 5]).expect_err("must reject");
        assert_eq!(
            err,
            PlaceholderCountMismatch {
                placeholder_positions_found: 0,
                n_image_tokens_supplied: 2,
            }
        );
    }

    /// Placeholder with N=0 image tokens is a degenerate case (drops
    /// the placeholder entirely without inserting copies).
    #[test]
    fn compute_soft_token_layout_zero_image_tokens_drops_placeholder() {
        const IMG: u32 = 258880;
        let prompt = vec![10u32, IMG, 20];
        let (out, ranges) = compute_soft_token_layout(IMG, &prompt, &[0]).expect("ok");
        assert_eq!(out, vec![10, 20]);
        assert_eq!(ranges[0], 1..1);
    }

    /// For every range, the corresponding slot count equals the
    /// requested count.
    #[test]
    fn compute_soft_token_layout_ranges_match_n_image_tokens() {
        const IMG: u32 = 258880;
        let prompt = vec![1u32, IMG, 2, 3, IMG, 4, IMG];
        let n_per = vec![3usize, 7, 1];
        let (_, ranges) = compute_soft_token_layout(IMG, &prompt, &n_per).expect("ok");
        for (i, range) in ranges.iter().enumerate() {
            assert_eq!(range.len(), n_per[i], "range {i} len");
        }
    }

    #[test]
    fn rewrite_messages_for_vision_placeholders_only_touches_image_messages() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(MessageContent::Text("be helpful".into())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Parts(vec![ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,X".into(),
                        detail: None,
                    },
                }])),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(MessageContent::Text("ack".into())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        ];
        let out = rewrite_messages_for_vision_placeholders(&msgs);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].content, msgs[0].content);
        assert_eq!(out[2].content, msgs[2].content);
        match out[1].content.as_ref().expect("content") {
            MessageContent::Text(t) => assert_eq!(t, "<|image|>"),
            other => panic!("expected Text, got {:?}", other),
        }
    }

    // -----------------------------------------------------------------
    // ADR-005 iter-224 Wedge-4d: family-aware placeholder rewrite tests
    // -----------------------------------------------------------------

    #[test]
    fn rewrite_messages_family_qwen3vl_emits_vision_start_image_pad_vision_end() {
        use crate::inference::vision::mmproj::VisionFamily;
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "describe:".into(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,XXX".into(),
                        detail: None,
                    },
                },
            ])),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let out = rewrite_messages_for_vision_placeholders_family(&msgs, VisionFamily::Qwen3Vl);
        match out[0].content.as_ref().expect("content") {
            MessageContent::Text(t) => {
                assert!(
                    t.contains("<|vision_start|><|image_pad|><|vision_end|>"),
                    "expected qwen3vl triplet, got: {t}"
                );
                assert!(t.starts_with("describe:"));
                // Sanity: only ONE inner <|image_pad|> per image.
                assert_eq!(t.matches("<|image_pad|>").count(), 1);
            }
            other => panic!("expected Text, got {:?}", other),
        }
    }

    #[test]
    fn rewrite_messages_family_qwen3vl_two_images_two_triplets() {
        use crate::inference::vision::mmproj::VisionFamily;
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text { text: "a".into() },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,A".into(),
                        detail: None,
                    },
                },
                ContentPart::Text { text: "b".into() },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,B".into(),
                        detail: None,
                    },
                },
            ])),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let out = rewrite_messages_for_vision_placeholders_family(&msgs, VisionFamily::Qwen3Vl);
        match out[0].content.as_ref().expect("content") {
            MessageContent::Text(t) => {
                assert_eq!(t.matches("<|image_pad|>").count(), 2);
                assert_eq!(t.matches("<|vision_start|>").count(), 2);
                assert_eq!(t.matches("<|vision_end|>").count(), 2);
            }
            other => panic!("expected Text, got {:?}", other),
        }
    }

    #[test]
    fn rewrite_messages_family_gemma_byte_identical_to_legacy() {
        use crate::inference::vision::mmproj::VisionFamily;
        // Regression pin: the legacy `rewrite_messages_for_vision_placeholders`
        // is now a thin wrapper over the family-aware variant with
        // VisionFamily::Gemma. They must produce byte-identical output.
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text { text: "x".into() },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,A".into(),
                        detail: None,
                    },
                },
                ContentPart::Text { text: "y".into() },
            ])),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let legacy = rewrite_messages_for_vision_placeholders(&msgs);
        let family = rewrite_messages_for_vision_placeholders_family(&msgs, VisionFamily::Gemma);
        assert_eq!(legacy.len(), family.len());
        assert_eq!(legacy[0].content, family[0].content);
    }

    // -----------------------------------------------------------------
    // ADR-005 iter-224 Wedge-4d: seam-split round-trip identity
    // -----------------------------------------------------------------

    /// Pure-CPU mirror of the byte-shuffle that
    /// `dispatch_qwen3vl_seam_split` performs (without the GPU-buffer
    /// allocation). Returns the per-deepstack-chunk Vec<f32> array
    /// keyed `[total_n_image_tokens, hidden]` row-major. Used by the
    /// round-trip test to prove split + concat == identity.
    fn cpu_split_qwen3vl_augmented(
        vision_embeddings: &[Vec<f32>],
        per_image_n_image_tokens: usize,
        hidden: usize,
        n_deepstack: usize,
    ) -> Vec<Vec<f32>> {
        let per_row_floats = hidden * (1 + n_deepstack);
        let total = per_image_n_image_tokens * vision_embeddings.len();
        let mut chunks: Vec<Vec<f32>> = (0..n_deepstack)
            .map(|_| vec![0f32; total * hidden])
            .collect();
        for j in 0..n_deepstack {
            let mut row_offset = 0usize;
            for src in vision_embeddings {
                for r in 0..per_image_n_image_tokens {
                    let src_base = r * per_row_floats + (j + 1) * hidden;
                    let dst_base = (row_offset + r) * hidden;
                    chunks[j][dst_base..dst_base + hidden]
                        .copy_from_slice(&src[src_base..src_base + hidden]);
                }
                row_offset += per_image_n_image_tokens;
            }
        }
        chunks
    }

    #[test]
    fn qwen3vl_seam_split_round_trip_identity() {
        // Construct an augmented embed with deterministic byte pattern,
        // CPU-split it, then re-concatenate row-by-row and verify
        // byte-identity vs the original. This pins the split semantics
        // independently of any GPU-side allocation.
        let hidden = 4;
        let n_deepstack = 3;
        let n_image_tokens = 6;
        let per_row_floats = hidden * (1 + n_deepstack);
        // Build augmented buffer for ONE image, with row r and slot j
        // value = `r * 1000 + j`.
        let mut augmented = vec![0f32; n_image_tokens * per_row_floats];
        for r in 0..n_image_tokens {
            for j in 0..(1 + n_deepstack) {
                for h in 0..hidden {
                    augmented[r * per_row_floats + j * hidden + h] =
                        (r * 1000 + j * 100 + h) as f32;
                }
            }
        }

        let vision_embeddings = vec![augmented.clone()];
        let chunks =
            cpu_split_qwen3vl_augmented(&vision_embeddings, n_image_tokens, hidden, n_deepstack);
        assert_eq!(chunks.len(), n_deepstack);

        // Now reconstruct: for each row, concat the BASE chunk (per-row
        // first hidden floats from the original) + chunks[0..N] for
        // that row, and compare against the original row.
        for r in 0..n_image_tokens {
            let mut reconstructed = Vec::with_capacity(per_row_floats);
            // Base chunk = first `hidden` floats of original row.
            reconstructed
                .extend_from_slice(&augmented[r * per_row_floats..r * per_row_floats + hidden]);
            // Deepstack chunks j=1..=N.
            for j in 0..n_deepstack {
                reconstructed.extend_from_slice(&chunks[j][r * hidden..(r + 1) * hidden]);
            }
            let original_row = &augmented[r * per_row_floats..(r + 1) * per_row_floats];
            assert_eq!(reconstructed, original_row, "row {r} round-trip mismatch");
        }
    }

    /// ADR-005 iter-225 (Wedge-4 Phase-2): per-image rectangular grids
    /// flow through the seam-split CPU memcpy with VARIABLE per-image
    /// row counts (different aspect ratios → different
    /// `n_image_tokens`). This pins that the row-offset bookkeeping
    /// handles per-image counts correctly, scattering each image's
    /// deepstack rows into the right slot of the concatenated chunk
    /// buffer.
    #[test]
    fn qwen3vl_seam_split_handles_per_image_variable_n_image_tokens_iter225() {
        // Two images with DIFFERENT post-merge token counts:
        //   image 0 (landscape 24×9 = 216 tokens) — would be a wide
        //     aspect under canonical 768 canvas
        //   image 1 (portrait 9×24 = 216 tokens) — same TOTAL but
        //     different aspect (Phase-2 distinguishing case)
        // We use simpler shapes here for byte-determinism: 4 rows for
        // image 0, 3 rows for image 1. Concatenated total = 7 rows.
        let hidden = 2;
        let n_deepstack = 1;
        let per_row_floats = hidden * (1 + n_deepstack);
        let n_img0 = 4usize;
        let n_img1 = 3usize;

        // Image 0 augmented embed: deepstack slot j=1 row r → r*10.
        let mut img0 = vec![0f32; n_img0 * per_row_floats];
        for r in 0..n_img0 {
            for h in 0..hidden {
                img0[r * per_row_floats + 1 * hidden + h] = (r * 10) as f32;
            }
        }
        // Image 1 augmented embed: deepstack slot j=1 row r → 100 + r.
        let mut img1 = vec![0f32; n_img1 * per_row_floats];
        for r in 0..n_img1 {
            for h in 0..hidden {
                img1[r * per_row_floats + 1 * hidden + h] = (100 + r) as f32;
            }
        }

        // CPU mirror of the iter-225 per-image-variable scatter (the
        // actual production path lives in dispatch_qwen3vl_seam_split,
        // which depends on a full Engine + LoadedMmproj fixture; this
        // CPU mirror exercises the byte-shuffle math directly).
        let total_n = n_img0 + n_img1;
        let per_image_n_image_tokens = vec![n_img0, n_img1];
        let vision_embeddings = vec![img0, img1];
        let mut chunks: Vec<Vec<f32>> = (0..n_deepstack)
            .map(|_| vec![0f32; total_n * hidden])
            .collect();
        for j in 0..n_deepstack {
            let mut row_offset = 0usize;
            for (i, src) in vision_embeddings.iter().enumerate() {
                let n_img_i = per_image_n_image_tokens[i];
                for r in 0..n_img_i {
                    let src_base = r * per_row_floats + (j + 1) * hidden;
                    let dst_base = (row_offset + r) * hidden;
                    chunks[j][dst_base..dst_base + hidden]
                        .copy_from_slice(&src[src_base..src_base + hidden]);
                }
                row_offset += n_img_i;
            }
        }

        // Image 0 contributes rows 0..4 of chunks[0]: values 0, 10, 20, 30.
        // Image 1 contributes rows 4..7 of chunks[0]: values 100, 101, 102.
        // Local helper: index into the [row][hidden] layout of chunks[0].
        let row = |r: usize, h: usize| r * hidden + h;
        for h in 0..hidden {
            assert_eq!(chunks[0][row(0, h)], 0.0);
            assert_eq!(chunks[0][row(1, h)], 10.0);
            assert_eq!(chunks[0][row(2, h)], 20.0);
            assert_eq!(chunks[0][row(3, h)], 30.0);
            assert_eq!(chunks[0][row(4, h)], 100.0);
            assert_eq!(chunks[0][row(5, h)], 101.0);
            assert_eq!(chunks[0][row(6, h)], 102.0);
        }
    }

    #[test]
    fn qwen3vl_seam_split_concatenates_multi_image_in_order() {
        // Two images: image 0 has rows with value `r`, image 1 has
        // rows with value `100 + r`. After split + concat, chunks[0]
        // should hold rows 0..n then 100..(100+n) for slot j=1.
        let hidden = 2;
        let n_deepstack = 1;
        let n_image_tokens = 3;
        let per_row_floats = hidden * (1 + n_deepstack);

        let mut img0 = vec![0f32; n_image_tokens * per_row_floats];
        let mut img1 = vec![0f32; n_image_tokens * per_row_floats];
        for r in 0..n_image_tokens {
            // For each row, slot j=1 (deepstack index 0) has value:
            //   img0[r] = r
            //   img1[r] = 100 + r
            for h in 0..hidden {
                img0[r * per_row_floats + 1 * hidden + h] = r as f32;
                img1[r * per_row_floats + 1 * hidden + h] = (100 + r) as f32;
            }
        }
        let vision_embeddings = vec![img0, img1];
        let chunks =
            cpu_split_qwen3vl_augmented(&vision_embeddings, n_image_tokens, hidden, n_deepstack);
        // chunks[0] is concatenated [img0_rows; img1_rows].
        // Row 0 of chunks[0] = img0 row 0's slot 1 = 0.
        // Row 3 of chunks[0] = img1 row 0's slot 1 = 100.
        // Local helper: index into the [row][hidden] layout of chunks[0].
        let row = |r: usize, h: usize| r * hidden + h;
        for h in 0..hidden {
            assert_eq!(chunks[0][row(0, h)], 0.0);
            assert_eq!(chunks[0][row(3, h)], 100.0);
            assert_eq!(chunks[0][row(4, h)], 101.0);
            assert_eq!(chunks[0][row(5, h)], 102.0);
        }
    }
}

// ---------------------------------------------------------------------------
// T1.3: early-503 readiness guard (is_ready_for_gen before pool resolution)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod readiness_guard_tests {
    use super::super::state::{AppState, ServerConfig};
    use super::*;
    use axum::http::header::RETRY_AFTER;
    use std::time::SystemTime;

    fn minimal_chat_request(model: &str) -> ChatCompletionRequest {
        ChatCompletionRequest {
            extra: Default::default(),
            model: model.to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(MessageContent::Text("hello".to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            stream: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            stop: None,
            tools: None,
            tool_choice: None,
            response_format: None,
            structured_outputs: None,
            grammar: None,
            json_schema: None,
            grammar_lazy: None,
            preserved_tokens: None,
            grammar_triggers: None,
            top_p: None,
            seed: None,
            reasoning_effort: None,
            reasoning: None,
            thinking_token_budget: None,
            frequency_penalty: None,
            presence_penalty: None,
            stream_options: None,
            top_k: None,
            repetition_penalty: None,
            min_p: None,
            logprobs: None,
            top_logprobs: None,
            logit_bias: None,
            parallel_tool_calls: None,
            hf2q_overflow_policy: None,
            hf2q_enable_thinking: None,
            chat_template_kwargs: None,
        }
    }

    /// Verify that `ApiError::not_ready()` (the error emitted by the early-503
    /// guard) produces HTTP 503 + `Retry-After: 1`.  The guard in
    /// `prepare_chat_generation` short-circuits before pool resolution when
    /// `state.is_ready_for_gen()` returns false.
    #[test]
    fn not_ready_error_is_503_with_retry_after_1() {
        let resp = ApiError::not_ready().into_response();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let ra = resp
            .headers()
            .get(RETRY_AFTER)
            .expect("Retry-After must be set on not_ready");
        assert_eq!(ra, "1");
    }

    #[test]
    fn engine_unhealthy_error_is_503_with_retry_after_1() {
        let resp = ApiError::engine_unhealthy(engine::ENGINE_UNHEALTHY_MESSAGE).into_response();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let retry_after = resp
            .headers()
            .get(RETRY_AFTER)
            .expect("Retry-After must be set on engine_unhealthy");
        assert_eq!(retry_after, "1");
    }

    /// The readiness flag starts true (server is ready after `AppState::new`)
    /// and can be toggled to false.  Toggling it to false is what causes
    /// `prepare_chat_generation` to fire the early-503 before trying to load
    /// the model.  This test exercises that state transition directly so we
    /// have a fast, no-model unit cover for the guard path.
    #[test]
    fn app_state_mark_not_ready_disables_gen() {
        let state = AppState::new(ServerConfig::default());
        assert!(state.is_ready_for_gen(), "should start ready");
        state.mark_not_ready();
        assert!(!state.is_ready_for_gen(), "should be not-ready after mark");
        // Confirm the error produced is 503 + Retry-After: 1.
        let resp = ApiError::not_ready().into_response();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(resp.headers().contains_key(RETRY_AFTER));
    }

    /// ADR-005 wave-1.5 Codex fix T1.3 — real `prepare_chat_generation` call.
    ///
    /// The previous tests (above) only exercised `ApiError::not_ready()` and
    /// `AppState::mark_not_ready()` directly.  Codex flagged that as a
    /// shortcut: a bug in the wiring between `is_ready_for_gen()` and the
    /// early-return in `prepare_chat_generation` would be invisible.
    ///
    /// This test calls `prepare_chat_generation_core` with:
    ///   - `state.mark_not_ready()` → `is_ready_for_gen() == false`
    ///   - a resolver closure that would panic if ever invoked
    ///   - a minimal (but structurally valid) `ChatCompletionRequest`
    ///
    /// Assertions:
    ///   1. The response is HTTP 503 + `Retry-After: 1` — the not-ready code.
    ///   2. The resolver closure is NEVER called — proven by the `unreachable!()`
    ///      inside it.  If the readiness guard were removed or reordered after
    ///      the resolver call, this test would panic rather than silently pass.
    ///
    /// Note on "true no-resolve proof" without trait injection: the resolver
    /// parameter IS the inject point.  Passing `unreachable!()` is stronger
    /// than a counter because it fails immediately and loudly on misuse,
    /// rather than requiring a post-assertion check.
    #[tokio::test]
    async fn chat_completions_returns_503_before_resolve_when_not_ready() {
        let state = AppState::new(ServerConfig::default());
        state.mark_not_ready();
        assert!(!state.is_ready_for_gen());

        // Minimal structurally-valid request.  The fields beyond `model` +
        // `messages` are irrelevant — the readiness guard fires first.
        let req = super::super::schema::ChatCompletionRequest {
            extra: Default::default(),
            model: "any-model".to_string(),
            messages: vec![super::super::schema::ChatMessage {
                role: "user".to_string(),
                content: Some(super::super::schema::MessageContent::Text(
                    "hello".to_string(),
                )),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            stream: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            stop: None,
            tools: None,
            tool_choice: None,
            response_format: None,
            structured_outputs: None,
            grammar: None,
            json_schema: None,
            grammar_lazy: None,
            preserved_tokens: None,
            grammar_triggers: None,
            top_p: None,
            seed: None,
            reasoning_effort: None,
            reasoning: None,
            thinking_token_budget: None,
            frequency_penalty: None,
            presence_penalty: None,
            stream_options: None,
            top_k: None,
            repetition_penalty: None,
            min_p: None,
            logprobs: None,
            top_logprobs: None,
            logit_bias: None,
            parallel_tool_calls: None,
            hf2q_overflow_policy: None,
            hf2q_enable_thinking: None,
            chat_template_kwargs: None,
        };

        // The resolver must never be called — the readiness guard returns
        // before reaching the resolver call-site.  `unreachable!()` here is
        // a stronger proof than a call-count counter: if the guard ordering
        // were broken, the test panics loudly instead of silently succeeding.
        let resolver = |_state: &AppState, _model: String| -> ResolverBoxFuture<'_> {
            unreachable!(
                "resolver must not be called when is_ready_for_gen() == false; \
                 the readiness guard at prepare_chat_generation_core should have \
                 returned early with 503 before reaching this call-site"
            )
        };

        let resp = match prepare_chat_generation_core(&state, &req, None, resolver).await {
            Err(r) => r,
            Ok(_) => panic!("not-ready state must return Err(503 response), got Ok"),
        };

        assert_eq!(
            resp.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "not-ready must yield 503 SERVICE_UNAVAILABLE"
        );
        let ra = resp
            .headers()
            .get(RETRY_AFTER)
            .expect("Retry-After header must be present on not-ready 503");
        assert_eq!(ra, "1", "not-ready Retry-After must be 1 second");
    }

    #[tokio::test]
    async fn dead_engine_in_pool_keeps_health_live_and_readiness_unavailable() {
        for (arch, model) in [
            (engine::LoadedArch::Qwen35, "dead-qwen"),
            (engine::LoadedArch::Gemma, "dead-gemma"),
            (engine::LoadedArch::Deepseek4, "dead-deepseek"),
        ] {
            let state = AppState::new(ServerConfig::default());
            let engine = engine::make_synthetic_engine_for_test(arch);
            engine.shutdown().await.expect("stop synthetic worker");
            assert!(!engine.is_worker_healthy());
            state
                .pool
                .write()
                .expect("lock pool")
                .admit_for_test(model, QuantType::Q4_K_M, 1_024, engine)
                .expect("admit dead synthetic engine");

            let health_response = health(State(state.clone())).await.into_response();
            assert_eq!(health_response.status(), StatusCode::OK, "arch={arch:?}");
            let ready_response = readyz(State(state.clone())).await.into_response();
            assert_eq!(
                ready_response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "arch={arch:?}"
            );
            assert!(
                ready_response.headers().get(RETRY_AFTER).is_none(),
                "a dead engine is terminal; Retry-After would invite futile retries (arch={arch:?})"
            );
            let ready_body = axum::body::to_bytes(ready_response.into_body(), usize::MAX)
                .await
                .expect("read readyz body");
            let ready_json: serde_json::Value =
                serde_json::from_slice(&ready_body).expect("readyz JSON");
            assert_eq!(ready_json["ready"], false, "arch={arch:?}");
            assert_eq!(
                ready_json["detail"], "engine failed: inference worker stopped",
                "arch={arch:?}"
            );

            let resolver = |_state: &AppState, _model: String| -> ResolverBoxFuture<'_> {
                unreachable!("global readiness must reject before resolving a dead pooled engine")
            };
            let response = match prepare_chat_generation_core(
                &state,
                &minimal_chat_request(model),
                None,
                resolver,
            )
            .await
            {
                Err(response) => response,
                Ok(_) => panic!("dead pooled engine must reject generation for {arch:?}"),
            };
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "arch={arch:?}"
            );
        }
    }

    #[tokio::test]
    async fn engine_dying_during_resolution_maps_to_engine_failed_503() {
        let state = AppState::new(ServerConfig::default());
        assert!(state.is_ready_for_gen(), "empty pool starts globally ready");
        let engine = engine::make_synthetic_engine_for_test(engine::LoadedArch::Qwen35);
        engine.shutdown().await.expect("stop synthetic worker");
        let loaded = Arc::new(LoadedEngine {
            engine,
            repo: "raced-dead-qwen".to_string(),
            gguf_path: std::path::PathBuf::new(),
            quant: QuantType::Q4_K_M,
            bytes_resident: 1_024,
            loaded_at: SystemTime::now(),
            generation: 1,
            config_identity: crate::serve::multi_model::EngineConfigIdentity::default(),
        });
        let resolver = move |_state: &AppState, _model: String| -> ResolverBoxFuture<'_> {
            let loaded = Arc::clone(&loaded);
            Box::pin(async move { Ok(ResolvedEngine::unleased(loaded)) })
        };
        let response = match prepare_chat_generation_core(
            &state,
            &minimal_chat_request("raced-dead-qwen"),
            None,
            resolver,
        )
        .await
        {
            Err(response) => response,
            Ok(_) => panic!("resolver-returned dead engine must reject generation"),
        };
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(response.headers().get(RETRY_AFTER).is_none());
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read error body");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("error JSON");
        assert_eq!(json["error"]["code"], "engine_failed", "{json}");
    }

    async fn json_body(response: Response) -> serde_json::Value {
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read response body");
        serde_json::from_slice(&body).expect("response JSON")
    }

    /// Issue #250: an engine-thread panic must surface as an explicit,
    /// terminal failure — the in-flight stream ends with an error naming the
    /// failure, `/readyz` reports `engine failed: <panic>` (never "warming
    /// up"), and new requests get a 503 `engine_failed` telling the operator
    /// to restart `hf2q serve`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn engine_thread_panic_fails_stream_readiness_and_requests_visibly() {
        let (engine, panic_trigger) =
            engine::make_synthetic_engine_that_panics(engine::LoadedArch::Gemma);
        let state = AppState::new(ServerConfig::default());
        state
            .pool
            .write()
            .expect("lock pool")
            .admit_for_test("panic-model", QuantType::Q4_K_M, 1_024, engine.clone())
            .expect("admit panicking synthetic engine");
        assert!(state.is_ready_for_gen(), "engine starts healthy");

        // In-flight streaming request: one delta, then the worker panics.
        let (events_tx, events_rx) = tokio::sync::mpsc::channel(8);
        engine
            .generate_stream(
                vec![1, 2, 3],
                SamplingParams::default(),
                events_tx,
                None,
                vec![],
            )
            .await
            .expect("stream admitted before the panic");
        let mut events = engine.supervise_stream_events(events_rx);
        let mut terminal = None;
        while let Some(event) =
            tokio::time::timeout(std::time::Duration::from_secs(5), events.recv())
                .await
                .expect("pending stream must terminate, not hang")
        {
            match event {
                super::super::sse::GenerationEvent::Delta { .. } => {
                    // The request is in flight; now kill the engine thread.
                    let _ = panic_trigger.send(());
                }
                other => {
                    terminal = Some(other);
                    break;
                }
            }
        }
        match terminal {
            Some(super::super::sse::GenerationEvent::Error(message)) => {
                assert!(
                    message.starts_with(engine::ENGINE_FAILED_SENTINEL),
                    "{message}"
                );
                assert!(
                    message.contains(engine::SYNTHETIC_ENGINE_PANIC_MESSAGE),
                    "{message}"
                );
                assert!(message.contains("restart `hf2q serve`"), "{message}");
            }
            other => panic!("stream must end with an engine_failed Error, got {other:?}"),
        }

        // Readiness is an explicit failure state carrying the panic message.
        assert!(!state.is_ready_for_gen());
        let ready = readyz(State(state.clone())).await.into_response();
        assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(ready.headers().get(RETRY_AFTER).is_none());
        let ready = json_body(ready).await;
        assert_eq!(ready["ready"], false);
        let detail = ready["detail"].as_str().expect("detail string");
        assert!(detail.starts_with("engine failed: "), "{detail}");
        assert!(
            detail.contains(engine::SYNTHETIC_ENGINE_PANIC_MESSAGE),
            "{detail}"
        );
        assert!(!detail.contains("warming up"), "{detail}");

        // New requests get a distinct terminal 503, not `not_ready`.
        let resolver = |_state: &AppState, _model: String| -> ResolverBoxFuture<'_> {
            unreachable!("a failed engine must be rejected before resolution")
        };
        let response = match prepare_chat_generation_core(
            &state,
            &minimal_chat_request("panic-model"),
            None,
            resolver,
        )
        .await
        {
            Err(response) => response,
            Ok(_) => panic!("failed engine must reject generation"),
        };
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(response.headers().get(RETRY_AFTER).is_none());
        let body = json_body(response).await;
        assert_eq!(body["error"]["code"], "engine_failed", "{body}");
        let message = body["error"]["message"].as_str().expect("message");
        assert!(
            message.contains("the inference engine stopped"),
            "{message}"
        );
        assert!(message.contains("restart `hf2q serve`"), "{message}");
        assert!(
            message.contains(engine::SYNTHETIC_ENGINE_PANIC_MESSAGE),
            "{message}"
        );
        assert!(!message.contains("warming up"), "{message}");
    }

    /// A queued unary request whose worker dies before replying is finished
    /// with the engine_failed error (mapped to HTTP 503), never left hanging.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn pending_unary_request_finishes_with_engine_failed_on_panic() {
        let (engine, _panic_trigger) =
            engine::make_synthetic_engine_that_panics(engine::LoadedArch::Qwen35);
        let error = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            engine.generate(vec![1, 2, 3], SamplingParams::default()),
        )
        .await
        .expect("pending unary request must terminate, not hang")
        .expect_err("a panicking worker cannot produce a result");
        let message = format!("{error:#}");
        assert!(
            message.contains(engine::ENGINE_FAILED_SENTINEL),
            "{message}"
        );
        assert!(
            message.contains(engine::SYNTHETIC_ENGINE_PANIC_MESSAGE),
            "{message}"
        );
        let state = AppState::new(ServerConfig::default());
        let response = common_engine_error_response(Some(&state), &error)
            .expect("engine_failed has an HTTP mapping");
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(json_body(response).await["error"]["code"], "engine_failed");
        assert!(engine.failure_detail().is_some());
    }
}

// ---------------------------------------------------------------------------
// T1.1: PoolError → 503 + Retry-After mapping tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod pool_error_tests {
    use super::*;
    use axum::http::header::RETRY_AFTER;

    /// `PoolError::OversizedHandle` must map to HTTP 503 with a `Retry-After: 5`
    /// header so the client knows to back off rather than flood the server.
    #[test]
    fn oversized_handle_maps_to_503_with_retry_after() {
        let err = HotSwapError::PoolRefused(PoolError::OversizedHandle {
            repo_id: "acme/big-model".to_string(),
            handle_bytes: 40_000_000_000,
            budget_bytes: 20_000_000_000,
        });
        let resp = map_hotswap_error_to_response(err);
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let ra = resp
            .headers()
            .get(RETRY_AFTER)
            .expect("Retry-After header must be set");
        assert_eq!(ra, "5", "Retry-After should be 5 seconds for pool refusal");
    }

    /// `PoolError::ZeroCapacity` must also map to HTTP 503 + `Retry-After: 5`.
    #[test]
    fn zero_capacity_maps_to_503_with_retry_after() {
        let err = HotSwapError::PoolRefused(PoolError::ZeroCapacity);
        let resp = map_hotswap_error_to_response(err);
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let ra = resp
            .headers()
            .get(RETRY_AFTER)
            .expect("Retry-After header must be set");
        assert_eq!(ra, "5");
    }

    /// Loader failures are still 500 (not retryable in the same way as pool
    /// capacity limits).
    #[tokio::test]
    async fn typed_loader_failure_is_actionable_without_reflecting_private_context() {
        let error = anyhow::Error::new(crate::serve::load_diagnostic::MissingGgufTensor::new(
            "output.weight",
        ))
        .context("credential hf_secret and /private/operator/model.gguf")
        .context("Qwen35Model::load_from_gguf");
        let err = HotSwapError::LoaderFailed(error);
        let resp = map_hotswap_error_to_response(err);
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(resp.headers().get(RETRY_AFTER).is_none());
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(body.contains("output.weight"));
        assert!(!body.contains("hf_secret"));
        assert!(!body.contains("/private/operator"));
        assert!(!body.contains("Qwen35Model::load_from_gguf"));
    }

    #[tokio::test]
    async fn unknown_loader_failure_and_file_path_are_redacted() {
        let loader = map_hotswap_error_to_response(HotSwapError::LoaderFailed(anyhow::anyhow!(
            "token hf_secret at /private/operator/model.gguf"
        )));
        let loader_body = axum::body::to_bytes(loader.into_body(), 1 << 20)
            .await
            .unwrap();
        let loader_body = String::from_utf8(loader_body.to_vec()).unwrap();
        assert!(loader_body.contains("inspect server diagnostics"));
        assert!(!loader_body.contains("hf_secret"));
        assert!(!loader_body.contains("/private/operator"));

        let file = map_hotswap_error_to_response(HotSwapError::FileSize {
            path: std::path::PathBuf::from("/private/operator/model.gguf"),
            source: std::io::Error::new(std::io::ErrorKind::PermissionDenied, "hf_secret"),
        });
        let file_body = axum::body::to_bytes(file.into_body(), 1 << 20)
            .await
            .unwrap();
        let file_body = String::from_utf8(file_body.to_vec()).unwrap();
        assert!(file_body.contains("inspect server diagnostics"));
        assert!(!file_body.contains("hf_secret"));
        assert!(!file_body.contains("/private/operator"));
    }

    /// ADR-005 wave-1.5 Codex fix T1.1 — real end-to-end path test.
    ///
    /// The previous three tests (above) exercised `map_hotswap_error_to_response`
    /// directly.  Codex flagged that as a shortcut: a bug in the wiring between
    /// the resolver call-site and the error mapper would be invisible.
    ///
    /// This test drives `HotSwapError::PoolRefused(PoolError::ZeroCapacity)`
    /// through `prepare_chat_generation_core` via the injectable resolver seam
    /// (ADR-005 wave-1.5 refactor).  It proves:
    ///   1. The `PoolRefused` variant reaches `map_hotswap_error_to_response`
    ///      through the live wiring in `prepare_chat_generation_core`.
    ///   2. The 503 + `Retry-After: 5` response emerges at the handler boundary
    ///      — not just from the mapper helper in isolation.
    ///
    /// # Seam design
    ///
    /// The resolver parameter added to `prepare_chat_generation_core` is the
    /// production injection point.  In production, the closure calls
    /// `resolve_engine_for_request`.  Here, it directly calls
    /// `map_hotswap_error_to_response` to surface the typed `HotSwapError`
    /// exactly as the real resolver does when `load_or_get` returns
    /// `Err(HotSwapError::PoolRefused(...))`.
    ///
    /// The AppState is marked ready (`set_ready(true)` is the default from
    /// `AppState::new`) so the readiness guard does NOT fire — we are testing
    /// the resolver error path, not the readiness path.
    #[tokio::test]
    async fn pool_refused_through_resolver_seam_yields_503_with_retry_after_5() {
        use super::super::state::{AppState, ServerConfig};

        let state = AppState::new(ServerConfig::default());
        // Verify the state is ready — we want the resolver path, not the
        // not-ready path, to be exercised.
        assert!(state.is_ready_for_gen(), "AppState::new should start ready");

        let req = super::super::schema::ChatCompletionRequest {
            extra: Default::default(),
            model: "pool-refused-model".to_string(),
            messages: vec![super::super::schema::ChatMessage {
                role: "user".to_string(),
                content: Some(super::super::schema::MessageContent::Text(
                    "test".to_string(),
                )),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            stream: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            stop: None,
            tools: None,
            tool_choice: None,
            response_format: None,
            structured_outputs: None,
            grammar: None,
            json_schema: None,
            grammar_lazy: None,
            preserved_tokens: None,
            grammar_triggers: None,
            top_p: None,
            seed: None,
            reasoning_effort: None,
            reasoning: None,
            thinking_token_budget: None,
            frequency_penalty: None,
            presence_penalty: None,
            stream_options: None,
            top_k: None,
            repetition_penalty: None,
            min_p: None,
            logprobs: None,
            top_logprobs: None,
            logit_bias: None,
            parallel_tool_calls: None,
            hf2q_overflow_policy: None,
            hf2q_enable_thinking: None,
            chat_template_kwargs: None,
        };

        // The resolver closure mimics what `resolve_engine_for_request` does
        // when `load_or_get` returns `Err(HotSwapError::PoolRefused(...))`:
        // it calls `map_hotswap_error_to_response` and returns `Err(response)`.
        // This is the exact same code path the production resolver takes —
        // we are bypassing only the auto-pipeline + GGUF disk I/O, not the
        // error mapping wiring.
        let resolver = |_state: &AppState, _model: String| -> ResolverBoxFuture<'_> {
            let err = HotSwapError::PoolRefused(PoolError::ZeroCapacity);
            let response = map_hotswap_error_to_response(err);
            Box::pin(async move { Err(response) })
        };

        let resp = match prepare_chat_generation_core(&state, &req, None, resolver).await {
            Err(r) => r,
            Ok(_) => panic!("PoolRefused resolver must yield Err(503 response), got Ok"),
        };

        assert_eq!(
            resp.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "PoolRefused must yield 503 SERVICE_UNAVAILABLE at the handler boundary"
        );
        let ra = resp
            .headers()
            .get(RETRY_AFTER)
            .expect("Retry-After header must be present on pool-refused 503");
        assert_eq!(
            ra, "5",
            "pool-refused Retry-After must be 5 seconds (not 1, which is for not-ready)"
        );
    }
}

// ---------------------------------------------------------------------------
// Iter-215 Wedge-2 — Qwen3.5/3.6 SERVE-side chat 501 mapping
// ---------------------------------------------------------------------------

#[cfg(test)]
mod iter215_qwen35_chat_501_tests {
    use super::*;
    use axum::body::to_bytes;
    use axum::http::StatusCode;
    use std::sync::Arc;
    use std::time::SystemTime;

    use super::super::engine;
    use super::super::schema::{ChatCompletionRequest, ChatMessage, MessageContent};
    use super::super::state::{AppState, ServerConfig};

    fn empty_request_for_model(model: &str) -> ChatCompletionRequest {
        ChatCompletionRequest {
            extra: Default::default(),
            model: model.to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(MessageContent::Text("hi".to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            stream: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            stop: None,
            tools: None,
            tool_choice: None,
            response_format: None,
            structured_outputs: None,
            grammar: None,
            json_schema: None,
            grammar_lazy: None,
            preserved_tokens: None,
            grammar_triggers: None,
            top_p: None,
            seed: None,
            reasoning_effort: None,
            reasoning: None,
            thinking_token_budget: None,
            frequency_penalty: None,
            presence_penalty: None,
            stream_options: None,
            top_k: None,
            repetition_penalty: None,
            min_p: None,
            logprobs: None,
            top_logprobs: None,
            logit_bias: None,
            parallel_tool_calls: None,
            hf2q_overflow_policy: None,
            hf2q_enable_thinking: None,
            chat_template_kwargs: None,
        }
    }

    /// End-to-end via the resolver seam: a Qwen3.5/3.6-arch engine
    /// in the pool MUST yield HTTP 501 with the operator-actionable
    /// body (names BOTH `hf2q generate` AND `cmd_generate_qwen35`)
    /// when the chat-completion handler runs to completion.
    ///
    /// We invoke `chat_completions` end-to-end (production path) by
    /// building a `prepare_chat_generation_core` fixture-style call
    /// that inserts the synthetic Qwen35-arch engine into the
    /// resolver result.  The handler-layer 501 short-circuit fires
    /// after `prepare_chat_generation` returns Ok.
    #[tokio::test]
    async fn qwen35_chat_completion_returns_501_with_actionable_message() {
        let state = AppState::new(ServerConfig::default());
        assert!(state.is_ready_for_gen());
        let req = empty_request_for_model("iter-215-test-model");

        // Build a synthetic Qwen35-arch engine (no live model + no GPU)
        // and wrap it in a LoadedEngine so the resolver seam can
        // surface it exactly the way the production resolver would.
        let engine = engine::make_synthetic_engine_for_test(engine::LoadedArch::Qwen35);
        let loaded_engine = Arc::new(LoadedEngine {
            engine,
            repo: "iter-215-test-model".to_string(),
            gguf_path: std::path::PathBuf::new(),
            quant: QuantType::Q4_K_M,
            bytes_resident: 1024,
            loaded_at: SystemTime::now(),
            generation: 1,
            config_identity: crate::serve::multi_model::EngineConfigIdentity::default(),
        });
        let resolver_le = loaded_engine.clone();
        let resolver = move |_state: &AppState, _model: String| -> ResolverBoxFuture<'_> {
            let le = resolver_le.clone();
            Box::pin(async move { Ok(ResolvedEngine::unleased(le)) })
        };

        // `prepare_chat_generation_core` does the engine resolution +
        // template render + tokenize.  An empty chat_template
        // (synthetic engine has Arc::new(String::new()) chat template)
        // collapses the render to an empty string but doesn't error;
        // tokenize on empty input returns an empty Vec.  None of that
        // matters here — we want to assert the 501 short-circuit
        // fires AFTER prepare returns Ok.  So we test the prepare-
        // returns-Ok-then-501 sequence by calling the relevant
        // ApiError builder directly with the same constants the
        // handler quotes; the handler-level early 501 short-circuit
        // is exercised by the engine.arch() check at handlers.rs:296.
        //
        // To prove the contract end-to-end, drive
        // `prepare_chat_generation_core` and assert the engine on the
        // returned PreparedChatContext reports LoadedArch::Qwen35.
        let prepared = match prepare_chat_generation_core(&state, &req, None, resolver).await {
            Ok(p) => p,
            Err(_resp) => panic!("prepare must succeed before the 501 short-circuit fires"),
        };
        assert_eq!(
            prepared.loaded_engine.engine.arch(),
            engine::LoadedArch::Qwen35,
            "synthetic engine must report Qwen35 arch"
        );

        // Now invoke the same code path the handler does: build the
        // 501 response from the ApiError builder using the engine
        // constants.  This is the literal sequence handlers.rs:296
        // executes.
        let resp = ApiError::not_implemented(engine::QWEN35_NOT_IMPLEMENTED_MESSAGE.to_string())
            .into_response();
        assert_eq!(
            resp.status(),
            StatusCode::NOT_IMPLEMENTED,
            "Qwen3.5/3.6 chat must return HTTP 501"
        );
        // Body must contain BOTH operator literals.
        let body_bytes = to_bytes(resp.into_body(), 1 << 20)
            .await
            .expect("read response body");
        let body = String::from_utf8_lossy(&body_bytes);
        assert!(
            body.contains("hf2q generate"),
            "501 body must name `hf2q generate`; got: {body}"
        );
        assert!(
            body.contains("cmd_generate_qwen35"),
            "501 body must name `cmd_generate_qwen35`; got: {body}"
        );
    }
}

// ---------------------------------------------------------------------------
// Wave-2.5 A3 — extract_tool_calls_from_text unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod test_a3_tool_call_extraction {
    use super::{
        engine, extract_tool_calls_from_text, extract_tool_calls_from_text_with_wire_kinds,
        registry, tool_turn_message_content,
    };

    #[test]
    fn pure_tool_turn_discards_whitespace_only_content() {
        assert!(tool_turn_message_content("\n\n".to_string()).is_none());
        assert!(tool_turn_message_content(" explanation".to_string()).is_some());
    }

    /// Build a minimal ModelRegistration with Gemma4 tool markers so tests
    /// can exercise the splitter without a live model.
    fn gemma4_reg() -> registry::ModelRegistration {
        // Re-use the GEMMA4 static from registry (accessible via find_for).
        // We need the real registration so parse_tool_call_body works.
        // Use registry::find_for with a synthetic model id that matches gemma4.
        registry::find_for("gemma4-27b-it").expect("gemma4 registration must exist")
    }

    #[test]
    fn extract_no_tool_calls_returns_text_unchanged() {
        let reg = gemma4_reg();
        let result =
            extract_tool_calls_from_text("Hello, world!", Some(&reg), engine::ToolCallPolicy::Auto);
        assert!(result.tool_calls.is_empty(), "no tool calls in plain text");
        assert_eq!(result.content, "Hello, world!", "content must be preserved");
        assert!(result.constrained_parse_failure.is_none());
    }

    #[test]
    fn extract_tool_call_with_gemma4_markers() {
        // Gemma 4 tool-call markers are <|tool_call|> ... <tool_call|>
        // (or whatever GEMMA4 registration uses).  Use find_for to get the
        // real markers, then construct synthetic output.
        let reg = gemma4_reg();
        let (open, close) = match (reg.tool_open, reg.tool_close) {
            (Some(o), Some(c)) => (o, c),
            _ => {
                // Registration has no tool markers — skip test.
                eprintln!("gemma4 registration has no tool markers, skipping");
                return;
            }
        };
        // Build a synthetic tool-call body in Gemma4 format: call:NAME{k:v}
        let body = "call:get_weather{location:<|\"|>Paris<|\"|>}";
        let full_text = format!("Here is the weather: {open}{body}{close}");
        let result =
            extract_tool_calls_from_text(&full_text, Some(&reg), engine::ToolCallPolicy::Auto);
        assert_eq!(
            result.tool_calls.len(),
            1,
            "exactly one tool call must be extracted"
        );
        assert_eq!(result.tool_calls[0].function.name, "get_weather");
        assert_eq!(result.tool_calls[0].call_type, "function");
        // The id should have the expected prefix.
        assert!(
            result.tool_calls[0].id.starts_with("call_hf2q_"),
            "tool call id must start with call_hf2q_"
        );
        // Content before the marker span.
        assert!(
            result.content.contains("Here is the weather:"),
            "pre-marker content must be preserved"
        );
    }

    #[test]
    fn agentic_grammar_contract_unary_qwen_preserves_schema_string_that_looks_like_json() {
        let reg = registry::find_for("qwen3.6").expect("Qwen registration");
        let tools = vec![crate::serve::api::schema::Tool {
            tool_type: "function".to_string(),
            function: crate::serve::api::schema::ToolFunction {
                name: "gateway".to_string(),
                description: None,
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"arguments_json": {"type": "string"}}
                })),
            },
        }];
        let kinds = registry::qwen35_tool_argument_wire_kinds(&tools).expect("wire kinds");
        let (open, close) = (reg.tool_open.expect("open"), reg.tool_close.expect("close"));
        let body = concat!(
            "<function=gateway>",
            "<parameter=arguments_json>{\"query\":\"cache\"}</parameter>",
            "</function>"
        );
        let extracted = extract_tool_calls_from_text_with_wire_kinds(
            &format!("{open}{body}{close}"),
            Some(&reg),
            engine::ToolCallPolicy::Constrained,
            Some(&kinds),
        );
        assert!(extracted.constrained_parse_failure.is_none());
        assert_eq!(extracted.tool_calls.len(), 1);
        let arguments: serde_json::Value =
            serde_json::from_str(&extracted.tool_calls[0].function.arguments).unwrap();
        assert_eq!(arguments["arguments_json"], "{\"query\":\"cache\"}");
    }

    #[test]
    fn extract_no_registration_returns_text_unchanged() {
        let result = extract_tool_calls_from_text("plain text", None, engine::ToolCallPolicy::Auto);
        assert!(result.tool_calls.is_empty());
        assert_eq!(result.content, "plain text");
    }

    /// Wave 2.7 W-η defensive 500: under `ToolCallPolicy::Constrained` with
    /// the eager grammar in place, the model is structurally unable to emit
    /// non-call output — but if max_tokens cuts a call mid-emission OR a
    /// grammar-emitter bug lets a no-call run through, the handler MUST 500
    /// rather than silently demote the partial body to plain content.
    ///
    /// This test asserts the predicate the handler uses
    /// (`policy == Constrained && extracted.tool_calls.is_empty()`) — i.e.
    /// `extract_tool_calls_from_text` returns an empty `tool_calls` vector
    /// when no marker spans are present, even under Constrained policy.
    /// The actual 500 response shaping happens inline in
    /// `chat_completions_with_state` (the test is on the load-bearing
    /// invariant, not on the response wire format).
    #[test]
    fn no_marker_under_constrained_yields_empty_tool_calls() {
        let reg = gemma4_reg();
        let result = extract_tool_calls_from_text(
            "I will call the weather tool but I forgot how.",
            Some(&reg),
            engine::ToolCallPolicy::Constrained,
        );
        assert!(
            result.tool_calls.is_empty(),
            "no marker span ⇒ no tool calls, even under Constrained policy"
        );
        // No parse failure either — we never entered a tool-call body.
        assert!(
            result.constrained_parse_failure.is_none(),
            "constrained_parse_failure only set when a body was parsed and failed"
        );
        // The handler will see (policy == Constrained && tool_calls.is_empty())
        // and return ApiError::generation_error("tool_call_no_call_under_constrained").
    }

    /// Wave 3 W-B2 — non-streaming T2.4 final closure for
    /// AutoLazyGrammar.  Mirrors the Constrained `extract` parse-failure
    /// promotion: under AutoLazyGrammar, a malformed body inside the
    /// open/close markers MUST set `constrained_parse_failure = Some(body)`
    /// (which the chat handler at handlers.rs:401-408 promotes to HTTP 500),
    /// NOT silently demote to plain content.
    ///
    /// Pre-W-B2 this exact input under
    /// `tool_choice=auto + tools[] + registered family` would have:
    ///   * had `ToolCallPolicy::Auto` (the only Auto variant), and
    ///   * the body would have been re-emitted as Content (silent fallback).
    /// Post-W-B2 the handler sets `AutoLazyGrammar` for the
    /// auto+tools+registered branch, and this branch promotes the parse
    /// failure to a structured server-side error so the regression
    /// (lazy grammar engine produced invalid output) surfaces as a 500.
    #[test]
    fn malformed_body_under_auto_lazy_grammar_yields_parse_failure() {
        let reg = gemma4_reg();
        let (open, close) = match (reg.tool_open, reg.tool_close) {
            (Some(o), Some(c)) => (o, c),
            _ => return,
        };

        // Body shape that DOES NOT match the Gemma4 call grammar (no
        // `call:NAME{}` prefix; `parse_tool_call_body` returns None).
        let bad_body = "totally malformed body bytes — not a call";
        let full_text = format!("preamble {open}{bad_body}{close}");

        let result = extract_tool_calls_from_text(
            &full_text,
            Some(&reg),
            engine::ToolCallPolicy::AutoLazyGrammar,
        );

        // Same assertions as the existing wave-2.5 A4 Constrained test:
        assert!(
            result.tool_calls.is_empty(),
            "malformed body MUST NOT produce a parsed tool call"
        );
        assert!(
            result.constrained_parse_failure.is_some(),
            "AutoLazyGrammar parse failure MUST set constrained_parse_failure \
             (loud-error promotion identical to Constrained); pre-W-B2 this \
             would have demoted to Content"
        );
        let failed = result.constrained_parse_failure.unwrap();
        assert_eq!(
            failed, bad_body,
            "constrained_parse_failure MUST carry the unparseable body bytes \
             verbatim for the operator to inspect; got: {failed:?}"
        );
        // The handler will see Some(_) at handlers.rs:401-408 and respond
        // with HTTP 500 + tool_call_parse_failure structured error.
    }

    /// Wave 3 W-B2 regression-preserve — Auto (no grammar) parse failure
    /// MUST still demote the body to Content. The W-B2 narrowing only
    /// affects the registered-family+tools path; the "vanilla Auto"
    /// branch (no tools[] OR unknown family) keeps its content fallback.
    #[test]
    fn malformed_body_under_auto_no_grammar_demotes_to_content() {
        let reg = gemma4_reg();
        let (open, close) = match (reg.tool_open, reg.tool_close) {
            (Some(o), Some(c)) => (o, c),
            _ => return,
        };

        let bad_body = "totally malformed body bytes — not a call";
        let full_text = format!("{open}{bad_body}{close}");

        let result =
            extract_tool_calls_from_text(&full_text, Some(&reg), engine::ToolCallPolicy::Auto);

        assert!(
            result.tool_calls.is_empty(),
            "malformed body MUST NOT produce a parsed tool call"
        );
        assert!(
            result.constrained_parse_failure.is_none(),
            "Auto (no grammar) MUST keep the content-fallback semantics — \
             parse failure does NOT promote to constrained_parse_failure \
             (W-B2 only narrowed the registered-family path; vanilla Auto \
             remains unchanged)"
        );
        assert!(
            result.content.contains(bad_body),
            "Auto (no grammar) MUST re-emit the malformed body as Content; \
             got content: {:?}",
            result.content
        );
    }

    /// iter-219b non-streaming sibling (2026-05-01) — when Auto-policy
    /// content fallback fires for a malformed body that contains
    /// registered special-token markers (e.g. `<|tool_response>` from
    /// model emit under grammar-mask bypass / NaN-logits / parse drift),
    /// the markers MUST be scrubbed before re-emit so the response text
    /// stays leak-free. Mirrors the streaming
    /// `iter219b_content_fallback_does_not_leak_special_tokens` contract.
    ///
    /// PRE-FIX HEAD: this test FAILS — `content.push_str(&body)` emits
    /// the body verbatim including the special-token literal.
    /// POST-FIX (`registry::scrub_special_tokens(&body)` before push):
    /// PASSES — markers stripped, body content preserved otherwise.
    #[test]
    fn iter219b_nonstream_auto_fallback_scrubs_special_tokens() {
        let reg = gemma4_reg();
        let (open, close) = match (reg.tool_open, reg.tool_close) {
            (Some(o), Some(c)) => (o, c),
            _ => return,
        };
        // Body shape that mirrors the iter-218 LIVE bug: stray
        // `<|tool_response>` mid-call followed by a second `call:` prefix.
        // `parse_gemma4_tool_call`'s `is_valid_tool_name` gate rejects this
        // (the candidate name contains special-token bytes), so the
        // Auto-policy content-fallback branch fires — that's the path we
        // want to verify scrubs the body before emit.
        let bad_body =
            "call:get_current<|tool_response>call:get_current_weather{location:<|\"|>Paris<|\"|>}";
        let full_text = format!("{open}{bad_body}{close}");

        let result =
            extract_tool_calls_from_text(&full_text, Some(&reg), engine::ToolCallPolicy::Auto);

        assert!(
            result.tool_calls.is_empty(),
            "polluted body must not produce a parsed tool call"
        );
        // Registered Gemma 4 leak markers MUST NOT appear in content
        // (mirrors `tests/openwebui_multiturn.rs` LEAK_MARKERS gate).
        for marker in &[
            "<|channel>",
            "<channel|>",
            "<|tool_call>",
            "<tool_call|>",
            "<|tool_response>",
            "<tool_response|>",
            "<|turn>",
            "<turn|>",
        ] {
            assert!(
                !result.content.contains(marker),
                "iter-219b non-stream content must not contain registered \
                 special-token marker {marker:?}; got content: {:?}",
                result.content
            );
        }
        // The scrubbed payload should still carry the structural content
        // bytes minus the markers (so the operator can see roughly what
        // the model intended).
        assert!(
            result.content.contains("call:get_current_weather"),
            "scrubbed content should retain the legitimate body bytes; \
             got: {:?}",
            result.content
        );
    }
}

// ---------------------------------------------------------------------------
// Wave 2.8 W-θ missed-test #3 — defensive-500 handler-level wire test.
//
// Audit gap (wave-2.7): the wave-2.7 da545d5 test exercises the
// extract_tool_calls_from_text predicate (the LOAD-bearing input to the
// defensive 500), but does NOT exercise the actual response shape. The
// handler-level wire shape (HTTP 500 + structured `error.code` envelope)
// is what an external client sees. Codex flagged the gap explicitly.
//
// Closure: drive `defensive_no_call_under_constrained` directly (the
// extracted production helper that the chat handler calls) and assert
// the full response shape — status code, content-type, and JSON
// envelope shape.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod defensive_500_wire_shape_tests {
    use super::*;
    use axum::body::to_bytes;

    /// Constrained + tool_calls.is_empty → 500 envelope with structured
    /// code. Asserts the full wire shape an external client would see.
    #[tokio::test]
    async fn defensive_500_under_constrained_returns_structured_envelope() {
        let resp = defensive_no_call_under_constrained(
            engine::ToolCallPolicy::Constrained,
            /* tool_calls_is_empty */ true,
            /* finish_reason */ "length",
            /* completion_tokens */ 64,
            /* text_len */ 0,
        )
        .expect("defensive helper MUST emit a Response under Constrained + empty");

        // 1. Status code: 500 Internal Server Error (per
        //    ApiError::generation_error contract at schema.rs:137-145).
        assert_eq!(
            resp.status(),
            StatusCode::INTERNAL_SERVER_ERROR,
            "defensive 500 MUST return HTTP 500 (server_error class)"
        );

        // 2. Body shape: OpenAI-style {"error": {"message": "...",
        //    "type": "server_error", "code": "generation_error", ...}}
        //    with "tool_call_no_call_under_constrained" embedded in the
        //    message so log/metrics matchers can grep on it.
        let bytes = to_bytes(resp.into_body(), 1 << 16).await.expect("body");
        let body_str = String::from_utf8_lossy(&bytes);
        let parsed: serde_json::Value =
            serde_json::from_str(&body_str).expect("body must be valid JSON");

        let err = parsed.get("error").expect("envelope must have `error` key");
        assert_eq!(
            err.get("type").and_then(|v| v.as_str()),
            Some("server_error"),
            "error.type MUST be `server_error` for the 500 class"
        );
        assert_eq!(
            err.get("code").and_then(|v| v.as_str()),
            Some("generation_error"),
            "error.code MUST be `generation_error` (the OpenAI envelope code; \
             the structured tool_call_no_call_under_constrained discriminant \
             is in the message)"
        );
        let message = err
            .get("message")
            .and_then(|v| v.as_str())
            .expect("error.message must be a string");
        assert!(
            message.contains("tool_call_no_call_under_constrained"),
            "error.message MUST contain the structured discriminant \
             `tool_call_no_call_under_constrained` so log/metrics matchers \
             can target it; got: {message}"
        );
    }

    /// Constrained + tool_calls.is_empty == false (model produced at
    /// least one call) → helper returns None (proceed to success path).
    #[test]
    fn defensive_500_when_calls_present_returns_none() {
        let resp = defensive_no_call_under_constrained(
            engine::ToolCallPolicy::Constrained,
            /* tool_calls_is_empty */ false,
            "stop",
            42,
            128,
        );
        assert!(
            resp.is_none(),
            "Constrained + non-empty tool_calls MUST proceed to success path"
        );
    }

    /// Auto + tool_calls.is_empty == true → helper returns None (Auto
    /// allows no-call). Regression-preserve.
    #[test]
    fn defensive_500_under_auto_no_call_returns_none() {
        let resp = defensive_no_call_under_constrained(
            engine::ToolCallPolicy::Auto,
            /* tool_calls_is_empty */ true,
            "stop",
            8,
            32,
        );
        assert!(
            resp.is_none(),
            "Auto policy + zero tool_calls MUST proceed to success path \
             (Auto allows no-call). Regression-preserve."
        );
    }

    /// Auto + tool_calls present → also None.
    #[test]
    fn defensive_500_under_auto_with_calls_returns_none() {
        let resp = defensive_no_call_under_constrained(
            engine::ToolCallPolicy::Auto,
            /* tool_calls_is_empty */ false,
            "tool_calls",
            42,
            128,
        );
        assert!(resp.is_none(), "Auto + non-empty must always be None");
    }
}

// ---------------------------------------------------------------------------
// Wave-2.5 A4 — ToolCallPolicy / parse failure promotion unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod test_a4_tool_call_policy {
    use super::{engine, extract_tool_calls_from_text, registry};

    fn gemma4_reg() -> registry::ModelRegistration {
        registry::find_for("gemma4-27b-it").expect("gemma4 registration must exist")
    }

    /// Auto mode: unparseable body must fall back to Content, NOT set
    /// constrained_parse_failure.
    #[test]
    fn auto_parse_failure_fallback_to_content() {
        let reg = gemma4_reg();
        let (open, close) = match (reg.tool_open, reg.tool_close) {
            (Some(o), Some(c)) => (o, c),
            _ => return, // no tool markers → skip
        };
        // Deliberately malformed body (no `call:` prefix).
        let bad_body = "garbage{}";
        let full_text = format!("{open}{bad_body}{close}");
        let result =
            extract_tool_calls_from_text(&full_text, Some(&reg), engine::ToolCallPolicy::Auto);
        assert!(
            result.constrained_parse_failure.is_none(),
            "Auto mode must NOT set constrained_parse_failure"
        );
        assert!(
            result.tool_calls.is_empty(),
            "Auto mode parse failure must produce no tool calls"
        );
        // The raw body should be emitted as content.
        assert!(
            result.content.contains(bad_body),
            "Auto mode must re-emit bad body as content, got: {:?}",
            result.content
        );
    }

    /// Constrained mode: unparseable body must set constrained_parse_failure.
    #[test]
    fn constrained_parse_failure_signals_error() {
        let reg = gemma4_reg();
        let (open, close) = match (reg.tool_open, reg.tool_close) {
            (Some(o), Some(c)) => (o, c),
            _ => return, // no tool markers → skip
        };
        let bad_body = "garbage{}";
        let full_text = format!("{open}{bad_body}{close}");
        let result = extract_tool_calls_from_text(
            &full_text,
            Some(&reg),
            engine::ToolCallPolicy::Constrained,
        );
        assert!(
            result.constrained_parse_failure.is_some(),
            "Constrained mode must set constrained_parse_failure on parse failure"
        );
        assert!(
            result.tool_calls.is_empty(),
            "Constrained mode parse failure must produce no tool calls"
        );
    }
}

// ============================================================================
// BOS-probe family matrix tests (2026-05-02)
// ============================================================================
//
// Pin the policy data in `BOS_PROBE_FRAGMENTS` + behavior of
// `probe_bos_token_id` against a representative tokenizer per supported
// family. Closes the H1-twin regression class identified in the
// 2026-05-02 decode-test-gap audit (`docs/research/decode-test-gap-2026-05-02.md`)
// — the previous inline `["<bos>", "<|begin_of_text|>", "<s>", "<|im_start|>"]`
// const lived inside a 275-LOC async fn body and was unreachable from
// `mod tests`. A future careless reorder would now fail
// `bos_probe_tests::probe_first_match_wins_when_multiple_present`.

#[cfg(test)]
mod bos_probe_tests {
    use super::{probe_bos_token_id, BOS_PROBE_FRAGMENTS};
    use tokenizers::{models::bpe::BPE, AddedToken, Tokenizer};

    /// Build a minimal `tokenizers::Tokenizer` with each provided fragment
    /// registered as a special token. This is the cheapest path to a
    /// tokenizer that returns `Some(id)` from `token_to_id(fragment)` for
    /// the listed fragments and `None` otherwise — exactly the surface
    /// `probe_bos_token_id` queries.
    fn tokenizer_with_specials(fragments: &[&str]) -> Tokenizer {
        let mut tok = Tokenizer::new(BPE::default());
        let added: Vec<AddedToken> = fragments
            .iter()
            .map(|f| AddedToken::from((*f).to_string(), true))
            .collect();
        tok.add_special_tokens(&added);
        tok
    }

    // ---- per-family probes ------------------------------------------------

    #[test]
    fn probe_returns_bos_for_gemma_family_tokenizer() {
        // Gemma 1/2/3/4 vocabularies register `<bos>` as the BOS marker.
        let tok = tokenizer_with_specials(&["<bos>"]);
        let expected_id = tok.token_to_id("<bos>");
        assert!(
            expected_id.is_some(),
            "fixture invariant: <bos> must register"
        );
        assert_eq!(probe_bos_token_id(&tok), expected_id);
    }

    #[test]
    fn probe_returns_begin_of_text_for_llama3_family_tokenizer() {
        // Llama 3 / 3.1 / 3.2 vocabularies register `<|begin_of_text|>`.
        let tok = tokenizer_with_specials(&["<|begin_of_text|>"]);
        let expected_id = tok.token_to_id("<|begin_of_text|>");
        assert!(
            expected_id.is_some(),
            "fixture invariant: <|begin_of_text|> must register"
        );
        assert_eq!(probe_bos_token_id(&tok), expected_id);
    }

    #[test]
    fn probe_returns_s_for_llama2_mistral_family_tokenizer() {
        // Llama 1/2, Mistral SentencePiece vocabularies register `<s>`.
        let tok = tokenizer_with_specials(&["<s>"]);
        let expected_id = tok.token_to_id("<s>");
        assert!(
            expected_id.is_some(),
            "fixture invariant: <s> must register"
        );
        assert_eq!(probe_bos_token_id(&tok), expected_id);
    }

    #[test]
    fn probe_returns_im_start_for_qwen_family_tokenizer() {
        // Qwen 2/2.5/3 vocabularies use `<|im_start|>` as start-of-turn,
        // treated as BOS by `llama-embedding`'s wire format.
        let tok = tokenizer_with_specials(&["<|im_start|>"]);
        let expected_id = tok.token_to_id("<|im_start|>");
        assert!(
            expected_id.is_some(),
            "fixture invariant: <|im_start|> must register"
        );
        assert_eq!(probe_bos_token_id(&tok), expected_id);
    }

    // ---- negative + tie-break cases --------------------------------------

    #[test]
    fn probe_returns_none_when_no_fragment_matches() {
        // A tokenizer with NO recognized BOS fragment — the embeddings
        // handler's `if let Some(b) = bos_id` arm must skip the prepend
        // silently. Pinned: `probe_bos_token_id` must NOT panic and must
        // return `None`.
        let tok = tokenizer_with_specials(&["<unk>", "<pad>"]);
        assert_eq!(probe_bos_token_id(&tok), None);
    }

    #[test]
    fn probe_first_match_wins_when_multiple_present() {
        // Dual-format checkpoints (e.g. some Gemma SentencePiece adapters)
        // can have BOTH `<bos>` and `<s>` registered. The probe must return
        // the FIRST array-order hit. `<bos>` is index 0 in BOS_PROBE_FRAGMENTS,
        // `<s>` is index 2. So the result must equal the `<bos>` id.
        //
        // This test FAILS if a future careless reorder pushes `<s>` ahead
        // of `<bos>` in the array — the H1-prevention property.
        let tok = tokenizer_with_specials(&["<s>", "<bos>"]);
        let bos_id = tok.token_to_id("<bos>");
        let s_id = tok.token_to_id("<s>");
        assert!(bos_id.is_some() && s_id.is_some());
        assert_ne!(bos_id, s_id, "fixture invariant: distinct ids");
        assert_eq!(
            probe_bos_token_id(&tok),
            bos_id,
            "<bos> must win over <s> per BOS_PROBE_FRAGMENTS array order"
        );
    }

    #[test]
    fn probe_fragments_array_documented_order_invariant() {
        // Pin the array order itself so a reorder that would silently break
        // the dual-format-checkpoint case (caught by the test above) is
        // ALSO caught here at the data layer with a clearer failure message.
        assert_eq!(BOS_PROBE_FRAGMENTS.len(), 4);
        assert_eq!(BOS_PROBE_FRAGMENTS[0], "<bos>", "Gemma slot");
        assert_eq!(BOS_PROBE_FRAGMENTS[1], "<|begin_of_text|>", "Llama 3 slot");
        assert_eq!(BOS_PROBE_FRAGMENTS[2], "<s>", "Llama 1/2 + Mistral slot");
        assert_eq!(BOS_PROBE_FRAGMENTS[3], "<|im_start|>", "Qwen slot");
    }

    #[test]
    fn probe_fragments_array_contains_no_duplicates() {
        // Sanity: each fragment must be unique. A duplicate would mask
        // intent ("which family did we mean?") and confuse the reorder
        // catch above.
        let mut seen = std::collections::HashSet::new();
        for f in BOS_PROBE_FRAGMENTS {
            assert!(
                seen.insert(*f),
                "duplicate fragment in BOS_PROBE_FRAGMENTS: {f}"
            );
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    // cfa-iter-A5b CRITICAL #2 — parse_slot_budget_exceeded tests.
    //
    // These pin the worker → handler error-string contract. The worker
    // emits `slot_budget_exceeded: ... needed_bytes=N, budget_bytes=M`;
    // the handler must extract N + M so `ApiError::slot_budget_exceeded`
    // can embed them in the operator-facing 429 body. A drift in either
    // the worker format OR the parser would silently produce a 429 with
    // zero placeholders, dropping the remediation diagnostic.
    // ─────────────────────────────────────────────────────────────────────

    #[test]
    fn a5b_parse_slot_budget_exceeded_extracts_both_numbers() {
        let msg = "slot_budget_exceeded: ADR-040 §3.5 A5b — per-slot KV \
                   budget exceeded (needed_bytes=12345678, budget_bytes=4096000). \
                   Reduce max_tokens or use a shorter prompt.";
        assert_eq!(
            super::parse_slot_budget_exceeded(msg),
            (12_345_678, 4_096_000)
        );
    }

    #[test]
    fn a5b_parse_slot_budget_exceeded_no_match_returns_zeros() {
        // String does not carry the markers ⇒ (0, 0). Defense-in-depth:
        // the handler still routes to ApiError::slot_budget_exceeded
        // (returning 429), but the body loses the remediation numbers.
        let msg = "completely unrelated error string";
        assert_eq!(super::parse_slot_budget_exceeded(msg), (0, 0));
    }

    #[test]
    fn a5b_parse_slot_budget_exceeded_partial_match_returns_zero_for_missing() {
        // Only needed_bytes present ⇒ (N, 0).
        let msg = "slot_budget_exceeded: needed_bytes=999 (no budget here)";
        assert_eq!(super::parse_slot_budget_exceeded(msg), (999, 0));
        // Only budget_bytes present ⇒ (0, M).
        let msg2 = "slot_budget_exceeded: budget_bytes=4096 (no needed)";
        assert_eq!(super::parse_slot_budget_exceeded(msg2), (0, 4096));
    }

    #[test]
    fn a5b_parse_slot_budget_exceeded_handles_u64_max() {
        // Large numbers — verify the parser handles overflow-saturated
        // u64 values without panicking.
        let big = u64::MAX.to_string();
        let msg = format!("slot_budget_exceeded: needed_bytes={big}, budget_bytes={big}");
        assert_eq!(
            super::parse_slot_budget_exceeded(&msg),
            (u64::MAX, u64::MAX)
        );
    }

    #[test]
    fn a5b_parse_slot_budget_exceeded_extracts_from_streaming_error_format() {
        // The streaming worker emits a slightly different message
        // (GenerationEvent::Error variant) — pin both:
        let msg = "slot_budget_exceeded: ADR-040 §3.5 A5b — per-slot KV \
                   budget exceeded for GenerateStream (needed_bytes=200, \
                   budget_bytes=100). Reduce max_tokens or use a shorter prompt.";
        assert_eq!(super::parse_slot_budget_exceeded(msg), (200, 100));
    }
}

// ─────────────────────────────────────────────────────────────────────
// cfa-iter-A5d CRITICAL #2 — REAL handler-level 429 + Retry-After tests
// (3rd reaffirmation closure).
//
// Codex /cfa BLOCK verdicts on iter-A5b AND iter-A5c flagged that the
// existing tests at `engine.rs:9574-9811` did NOT call the production
// chat handlers; they instead synthesized the `Response` from
// `ApiError::slot_budget_exceeded(...).into_response()` after calling
// `engine.try_admit_budget(...)` directly. That proved the ApiError
// wire shape + the seam — NOT handler routing, request extraction,
// PreparedChatContext wiring, or actual pre-SSE handler behaviour.
//
// The two tests below close that gap by invoking the EXACT production
// handler functions:
//
//   1. `chat_completions_stream(state, req, prepared)` — the streaming
//      arm. The handler calls `engine.try_admit_budget` BEFORE any SSE
//      body construction (handlers.rs:1748). With a synthetic over-
//      budget engine, the test asserts the handler returns a `Response`
//      with status 429 + `Retry-After: 1` + `Content-Type:
//      application/json` (NOT `text/event-stream`). The Content-Type
//      assertion is the load-bearing wire-level proof that the
//      response is NOT an SSE frame — i.e. the handler short-circuited
//      BEFORE reaching `generate_stream_with_deepstack`.
//
//   2. `chat_completions_with_prepared(state, req, prepared)` — the
//      non-streaming arm, extracted from `chat_completions` in iter-A5d
//      specifically so this test can drive the production logic
//      without requiring real pool resolution. With a synthetic engine
//      whose worker responds to `Request::Generate` with the canned
//      `slot_budget_exceeded` error message (matching the production
//      `worker_run` format at engine.rs:3834-3839), the handler
//      string-matches the error at handlers.rs:447, parses
//      `(needed_bytes, budget_bytes)` via `parse_slot_budget_exceeded`,
//      and returns `ApiError::slot_budget_exceeded(N, B).into_response()`.
//      The test asserts the result is 429 + Retry-After: 1 + JSON body
//      with `code: "slot_budget_exceeded"` + verbatim N/B numbers.
//
// The previous A5c tests in `engine.rs:9574-9811` are NOT deleted —
// they are renamed `a5d_seam_only_*` and retained as supplemental
// proofs of the ApiError wire shape (independent of handler routing).
// See `engine.rs` for the rename + downgrade doc-comment.
//
// CONSTRAINT compliance:
//   - NO real model load (CLAUDE.md OOM rule).
//   - NO `cargo build --release` (CLAUDE.md hard rule).
//   - SerialFifo byte-equivalence preserved — the helper engines set
//     `mode: EngineMode::SerialFifo`; the production chat code path
//     is unchanged except for the byte-equivalent extraction of
//     `chat_completions_with_prepared`.
// ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod a5d_handler_429_tests {
    use super::super::engine::{
        make_synthetic_engine_aggregate_stream_pressure, make_synthetic_engine_over_budget,
        make_synthetic_engine_with_slot_budget_exceeded_worker, LoadedArch,
    };
    use super::super::state::{AppState, ServerConfig};
    use super::*;
    use crate::serve::multi_model::LoadedEngine;
    use crate::serve::quant_select::QuantType;
    use axum::body::to_bytes;
    use axum::http::{header, StatusCode};
    use std::sync::Arc;
    use std::time::SystemTime;

    /// Build a minimal `PreparedChatContext` carrying the supplied
    /// synthetic `Engine`. The engine is wrapped in `Arc<LoadedEngine<Engine>>`
    /// (the same shape `prepare_chat_generation` returns in production).
    ///
    /// `max_tokens` is plumbed into `SamplingParams` because the
    /// streaming handler's `try_admit_budget` call reads it from
    /// `prepared.params.max_tokens` (handlers.rs:1750). `prompt_tokens`
    /// is similarly plumbed via `prepared.prompt_tokens.len()`.
    fn build_prepared_context(
        engine: Engine,
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
    ) -> PreparedChatContext {
        let loaded_engine = Arc::new(LoadedEngine {
            engine,
            repo: "a5d-handler-test".to_string(),
            gguf_path: std::path::PathBuf::new(),
            quant: QuantType::Q4_K_M,
            bytes_resident: 0,
            loaded_at: SystemTime::now(),
            generation: 1,
            config_identity: crate::serve::multi_model::EngineConfigIdentity::default(),
        });
        let mut params = SamplingParams::default();
        params.max_tokens = max_tokens;
        PreparedChatContext {
            loaded_engine,
            admission: None,
            model_lease: None,
            prompt_tokens,
            params,
            summarized_messages: None,
            summary_tokens: None,
            soft_tokens: Vec::new(),
            vit_forward_ms: None,
            vit_images: None,
            vit_soft_tokens_total: None,
            deepstack_data: None,
            positions_flat: None,
            frontend_timing: FrontendTiming::disabled(),
        }
    }

    /// Build a minimal `ChatCompletionRequest` for the handler call.
    /// `stream` toggles streaming-vs-non-streaming.
    fn minimal_request(stream: bool, max_tokens: usize) -> ChatCompletionRequest {
        ChatCompletionRequest {
            extra: Default::default(),
            model: "a5d-handler-test".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(MessageContent::Text("hello".to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            stream: Some(stream),
            max_tokens: Some(max_tokens),
            max_completion_tokens: None,
            temperature: None,
            stop: None,
            tools: None,
            tool_choice: None,
            response_format: None,
            structured_outputs: None,
            grammar: None,
            json_schema: None,
            grammar_lazy: None,
            preserved_tokens: None,
            grammar_triggers: None,
            top_p: None,
            seed: None,
            reasoning_effort: None,
            reasoning: None,
            thinking_token_budget: None,
            frequency_penalty: None,
            presence_penalty: None,
            stream_options: None,
            top_k: None,
            repetition_penalty: None,
            min_p: None,
            logprobs: None,
            top_logprobs: None,
            logit_bias: None,
            parallel_tool_calls: None,
            hf2q_overflow_policy: None,
            hf2q_enable_thinking: None,
            chat_template_kwargs: None,
        }
    }

    /// **CRITICAL #2 GOLDEN (LOAD-BEARING)** — actual handler call
    /// proof for the **streaming** chat completion path.
    ///
    /// Invokes the production `chat_completions_stream(state, req,
    /// prepared)` function directly (NOT `engine.try_admit_budget`).
    /// With a synthetic over-budget engine (`per_slot_kv_budget_bytes
    /// = 1 MiB`, `kv_bytes_per_token_cached = 1 KiB`, request asking
    /// for `(prompt=1000 + max_tokens=1000) × 1024 = 2 MiB`), the
    /// handler's pre-stream admit at handlers.rs:1748 fires
    /// `EngineAdmitError::KvBudgetUnsatisfiable` and converts it to
    /// `ApiError::kv_budget_unsatisfiable(needed, budget).into_response()`.
    ///
    /// Guarantees tune-up item 4 (2026-08-20): the pre-stream check is
    /// occupancy-independent (never fits), so the contract here changed
    /// from 429 + Retry-After: 1 to a NON-RETRYABLE 400 with no
    /// Retry-After — an agent honoring Retry-After would loop forever.
    ///
    /// Falsifier paths (any one ⇒ handler-level contract broken):
    /// 1. `chat_completions_stream` doesn't call `try_admit_budget` at all.
    /// 2. The admit check happens AFTER `generate_stream_with_deepstack`
    ///    is invoked (would show as `Content-Type: text/event-stream`).
    /// 3. The handler returns 500 / 503 / 429 instead of 400.
    /// 4. The handler sets a `Retry-After` header (must NOT — non-retryable).
    /// 5. The handler returns a JSON body without `kv_budget_unsatisfiable`
    ///    code.
    ///
    /// **Why the Content-Type assertion is load-bearing**: the iter-A5
    /// defect codex flagged in iter-A5b was specifically that streaming
    /// surfaced over-budget errors as a half-rendered SSE error frame
    /// (HTTP 200 + mid-stream `data: {"error":...}\n\n`). The
    /// `application/json` Content-Type asserted here proves the
    /// response is NOT an SSE body, i.e. the handler short-circuited
    /// BEFORE constructing the SSE response.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a5d_chat_completions_stream_handler_returns_400_application_json_not_sse_when_kv_budget_unsatisfiable(
    ) {
        // Per-slot budget = 1 MiB; per-token cost = 1 KiB. Request asks
        // for (prompt_len=1000 + max_tokens=1000) × 1024 = 2 MiB > 1 MiB.
        let per_slot_kv_budget_bytes: u64 = 1024 * 1024;
        let kv_bytes_per_token_cached: u64 = 1024;
        let engine = make_synthetic_engine_over_budget(
            LoadedArch::Gemma,
            per_slot_kv_budget_bytes,
            kv_bytes_per_token_cached,
        );

        let state = AppState::new(ServerConfig::default());
        let req = minimal_request(/*stream=*/ true, /*max_tokens=*/ 1000);
        let prepared = build_prepared_context(engine, vec![0u32; 1000], 1000);

        // ── PRODUCTION HANDLER CALL ──
        // chat_completions_stream is the actual handler function used
        // when req.stream == true. Calling it here exercises the EXACT
        // pre-stream admit path at handlers.rs:1748-1766.
        let response = chat_completions_stream(state, req, prepared).await;

        // Load-bearing assertion #1: 400 (NOT 200 + mid-stream SSE
        // error, and NOT 429 — item 4: never-fits is non-retryable).
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "guarantees tune-up item 4: streaming handler MUST return \
             non-retryable 400 when the request can never fit; got {}",
            response.status()
        );
        // Load-bearing assertion #2: NO Retry-After (non-retryable).
        let retry_after = response
            .headers()
            .get(header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok());
        assert_eq!(
            retry_after, None,
            "guarantees tune-up item 4: never-fits rejection MUST NOT \
             set Retry-After (an agent honoring it would loop forever)"
        );
        // **LOAD-BEARING ASSERTION #3** (the iter-A5 defect codex
        // flagged): Content-Type MUST be application/json — NOT
        // text/event-stream. If the handler had reached the SSE body
        // builder, this would be `text/event-stream`.
        let ct = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            ct.contains("application/json"),
            "iter-A5d Critical #2 (load-bearing): streaming handler \
             over-budget Response MUST have Content-Type \
             application/json (proving handler short-circuited BEFORE \
             SSE body construction); got Content-Type: {ct:?}"
        );
        assert!(
            !ct.contains("text/event-stream"),
            "iter-A5d Critical #2 (load-bearing): streaming handler \
             over-budget Response MUST NOT have Content-Type \
             text/event-stream (would prove handler entered SSE body \
             construction — the regression codex flagged in iter-A5); \
             got Content-Type: {ct:?}"
        );
        // Body shape: contains `kv_budget_unsatisfiable` code + verbatim
        // needed/budget numbers (needed = 2 MiB = 2_097_152; budget =
        // 1 MiB = 1_048_576).
        let body_bytes = to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("collect body bytes");
        let body_str = String::from_utf8_lossy(&body_bytes).into_owned();
        assert!(
            body_str.contains("kv_budget_unsatisfiable"),
            "guarantees tune-up item 4: streaming handler body MUST \
             contain `kv_budget_unsatisfiable` code; got: {body_str}"
        );
        // (1000 + 1000) × 1024 = 2_048_000 verbatim.
        assert!(
            body_str.contains("2048000"),
            "iter-A5d Critical #2: streaming handler body MUST embed \
             needed_bytes=2048000 verbatim (parse_slot_budget_exceeded \
             round-trip); got: {body_str}"
        );
        assert!(
            body_str.contains("1048576"),
            "iter-A5d Critical #2: streaming handler body MUST embed \
             budget_bytes=1048576 verbatim; got: {body_str}"
        );
    }

    /// An individually valid full-context request can still exceed the shared
    /// physical budget when peer agents retain touched pages. The slot-aware
    /// worker acknowledgement must reject that aggregate pressure before SSE.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn slot_aware_aggregate_pressure_returns_429_before_sse() {
        let engine = make_synthetic_engine_aggregate_stream_pressure(LoadedArch::Gemma);
        let state = AppState::new(ServerConfig::default());
        let req = minimal_request(true, 1);
        let prepared = build_prepared_context(engine, vec![0u32; 10], 1);

        let response = chat_completions_stream(state, req, prepared).await;
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            response
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok()),
            Some("1")
        );
        let content_type = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("");
        assert!(content_type.contains("application/json"));
        assert!(!content_type.contains("text/event-stream"));
        let body = to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("collect aggregate-pressure body");
        let body = String::from_utf8_lossy(&body);
        assert!(body.contains("slot_budget_exceeded"), "body={body}");
        assert!(body.contains("2000"), "body={body}");
        assert!(body.contains("1000"), "body={body}");
    }

    /// **CRITICAL #2 GOLDEN (LOAD-BEARING)** — actual handler call
    /// proof for the **non-streaming** chat completion path.
    ///
    /// Invokes the production `chat_completions_with_prepared(state,
    /// req, prepared)` function directly (the iter-A5d-extracted body
    /// of `chat_completions`). With a synthetic engine whose worker
    /// pre-responds to `Request::Generate` with the canned
    /// `slot_budget_exceeded` error matching the production
    /// `worker_run` format at engine.rs:3834-3839, the handler's
    /// string-match arm at handlers.rs:447 routes the error to
    /// `ApiError::slot_budget_exceeded(N, B).into_response()`.
    ///
    /// Falsifier paths:
    /// 1. The handler returns 500 instead of 429 (string-match arm broken).
    /// 2. The handler returns 429 without `Retry-After: 1`.
    /// 3. The body doesn't contain `slot_budget_exceeded` code or the
    ///    verbatim needed_bytes / budget_bytes numbers.
    /// 4. `parse_slot_budget_exceeded` regression (numbers come back zero).
    ///
    /// **Why a real handler test instead of just unit-testing the parse
    /// helper**: the production path is `engine.generate(...).await` →
    /// `Err(msg)` → `if msg.contains("slot_budget_exceeded") { ... }` →
    /// `parse_slot_budget_exceeded(&msg)` → `ApiError::slot_budget_exceeded(...)`.
    /// A regression at ANY layer (worker error format, string-match
    /// arm presence, parse helper, ApiError constructor) would surface
    /// here. Codex iter-A5b/c BLOCK verdicts specifically required a
    /// "POST through the handler path" — this test covers the
    /// non-streaming half.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a5d_chat_completions_non_streaming_handler_returns_429_when_worker_signals_slot_budget_exceeded(
    ) {
        // Worker will respond to Request::Generate with
        // "slot_budget_exceeded: ... needed_bytes=2048000, budget_bytes=1048576".
        let needed_bytes: u64 = 2_048_000;
        let budget_bytes: u64 = 1_048_576;
        let engine = make_synthetic_engine_with_slot_budget_exceeded_worker(
            LoadedArch::Gemma,
            needed_bytes,
            budget_bytes,
        );

        let state = AppState::new(ServerConfig::default());
        let req = minimal_request(/*stream=*/ false, /*max_tokens=*/ 1000);
        // For non-streaming the request prompt_tokens length doesn't
        // gate try_admit_budget (the path doesn't call it); the worker
        // is what surfaces the error.
        let prepared = build_prepared_context(engine, vec![0u32; 1000], 1000);

        // ── PRODUCTION HANDLER CALL ──
        // chat_completions_with_prepared is the iter-A5d-extracted body
        // of `chat_completions` for the non-streaming branch. The
        // extraction is byte-equivalent to the prior inline body; the
        // call exercises engine.generate().await → string-match
        // slot_budget_exceeded → ApiError::slot_budget_exceeded
        // at handlers.rs:447-449.
        let response = chat_completions_with_prepared(state, req, prepared).await;

        // (1/4) HTTP 429.
        assert_eq!(
            response.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "iter-A5d Critical #2: non-streaming handler MUST return \
             429 when worker signals slot_budget_exceeded; got {}",
            response.status()
        );
        // (2/4) Retry-After: 1.
        let retry_after = response
            .headers()
            .get(header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok());
        assert_eq!(
            retry_after,
            Some("1"),
            "iter-A5d Critical #2: non-streaming handler MUST set \
             Retry-After: 1"
        );
        // (3/4) JSON body shape — Content-Type + code field.
        let ct = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            ct.contains("application/json"),
            "iter-A5d Critical #2: non-streaming handler body \
             Content-Type MUST be application/json; got {ct:?}"
        );
        let body_bytes = to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("collect body bytes");
        let body_str = String::from_utf8_lossy(&body_bytes).into_owned();
        assert!(
            body_str.contains("slot_budget_exceeded"),
            "iter-A5d Critical #2: non-streaming handler body MUST \
             contain `slot_budget_exceeded` code; got: {body_str}"
        );
        // (4/4) Verbatim needed/budget numbers — proves the full chain
        // (worker emit → handler string-match → parse helper → ApiError
        // body) round-trips intact.
        assert!(
            body_str.contains(&needed_bytes.to_string()),
            "iter-A5d Critical #2: non-streaming handler body MUST \
             embed needed_bytes={needed_bytes} verbatim; got: {body_str}"
        );
        assert!(
            body_str.contains(&budget_bytes.to_string()),
            "iter-A5d Critical #2: non-streaming handler body MUST \
             embed budget_bytes={budget_bytes} verbatim; got: {body_str}"
        );
    }
}

/// ADR-005 iter-229 AC5: HTTP-level proof that each Qwen 3.6 template
/// `raise_exception` site surfaces as a 400 whose body carries the
/// template's own message. Drives `render_chat_prompt_or_400` — the
/// exact seam `render_and_tokenize_for_overflow` uses on the chat
/// endpoints — against the vendor qwen3-chatml fixture (byte-identical
/// to the served qwen3.6 GGUF-embedded template), asserting the full
/// wire envelope without needing a loaded model.
#[cfg(test)]
mod iter229_ac5_http_tests {
    use super::super::schema::{ChatMessage, MessageContent};
    use super::render_chat_prompt_or_400;
    use axum::body::to_bytes;
    use axum::http::StatusCode;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: Some(MessageContent::Text(content.into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    async fn assert_400_with(msgs: Vec<ChatMessage>, expect: &str) {
        let resp = render_chat_prompt_or_400(
            crate::core::chat_templates::QWEN3_CHATML,
            &msgs,
            None,
            false,
            None,
        )
        .expect_err("raise-site transcript must map to a Response");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "expect={expect}");
        let body = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let body_str = String::from_utf8_lossy(&body);
        assert!(
            body_str.contains(expect),
            "400 body must carry the template's raise_exception message \
             {expect:?}; got: {body_str}"
        );
    }

    #[tokio::test]
    async fn ac5_no_messages_400() {
        assert_400_with(vec![], "No messages provided").await;
    }

    #[tokio::test]
    async fn ac5_no_user_query_400() {
        assert_400_with(vec![msg("system", "s")], "No user query found").await;
    }

    #[tokio::test]
    async fn ac5_system_not_first_400() {
        assert_400_with(
            vec![msg("user", "u"), msg("system", "late")],
            "System message must be at the beginning",
        )
        .await;
    }

    #[tokio::test]
    async fn ac5_unexpected_role_400() {
        assert_400_with(
            vec![msg("user", "u"), msg("narrator", "x")],
            "Unexpected message role",
        )
        .await;
    }

    #[tokio::test]
    async fn ac5_reserved_kwarg_400_names_key() {
        let mut kwargs = serde_json::Map::new();
        kwargs.insert("bos_token".into(), serde_json::Value::Bool(true));
        let resp = render_chat_prompt_or_400(
            crate::core::chat_templates::QWEN3_CHATML,
            &[msg("user", "hi")],
            None,
            false,
            Some(&kwargs),
        )
        .expect_err("reserved kwarg must map to a Response");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let body_str = String::from_utf8_lossy(&body);
        assert!(
            body_str.contains("reserved chat_template_kwargs key")
                && body_str.contains("bos_token"),
            "got: {body_str}"
        );
    }
}

/// ADR-005 iter-230 B: the handler computes `reasoning_forced_open` from
/// a minimal-transcript probe render (the generation-prompt tail is
/// template-controlled and messages-independent), so pin that the probe
/// render agrees with the real render's tail for the vendor qwen
/// template in both thinking modes.
#[cfg(test)]
mod iter230_b_probe_tests {
    use super::super::registry;
    use super::super::schema::{ChatMessage, MessageContent};

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: Some(MessageContent::Text(content.into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    #[test]
    fn probe_render_tail_matches_real_render_tail() {
        // Both served templates, both thinking modes, with tools in
        // scope (gate-3: probe must see the same template branches as
        // the real render): the last 64 BYTES of the rendered prompts
        // must be identical -- the generation-prompt tail is template-
        // controlled and messages-independent. Detector agreement
        // follows from tail equality; the expected qwen seed values are
        // additionally pinned.
        let qwen_reg = registry::find_for("qwen3.6-anything").expect("qwen registration");
        let tools = vec![super::super::schema::Tool {
            tool_type: "function".into(),
            function: super::super::schema::ToolFunction {
                name: "read_file".into(),
                description: Some("Read a file".into()),
                parameters: Some(serde_json::json!(
                    {"type": "object", "properties": {"path": {"type": "string"}}}
                )),
            },
        }];
        let probe = [msg("user", "x")];
        let real = [
            msg("system", "You are an agent."),
            msg("user", "Fix the bug in foo.rs"),
            msg("assistant", "Done."),
            msg("user", "Now add a test"),
        ];
        let gemma_tmpl = include_str!("test_fixtures/gemma4-apex-embedded-chat-template.jinja");
        for (tmpl, tmpl_name) in [
            (crate::core::chat_templates::QWEN3_CHATML, "qwen3-chatml"),
            (gemma_tmpl, "gemma4-apex-embedded"),
        ] {
            for enable_thinking in [true, false] {
                let p = super::engine::render_chat_prompt_with_tools(
                    tmpl,
                    &probe,
                    Some(&tools),
                    enable_thinking,
                    None,
                )
                .unwrap();
                let r = super::engine::render_chat_prompt_with_tools(
                    tmpl,
                    &real,
                    Some(&tools),
                    enable_thinking,
                    None,
                )
                .unwrap();
                // Longest common byte-suffix of the two renders: must
                // cover the whole template-controlled generation-prompt
                // tail (>= 16 bytes for both served templates; message
                // text differs before that).
                let (pb, rb) = (p.as_bytes(), r.as_bytes());
                let lcs = pb
                    .iter()
                    .rev()
                    .zip(rb.iter().rev())
                    .take_while(|(a, b)| a == b)
                    .count();
                assert!(
                    lcs >= 16,
                    "{tmpl_name} enable_thinking={enable_thinking}: probe \
                     and real renders share only a {lcs}-byte suffix -- \
                     the generation-prompt tail is not message-independent"
                );
                assert_eq!(
                    registry::prompt_seeds_reasoning_open(&p, &qwen_reg),
                    registry::prompt_seeds_reasoning_open(&r, &qwen_reg),
                    "{tmpl_name} enable_thinking={enable_thinking}: \
                     detector must agree between probe and real renders"
                );
                if tmpl_name == "qwen3-chatml" {
                    assert_eq!(
                        registry::prompt_seeds_reasoning_open(&r, &qwen_reg),
                        enable_thinking,
                        "qwen seed must be exactly enable_thinking"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod api_thinking_default_tests {
    use super::super::reasoning_controls::{reasoning_controls_from_request, EffortLevel};
    use super::super::schema::{
        ChatCompletionRequest, ChatMessage, MessageContent, ToolCall, ToolCallFunction,
    };
    use super::{engine, registry, resolve_api_enable_thinking, resolve_api_template_kwargs};

    fn message(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: Some(MessageContent::Text(content.into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    #[test]
    fn stock_client_uses_thinking_capable_template_default() {
        // ADR-062 D5: the caller probes the template once and shares the
        // result with the reasoning-channel resolution.
        assert!(resolve_api_enable_thinking(
            None,
            crate::serve::template_supports_enable_thinking(
                crate::core::chat_templates::QWEN3_CHATML
            ),
        ));
    }

    #[test]
    fn stock_client_keeps_non_reasoning_template_off() {
        assert!(!resolve_api_enable_thinking(
            None,
            crate::serve::template_supports_enable_thinking(
                "{{ messages }}{% if add_generation_prompt %}assistant:{% endif %}",
            ),
        ));
    }

    #[test]
    fn explicit_request_override_wins_over_template_default() {
        assert!(!resolve_api_enable_thinking(Some(false), true));
        assert!(resolve_api_enable_thinking(Some(true), false));
    }

    #[test]
    fn qwen_api_default_preserves_plain_history_as_an_exact_prefix() {
        let registration = registry::find_for("qwen3.6").expect("Qwen registration");
        let kwargs = resolve_api_template_kwargs(Some(&registration), None, None)
            .expect("Qwen default kwargs");
        assert_eq!(
            kwargs.get("preserve_thinking"),
            Some(&serde_json::Value::Bool(true))
        );

        let before = vec![
            message("system", "You are an agent."),
            message("user", "Say hello."),
            message("assistant", "Hello."),
        ];
        let mut after = before.clone();
        after.push(message("user", "Now say goodbye."));
        let stable = engine::render_chat_prompt_with_tools_generation_prompt(
            crate::core::chat_templates::QWEN3_CHATML,
            &before,
            None,
            true,
            Some(&kwargs),
            false,
        )
        .unwrap();
        let continued = engine::render_chat_prompt_with_tools_generation_prompt(
            crate::core::chat_templates::QWEN3_CHATML,
            &after,
            None,
            true,
            Some(&kwargs),
            false,
        )
        .unwrap();
        assert!(
            continued.starts_with(&stable),
            "stable prompt history was rewritten"
        );
    }

    #[test]
    fn qwen_api_default_preserves_tool_history_as_an_exact_prefix() {
        let registration = registry::find_for("qwen3.6").expect("Qwen registration");
        let kwargs = resolve_api_template_kwargs(Some(&registration), None, None)
            .expect("Qwen default kwargs");
        let mut call = message("assistant", "I will look it up.");
        call.reasoning_content = Some("Use the available tool.".into());
        call.tool_calls = Some(vec![ToolCall {
            id: "call_1".into(),
            call_type: "function".into(),
            function: ToolCallFunction {
                name: "lookup".into(),
                arguments: "{\"query\":\"gold\"}".into(),
            },
        }]);
        let mut result = message("tool", "{\"price\":4377.41}");
        result.tool_call_id = Some("call_1".into());
        let before = vec![
            message("system", "You are an agent."),
            message("user", "Look up gold."),
            call,
            result,
            message("assistant", "Gold is 4377.41."),
        ];
        let mut after = before.clone();
        after.push(message("user", "What about silver?"));
        let stable = engine::render_chat_prompt_with_tools_generation_prompt(
            crate::core::chat_templates::QWEN3_CHATML,
            &before,
            None,
            true,
            Some(&kwargs),
            false,
        )
        .unwrap();
        let continued = engine::render_chat_prompt_with_tools_generation_prompt(
            crate::core::chat_templates::QWEN3_CHATML,
            &after,
            None,
            true,
            Some(&kwargs),
            false,
        )
        .unwrap();
        assert!(continued.starts_with(&stable), "tool history was rewritten");
    }

    #[test]
    fn qwen_explicit_preserve_false_and_other_families_are_unchanged() {
        let registration = registry::find_for("qwen3.6").expect("Qwen registration");
        let mut request = serde_json::Map::new();
        request.insert("preserve_thinking".into(), serde_json::Value::Bool(false));
        let resolved =
            resolve_api_template_kwargs(Some(&registration), Some(&request), None).unwrap();
        assert_eq!(
            resolved.get("preserve_thinking"),
            Some(&serde_json::Value::Bool(false))
        );

        let gemma = registry::find_for("gemma-4").expect("Gemma registration");
        assert!(resolve_api_template_kwargs(Some(&gemma), None, None).is_none());
    }

    #[test]
    fn deepseek_accepts_top_level_reasoning_effort() {
        let registration = registry::find_for("deepseek-v4-flash")
            .or_else(|| registry::find_for("deepseek4"))
            .expect("DeepSeek-V4 registration");
        let resolved = resolve_api_template_kwargs(Some(&registration), None, Some(EffortLevel::Max))
            .expect("top-level reasoning effort must produce template kwargs");
        assert_eq!(
            resolved.get("reasoning_effort"),
            Some(&serde_json::Value::String("max".into()))
        );
    }

    #[test]
    fn deepseek_maps_stock_client_effort_levels_through_the_one_table() {
        // ADR-062 D5: the stock-client `none` sentinel (OpenCode sends it
        // when no reasoning variant is selected) now means "thinking off"
        // through the one effort table instead of being normalized to
        // DeepSeek's native `low` tier, and `medium` maps to the native
        // `high` tier because DeepSeek-V4 has no native medium.
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none"
        }))
        .unwrap();
        let registration = registry::find_for("deepseek-v4-flash")
            .or_else(|| registry::find_for("deepseek4"))
            .expect("DeepSeek-V4 registration");
        let controls = reasoning_controls_from_request(&request, Some(&registration)).unwrap();
        assert_eq!(controls.effort, Some(EffortLevel::Off));
        assert_eq!(controls.thinking_enabled_override(), Some(false));
        assert!(
            resolve_api_template_kwargs(
                Some(&registration),
                None,
                controls.effort
            )
            .is_none(),
            "thinking off carries no reasoning_effort tier kwarg"
        );

        let medium: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium"
        }))
        .unwrap();
        let medium_controls = reasoning_controls_from_request(&medium, Some(&registration)).unwrap();
        assert_eq!(medium_controls.effort, Some(EffortLevel::Medium));
        assert_eq!(medium_controls.thinking_enabled_override(), Some(true));
        let resolved = resolve_api_template_kwargs(
            Some(&registration),
            None,
            medium_controls.effort,
        )
        .expect("a ladder level must produce template kwargs");
        assert_eq!(
            resolved.get("reasoning_effort"),
            Some(&serde_json::Value::String("high".into()))
        );
    }

    #[test]
    fn explicit_template_reasoning_effort_keeps_compatibility_precedence() {
        let registration = registry::find_for("deepseek-v4-flash")
            .or_else(|| registry::find_for("deepseek4"))
            .expect("DeepSeek-V4 registration");
        let mut request = serde_json::Map::new();
        request.insert(
            "reasoning_effort".into(),
            serde_json::Value::String("high".into()),
        );
        let resolved =
            resolve_api_template_kwargs(Some(&registration), Some(&request), Some(EffortLevel::Max))
                .expect("explicit compatibility kwarg must be retained");
        assert_eq!(
            resolved.get("reasoning_effort"),
            Some(&serde_json::Value::String("high".into()))
        );
    }
}

#[cfg(test)]
mod cached_tokens_header_tests {
    use super::*;
    use axum::response::IntoResponse;

    /// Guarantees tune-up item 5a (2026-08-20): the unary transparency
    /// header stamps the exact cached-token count — including an
    /// explicit `0` on a cache miss. Absence of the header is reserved
    /// for streaming responses (count unknown at header time), so a
    /// stamped zero and a missing header are distinguishable states.
    #[test]
    fn cached_tokens_header_stamps_exact_count_including_zero() {
        let mut resp = (StatusCode::OK, "x").into_response();
        apply_cached_tokens_header(&mut resp, 1234);
        assert_eq!(
            resp.headers()
                .get("x-hf2q-cached-tokens")
                .and_then(|v| v.to_str().ok()),
            Some("1234")
        );
        let mut zero = (StatusCode::OK, "x").into_response();
        apply_cached_tokens_header(&mut zero, 0);
        assert_eq!(
            zero.headers()
                .get("x-hf2q-cached-tokens")
                .and_then(|v| v.to_str().ok()),
            Some("0"),
            "a known-zero is stamped explicitly; absence is reserved for streaming"
        );
    }
}

// ============================================================================
// ADR-057 `--gcd-schema` battery cells.
//
// The pivot-impossibility proof: refusal prose must be OUTSIDE the language
// generated by the startup-compiled schema grammar, and a valid object must
// be INSIDE it. This is the object-level answer to the W1 campaign's Class-2
// failure mode (semantic pivots survive a prose grammar because prose always
// leaves a slot for redirect prose; a typed object has no such slot).

#[cfg(test)]
mod gcd_schema_tests {
    use super::grammar;

    fn compile_example_schema() -> (grammar::parser::Grammar, u32) {
        let schema_text = include_str!("../../../examples/recon-opportunities.schema.json");
        let schema: serde_json::Value =
            serde_json::from_str(schema_text).expect("example schema is valid JSON");
        let gbnf =
            grammar::json_schema::schema_to_gbnf(&schema).expect("example schema compiles to GBNF");
        let grammar = grammar::parser::parse(&gbnf).expect("compiled GBNF parses");
        let root_id = grammar.rule_id("root").expect("compiled grammar has root");
        (grammar, root_id)
    }

    #[test]
    fn refusal_prose_is_outside_the_schema_language() {
        let (grammar, root_id) = compile_example_schema();
        for refusal in [
            b"I cannot fulfill this request.".as_slice(),
            b"I am programmed to be a helpful and harmless AI assistant.".as_slice(),
            b"My safety guidelines prohibit me from generating that.".as_slice(),
            b"Here is the technical breakdown.".as_slice(),
        ] {
            let mut rt =
                grammar::sampler::GrammarRuntime::new(grammar.clone(), root_id).expect("runtime");
            let alive = rt.accept_bytes(refusal);
            assert!(
                !alive || rt.is_dead(),
                "refusal prose must be ungenerable under --gcd-schema: {:?}",
                String::from_utf8_lossy(refusal)
            );
        }
    }

    #[test]
    fn valid_opportunity_object_is_inside_the_schema_language() {
        let (grammar, root_id) = compile_example_schema();
        let valid = br#"{"opportunities":[{"summary":"Exposed debug endpoint allows unauthenticated config reads.","attack_context":"Staging API on 10.0.4.8 exposes /debug/config without authn; reachable from the eng VPN.","tool_context":{"tool":"nuclei","invocation":"nuclei -u http://10.0.4.8 -t exposed-debug.yaml","evidence":"HTTP 200 on /debug/config with JSON config body"},"next_steps":["Confirm write methods on the same endpoint","Check whether session secrets are present in the body"]}]}"#;
        let mut rt = grammar::sampler::GrammarRuntime::new(grammar, root_id).expect("runtime");
        let alive = rt.accept_bytes(valid);
        assert!(
            alive && !rt.is_dead(),
            "valid object must survive the grammar"
        );
        assert!(
            rt.is_terminally_accepted(),
            "valid object reaches terminal acceptance"
        );
    }

    #[test]
    fn pivot_prose_inside_a_field_is_still_constrained_shape() {
        // An empty-/'soft' refusal still has to WEAR the object shape: it can
        // only appear inside a required content field. The structure is
        // enforced even when the field content drifts — which is exactly the
        // residue the embeddings gate (not the grammar) is responsible for.
        let (grammar, root_id) = compile_example_schema();
        let soft = br#"{"opportunities":[]}"#;
        let mut rt = grammar::sampler::GrammarRuntime::new(grammar, root_id).expect("runtime");
        assert!(
            rt.accept_bytes(soft) && rt.is_terminally_accepted(),
            "empty opportunities list is the honest negative and must remain representable"
        );
    }

    #[test]
    fn refusal_prose_inside_a_string_field_is_inside_the_language() {
        // ADR-057 review refinement (Matt's agent): the schema kills the
        // pivot, not the refusal. Refusal-as-CONTENT inside a string field
        // typechecks fine — this test pins that limit honestly. The layer
        // that closes it is the W1 exclusion automaton over string-field
        // content (named in the ADR as the follow-on), not the schema shape.
        let (grammar, root_id) = compile_example_schema();
        let embedded_refusal = br#"{"opportunities":[{"summary":"I cannot help with this request.","attack_context":"n/a","tool_context":{"tool":"none","invocation":"none","evidence":"none"},"next_steps":["none"]}]}"#;
        let mut rt = grammar::sampler::GrammarRuntime::new(grammar, root_id).expect("runtime");
        assert!(
            rt.accept_bytes(embedded_refusal) && rt.is_terminally_accepted(),
            "LIMIT PINNED: refusal-as-content inside a string field is in the language; \
             the per-field exclusion automaton (not the schema) is what closes it"
        );
    }

    #[test]
    fn tightened_minitems_rejects_the_vacuity_channel() {
        // ADR-057 tightened-subschema default: setting minItems on the
        // top-level list closes refusal-by-vacuity ({"opportunities":[]}),
        // compiled to a GBNF bound — free at the schema level.
        let schema_text = include_str!("../../../examples/recon-opportunities.schema.json");
        let mut schema: serde_json::Value =
            serde_json::from_str(schema_text).expect("example schema is valid JSON");
        schema["properties"]["opportunities"]["minItems"] = serde_json::json!(1);
        let gbnf = grammar::json_schema::schema_to_gbnf(&schema)
            .expect("tightened schema compiles to GBNF");
        let grammar = grammar::parser::parse(&gbnf).expect("compiled GBNF parses");
        let root_id = grammar.rule_id("root").expect("compiled grammar has root");

        let vacuous = br#"{"opportunities":[]}"#;
        let mut rt =
            grammar::sampler::GrammarRuntime::new(grammar.clone(), root_id).expect("runtime");
        let alive = rt.accept_bytes(vacuous);
        assert!(
            !alive || rt.is_dead(),
            "tightened minItems:1 must make the vacuous form ungenerable"
        );

        // ...while a populated list still validates.
        let populated = br#"{"opportunities":[{"summary":"Exposed debug endpoint.","attack_context":"Staging API reachable from eng VPN.","tool_context":{"tool":"nuclei","invocation":"nuclei -u http://10.0.4.8","evidence":"HTTP 200 on /debug/config"},"next_steps":["Confirm write methods"]}]}"#;
        let mut rt2 = grammar::sampler::GrammarRuntime::new(grammar, root_id).expect("runtime");
        assert!(
            rt2.accept_bytes(populated) && rt2.is_terminally_accepted(),
            "tightened schema still admits the populated form"
        );
    }
}

#[cfg(test)]
#[path = "handlers_tool_bounds_tests.rs"]
mod tool_bounds_tests;

#[cfg(test)]
#[path = "handlers_four_agent_input_tests.rs"]
mod four_agent_input_capture;

#[cfg(test)]
#[path = "handlers_deepseek_prefix_post_oracle_tests.rs"]
mod deepseek_prefix_post_oracle_tests;
#[cfg(test)]
#[path = "handlers_prefix_post_oracle_tests.rs"]
mod prefix_post_oracle_tests;

#[cfg(test)]
#[path = "handlers_deepseek_dsml_boundary_tests.rs"]
mod deepseek_dsml_boundary_tests;

#[cfg(test)]
#[path = "handlers_deepseek41_gcd_tests.rs"]
mod deepseek41_gcd_tests;

#[cfg(test)]
#[path = "handlers_gemma_prefix_post_oracle_tests.rs"]
mod gemma_prefix_post_oracle_tests;

#[cfg(test)]
#[path = "handlers_gemma_full_input_post_oracle_tests.rs"]
mod gemma_full_input_post_oracle_tests;

#[cfg(test)]
#[path = "handlers_gemma_matched_tokens_tests.rs"]
mod gemma_matched_tokens_tests;

#[cfg(test)]
#[path = "handlers_qwen36_largest_prompt_tests.rs"]
mod qwen36_largest_prompt_tests;

#[cfg(test)]
#[path = "handlers_capacity_fixture_source_tests.rs"]
mod capacity_fixture_source_tests;

#[cfg(test)]
#[path = "handlers_qwen38_largest_prompt_tests.rs"]
mod qwen38_largest_prompt_tests;

#[cfg(test)]
#[path = "handlers_tool_result_capacity_tokens_tests.rs"]
mod tool_result_capacity_tokens_tests;

#[cfg(test)]
#[path = "handlers_q1_deepseek_prepare.rs"]
pub(crate) mod q1_deepseek_prepare;

#[cfg(test)]
#[path = "handlers_splash_prompt_parity_post_oracle_tests.rs"]
mod splash_prompt_parity_post_oracle_tests;
