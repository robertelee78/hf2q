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
use super::qwen_thinking_policy::{
    constrained_thinking_budget_conflicts, qwen_thinking_mode, qwen_tool_chain_state,
};
use super::reasoning_controls::{
    can_switch_thinking, reasoning_channel_for, reasoning_controls_from_request,
    resolve_thinking_budget_policy, EffortLevel, ReasoningChannel, ThinkingLevels,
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
use super::token_text::without_written;
use crate::serve::auto_pipeline;
use crate::serve::multi_model::{
    AdmissionOutcome, AdmissionPlan, HotSwapError, LoadedEngine, NonEvictingLoad, PoolError,
};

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
            forget_unreadable_pictures(&mut request.messages);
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
            Some(MessageContent::Text(without_written(result.text))),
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
                reasoning_content: result.reasoning_text.map(without_written),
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
                                        name: without_written(parsed.name),
                                        arguments: without_written(parsed.arguments_json),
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
        content: without_written(content),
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
    if registration.is_some_and(|reg| matches!(reg.family, "qwen35" | "gemma4")) {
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
    // Before hf2q writes its own control tokens for the pictures.
    let mut marked_messages = req.messages.clone();
    let mut marked_tools = req.tools.clone();
    if let Some(marker) = super::written_tokens::marker(engine.chat_encoding(), engine.tokenizer())
        .map_err(tokenize_error)?
    {
        super::written_tokens::mark_request(
            &marker, engine.chat_encoding(), &mut marked_messages, marked_tools.as_mut(),
        );
    }
    let (
        mut messages_for_render,
        vision_embeddings,
        vision_fingerprints,
        vit_forward_ms_v,
        vit_images_v,
        vision_family,
        per_row_floats,
        qwen3vl_image_grids,
    ) = prepare_vision_context(marked_messages, state.mmproj.as_ref(), engine, cancellation.clone()).await?;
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
        _ => marked_tools.as_deref(),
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
    // Contradictory combinations are a 400, and a control the family cannot
    // satisfy is rejected instead of accepted-and-ignored.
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
        // 400ing it would break every stock request on Gemma 4). Gemma 4 can
        // think but has no levels and no budget: there an effort level means
        // thinking on. An explicit budget, or thinking on a model without
        // it, can never be satisfied and stays a 400 (ADR-062 D5).
        let can_think = can_switch_thinking(engine.registration(), engine.chat_template());
        let switch_only = can_think && reasoning_controls.budget.is_none();
        if !switch_only && !reasoning_controls.requested_thinking_off() {
            let (param, need) = if can_think {
                (reasoning_controls.budget_param, "thinking budgets")
            } else {
                (reasoning_controls.first_d5_param(), "a thinking channel")
            };
            return Err(ApiError::invalid_request(
                format!("{param} requires a model with {need}"),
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
    // Qwen's and Gemma's templates otherwise re-render historical assistant
    // turns when a later ordinary user message arrives. That invalidates
    // the already-cached prompt before its stable anchor. Preserve wrappers
    // from the first request so both plain and tool-bearing histories remain
    // append-only. An explicit caller value still wins.
    let mut resolved_template_kwargs = resolve_api_template_kwargs(
        engine.registration(),
        req.chat_template_kwargs.as_ref(),
        reasoning_controls.effort,
    );
    // Some clients send `enable_thinking: true` in the template arguments on
    // every request, also when the same request turns thinking off. The
    // request's own switch wins, as it does for Qwen4 and Inkling.
    if let Some((kwargs, thinking)) = resolved_template_kwargs
        .as_mut()
        .zip(reasoning_controls.explicit_switch())
    {
        for key in ["enable_thinking", "thinking"] {
            if let Some(value) = kwargs.get_mut(key) {
                *value = thinking.into();
            }
        }
    }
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
        let context = engine.context_length().unwrap_or(usize::MAX);
        let (expanded, images) = tokio::task::spawn_blocking(move || {
            super::engine_deepseek41::vision::PromptImages::expand(
                &tokens, &records, context, cancellation.as_deref(),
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
        let stable_tokens = tokenize_http_prompt(engine.tokenizer(), &stable)?;
        let stable_tokens = stable_tokens.as_slice();
        frontend_timing.record(FrontendSpan::StableTokenize, span);
        let span = frontend_timing.start();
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
                .is_some_and(|message| message.role == "tool"),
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
    // Does the prompt end inside an open reasoning block? Read it from the end
    // of the prompt itself: a template may open one only after some messages
    // (Gemma 4 does after a tool result, not after a user message).
    let reasoning_forced_open = match engine.registration() {
        Some(reg) => {
            let span = frontend_timing.start();
            let tail = &prompt_tokens[prompt_tokens.len().saturating_sub(16)..];
            let tail = engine.tokenizer().decode(tail, false).map_err(|error| {
                tracing::warn!(%error, "prompt tail could not be decoded");
                ApiError::internal_error().into_response()
            })?;
            let open = super::registry::prompt_seeds_reasoning_open(&tail, reg);
            frontend_timing.record(FrontendSpan::ProbeRender, span);
            open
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
    let tool_argument_wire_kinds = match (engine.registration(), req_tools.and(req.tools.as_deref())) {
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
        waiting: None,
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
        pictures: v41_images.as_ref().map(|images| images.pictures.clone()).unwrap_or_default(),
        v41_images,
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
    if !soft_tokens.is_empty() {
        // Its tokens were counted before the pictures took their rows.
        params.gemma_full_input_checkpoint = None;
        let starts = soft_tokens.iter().map(|soft| soft.range.start);
        params.pictures = crate::inference::vision::PromptPictures::new(starts.zip(vision_fingerprints));
    }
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
    vision_embeddings: &[Arc<Vec<f32>>],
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
    super::written_tokens::check_rendered(messages, tools, &rendered);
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
    crate::core::written_tokens::encode(tokenizer, rendered).map_err(tokenize_error)
}

fn tokenize_error(error: anyhow::Error) -> Response {
    tracing::warn!(%error, "tokenization failed");
    ApiError::internal_error().into_response()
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
            let text = without_written(result.text).trim().to_string();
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
            // The user asked for summarize and we could not deliver. Say so:
            // falling through would hide it, also from the operator.
            tracing::warn!(error = %e, "summarize engine.generate failed");
            if let Some(refused) = common_engine_error_response(None, &e) {
                return Err(refused);
            }
            return Err(
                ApiError::generation_error(format!("summarize forward pass failed: {e}"))
                    .into_response(),
            );
        }
    };
    let (summary_text, summary_completion_tokens) = summary_text;

    // Build the rewritten message list with the synthetic summary
    // inserted after the system prefix.
    let mut summary_text = summary_text;
    if let Some(marker) = super::written_tokens::marker(engine.chat_encoding(), engine.tokenizer())
        .map_err(tokenize_error)?
    {
        marker.mark(&mut summary_text, &|_| false);
    }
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
    Vec<Arc<Vec<f32>>>,
    Vec<[u8; 32]>,
    Option<u64>,
    Option<usize>,
    crate::inference::vision::mmproj::VisionFamily,
    usize,
    Vec<(u32, u32)>,
);

async fn prepare_vision_context(
    messages: Vec<super::schema::ChatMessage>,
    mmproj: Option<&super::state::LoadedMmproj>,
    engine: &Engine,
    cancellation: Option<Arc<std::sync::atomic::AtomicBool>>,
) -> std::result::Result<PreparedVisionContext, Response> {
    if engine.info().arch_family == crate::serve::load_info::ArchFamily::Deepseek41
        || !chat_messages_have_images(&messages)
    {
        return Ok((
            messages,
            Vec::new(),
            Vec::new(),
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
            inputs,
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
        prepared.input_fingerprints,
        Some(prepared.forward_ms),
        Some(n_images),
        prepared.family,
        prepared.per_row_floats,
        prepared.qwen3vl_image_grids,
    ))
}

/// Put a line of text in place of each unreadable picture that came before the
/// user's last message.
fn forget_unreadable_pictures(messages: &mut [super::schema::ChatMessage]) {
    use super::schema::{ContentPart, MessageContent};
    use crate::inference::vision::{unreadable, UNREADABLE_PICTURE};
    let last = messages.iter().rposition(|message| message.role == "user");
    for message in &mut messages[..last.unwrap_or(0)] {
        let Some(MessageContent::Parts(parts)) = &mut message.content else {
            continue;
        };
        for part in parts {
            if matches!(part, ContentPart::ImageUrl { image_url } if unreadable(&image_url.url)) {
                *part = ContentPart::Text { text: UNREADABLE_PICTURE.into() };
            }
        }
    }
}

fn process_multimodal_content(
    messages: &[super::schema::ChatMessage],
    mmproj: Option<&super::state::LoadedMmproj>,
) -> std::result::Result<Vec<crate::inference::vision::pipeline::Picture>, Response> {
    use super::schema::{ContentPart, MessageContent};
    use crate::inference::vision::mmproj::ArchProfile;
    use crate::inference::vision::pipeline::Picture;
    use crate::inference::vision::vit_gpu::{Gemma4vPreprocessedImage, VisionInput};
    use sha2::{Digest as _, Sha256};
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

    let mut out: Vec<Picture> = Vec::with_capacity(image_refs.len());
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

        // A client sends every picture of the conversation again each turn.
        let file: [u8; 32] = Sha256::digest(&bytes).into();
        if let Some(known) = mmproj.vision_cache.of_file(&file) {
            out.push(Picture::Known(known));
            continue;
        }
        let new = |input| Picture::New { file, input };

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
                out.push(new(VisionInput::Siglip49(
                    crate::inference::vision::PreprocessedImage {
                        pixel_values,
                        target_size: preprocess_cfg.target_size,
                        pixel_w: None,
                        pixel_h: None,
                        source_label,
                    },
                )));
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
                out.push(new(VisionInput::Gemma4v(Gemma4vPreprocessedImage {
                    patches: preprocessed.patches,
                    pos_x: preprocessed.pos_x,
                    pos_y: preprocessed.pos_y,
                    n_x: preprocessed.n_x,
                    n_y: preprocessed.n_y,
                    source_label,
                })));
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
                out.push(new(VisionInput::Siglip49(
                    crate::inference::vision::PreprocessedImage {
                        pixel_values: preprocessed.pixel_values,
                        target_size: preprocessed.target_size,
                        pixel_w: Some(target_w),
                        pixel_h: Some(target_h),
                        source_label,
                    },
                )));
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
    embeddings: &[Arc<Vec<f32>>],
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
    embeddings: &[Arc<Vec<f32>>],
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
    shutdown_response(&state, state.kv_spiller.is_some())
}

/// Native family owners report their own persistence capability while sharing
/// the same signal, metrics and response lifecycle as the ordinary engine.
pub(super) fn shutdown_response(state: &AppState, kv_persist_enabled: bool) -> Response {
    state
        .metrics
        .requests_total
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    let pre_shutdown_queue_depth = state
        .kv_spiller
        .as_ref()
        .map(|sp| sp.pending_writer_queue_depth())
        .unwrap_or(0);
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
        model.thinking = Some(thinking_levels(&state, &le.engine));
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
                    thinking: None,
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

fn thinking_levels(state: &AppState, engine: &Engine) -> ThinkingLevels {
    let family = engine.registration().map(|registration| registration.family);
    let budget = state.config.default_thinking_token_budget.or_else(|| {
        crate::serve::operator_settings::family_serve_profile(family).thinking_token_budget
    });
    ThinkingLevels::of_engine(engine, budget)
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
        model.thinking = Some(thinking_levels(&state, &entry.engine));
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
        thinking: None,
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
        thinking: None,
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
