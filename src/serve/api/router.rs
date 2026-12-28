//! Axum route assembly for the hf2q API server.
//!
//! Mounts the `AppState`-threaded handlers under their OpenAI-compatible
//! paths, layers on middleware (CORS, request-id, optional Bearer auth), and
//! installs the OpenAI-shaped 404 fallback.
//!
//! Layer order matters. axum layers run outside-in on request and inside-out
//! on response; the composition below is:
//!
//!     request  → cors → request-id → [route] → bearer_auth → handler
//!     response ← cors ← request-id ← [route] ← bearer_auth ← handler
//!
//! - CORS is outermost so preflight `OPTIONS` requests are handled without
//!   hitting auth (matches the peer-server convention for LAN deployments).
//! - request-id is between CORS and auth so every response carries the id
//!   even when auth rejects the request (useful for client-side debugging).
//! - auth is innermost so it runs AFTER the request-id is stamped, allowing
//!   401 responses to carry the request-id for correlation.

use axum::middleware::from_fn_with_state;
use axum::routing::{get, post};
use axum::Router;

use super::middleware::{
    bearer_auth, cors_layer, fallback, request_cancellation_layer, request_id_layer,
    unfinished_body_layer,
};
use super::state::AppState;
use super::{control, handlers};

/// Clients send the whole conversation with each turn, with every screenshot
/// in it. A body is read into memory only after the token was checked.
pub(crate) const MAX_REQUEST_BYTES: usize = 512 << 20;

/// Build the complete axum router with all routes and middleware.
///
/// In iter 2, POST `/v1/chat/completions` and POST `/v1/embeddings` are NOT
/// yet routed — adding them is a later iter's additive change. Hitting them
/// under this iter returns the OpenAI-shaped 404 error envelope via
/// `fallback`.
pub fn build_router(state: AppState) -> Router {
    let cors = cors_layer(&state.config.cors_allowed_origins);

    let router = Router::new()
        .route("/health", get(handlers::health))
        .route("/readyz", get(handlers::readyz))
        .route("/metrics", get(handlers::metrics))
        .route("/hf2q/v1/runtime", get(control::hf2q_runtime))
        .route("/hf2q/v1/models/catalog", get(control::hub_gguf_catalog))
        .route(
            "/hf2q/v1/models/local-artifacts",
            get(control::local_gguf_catalog),
        )
        .route("/hf2q/v1/models/activate", post(control::activate_model))
        .route("/v1/models", get(handlers::list_models))
        .route("/v1/models/:model_id", get(handlers::get_model))
        .route("/v1/chat/completions", post(handlers::chat_completions))
        .route("/v1/embeddings", post(handlers::embeddings))
        // ADR-017 Closure iter-2 (2026-05-04): graceful-shutdown
        // trigger via HTTP. Calls `libc::raise(SIGTERM)` on itself
        // so the same signal-driven drain path runs (single drain
        // implementation; orchestrators that prefer HTTP get the
        // same semantics as `kill <pid>`).
        .route("/shutdown", post(handlers::shutdown))
        .fallback(fallback)
        .layer(axum::extract::DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        // Apply layers outside-in. The axum convention is `.layer()` wraps,
        // so the last `.layer(X)` call becomes the outermost layer.
        // Order chosen: bearer_auth innermost, then request-id, then CORS.
        .layer(from_fn_with_state(state.clone(), bearer_auth))
        .layer(axum::middleware::from_fn(request_cancellation_layer))
        .layer(axum::middleware::from_fn(unfinished_body_layer))
        .layer(axum::middleware::from_fn(request_id_layer))
        .layer(cors)
        .with_state(state);
    router
}
