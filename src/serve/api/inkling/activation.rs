//! One operator-selected generation. HTTP can request placement, never
//! supply a path, choose a modifier, switch a victim or own a Metal object.
use super::*;
use crate::serve::api::control::{ModelActivationAction, ModelActivationRequest};
use std::sync::OnceLock;
use tokio::sync::Notify;

pub(super) struct Gate {
    pub(super) identity: String,
    pub(super) deferred: bool,
    revision: u64,
    pub(super) demand: Notify,
    published: OnceLock<Option<GlpReport>>,
    complete: Notify,
}

impl Gate {
    pub(super) fn new(identity: String, deferred: bool, revision: u64) -> Self {
        Self {
            identity,
            deferred,
            revision,
            demand: Notify::new(),
            published: OnceLock::new(),
            complete: Notify::new(),
        }
    }

    pub(super) fn publish(&self, report: Option<GlpReport>) {
        assert!(self.published.set(report).is_ok());
        self.complete.notify_waiters();
    }

    pub(super) fn loaded(&self) -> bool {
        self.published.get().is_some()
    }

    pub(super) fn snapshot(&self) -> (u64, Option<&Option<GlpReport>>) {
        let policy = self.published.get();
        (self.revision + u64::from(policy.is_some()), policy)
    }
}

impl Endpoint {
    pub(super) fn ready(&self) -> bool {
        self.gate.loaded() && !self.queue.is_closed()
    }
}

pub(super) async fn select(
    State(e): State<Arc<Endpoint>>,
    Json(req): Json<ModelActivationRequest>,
) -> Result<Json<Value>, ApiError> {
    if !e.model.accepts(&req.model) {
        return Err(ApiError::model_not_found(&req.model));
    }
    let gate = &e.gate;
    if req.candidate_id.is_some_and(|id| id != gate.identity) {
        return Err(request::invalid("candidate_id", "stale Inkling candidate"));
    }
    if req
        .expected_revision
        .is_some_and(|r| r != gate.snapshot().0)
    {
        return Err(request::invalid(
            "expected_revision",
            "stale Inkling activation revision",
        ));
    }
    if req.action == ModelActivationAction::Switch || !req.victims.is_empty() {
        return Err(request::invalid(
            "action",
            "single-model Inkling control cannot switch or evict",
        ));
    }
    if req.action == ModelActivationAction::Load {
        // Register before checking publication. A concurrent load joins the
        // same generation; dropping the initiating HTTP request cannot cancel it.
        let done = gate.complete.notified();
        if !gate.loaded() {
            gate.demand.notify_one();
            tokio::select! {
                _ = done => (),
                _ = e.queue.closed() => return Err(worker_failed()),
            }
        }
        if !e.ready() {
            return Err(worker_failed());
        }
    }
    let (revision, policy) = gate.snapshot();
    Ok(Json(
        json!({"candidate":model_info(&e, &req.model, policy.is_some() && !e.queue.is_closed()),"pool":{"revision":revision}}),
    ))
}
