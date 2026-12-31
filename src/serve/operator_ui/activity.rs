//! One request on the live screen, for every model family that follows its
//! requests with one object. It costs nothing while there is no live screen.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::serve::api::engine::GenerationResult;
use super::{track_request, RequestLifecycle};

static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Default)]
pub(crate) struct RequestActivity(Option<Arc<Activity>>);

struct Activity {
    lifecycle: RequestLifecycle,
    prompt_tokens: usize,
    cached_tokens: AtomicUsize,
    /// When it left the queue.
    started: OnceLock<Instant>,
    finished: AtomicBool,
}

impl RequestActivity {
    pub(crate) fn new(
        family: &'static str,
        slot: Option<u32>,
        mode: &'static str,
        prompt_tokens: usize,
        max_tokens: usize,
    ) -> Self {
        let id = NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
        match track_request(family, id, slot, mode, prompt_tokens, max_tokens) {
            Some(lifecycle) => Self::from_lifecycle(lifecycle, prompt_tokens),
            None => Self::default(),
        }
    }

    fn from_lifecycle(lifecycle: RequestLifecycle, prompt_tokens: usize) -> Self {
        Self(Some(Arc::new(Activity {
            lifecycle,
            prompt_tokens,
            cached_tokens: AtomicUsize::new(0),
            started: OnceLock::new(),
            finished: AtomicBool::new(false),
        })))
    }

    pub(crate) fn assign_slot(&self, slot: u32) {
        if let Some(activity) = &self.0 {
            activity.lifecycle.assign_slot(slot);
        }
    }

    pub(crate) fn plan(&self, cached_tokens: usize) {
        if let Some(activity) = &self.0 {
            let _ = activity.started.set(Instant::now());
            activity.cached_tokens.store(cached_tokens, Ordering::Relaxed);
            activity.lifecycle.plan(
                cached_tokens,
                activity.prompt_tokens.saturating_sub(cached_tokens),
            );
        }
    }

    pub(crate) fn prefill(&self, position: usize) {
        if let Some(activity) = &self.0 {
            let cached = activity.cached_tokens.load(Ordering::Relaxed);
            let processed = position.saturating_sub(cached);
            activity.lifecycle.prefill(
                processed,
                activity.prompt_tokens.saturating_sub(cached),
                rate(processed, activity.started.get_or_init(Instant::now).elapsed()),
            );
        }
    }

    pub(crate) fn decode(&self, generated: usize, maximum: usize, elapsed: Duration) {
        if let Some(activity) = &self.0 {
            // The clock starts with the first token.
            let rate = rate(generated.saturating_sub(1), elapsed);
            activity.lifecycle.decode(generated, maximum, rate);
        }
    }

    pub(crate) fn finish(&self, outcome: &'static str) {
        if let Some(activity) = &self.0 {
            if !activity.finished.swap(true, Ordering::Relaxed) {
                activity.lifecycle.finish(outcome);
            }
        }
    }

    pub(crate) fn send_unary(
        &self,
        reply: tokio::sync::oneshot::Sender<anyhow::Result<GenerationResult>>,
        result: anyhow::Result<GenerationResult>,
    ) {
        let success = result.is_ok();
        let delivered = reply.send(result).is_ok();
        // Unlike SSE's Done frame, unary output has not been published by
        // Decode::finish. Only a successful oneshot send completes that path.
        self.finish(if !success {
            "failed"
        } else if delivered {
            "complete"
        } else {
            "cancelled"
        });
    }

    pub(crate) fn finish_result(
        &self,
        result: &anyhow::Result<GenerationResult>,
        cancelled: bool,
    ) {
        self.finish(if result.is_ok() {
            "complete"
        } else if cancelled {
            "cancelled"
        } else {
            "failed"
        });
    }
}

impl Drop for Activity {
    fn drop(&mut self) {
        // Fatal propagation, early errors and unwinds cannot leave an active
        // row behind. An explicit terminal transition always wins exactly once.
        if !*self.finished.get_mut() {
            self.lifecycle.finish("failed");
        }
    }
}

fn rate(tokens: usize, elapsed: Duration) -> f64 {
    tokens as f64 / elapsed.as_secs_f64().max(f64::EPSILON)
}
