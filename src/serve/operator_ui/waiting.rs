//! A request between its arrival and the slot it gets, for the families whose
//! worker only reports a request once it has one.
use super::*;
use std::sync::atomic::AtomicU64;

/// Shown as queued until [`Self::leave`], or until the last copy is dropped.
#[derive(Debug)]
pub(crate) struct Waiting {
    key: RequestKey,
    left: AtomicBool,
}

impl Waiting {
    pub(crate) fn begin(prompt_tokens: usize, max_tokens: usize) -> Option<Arc<Self>> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        EVENT_SINK.lock().ok()?.as_ref()?;
        let key = RequestKey { family: "waiting", id: NEXT.fetch_add(1, Ordering::Relaxed) };
        publish(Event::Started { key, slot: None, prompt_tokens, max_tokens });
        Some(Arc::new(Self { key, left: AtomicBool::new(false) }))
    }

    /// The worker took the request; from now on it reports it.
    pub(crate) fn leave(&self) {
        if !self.left.swap(true, Ordering::AcqRel) {
            publish(Event::LeftQueue { key: self.key });
        }
    }

    /// It ended without a slot: the client left, or the answer was at hand.
    pub(crate) fn finish(&self, outcome: &'static str) {
        if !self.left.swap(true, Ordering::AcqRel) {
            publish(Event::Finished { key: self.key, outcome });
        }
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.leave();
    }
}
