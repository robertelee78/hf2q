//! A Flash singleton has one fixed staging partition per lane. Keep its
//! reader parked after success only. A lane has no queue: `settle` consumes
//! the result and releases the cancellation token before another dispatch.
use super::*;
use std::sync::Condvar;

#[derive(Default)]
pub(super) struct Lane {
    slot: Arc<Slot>,
    thread: Option<JoinHandle<()>>,
}

#[derive(Default)]
struct Slot {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
enum State {
    #[default]
    Idle,
    Read(Arc<Cancellation>),
    Running,
    Complete(Result<()>),
    Shutdown,
}

impl Lane {
    pub(super) const BYTES: usize = size_of::<Self>() + size_of::<Slot>();

    pub(super) fn start(
        &mut self,
        worker: &Arc<Mutex<WorkerStaging>>,
        file: &Arc<File>,
        decoder: GgufRowDecoder,
        source: Range<u64>,
        cancellation: &Arc<Cancellation>,
    ) -> Result<()> {
        if self.thread.is_none() {
            #[cfg(test)]
            if let Some(hook) = &cancellation.hook {
                hook.before_spawn()?;
            }
            let worker = Arc::clone(worker);
            let file = Arc::clone(file);
            let slot = Arc::clone(&self.slot);
            self.thread = Some(
                thread::Builder::new()
                    .stack_size(WORKER_STACK_BYTES)
                    .spawn(move || slot.serve(worker, file, decoder, source))?,
            );
        }
        let mut state = lock(&self.slot.state);
        debug_assert!(matches!(*state, State::Idle));
        *state = State::Read(Arc::clone(cancellation));
        self.slot.changed.notify_one();
        Ok(())
    }

    pub(super) fn settle(&self) -> Result<()> {
        let mut state = lock(&self.slot.state);
        loop {
            match *state {
                State::Idle => return Ok(()),
                State::Complete(_) => {
                    let State::Complete(result) = std::mem::take(&mut *state) else {
                        unreachable!()
                    };
                    return result;
                }
                State::Running | State::Read(_) => state = self.slot.wait(state),
                State::Shutdown => unreachable!(),
            }
        }
    }

    #[cfg(test)]
    pub(super) fn finished(&self) -> bool {
        matches!(*lock(&self.slot.state), State::Complete(_) | State::Idle)
    }

    #[cfg(test)]
    pub(super) fn id(&self) -> Option<thread::ThreadId> {
        self.thread.as_ref().map(|h| h.thread().id())
    }
}

impl Slot {
    fn wait<'a>(&self, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed.wait(state).unwrap_or_else(|e| e.into_inner())
    }

    fn serve(
        &self,
        worker: Arc<Mutex<WorkerStaging>>,
        file: Arc<File>,
        decoder: GgufRowDecoder,
        source: Range<u64>,
    ) {
        let mut state = lock(&self.state);
        loop {
            match *state {
                State::Shutdown => return,
                State::Read(_) => {
                    let State::Read(cancel) = std::mem::replace(&mut *state, State::Running) else {
                        unreachable!()
                    };
                    drop(state);
                    let result = std::panic::catch_unwind(|| {
                        read_partition(Arc::clone(&worker), &file, decoder, source.clone(), &cancel)
                    })
                    .unwrap_or(Err(EngramReadError::WorkerPanicked));
                    drop(cancel);
                    state = lock(&self.state);
                    *state = State::Complete(result);
                    self.changed.notify_one();
                }
                _ => state = self.wait(state),
            }
        }
    }
}

impl Lane {
    pub(super) fn shutdown(&mut self) {
        if let Some(handle) = self.thread.take() {
            // The reader cancels outstanding work first; shutdown itself only joins.
            let _ = self.settle();
            *lock(&self.slot.state) = State::Shutdown;
            self.slot.changed.notify_one();
            let _ = handle.join();
            *lock(&self.slot.state) = State::Idle;
        }
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        self.shutdown();
    }
}
