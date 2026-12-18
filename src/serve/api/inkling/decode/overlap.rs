//! One lazy CPU worker per physical lane. Only the next row's support can
//! be prepared without its logits. Sampling, parser and RNG stay on the owner.
use super::*;
use mlx_native::command_timeline::now_seconds;
use std::{
    sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError},
    thread::{self, JoinHandle},
};

struct Work {
    state: GrammarRuntime,
    scratch: Vec<f32>,
    reply: SyncSender<Support>,
    measure: bool,
}

struct Support {
    mask: Vec<f32>,
    interval: Option<[f64; 2]>,
}

#[derive(Default)]
pub(in crate::serve::api::inkling) struct Worker {
    sender: Option<SyncSender<Work>>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    fn start(&mut self, bytes: Arc<Vec<Vec<u8>>>) -> Result<()> {
        let (tx, rx) = sync_channel::<Work>(1);
        self.thread = Some(thread::Builder::new().name("inkling-mask".into()).spawn(
            move || {
                while let Ok(work) = rx.recv() {
                    let begin = work.measure.then(now_seconds);
                    let mut mask = work.scratch;
                    mask.resize(bytes.len(), 0.);
                    mask[..ORDINARY as usize].fill(0.);
                    mask[ORDINARY as usize..].fill(f32::NEG_INFINITY);
                    mask[END as usize] = 0.;
                    mask::mask_invalid_tokens_with_eog(&work.state, &bytes, &[END], &mut mask);
                    let interval = begin.map(|start| [start, now_seconds()]);
                    // Cancellation drops this specific receiver. Even a new request
                    // on the same lane has no path to a retired result.
                    let _ = work.reply.send(Support { mask, interval });
                }
            },
        )?);
        self.sender = Some(tx);
        Ok(())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Default)]
pub(super) struct Lookahead {
    pending: Option<Receiver<Support>>,
    ready: Option<Support>,
    pub(super) consumed: Option<[f64; 3]>,
    scratch: Vec<f32>,
}

impl Decode<'_> {
    pub(in crate::serve::api::inkling) fn prepare_mask(
        &mut self,
        req: &Request,
        worker: &mut Worker,
        measure: bool,
    ) -> Result<()> {
        let Some(state) = &self.active else {
            return Ok(());
        };
        // Greedy probing is cheaper than exhaustive masking. Z_t requires the
        // actual pre-mask scores, not a support bitmap.
        if req.sampling.temperature < SAMPLING_EPS
            || state.is_awaiting_trigger()
            || mask::zt_log_path().is_some()
        {
            return Ok(());
        }
        if worker.sender.is_none() {
            worker.start(self.vocab.bytes.clone())?;
        }
        let (reply, rx) = sync_channel(1);
        let job = Work {
            state: state.clone(),
            scratch: std::mem::take(&mut self.lookahead.scratch),
            reply,
            measure,
        };
        match worker.sender.as_ref().unwrap().try_send(job) {
            Ok(()) => self.lookahead.pending = Some(rx),
            // A cancelled predecessor may still be draining. Do not block the
            // device owner to enqueue: select will use the synchronous path.
            Err(TrySendError::Full(work)) => self.lookahead.scratch = work.scratch,
            Err(TrySendError::Disconnected(_)) => anyhow::bail!("Inkling mask worker stopped"),
        }
        Ok(())
    }

    /// Recheck delivery after joining and before drawing a sample.
    pub(in crate::serve::api::inkling) fn wait_mask(&mut self) -> Result<()> {
        if let Some(rx) = self.lookahead.pending.take() {
            self.lookahead.ready = Some(rx.recv().context("Inkling mask worker stopped")?);
        }
        Ok(())
    }

    pub(in crate::serve::api::inkling) fn take_mask_interval(&mut self) -> Option<[f64; 3]> {
        self.lookahead.consumed.take()
    }
}

impl Lookahead {
    pub(super) fn apply(&mut self, logits: &mut [f32]) -> bool {
        let Some(Support { mask, interval }) = self.ready.take() else {
            return false;
        };
        for (score, &support) in logits.iter_mut().zip(&mask) {
            if support == f32::NEG_INFINITY {
                *score = f32::NEG_INFINITY;
            }
        }
        self.scratch = mask;
        self.consumed = interval.map(|[a, b]| [a, b, now_seconds()]);
        true
    }
}
