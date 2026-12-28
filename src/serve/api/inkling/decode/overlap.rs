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
    fn start(&mut self, bytes: Arc<Vec<Vec<u8>>>, first: Work) -> Result<()> {
        // Rendezvous only: an empty buffered queue would also accept work
        // while a retired generation is still computing, stalling every lane
        // when the owner joins. Give the new thread its first job directly.
        let (tx, rx) = sync_channel::<Work>(0);
        self.thread = Some(thread::Builder::new().name("inkling-mask".into()).spawn(
            move || {
                for work in std::iter::once(first).chain(rx) {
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
        // Probing the best tokens is cheaper than exhaustive masking. Z_t
        // requires the actual pre-mask scores, not a support bitmap.
        if req.sampling.temperature < SAMPLING_EPS
            || self.noise(req)
            || state.is_awaiting_trigger()
            || mask::zt_log_path().is_some()
        {
            return Ok(());
        }
        let (reply, rx) = sync_channel(1);
        let job = Work {
            state: state.clone(),
            scratch: std::mem::take(&mut self.lookahead.scratch),
            reply,
            measure,
        };
        if let Some(tx) = &worker.sender {
            match tx.try_send(job) {
                Ok(()) => (),
                Err(TrySendError::Full(work)) => {
                    // Worker isn't waiting: use inline selection for this row.
                    self.lookahead.scratch = work.scratch;
                    return Ok(());
                }
                Err(TrySendError::Disconnected(_)) => anyhow::bail!("Inkling mask worker stopped"),
            }
        } else {
            worker.start(self.vocab.bytes.clone(), job)?;
        }
        self.lookahead.pending = Some(rx);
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
