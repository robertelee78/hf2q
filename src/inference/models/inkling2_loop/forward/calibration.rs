//! I2 teacher forcing. Only the final FFN needs a read barrier. Earlier
//! positions run through ordinary prompt tiles; the final row stops before
//! the next visit can consume or restart the live stream.
use super::*;
use crate::inference::glp::{envelope::Envelope, GlpHookPoint};

/// One admitted text bank. Each canary consumes the old lane before creating
/// another so that no slots, recovery keys or journals survive a dose change.
pub(crate) struct Calibration<'a> {
    worker: &'a Worker<'a>,
    pub(crate) lane: Target<'a>,
    /// The checkpoint the weights were recognised as, if any.
    pub(crate) label: crate::inference::glp::CheckpointIdentity,
}

impl<'a> Calibration<'a> {
    pub(crate) const HIDDEN: usize = WIDTH;

    pub(crate) fn load(
        worker: &'a Worker<'a>,
        path: &std::path::Path,
        capacity: usize,
    ) -> Result<Self> {
        let set = VerifiedSet::open(path)?;
        let label = crate::inference::glp::checkpoint::identify(&set.text)?.label();
        let lane = Target::place(worker, set, path, capacity, 1, Route::Calibration)?
            .0
            .pop()
            .context("missing calibration lane")?;
        Ok(Self { worker, lane, label })
    }

    pub(crate) fn bind(self, envelope: Envelope) -> Result<Self> {
        let Self { worker, lane, label } = self;
        let capacity = lane.capacity;
        let mut bank = Rc::clone(&lane.bank);
        let pool = Rc::clone(&lane.state.pool);
        drop(lane);
        Rc::get_mut(&mut bank)
            .context("shared Inkling calibration bank")?
            .glp = Some(steering::Plan::new(envelope)?);
        let lane = Target::new(worker, bank, pool, capacity, VOCAB)?;
        lane.observe()?;
        Ok(Self { worker, lane, label })
    }
}

impl Target<'_> {
    /// Dedicated calibration lane. Never publish a partial final row or reuse
    /// another arm's prefix. Return the same widened BF16 values GLP reads.
    pub(crate) fn capture_visit(
        &mut self,
        tokens: &[u32],
        logical: usize,
        site: GlpHookPoint,
    ) -> Result<Vec<f32>> {
        ensure!(
            self.bank.glp.is_none(),
            "capture requires an unsteered Inkling lane"
        );
        ensure!(
            logical < VisitPlan::reference().0.len(),
            "invalid Inkling logical visit"
        );
        let writer = match site {
            GlpHookPoint::FfnOutPreResidual => true,
            GlpHookPoint::ResidualStreamPostLayer => false,
            GlpHookPoint::AttnOutPreResidual => anyhow::bail!("unsupported Inkling capture site"),
        };
        let (&last, prefix) = tokens.split_last().context("empty Inkling capture")?;
        ensure!(
            tokens.len() <= self.capacity && tokens.iter().all(|&id| (id as usize) < self.valid),
            "invalid Inkling capture input"
        );
        self.reset()?;
        while self.cursor < prefix.len() {
            self.begin_prefill(&prefix[self.cursor..], false)?;
            if let Some(tile) = self.tile.take() {
                tile.resume(self, usize::MAX, || true)?;
            } else {
                self.run(&mut Trace::default(), usize::MAX, None, Self::head)?;
            }
        }
        // Reserve the head stage even on visit 47, so the journal remains
        // provisional. A one-stage FFN cut also excludes joined submissions.
        self.begin_row(last, true)?;
        self.run(&mut Trace::default(), 2 * logical + 1, None, Self::head)?;
        let mut read = Trace {
            ffn_writer: writer.then(Vec::new),
            ..Trace::default()
        };
        self.run(&mut read, 1, None, Self::head)?;
        let pending = self
            .pending
            .as_mut()
            .context("missing Inkling capture row")?;
        let reached = pending.logical;
        let values = read
            .ffn_writer
            .unwrap_or_else(|| std::mem::take(&mut pending.live));
        self.cancel_row()?;
        self.reset()?;
        ensure!(
            reached == logical + 1 && values.len() == WIDTH,
            "missing Inkling visit {logical} capture"
        );
        Ok(values)
    }
}
