//! I2 teacher forcing. Earlier positions run through ordinary prompt tiles;
//! the final row stops after the last writer of the visit to capture.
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
        Ok(Self {
            worker,
            lane,
            label,
        })
    }

    pub(crate) fn bind(self, envelope: Envelope) -> Result<Self> {
        let Self {
            worker,
            lane,
            label,
        } = self;
        let capacity = lane.capacity;
        let mut bank = Rc::clone(&lane.bank);
        let pool = Rc::clone(&lane.state.pool);
        drop(lane);
        let shared = Rc::get_mut(&mut bank).context("shared Inkling calibration bank")?;
        let glp = steering::Plan::new(envelope)?;
        let registry = &mut worker.registry.borrow_mut();
        let graph = graph::Graph::new(worker.device, registry, 1, &shared.shared, Some(&glp))?;
        shared.graph = RefCell::new(graph);
        shared.glp = Some(glp);
        let lane = Target::new(worker, bank, pool, capacity, VOCAB)?;
        lane.observe()?;
        Ok(Self {
            worker,
            lane,
            label,
        })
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
        let far = Instant::now() + std::time::Duration::from_secs(1 << 32);
        while self.cursor < prefix.len() {
            self.begin_prefill(&prefix[self.cursor..], false)?;
            while self.resume_row(usize::MAX, far)?.result.is_pending() {}
        }
        self.begin_row(last, true)?;
        let values = self.capture_row(logical, writer)?;
        self.reset()?;
        ensure!(
            values.len() == WIDTH,
            "missing Inkling visit {logical} capture"
        );
        Ok(values)
    }
}
