//! I2: what a control vector would act on, for each of the 48 passes, in the
//! ordinary GGUF that clients are served from. The prompt is read as always;
//! its last row then runs once per pass and stops after that pass.
use super::*;
use crate::inference::glp::{envelope::Envelope, GlpHookPoint};
use mlx_native::GgufFile;

/// One conversation without a drafter or pictures. Binding a file replaces the
/// conversation, so that no state or saved position of another dose survives.
pub(crate) struct Calibration<'a> {
    worker: &'a Worker<'a>,
    lane: Target<'a>,
}

impl<'a> Calibration<'a> {
    /// Tokens of the longest prompt.
    const CONTEXT: usize = 1024;

    pub(crate) fn load(
        worker: &'a Worker<'a>,
        path: &std::path::Path,
        file: &GgufFile,
    ) -> Result<Self> {
        let request = admission::PublicRequest {
            capacity: Self::CONTEXT,
            context_explicit: true,
            slots: 1,
            slots_explicit: true,
            queue: 1,
            kv_ceiling: None,
        };
        let plan = admission::PublicPreflight::new(worker.device, file, request)?.with_glp();
        // The names only label saved conversations, and none is saved here.
        let lane = Target::load_public_serving(
            worker, path, plan, None, None, false, "calibrate", "calibrate",
        )?
        .0
        .pop()
        .context("missing calibration lane")?;
        Ok(Self { worker, lane })
    }

    pub(crate) fn bind(self, envelope: Envelope) -> Result<Self> {
        let Self { worker, lane } = self;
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
        Ok(Self { worker, lane })
    }

    /// The state of the last row at every pass, in the order in which they run.
    pub(crate) fn passes(&mut self, tokens: &[u32], site: GlpHookPoint) -> Result<Vec<Vec<f32>>> {
        let writer = match site {
            GlpHookPoint::FfnOutPreResidual => true,
            GlpHookPoint::ResidualStreamPostLayer => false,
            _ => anyhow::bail!("hf2q does not measure Inkling at {}", site.as_str()),
        };
        let last = self.read(tokens)?;
        (0..VisitPlan::reference().0.len())
            .map(|pass| {
                self.lane.begin_row(last, true)?;
                self.lane.capture_row(pass, writer)
            })
            .collect()
    }

    /// The scores after the last row.
    pub(crate) fn scores(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let last = self.read(tokens)?;
        Ok(self.lane.token(last)?.logits)
    }

    /// Read all but the last token, which is returned, into an empty lane.
    fn read(&mut self, tokens: &[u32]) -> Result<u32> {
        let (&last, prompt) = tokens.split_last().context("empty calibration prompt")?;
        let lane = &mut self.lane;
        ensure!(tokens.len() <= lane.capacity, "the calibration prompt is too long");
        lane.reset()?;
        let far = Instant::now() + std::time::Duration::from_secs(1 << 32);
        while lane.cursor < prompt.len() {
            lane.begin_prefill(&prompt[lane.cursor..], false)?;
            while lane.resume_row(usize::MAX, far)?.result.is_pending() {}
        }
        Ok(last)
    }
}
