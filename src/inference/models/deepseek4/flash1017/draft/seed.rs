//! Confirmed rows seed their live windows in the target command. Verification
//! projects only into private tiles until the sampler decides how much to keep.
use super::*;

pub(in super::super) struct Seed {
    taps: MainTaps,
    capture: Option<([MlxBuffer; STAGES], Rotary)>,
}

impl Seed {
    pub(in super::super) fn prepare(
        device: &MlxDevice,
        draft: &Draft,
        cache: &Cache,
        slot: usize,
        step: Step,
        rows: usize,
        served: bool,
        tentative: bool,
    ) -> Result<Self> {
        let end = cache
            .position()
            .checked_add(rows)
            .context("DSpark position overflow")?;
        let count = if step == Step::Replay { WINDOW } else { rows };
        let start = end.checked_sub(count).context("incomplete DSpark replay")?;
        ensure!(
            step == Step::Replay || start == cache.progress().draft,
            "noncontiguous DSpark seed"
        );
        ensure!(
            end <= draft.weights.config().context_length,
            "DSpark context exhausted"
        );
        let capture = if tentative {
            None
        } else {
            let keep = count.min(WINDOW);
            let rotary = Rotary::for_forward(device, &draft.slot, end - keep, keep, served)?;
            Some((cache.draft_views()?, rotary))
        };
        Ok(Self {
            taps: MainTaps::for_slot(device, &draft.slot, slot, start, count)?,
            capture,
        })
    }

    pub(in super::super) fn taps(&self) -> &MainTaps {
        &self.taps
    }

    #[cfg(test)]
    pub(in super::super) fn reject_projection(&mut self) -> Result<()> {
        self.taps.verify_private(true, true)
    }

    pub(in super::super) fn encode(
        &mut self,
        draft: &Draft,
        slot: usize,
        target: &mut Encode<'_, '_>,
        project: bool,
    ) -> Result<()> {
        let end = target.start + target.rows;
        ensure!(
            self.taps.lane == slot
                && Arc::ptr_eq(&self.taps.slot, &draft.slot)
                && self.taps.start == target.start
                && self.taps.values.shape()[0] == target.rows,
            "foreign DSpark seed"
        );
        let Some((rings, rotary)) = &self.capture else {
            if project {
                self.taps.projected = draft.project_verified(target, &self.taps)?;
            }
            return Ok(());
        };
        // As in serial capture, keep the exact final window. Project each
        // lane separately: the FC reduction depends on its input row count.
        let rows = target.rows.min(WINDOW);
        let start = end - rows;
        let features = self.taps.features(target.rows - rows..target.rows)?;
        let mut graph = Encode {
            session: target.session,
            registry: target.registry,
            device: target.device,
            cfg: target.cfg,
            weights: GraphWeights::Draft(&draft.weights),
            served: target.served,
            floor: None,
            shape: draft.shape,
            start,
            rows,
            invalid: target.invalid,
            rotary,
        };
        graph.prepare_phases(rotary, start)?;
        let main = graph.draft_main(&features)?;
        graph.capture_windows(&main, rings)
    }
}
