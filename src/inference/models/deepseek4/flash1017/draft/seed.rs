//! Confirmed rows seed their live windows in the target command. Verification
//! projects only into private tiles until the sampler decides how much to keep.
use super::*;

// A packed verification is all singletons in physical slot order. The
// position-free FC and KV kernels use the one-row fold through four rows.
// The per-slot input views also survive a failed private-window projection.
pub(in super::super) struct PackedTaps {
    values: MlxBuffer,
    mean: MlxBuffer,
    kv: Option<[MlxBuffer; STAGES]>,
}

fn row(x: &MlxBuffer, i: usize) -> Result<MlxBuffer> {
    let width = x.shape()[1];
    let offset = i * width * x.dtype().size_of();
    Ok(x.slice_view(offset as u64, width)
        .with_shape(vec![1, width])?)
}

impl PackedTaps {
    pub(in super::super) fn new(
        device: &MlxDevice,
        cfg: &Deepseek4Config,
        rows: usize,
    ) -> Result<Self> {
        let (values, mean) = allocate_rows(device, cfg, rows)?;
        Ok(Self {
            values,
            mean,
            kv: None,
        })
    }

    pub(in super::super) fn record(
        &self,
        graph: &mut Encode<'_, '_>,
        layer: usize,
        state: &MlxBuffer,
    ) -> Result<()> {
        record(graph, layer, state, &self.mean, &self.values)
    }

    pub(in super::super) fn project(
        &mut self,
        i: usize,
        draft: &Draft,
        slot: usize,
        seed: &mut Seed,
        target: &mut Encode<'_, '_>,
    ) -> Result<()> {
        seed.check(draft, slot, target)?;
        ensure!(
            matches!(draft.shape, DeepSeek41Shape::Dspark) && seed.capture.is_none(),
            "unexpected packed verification"
        );
        let invalid = target.device.alloc_buffer(4, DType::U32, vec![1])?;
        let mut graph = Encode {
            session: target.session,
            registry: target.registry,
            device: target.device,
            cfg: target.cfg,
            weights: GraphWeights::Draft(&draft.weights),
            served: target.served,
            floor: None,
            shape: draft.shape,
            start: target.start,
            rows: 1,
            invalid: &invalid,
            rotary: target.rotary,
        };
        // Served QMV and norm have no phase or activation-fault outputs.
        // Rotate and quantize individually: only these write `invalid`.
        let kv = match &mut self.kv {
            Some(kv) => kv,
            slot @ None => {
                graph.rows = self.values.shape()[0];
                let main = graph.draft_main(&self.values)?;
                let mut input = linear::ProjectionInput::new(&main);
                let mut project = |layer| graph.project_window(layer, &mut input);
                let tiles = [project(0)?, project(1)?, project(2)?];
                graph.rows = 1;
                slot.insert(tiles)
            }
        };
        let mut finish =
            |layer: usize| graph.rotate_window(layer, &row(&kv[layer], i)?, &target.rotary.base);
        let windows = [finish(0)?, finish(1)?, finish(2)?];
        seed.taps.projected = Some(Projected {
            weights: draft.weights.clone(),
            invalid,
            windows,
        });
        Ok(())
    }
}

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
        packed: Option<(&PackedTaps, usize)>,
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
            taps: if let Some((batch, i)) = packed {
                ensure!(
                    tentative && count == 1 && step == Step::All,
                    "invalid packed DSpark seed"
                );
                MainTaps {
                    slot: draft.slot.clone(),
                    lane: slot,
                    start,
                    values: row(&batch.values, i)?,
                    mean: row(&batch.mean, i)?,
                    projected: None,
                }
            } else {
                MainTaps::for_slot(device, &draft.slot, slot, start, count)?
            },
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

    fn check(&self, draft: &Draft, slot: usize, target: &Encode<'_, '_>) -> Result<()> {
        ensure!(
            self.taps.lane == slot
                && Arc::ptr_eq(&self.taps.slot, &draft.slot)
                && self.taps.start == target.start
                && self.taps.values.shape()[0] == target.rows,
            "foreign DSpark seed"
        );
        Ok(())
    }

    pub(in super::super) fn encode(
        &mut self,
        draft: &Draft,
        slot: usize,
        target: &mut Encode<'_, '_>,
        project: bool,
    ) -> Result<()> {
        let end = target.start + target.rows;
        self.check(draft, slot, target)?;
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
