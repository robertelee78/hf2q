//! Decoder rows are provisional. Prompt rows in the same command follow
//! the normal CED rules. A cancelled decoder rewinds independently, without
//! resubmitting a narrower target graph or advancing a neighbour's sampler.
use super::super::super::cache::flash1017::Snapshot;
use super::*;

impl Encode<'_, '_> {
    // The first layer can run without the pending Engram rows only on a
    // target whose plan says so. Keep mixed prompt steps on the normal path.
    pub(super) fn verify_lead(&self, lanes: &[Lane<'_>]) -> bool {
        matches!(self.shape, DeepSeek41Shape::Main)
            && self.device.name() == "Apple M5 Ultra"
            && matches!(
                self.cfg.layer_plans.first(),
                Some(LayerPlan::Flash1017 {
                    engram_slot: None,
                    ..
                })
            )
            && lanes.iter().all(|lane| {
                lane.step == Step::All && lane.image.is_none() && lane.tokens.len() <= 6
            })
    }
}

pub(super) struct Round<'a> {
    pub(super) anchors: [Option<(usize, usize, Snapshot)>; MAX_SLOTS],
    pub(super) pools: [VerifiedPools; MAX_SLOTS],
    draw: &'a mut dyn FnMut(usize, MlxBuffer) -> Option<usize>,
}

impl Flash1017 {
    /// `None` remaining marks decoder input: the pending token followed by
    /// zero to five guesses. Stage output until this call succeeds. Return
    /// None from draw for a cancelled/failed slot, otherwise the number of
    /// target inputs consumed, including the pending token.
    pub(crate) fn verify_cohort(
        &mut self,
        lanes: &[(usize, &[u32], &[ImageSpan], Option<usize>)],
        draft: &Draft,
        mut draw: impl FnMut(usize, MlxBuffer) -> Option<usize>,
    ) -> Result<Vec<Option<MlxBuffer>>> {
        let mut anchors = [const { None }; MAX_SLOTS];
        for (index, &(slot, ids, images, remaining)) in lanes.iter().enumerate() {
            if remaining.is_none() {
                ensure!(
                    images.is_empty() && (1..=6).contains(&ids.len()),
                    "invalid DSpark verification input"
                );
                let cache = self.cache_at(slot)?;
                ensure!(anchors[slot].is_none(), "duplicate DSpark verifier");
                anchors[slot] = Some((index, ids.len(), cache.snapshot()?));
            }
        }
        let round = Round {
            anchors,
            pools: [const { VerifiedPools::new() }; MAX_SLOTS],
            draw: &mut draw,
        };
        self.forward_lanes(requests(lanes), Some(draft), Some(round))
    }
}

impl Round<'_> {
    pub(super) fn settle(
        self,
        model: &mut Flash1017,
        draft: &Draft,
        seeds: &[Option<draft::Seed>; MAX_SLOTS],
        states: &mut [Option<MlxBuffer>; MAX_SLOTS],
    ) -> Result<()> {
        // Validate every decision before mutating any draft window. Callback
        // failures are slot-local cancellations; invalid widths are a worker bug.
        let mut decisions = [None; MAX_SLOTS];
        let mut invalid = false;
        for (slot, anchor) in self.anchors.iter().enumerate() {
            let Some((index, rows, _)) = anchor else {
                continue;
            };
            let logits = states[*index]
                .take()
                .context("missing DSpark target logits")?;
            let keep = (self.draw)(slot, logits);
            invalid |= keep.is_some_and(|n| n == 0 || n > *rows);
            decisions[slot] = keep;
        }
        for (slot, (anchor, pools)) in self.anchors.into_iter().zip(self.pools).enumerate() {
            let Some((_, rows, anchor)) = anchor else {
                continue;
            };
            let cache = model.cache_at(slot)?;
            let Some(keep) = decisions[slot].filter(|_| !invalid) else {
                cache.restore(&anchor)?;
                continue;
            };
            if keep < rows {
                cache.retain_verified(&anchor, keep, pools)?;
            }
            let taps = seeds[slot]
                .as_ref()
                .context("missing DSpark verification taps")?
                .taps();
            draft.capture_at(model, slot, taps, 0..keep)?;
        }
        ensure!(!invalid, "invalid DSpark consumption");
        Ok(())
    }
}
