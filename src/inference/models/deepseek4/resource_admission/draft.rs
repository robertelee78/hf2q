//! DSpark shares the target embedding/head and loads its own weights once.
//! Rings, snapshots and rollback windows are owned by each provisioned slot.
use super::{add, product, ResourcePlan};
use anyhow::{ensure, Context, Result};

impl ResourcePlan {
    pub(crate) fn include_dspark(
        &mut self,
        cache_per_slot: u64,
        weights: u64,
        hidden: u32,
    ) -> Result<()> {
        let kv = self
            .shared_kv
            .as_mut()
            .context("missing DSpark target cache plan")?;
        let rings = cache_per_slot
            .checked_sub(kv.resident_bytes_per_slot)
            .context("DSpark cache smaller than target")?;
        ensure!(
            rings == 3 * 128 * 512 * 2,
            "unexpected DSpark window layout"
        );
        let slots = u64::from(self.envelope.slots);
        let rows = self.envelope.prefill_rows.min(product(
            &[slots, self.envelope.context_tokens],
            "DSpark capacity",
        )?);
        let taps = product(&[rows, 3 * u64::from(hidden) + 4, 4], "DSpark taps")?;
        let windows = add(kv.window_bytes, rings, "DSpark windows")?;
        let snapshot = add(windows, kv.compressor_state_bytes, "DSpark snapshot")?;
        let per_slot = add(snapshot, 2 * rings, "DSpark rollback")?;
        let extras = add(
            taps,
            product(&[slots, per_slot], "DSpark slot scratch")?,
            "DSpark scratch",
        )?;
        // The serial proposal is already in the target working set. A joint
        // submission holds one additional fixed-width arena per extra lane.
        // 1214 uses 23,092,832 logical pool bytes each; allow for Metal root
        // rounding, private command state and non-pooled validation outputs.
        let proposals = product(&[slots - 1, 48 << 20], "DSpark concurrent proposals")?;
        let extras = add(extras, proposals, "DSpark joint scratch")?;
        // Private verify commands cannot reuse the layer-0 or proposal pools.
        // At <=6 rows and <=1M keys, ratio-1 and ratio-2 score/merge roots
        // use at most 2 * (32 + 16) MiB per lane after bucket rounding.
        // Reserve 32 MiB more per lane for fixed roots and command state.
        let extras = if slots > 1 {
            add(
                extras,
                product(&[slots, 128 << 20], "DSpark verify tails")?,
                "DSpark concurrent verification",
            )?
        } else {
            extras
        };
        let scratch = self
            .prefill_scratch_bytes
            .context("missing DSpark target scratch plan")?;
        self.prefill_scratch_bytes = Some(add(scratch, extras, "DSpark scratch")?);
        self.planned_kv_bytes = product(&[cache_per_slot, slots], "DSpark KV slots")?;
        self.resident_body_bytes = add(self.resident_body_bytes, weights, "DSpark weights")?;
        kv.window_bytes = windows;
        kv.resident_bytes_per_slot = cache_per_slot;
        Ok(())
    }
}
