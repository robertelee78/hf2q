//! Drafter payload/load extents composed with target scratch by whole lifetime.
//! Non-payload parser/native/allocator/driver owners remain outside this bound
//! and under the policy's unchanged process reserve and hardware qualification.

use anyhow::{bail, Context, Result};

use super::{switch, DFlash2CheckpointDescriptor, ResolvedRoutes, TargetFacts};
use crate::inference::models::qwen35::prefill_fold::MAX_CUE_ROWS;
use crate::inference::spec_decode::dflash2::{
    runtime_memory::DFlash2RuntimeMemory,
    tensors::ProjectionFormat,
    weights::required_tensor_count,
};

#[derive(Clone, Copy, Debug)]
pub(super) struct DrafterMemoryBound {
    pub(super) load_bytes: u64,
    pub(super) run_bytes: u64,
}

impl DrafterMemoryBound {
    pub(super) fn required(
        descriptor: &DFlash2CheckpointDescriptor,
        facts: &TargetFacts,
        routes: &ResolvedRoutes,
    ) -> Result<Self> {
        let config = descriptor.allocation_config()?;
        let required_tensors = required_tensor_count(config)
            .context("DFlash2 manifest cardinality overflows")?;
        let has_mask = match descriptor.tensor_count.checked_sub(required_tensors) {
            Some(0) => false,
            Some(1) => true,
            _ => bail!("DFlash2 descriptor tensor count cannot bind allocation geometry"),
        };
        let lanes = facts.slots.unwrap_or(1).max(1) as usize;
        let content_rows = super::prefill_content_rows(facts)
            .context("DFlash2 capture capacity is unknown")?;
        let capture_rows = content_rows.checked_add(
            if routes.is_on(switch("HF2Q_QWEN_PREFILL_FOLD_CUE")) {
                MAX_CUE_ROWS
            } else {
                0
            },
        ).context("DFlash2 folded capture row bound overflows")?;
        let format = if routes.is_on(switch("HF2Q_DFLASH2_DRAFT_AF4_G64")) {
            ProjectionFormat::Af4G64
        } else {
            ProjectionFormat::Bf16
        };
        let payload = DFlash2RuntimeMemory::required(
            config, lanes, format,
            routes.is_on(switch("HF2Q_DFLASH2_DRAFT_STAGED")),
            has_mask, capture_rows, content_rows,
        )?;
        let load = payload.with_load_file_extents(
            descriptor.allocation_config_bytes()?.len(),
            usize::try_from(descriptor.weights_bytes)
                .context("DFlash2 checkpoint mapping extent exceeds usize")?,
        )?;
        Ok(Self {
            load_bytes: u64::try_from(load.load_payload_plus_mapping_extent_bytes)
                .context("DFlash2 load extent exceeds u64")?,
            run_bytes: u64::try_from(payload.run_payload_peak_bytes)
                .context("DFlash2 run payload exceeds u64")?,
        })
    }

    /// Increment beside the target's existing scratch charge. Load-only mmap
    /// and upload peaks never overlap the target's run-prefill scratch peak.
    pub(super) fn charge(self, scratch: u64) -> u64 {
        self.run_bytes.max(self.load_bytes.saturating_sub(scratch))
    }

}
