//! ADR-066 G6. Only replace the synthetic cache-plan term. Capacity,
//! projector, recovery cuts and the actual-device reservation stay independent.
use super::ResourcePlan;
use crate::inference::glp::flash1017::Policy;
use crate::inference::models::deepseek4::{
    engram::{reader::EngramReaderConfig, EngramInputs},
    resource_admission::{add, CapacitySnapshot, ScratchBasis, ScratchEnvelope},
    Deepseek4Config, Deepseek4Variant,
};
use anyhow::{ensure, Result};

pub(super) const CHIP: &str = "Apple M5 Ultra";
const RAM: u64 = 512 << 30;
// The largest measured graphs: four 1M slots, plain, drafted and steered. Row
// counts and matrix shapes come from the architecture, so another publisher's
// file, a shorter context or another steering vector cannot exceed them.
const FULL: &str = "191e63dc02898eaa35cc3c235fca60411bf7ef23b43e8c58a880d568371291ca";
const GLP_FULL: &str = "d7924958b333b476f53487d6fb1bdc06aacb19020ed145de012ecceef4b6f268";
const DRAFT_FULL: &str = "1b979b247eabedb10231e8b1d8342bd08037fdcc6329b2c25acb63d495b96ebf";

// Never probe Metal from info, or infer the GPU from memory size alone.
pub(super) fn host_matches() -> bool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use sysctl::Sysctl;
        let Ok(brand) = sysctl::Ctl::new("machdep.cpu.brand_string").and_then(|c| c.value_string())
        else {
            return false;
        };
        brand.trim() == CHIP
            && CapacitySnapshot::for_info().physical_memory_bytes().ok() == Some(RAM)
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    false
}

pub(super) fn retained() -> bool {
    std::env::var_os("MLX_UNRETAINED_REFS").is_none()
        && std::env::var_os("MLX_NO_RESIDENCY_SET").is_none()
}

fn covered(e: ScratchEnvelope) -> bool {
    e.slots == 4
        && e.prefill_rows == 2048
        // The wide arena alone holds 8192 rows.
        && (8192..=1_048_576).contains(&e.context_tokens)
}

pub(super) fn basis(
    envelope: ScratchEnvelope,
    dspark: bool,
    glp: Option<&Policy>,
) -> Option<ScratchBasis> {
    if !covered(envelope) || !retained() || !host_matches() {
        return None;
    }
    Some(match glp {
        Some(_) => ScratchBasis::Flash1214GlpFourSlot { reference: GLP_FULL, dspark },
        None => ScratchBasis::Flash1214FourSlot {
            reference: if dspark { DRAFT_FULL } else { FULL },
            dspark,
        },
    })
}

/// One authority for both the planned arenas and the session that binds them.
pub(super) fn wide_solo(basis: ScratchBasis) -> bool {
    matches!(
        basis,
        ScratchBasis::Flash1214FourSlot { .. } | ScratchBasis::Flash1214GlpFourSlot { .. }
    )
}

pub(super) fn plan(
    plan: &mut ResourcePlan,
    cfg: &Deepseek4Config,
    basis: Option<ScratchBasis>,
) -> Result<()> {
    let Some(basis) = basis else {
        return Ok(());
    };
    // Every covered graph provisions wide solo text prefill.
    if wide_solo(basis) {
        let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
            unreachable!()
        };
        plan.envelope.prefill_rows = 8192;
        let staging = u64::try_from(EngramInputs::planned_staging(
            &extra.engram,
            usize::try_from(plan.envelope.prefill_rows)?,
            EngramReaderConfig::FLASH1017_WORKERS,
            EngramReaderConfig::default().io_policy,
        )?)?;
        // Sliced prefill needs a drafter. It adds the span in use, the one
        // read ahead of it and one for a short prompt that passes.
        let sliced = matches!(
            basis,
            ScratchBasis::Flash1214FourSlot { dspark: true, .. }
                | ScratchBasis::Flash1214GlpFourSlot { dspark: true, .. }
        );
        plan.engram_staging_bytes = if sliced { 4 * staging } else { staging };
    }
    // Preserve the full allowances, not just the measured peaks (ADR-066 G6).
    // The KV margin is not a KV copy. Charge the draft separately afterwards.
    let load = 24_u64 << 30;
    let transaction = 24_u64 << 30;
    plan.prefill_scratch_bytes = Some(add(
        load + 2 * transaction,
        plan.planned_kv_bytes,
        "G6 scratch and state margin",
    )?);
    plan.scratch_basis = basis;
    Ok(())
}

pub(super) fn validate_device(basis: ScratchBasis, name: &str) -> Result<()> {
    ensure!(
        !matches!(
            basis,
            ScratchBasis::Flash1214FourSlot { .. } | ScratchBasis::Flash1214GlpFourSlot { .. }
        ) || name == CHIP,
        "Flash-1214 G6 scratch measurement does not cover device {name}"
    );
    Ok(())
}
