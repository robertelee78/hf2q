//! ADR-066 G6. Only replace the synthetic cache-plan term. Capacity,
//! projector, recovery cuts and the actual-device reservation stay independent.
use super::ResourcePlan;
use crate::inference::glp::flash1017::AUDITED_TEXT;
use crate::inference::models::deepseek4::{
    engram::{reader::EngramReaderConfig, EngramInputs},
    resource_admission::{add, CapacitySnapshot, ScratchBasis, ScratchEnvelope},
    Deepseek4Config, Deepseek4Variant,
};
use anyhow::{ensure, Result};

pub(super) const CHIP: &str = "Apple M5 Ultra";
const RAM: u64 = 512 << 30;
const PROJECTOR: &str = "cd0e6132162d4a06c3b843d729b0f924c8aa8137b44775a062f48c5ae7b31e6d";
const HALF: &str = "e2aff065091df99b5b99c824d1b4dcac3526f1c8fe577f72a2fe9ce3201b525a";
const FULL: &str = "191e63dc02898eaa35cc3c235fca60411bf7ef23b43e8c58a880d568371291ca";
pub(super) const DSPARK: &str = "ae6dbbff6df18ceebb67d8cdabc64fe47fc3774ea66e5a6327f2cd884cdbe019";
const DRAFT_HALF: &str = "2b46bd28197ccd8e29b9c2476ae07456c2be0891e580c46b12e72ade31f44b51";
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

fn reference(
    e: ScratchEnvelope,
    text: &str,
    projector: Option<&str>,
    draft: Option<&str>,
) -> Option<&'static str> {
    if e.slots != 4
        || e.prefill_rows != 2048
        || text != AUDITED_TEXT
        || projector.is_some_and(|p| p != PROJECTOR)
    {
        return None;
    }
    match (draft, projector, e.context_tokens) {
        (None, _, 524_288) => Some(HALF),
        (None, _, 524_289..=1_048_576) => Some(FULL),
        (Some(DSPARK), Some(PROJECTOR), 524_288) => Some(DRAFT_HALF),
        (Some(DSPARK), Some(PROJECTOR), 1_048_576) => Some(DRAFT_FULL),
        _ => None,
    }
}

pub(super) fn plan(
    plan: &mut ResourcePlan,
    cfg: &Deepseek4Config,
    text: &str,
    projector: Option<&str>,
    draft: Option<&str>,
) -> Result<()> {
    let Some(reference) = reference(plan.envelope, text, projector, draft) else {
        return Ok(());
    };
    let dspark = draft.is_some();
    if dspark && !retained() {
        return Ok(());
    }
    if !host_matches() {
        return Ok(());
    }
    // The measured DSpark graph provisions every arena for solo text prefill.
    // Charge the shared reader and (via include_dspark) taps at that width.
    if dspark {
        let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
            unreachable!()
        };
        plan.envelope.prefill_rows = 8192;
        plan.engram_staging_bytes = u64::try_from(EngramInputs::planned_staging(
            &extra.engram,
            usize::try_from(plan.envelope.prefill_rows)?,
            EngramReaderConfig::FLASH1017_WORKERS,
            EngramReaderConfig::default().io_policy,
        )?)?;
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
    plan.scratch_basis = ScratchBasis::Flash1214FourSlot { reference, dspark };
    Ok(())
}

pub(super) fn validate_device(basis: ScratchBasis, name: &str) -> Result<()> {
    ensure!(
        !matches!(basis, ScratchBasis::Flash1214FourSlot { .. }) || name == CHIP,
        "Flash-1214 G6 scratch measurement does not cover device {name}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g6_actual_device_must_match_static_host() {
        for (reference, dspark) in [(FULL, false), (DRAFT_FULL, true)] {
            let covered = ScratchBasis::Flash1214FourSlot { reference, dspark };
            assert!(validate_device(covered, "Apple M5 Max").is_err());
            validate_device(covered, CHIP).unwrap();
        }
        validate_device(
            ScratchBasis::ProvisionalV41SyntheticCachePlan,
            "Apple M5 Max",
        )
        .unwrap();
    }

    #[test]
    fn g6_larger_envelope_never_borrows_a_smaller_measurement() {
        let mut e = ScratchEnvelope {
            slots: 4,
            context_tokens: 524_288,
            prefill_rows: 2048,
        };
        let reference = |e, text, projector| reference(e, text, projector, None);
        assert_eq!(reference(e, AUDITED_TEXT, Some(PROJECTOR)), Some(HALF));
        for limit in [524_289, 1_048_576] {
            e.context_tokens = limit;
            assert_eq!(reference(e, AUDITED_TEXT, None), Some(FULL));
        }
        for limit in [524_287, 1_048_577] {
            assert_eq!(
                reference(
                    ScratchEnvelope {
                        context_tokens: limit,
                        ..e
                    },
                    AUDITED_TEXT,
                    None
                ),
                None
            );
        }
        assert_eq!(reference(e, "different", None), None);
        assert_eq!(reference(e, AUDITED_TEXT, Some("different")), None);
        assert_eq!(
            reference(ScratchEnvelope { slots: 3, ..e }, AUDITED_TEXT, None),
            None
        );
        assert_eq!(
            reference(
                ScratchEnvelope {
                    prefill_rows: 4096,
                    ..e
                },
                AUDITED_TEXT,
                None
            ),
            None
        );
    }
}
