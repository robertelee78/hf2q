//! Header-only planning shared by info, initial load and hot-swap. The load
//! revalidates its exact reservation on the actual mapping device before map.

use anyhow::{ensure, Context, Result};
use mlx_native::{gguf::GgufFile, MlxDevice};

use crate::inference::models::deepseek4::{
    engram::reader::EngramReaderConfig,
    resource_admission::{
        CapacitySnapshot, ResidentWeightPlan, ResourcePlan, ResourcePolicy, ResourceStatus,
    },
};

use super::{
    api::engine::{EngineMode, LoadOptions},
    multi_model::EngineConfig,
    resident_memory::{Commitment, Reservation},
};

#[derive(Clone, Copy, Default)]
pub(crate) struct AllocationProfile {
    pub glp: bool,
    pub graft: bool,
    pub persistence: bool,
}

pub(crate) fn plan(
    gguf: &GgufFile,
    context: u32,
    mode: EngineMode,
    profile: AllocationProfile,
    physical_bytes: u64,
) -> Result<ResourcePlan> {
    let architecture = gguf
        .metadata_string("general.architecture")
        .context("resource plan requires general.architecture")?;
    let window_key = format!("{architecture}.attention.sliding_window");
    let window = gguf
        .metadata_u32(&window_key)
        .with_context(|| format!("resource plan requires {window_key}"))?;
    let reader = EngramReaderConfig::default();
    let weights = ResidentWeightPlan::from_gguf(gguf)?;
    let policy = ResourcePolicy::standard(
        physical_bytes,
        weights.logical_resident_bytes,
        u64::from(window),
        if architecture == "deepseek41" {
            EngramReaderConfig::FLASH1017_WORKERS
        } else {
            reader.workers
        },
        reader.io_policy,
    )?;
    let slots = match mode {
        EngineMode::SerialFifo => 1,
        EngineMode::SlotAware { max_slots } => max_slots,
    };
    let mut plan = ResourcePlan::from_gguf(gguf, u64::from(context), slots, policy)?;
    plan.bind_profile(profile.glp, profile.graft, profile.persistence)?;
    Ok(plan)
}

/// Whether the plan fits, for `info` and `serve` alike.
pub(crate) fn require_fit(plan: &ResourcePlan, capacity: &CapacitySnapshot) -> Result<()> {
    if plan.architecture == "deepseek4" && plan.prefill_scratch_bytes.is_none() {
        // L4 adds no hosted admission contract for optional 0731 routes.
        // Keep established generic admission, reject impossible known
        // terms, and never turn incomplete accounting into a fit claim.
        plan.refuse_deficit(capacity)
    } else {
        plan.require_admission(capacity)
    }
}

/// A real loading reservation, not an optional approval callback. Diagnostic
/// constructors have no serving ledger; the serving factory always supplies it.
pub(crate) struct ServingAdmission<'a> {
    pub config: &'a EngineConfig,
    pub reservation: &'a Reservation,
    pub commitment: &'a mut Commitment,
}

impl ServingAdmission<'_> {
    pub fn plan(&self, gguf: &GgufFile, context: u32, opts: &LoadOptions) -> Result<ResourcePlan> {
        plan(
            gguf,
            context,
            self.config.engine_mode,
            AllocationProfile {
                glp: opts.glp_path.is_some(),
                graft: opts.kv_graft_path.is_some(),
                persistence: opts.kv_persist_dir.is_some(),
            },
            CapacitySnapshot::for_info().physical_memory_bytes()?,
        )
    }

    pub fn reserve(self, plan: &ResourcePlan, device: &MlxDevice) -> Result<()> {
        self.reserve_or_plain(plan, device, None).map(|_| ())
    }

    /// Return true only when an implicit draft did not fit and the plain
    /// target was admitted instead. One device sample, one ledger update.
    pub fn reserve_or_plain<'a>(
        self,
        mut plan: &'a ResourcePlan,
        device: &MlxDevice,
        plain: Option<&'a ResourcePlan>,
    ) -> Result<bool> {
        let mut used_plain = false;
        let mut sampled = None;
        let commitment = self
            .reservation
            .revalidate_loading_commitment(|other, current| {
                let host = CapacitySnapshot::for_device(device)?;
                host.physical_memory_bytes()?;
                let (mut updated, mut capacity) = charge(plan, current, other, &host)?;
                if let Some(fallback) = plain {
                    if plan.assess(&capacity)?.status == ResourceStatus::Insufficient {
                        (updated, capacity) = charge(fallback, current, other, &host)?;
                        plan = fallback;
                        used_plain = true;
                    }
                }
                require_fit(plan, &capacity)?;
                sampled = Some(capacity);
                Ok(updated)
            })?;
        *self.commitment = commitment;
        let report = plan.report(
            &sampled.expect("successful decision samples its actual device"),
            self.config.kv_cache_budget_bytes,
        )?;
        tracing::info!(%report, "DeepSeek pre-mapping resource accounting");
        Ok(used_plain)
    }
}

/// What a load of `plan` commits to, and the host as that load finds it. Room
/// set aside beyond the plan, such as a larger `--kv-cache-budget`, is taken.
/// `info` asks the same question with nothing else loaded.
pub(crate) fn charge(
    plan: &ResourcePlan,
    current: Commitment,
    other: u64,
    host: &CapacitySnapshot,
) -> Result<(Commitment, CapacitySnapshot)> {
    let (updated, own_extra) = revised_commitment(
        current,
        plan.weight_commitment_bytes()?,
        plan.kv_commitment_bytes()?,
        plan.runtime_commitment_bytes()?,
    )?;
    Ok((updated, host.clone().with_promises(other, own_extra)?))
}

fn revised_commitment(
    mut current: Commitment,
    weights: u64,
    kv: u64,
    runtime: u64,
) -> Result<(Commitment, u64)> {
    ensure!(
        current.canonical == Default::default(),
        "DeepSeek resource admission requires an ordinary loading promise"
    );
    current.model_file_bytes = current.model_file_bytes.max(weights);
    current.kv_budget_bytes = current.kv_budget_bytes.max(kv);
    current.scratch_bytes = current.scratch_bytes.max(runtime);
    let total = [
        current.model_file_bytes,
        current.kv_budget_bytes,
        current.drafter_bytes,
        current.plane_bytes,
        current.scratch_bytes,
    ]
    .into_iter()
    .try_fold(0_u64, |sum, bytes| {
        sum.checked_add(bytes)
            .context("revalidated DeepSeek commitment overflow")
    })?;
    let named = weights
        .checked_add(kv)
        .and_then(|bytes| bytes.checked_add(runtime))
        .context("named DeepSeek resource terms overflow")?;
    Ok((
        current,
        total
            .checked_sub(named)
            .context("DeepSeek commitment omitted a named term")?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn revalidation_preserves_component_promises_instead_of_crediting_them() {
        let old = Commitment {
            model_file_bytes: 120,
            kv_budget_bytes: 30,
            scratch_bytes: 7,
            drafter_bytes: 11,
            plane_bytes: 13,
            ..Default::default()
        };
        let (new, extra) = revised_commitment(old, 100, 40, 20).unwrap();
        assert_eq!(
            (new.model_file_bytes, new.kv_budget_bytes, new.scratch_bytes),
            (120, 40, 20)
        );
        assert_eq!((new.drafter_bytes, new.plane_bytes), (11, 13));
        assert_eq!(new.total(), 204);
        assert_eq!(extra, 44);
    }

    #[test]
    fn revalidation_rejects_overflow_and_cross_family_phase_plans() {
        let overflow = Commitment {
            drafter_bytes: u64::MAX,
            ..Default::default()
        };
        assert!(revised_commitment(overflow, 1, 1, 1).is_err());
        assert!(revised_commitment(Commitment::default(), u64::MAX, 1, 0).is_err());
        let mut canonical = Commitment::default();
        canonical.canonical.raw_bytes = 1;
        assert!(revised_commitment(canonical, 1, 1, 1).is_err());
    }
}
