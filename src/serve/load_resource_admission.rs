//! Header-only planning shared by info, initial load and hot-swap. The load
//! revalidates its exact reservation on the actual mapping device before map.

use anyhow::{ensure, Context, Result};
use mlx_native::{gguf::GgufFile, MlxDevice};

use crate::inference::models::deepseek4::{
    engram::reader::EngramReaderConfig,
    resource_admission::{
        CapacitySnapshot, ResidentWeightPlan, ResourcePlan, ResourcePolicy,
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
    /// V4.1 on a GPU without the served kernels.
    pub plain: bool,
}

/// The plain V4.1 graph reads some 45 tokens per second on an M5 Ultra. A step
/// must end well within the worker's 30 seconds on slower GPUs too.
const PLAIN_ROWS: u64 = 256;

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
    let mut policy = ResourcePolicy::standard(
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
    if profile.plain {
        policy.max_prefill_rows = policy.max_prefill_rows.min(PLAIN_ROWS);
    }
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

/// This machine with nothing else loaded, for questions asked before a load.
pub(crate) struct EmptyHost {
    host: CapacitySnapshot,
    commitment: Commitment,
    /// Why this process sees no Metal device, if so.
    pub no_metal: Option<String>,
}

impl EmptyHost {
    pub fn new(gguf: &GgufFile, config: &EngineConfig) -> Result<Self> {
        let commitment = super::dflash2_policy::preview(gguf, config)?.commitment;
        Ok(match MlxDevice::new() {
            Ok(device) => {
                let host = CapacitySnapshot::for_device(&device)?.when_empty();
                Self { host, commitment, no_metal: None }
            }
            Err(error) => {
                Self { host: CapacitySnapshot::for_info(), commitment, no_metal: Some(error.to_string()) }
            }
        })
    }

    pub fn physical_memory_bytes(&self) -> Result<u64> {
        self.host.physical_memory_bytes()
    }

    /// The machine as a load of `plan` would find it.
    pub fn capacity(&self, plan: &ResourcePlan) -> Result<CapacitySnapshot> {
        Ok(charge(plan, self.commitment, 0, &self.host)?.1)
    }

    pub fn admit(&self, plan: &ResourcePlan) -> Result<()> {
        let capacity = self.capacity(plan)?;
        if self.no_metal.is_some() {
            plan.refuse_deficit(&capacity)
        } else {
            require_fit(plan, &capacity)
        }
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
                plain: false,
            },
            CapacitySnapshot::for_info().physical_memory_bytes()?,
        )
    }

    /// Whether `plan` fits now. Changes nothing, so any other plan may follow;
    /// what [`Self::reserve`] has taken is never given back to a smaller one.
    pub fn check(&self, plan: &ResourcePlan, device: &MlxDevice) -> Result<()> {
        self.reservation.revalidate_loading_commitment(|other, current| {
            let host = CapacitySnapshot::for_device(device)?;
            require_fit(plan, &charge(plan, current, other, &host)?.1)?;
            Ok(current)
        })?;
        Ok(())
    }

    /// A refusal leaves the reservation as it was, so a smaller plan may follow.
    pub fn reserve(&mut self, plan: &ResourcePlan, device: &MlxDevice) -> Result<()> {
        let mut sampled = None;
        let commitment = self
            .reservation
            .revalidate_loading_commitment(|other, current| {
                let host = CapacitySnapshot::for_device(device)?;
                host.physical_memory_bytes()?;
                let (updated, capacity) = charge(plan, current, other, &host)?;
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
        Ok(())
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
