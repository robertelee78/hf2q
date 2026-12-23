//! Shared, pre-mapping DeepSeek resource accounting. No tensor payload reads,
//! device initialization, limit writes, context reductions or quality changes.
//! Capacity is sampled from the caller's actual device immediately before map.

mod cache_plan;
pub(crate) use cache_plan::SharedKvPlan;
mod resident;
pub(crate) use resident::ResidentWeightPlan;
mod calibration;
mod draft;
mod report;
mod scratch_bounds;

use std::fmt;

use anyhow::{bail, ensure, Context, Result};
use mlx_native::gguf::GgufFile;
use mlx_native::MlxDevice;

use super::cache::Deepseek4CachePlan;
use super::engram::{hash::EngramHashConfig, reader::EngramIoPolicy, EngramInputs};
use super::Deepseek4Config;

pub(crate) fn add(left: u64, right: u64, term: &str) -> Result<u64> {
    left.checked_add(right)
        .with_context(|| format!("resource accounting overflow: {term}"))
}

pub(crate) fn product(values: &[u64], term: &str) -> Result<u64> {
    values.iter().try_fold(1_u64, |total, &value| {
        total
            .checked_mul(value)
            .with_context(|| format!("resource accounting overflow: {term}"))
    })
}

/// Explicit integration-owned policy, not host measurements or quality knobs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResourcePolicy {
    pub runtime_reserve_bytes: u64,
    pub os_reserve_bytes: u64,
    /// Maximum aggregate rows in one transaction, not rows per slot.
    pub max_prefill_rows: u64,
    pub engram_workers: usize,
    pub engram_io_policy: EngramIoPolicy,
}
impl ResourcePolicy {
    /// Integration policy shared by info/load/hot-swap: the existing generic
    /// 80% loaded-pool ceiling leaves 20% for the OS, and the generic artifact
    /// admission headroom floor contributes 2 GiB for unmodeled runtime costs.
    /// Known KV, scratch and staging replace (do not add) body-proportional
    /// heuristics. A pool-cache override does not change this physical reserve.
    /// `resident_bytes` is the logical post-expansion weight total, not mapped
    /// page geometry; obtain it from ResidentWeightPlan before a model exists.
    pub fn standard(
        physical_bytes: u64,
        resident_bytes: u64,
        sliding_window: u64,
        engram_workers: usize,
        engram_io_policy: EngramIoPolicy,
    ) -> Result<Self> {
        ensure!(
            physical_bytes > 0 && sliding_window > 0,
            "standard resource policy requires physical memory and native window"
        );
        let windows =
            super::verifier_forward::prefill_window_multiplier_for_resident_bytes(resident_bytes)?;
        Self::with_resolved_windows(
            physical_bytes,
            sliding_window,
            windows,
            engram_workers,
            engram_io_policy,
        )
    }

    fn with_resolved_windows(
        physical_bytes: u64,
        sliding_window: u64,
        windows: usize,
        engram_workers: usize,
        engram_io_policy: EngramIoPolicy,
    ) -> Result<Self> {
        let max_prefill_rows = product(
            &[sliding_window, u64::try_from(windows)?],
            "resolved matrix prefill row envelope",
        )?
        .max(super::MAX_COOPERATIVE_PREFILL_ROWS as u64);
        Ok(Self {
            runtime_reserve_bytes: 2 << 30,
            os_reserve_bytes: physical_bytes.div_ceil(5),
            max_prefill_rows,
            engram_workers,
            engram_io_policy,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ScratchEnvelope {
    pub context_tokens: u64,

    pub slots: u32,
    pub prefill_rows: u64,
}

/// Observed reference bound to an exact source, artifact and measured envelope.
/// The separate structural recipe covers retained allocation histories; a
/// larger source-derived envelope is never presented as a larger measurement.
#[derive(Clone, Copy, Debug)]
struct ScratchCalibration {
    bytes: u64,
    decode_bytes: u64,
    envelope: ScratchEnvelope,
    receipt: &'static str,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ScratchBasis {
    Measured0731 { receipt: &'static str },
    Missing0731Measurement,
    Unbound0731Profile { reason: &'static str },
    Flash1214FourSlot { reference: &'static str, dspark: bool },
    Flash1214GlpFourSlot { reference: &'static str, dspark: bool },
    ProvisionalV41SyntheticCachePlan,
}

impl fmt::Display for ScratchBasis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Measured0731 { receipt } => write!(f, "0731 source-closed bound with measured reference; receipt={receipt}"),
            Self::Missing0731Measurement => f.write_str("unavailable: exact source/artifact/envelope-bound 0731 pool measurement required; RSS is not scratch"),
            Self::Unbound0731Profile { reason } => write!(f, "unavailable: {reason}; existing 0731 admission is not a measured fit claim"),
            Self::Flash1214FourSlot { reference, dspark } => {
                let mode = if *dspark { " DSpark" } else { "" };
                let extra = if *dspark { ", draft extra; 8192 solo text Encode or terminal Replay / 2048 joint" } else { "" };
                write!(f, "G6 Flash-1214 M5 Ultra four-slot{mode} policy; measured reference={reference}; 24 GiB load + two 24 GiB transactions + KV-sized margin, cut and active vision extra{extra}")
            }
            Self::Flash1214GlpFourSlot { reference, dspark } => {
                let extra = if *dspark { "; DSpark additional/derived model, KV, taps and recovery commitments; 8192 solo text Encode or terminal Replay / 2048 joint, not a measured combined graph" } else { "" };
                write!(f, "F7 Flash-1214 M5 Ultra four-slot L40 GLP policy; target-only measured reference={reference}; 24 GiB load + two 24 GiB transactions + KV-sized margin, GLP banks/coefficients and cut extra{extra}")
            }
            Self::ProvisionalV41SyntheticCachePlan => f.write_str("PROVISIONAL V4.1 materialized synthetic/cache-plan bound; not measured; replace at M2/G6"),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ResourcePlan {
    pub architecture: &'static str,
    pub envelope: ScratchEnvelope,
    pub resident_body_bytes: u64,
    pub expanded_norm_bytes: u64,
    pub planned_kv_bytes: u64,
    pub prefill_scratch_bytes: Option<u64>,
    pub scratch_basis: ScratchBasis,
    pub engram_staging_bytes: u64,
    /// Storage only: excluded from `resident_body_bytes` and required totals.
    pub excluded_engram_bytes: u64,
    pub runtime_reserve_bytes: u64,
    pub os_reserve_bytes: u64,
    pub shared_kv: Option<SharedKvPlan>,
    canonical_bound: Option<scratch_bounds::CanonicalScratchBound>,
    measured_reference: Option<ScratchCalibration>,
}

impl ResourcePlan {
    /// The same plan is consumed by static info and the pre-mapping factory.
    /// Engram staging is one shared owner sized for aggregate transaction rows,
    /// matching L3's fixed reader; it is not one table or reader per KV slot.
    pub fn from_gguf(
        gguf: &GgufFile,
        context_tokens: u64,
        slots: u32,
        policy: ResourcePolicy,
    ) -> Result<Self> {
        ensure!(
            context_tokens > 0 && slots > 0 && policy.max_prefill_rows > 0,
            "resource context, slots and maximum aggregate prefill rows must be positive"
        );
        let architecture = match gguf.metadata_string("general.architecture") {
            Some("deepseek4") => "deepseek4",
            Some("deepseek41") => "deepseek41",
            other => bail!("DeepSeek resource plan does not support architecture {other:?}"),
        };
        let excluded_engram_bytes =
            if let Some(info) = gguf.tensor_info(super::engram::reader::ENGRAM_TABLE_NAME) {
                ensure!(
                    gguf.is_tensor_excluded(super::engram::reader::ENGRAM_TABLE_NAME),
                    "Engram table must be excluded before resource planning and device mapping"
                );
                u64::try_from(info.byte_len)?
            } else {
                0
            };
        let resident_body_bytes = crate::inference::gguf_storage::body_bytes(gguf)?;
        let weights = ResidentWeightPlan::from_gguf(gguf)?;
        let envelope = ScratchEnvelope {
            context_tokens,
            slots,
            prefill_rows: policy.max_prefill_rows,
        };
        let mut canonical_bound = None;
        let mut measured_reference = None;
        let (
            kv_per_slot,
            expanded_norm_bytes,
            prefill_scratch_bytes,
            scratch_basis,
            engram_staging_bytes,
            shared_kv,
        ) = match architecture {
            "deepseek4" => {
                let config = Deepseek4Config::from_gguf(gguf)?;
                let cache =
                    Deepseek4CachePlan::for_context(&config, usize::try_from(context_tokens)?)?;
                let expanded = weights.expanded_norm_bytes;
                let (scratch, basis) = match scratch_bounds::canonical(
                    &config,
                    context_tokens,
                    slots,
                    policy.max_prefill_rows,
                )? {
                    Some(bound) => {
                        let reference = calibration::REFERENCE;
                        canonical_bound = Some(bound);
                        measured_reference = Some(reference);
                        (
                            Some(bound.prefill_pool_bytes),
                            ScratchBasis::Measured0731 {
                                receipt: reference.receipt,
                            },
                        )
                    }
                    None => (None, ScratchBasis::Missing0731Measurement),
                };
                (cache.resident_bytes, expanded, scratch, basis, 0, None)
            }
            "deepseek41" => {
                let geometry = cache_plan::V41Geometry::from_gguf(gguf)?;
                let cache = geometry.cache_plan(context_tokens)?;
                let scratch = geometry.provisional_scratch(
                    context_tokens,
                    policy.max_prefill_rows,
                    u64::from(slots),
                    cache,
                )?;
                let expanded = weights.expanded_norm_bytes;
                ensure!(
                    excluded_engram_bytes > 0,
                    "V4.1 resource plan requires its excluded Engram table"
                );
                let hash = EngramHashConfig::from_gguf(gguf)?;
                let staging = EngramInputs::planned_staging(
                    &hash,
                    usize::try_from(policy.max_prefill_rows)?,
                    policy.engram_workers,
                    policy.engram_io_policy,
                )?;
                let table_rows = super::engram::reader::table_decoder(gguf)?.row_count();
                ensure!(
                    table_rows == hash.total_table_rows(),
                    "Engram: table rows differ from serialized hash bucket geometry"
                );
                (
                    cache.resident_bytes_per_slot,
                    expanded,
                    Some(scratch),
                    ScratchBasis::ProvisionalV41SyntheticCachePlan,
                    u64::try_from(staging)?,
                    Some(cache),
                )
            }
            _ => unreachable!("architecture resolved above"),
        };
        Ok(Self {
            architecture,
            envelope,
            resident_body_bytes,
            expanded_norm_bytes,
            planned_kv_bytes: product(&[kv_per_slot, u64::from(slots)], "all configured KV slots")?,
            prefill_scratch_bytes,
            scratch_basis,
            engram_staging_bytes,
            excluded_engram_bytes,
            runtime_reserve_bytes: policy.runtime_reserve_bytes,
            os_reserve_bytes: policy.os_reserve_bytes,
            shared_kv,
            canonical_bound,
            measured_reference,
        })
    }

    pub fn weight_commitment_bytes(&self) -> Result<u64> {
        add(
            self.resident_body_bytes,
            self.expanded_norm_bytes,
            "body and expanded norms",
        )
    }

    pub fn kv_commitment_bytes(&self) -> Result<u64> {
        let Some(bound) = self.canonical_bound else {
            return Ok(self.planned_kv_bytes);
        };
        [
            bound.compact_snapshots_bytes,
            bound.growth_cache_bytes,
            bound.swap_cache_bytes,
        ]
        .into_iter()
        .try_fold(self.planned_kv_bytes, |total, bytes| {
            add(total, bytes, "live KV, recovery, growth and swap ownership")
        })
    }

    pub fn runtime_commitment_bytes(&self) -> Result<u64> {
        let mut total = add(
            self.prefill_scratch_bytes.unwrap_or(0),
            self.engram_staging_bytes,
            "scratch and Engram staging",
        )?;
        total = add(total, self.runtime_reserve_bytes, "runtime reserve")?;
        if let Some(bound) = self.canonical_bound {
            for bytes in [
                bound.decode_pool_bytes,
                bound.prefill_graph_bytes,
                bound.decode_graph_bytes,
                bound.output_head_bytes,
                bound.retained_logits_bytes,
            ] {
                total = add(total, bytes, "named non-prefill runtime ownership")?;
            }
        }
        Ok(total)
    }

    pub fn known_required_bytes(&self) -> Result<u64> {
        add(
            add(
                self.weight_commitment_bytes()?,
                self.kv_commitment_bytes()?,
                "weights and KV",
            )?,
            self.runtime_commitment_bytes()?,
            "required load bytes",
        )
    }

    /// Optional 0731 profiles keep their established admission, without
    /// borrowing the default graph's retained-history capacity verdict.
    pub fn bind_profile(&mut self, glp: bool, graft: bool, persistence: bool) -> Result<()> {
        if self.architecture == "deepseek4" {
            if let Some(reason) =
                super::verifier_forward::resource_profile_exclusion(glp, graft, persistence)?
            {
                self.prefill_scratch_bytes = None;
                self.canonical_bound = None;
                self.measured_reference = None;
                self.scratch_basis = ScratchBasis::Unbound0731Profile { reason };
            }
        }
        Ok(())
    }

    pub fn assess(&self, capacity: &CapacitySnapshot) -> Result<ResourceAssessment> {
        let known_required_bytes = self.known_required_bytes()?;
        let promises = add(
            capacity.other_promises_bytes,
            capacity.preserved_own_extra_bytes,
            "disjoint ledger promises",
        )?;
        let required_physical_bytes = add(
            add(
                known_required_bytes,
                self.os_reserve_bytes,
                "required physical memory",
            )?,
            promises,
            "physical memory and ledger promises",
        )?;
        let metal_headroom_bytes = capacity.metal.map(|metal| {
            metal
                .recommended_bytes
                .saturating_sub(metal.current_allocated_bytes)
                .saturating_sub(promises)
        });
        let physical_headroom_bytes = capacity.physical_bytes.as_ref().ok().map(|&physical| {
            physical
                .saturating_sub(self.os_reserve_bytes)
                .saturating_sub(promises)
        });
        let required_working_set_bytes = capacity
            .metal
            .map(|metal| {
                add(
                    add(
                        known_required_bytes,
                        metal.current_allocated_bytes,
                        "required configured Metal working set",
                    )?,
                    promises,
                    "configured working set and ledger promises",
                )
            })
            .transpose()?;
        let binding_limit = match (metal_headroom_bytes, physical_headroom_bytes) {
            (Some(metal), Some(physical)) if metal < physical => {
                Some(BindingLimit::ConfiguredWorkingSet)
            }
            (Some(metal), Some(physical)) if physical < metal => Some(BindingLimit::PhysicalMemory),
            (Some(_), Some(_)) => Some(BindingLimit::Both),
            _ => None,
        };
        let violates_metal = metal_headroom_bytes.is_some_and(|bytes| known_required_bytes > bytes);
        let violates_physical =
            physical_headroom_bytes.is_some_and(|bytes| known_required_bytes > bytes);
        let complete = self.prefill_scratch_bytes.is_some()
            && metal_headroom_bytes.is_some()
            && physical_headroom_bytes.is_some();
        let status = if violates_metal || violates_physical {
            ResourceStatus::Insufficient
        } else if complete {
            ResourceStatus::Fits
        } else {
            ResourceStatus::Unavailable
        };
        Ok(ResourceAssessment {
            known_required_bytes,
            complete,
            metal_headroom_bytes,
            physical_headroom_bytes,
            required_working_set_bytes,
            required_physical_bytes,
            binding_limit,
            violates_metal,
            violates_physical,
            status,
        })
    }

    /// Capacity permission does not qualify a graph. The family loader retains
    /// its independent architecture/shipping gate, including V4.1's rejection.
    pub fn require_admission(&self, capacity: &CapacitySnapshot) -> Result<()> {
        self.refuse_deficit(capacity)?;
        ensure!(
            self.assess(capacity)?.status == ResourceStatus::Fits,
            "this machine does not say how much memory the model may use"
        );
        Ok(())
    }

    /// Refuse a plan that is known not to fit.
    pub fn refuse_deficit(&self, capacity: &CapacitySnapshot) -> Result<()> {
        let assessment = self.assess(capacity)?;
        if assessment.status == ResourceStatus::Insufficient {
            let room = [assessment.metal_headroom_bytes, assessment.physical_headroom_bytes];
            bail!(
                "the model needs {:.1} GB of memory with {} slots of {} tokens and this machine has \
                 {:.1} GB for it; a smaller --ctx, fewer --max-slots or a smaller quantization needs less",
                assessment.known_required_bytes as f64 / 1e9,
                self.envelope.slots,
                self.envelope.context_tokens,
                room.into_iter().flatten().min().unwrap_or(0) as f64 / 1e9,
            );
        }
        Ok(())
    }
}

fn is_v41_elementwise(name: &str) -> bool {
    name.ends_with("_norm.weight")
        || name.ends_with(".k_norm.weight")
        || name.ends_with("_sinks.weight")
        || name.ends_with(".bias")
        || name.ends_with("engram_gate.weight")
        || (name.contains("hc_")
            && (name.ends_with("_base.weight") || name.ends_with("_scale.weight")))
}

#[derive(Clone, Copy, Debug)]
struct MetalCapacity {
    recommended_bytes: u64,
    current_allocated_bytes: u64,
}

/// Fields are private: production Metal values can only come from the device
/// reference supplied by the mapping caller, never an arbitrary default GPU.
#[derive(Clone, Debug)]
pub(crate) struct CapacitySnapshot {
    metal: Option<MetalCapacity>,
    physical_bytes: std::result::Result<u64, String>,
    other_promises_bytes: u64,
    preserved_own_extra_bytes: u64,
}

impl CapacitySnapshot {
    pub fn for_device(device: &MlxDevice) -> Result<Self> {
        let metal = device.metal_device();
        let recommended_bytes = metal.recommended_max_working_set_size();
        ensure!(
            recommended_bytes > 0,
            "actual device recommendedMaxWorkingSetSize is unavailable"
        );
        Ok(Self {
            metal: Some(MetalCapacity {
                recommended_bytes,
                current_allocated_bytes: metal.current_allocated_size() as u64,
            }),
            physical_bytes: physical_memory_bytes().map_err(|error| format!("{error:#}")),
            other_promises_bytes: 0,
            preserved_own_extra_bytes: 0,
        })
    }

    /// Static info never initializes Metal merely to fabricate a capacity report.
    pub fn for_info() -> Self {
        Self {
            metal: None,
            physical_bytes: physical_memory_bytes().map_err(|error| format!("{error:#}")),
            other_promises_bytes: 0,
            preserved_own_extra_bytes: 0,
        }
    }
    pub fn physical_memory_bytes(&self) -> Result<u64> {
        self.physical_bytes
            .as_ref()
            .copied()
            .map_err(|reason| anyhow::anyhow!("{reason}"))
    }

    /// Other reservations stay charged in full, even if already represented in
    /// currentAllocatedSize. Only the ledger may exclude this loading identity.
    pub fn with_promises(mut self, other: u64, preserved_own_extra: u64) -> Result<Self> {
        add(other, preserved_own_extra, "disjoint ledger promises")?;
        self.other_promises_bytes = other;
        self.preserved_own_extra_bytes = preserved_own_extra;
        Ok(self)
    }
}

fn physical_memory_bytes() -> Result<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut bytes = 0_u64;
        let mut length = std::mem::size_of::<u64>();
        // SAFETY: writable u64 storage and its exact size; read-only sysctl.
        let status = unsafe {
            libc::sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&mut bytes as *mut u64).cast(),
                &mut length,
                std::ptr::null_mut(),
                0,
            )
        };
        ensure!(
            status == 0,
            "read hw.memsize failed: {}",
            std::io::Error::last_os_error()
        );
        ensure!(
            length == std::mem::size_of::<u64>() && bytes > 0,
            "hw.memsize returned an invalid size/value"
        );
        Ok(bytes)
    }
    #[cfg(not(target_os = "macos"))]
    {
        bail!("hw.memsize is unavailable on this platform")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BindingLimit {
    ConfiguredWorkingSet,
    PhysicalMemory,
    Both,
}

impl fmt::Display for BindingLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ConfiguredWorkingSet => "configured Metal working-set limit",
            Self::PhysicalMemory => "physical memory minus OS reserve",
            Self::Both => {
                "configured Metal working set and physical memory minus OS reserve (equal headroom)"
            }
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResourceStatus {
    Fits,
    Insufficient,
    Unavailable,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResourceAssessment {
    pub known_required_bytes: u64,
    pub complete: bool,
    pub metal_headroom_bytes: Option<u64>,
    pub physical_headroom_bytes: Option<u64>,
    pub required_working_set_bytes: Option<u64>,
    pub required_physical_bytes: u64,
    pub binding_limit: Option<BindingLimit>,
    pub violates_metal: bool,
    pub violates_physical: bool,
    pub status: ResourceStatus,
}

#[cfg(test)]
#[path = "resource_admission/tests.rs"]
mod tests;
