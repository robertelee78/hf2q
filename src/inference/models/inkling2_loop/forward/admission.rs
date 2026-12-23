//! ADR-070 G2 resource admission for the serial experimental graph. Neither
//! a reservation nor a sample is a B3 run, high-water mark or qualification.
mod plan;
#[cfg(test)]
mod tests;

use super::{experts, VerifiedSet};
use crate::serve::resident_memory::{self, Commitment, Ledger, Reservation};
use anyhow::{ensure, Context, Result};
use mlx_native::{GgufFile, MlxDevice};
use serde::Serialize;
use std::{cell::Cell, path::Path, rc::Rc, sync::Arc};

pub(crate) use plan::Plan;

pub(super) const ALLOCATOR_MARGIN: u64 = 1 << 30;

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Sample {
    pub(crate) registry: u64,
    pub(crate) page: u64,
    pub(crate) physical: u64,
    pub(crate) available: u64,
    pub(crate) recommended: u64,
    pub(crate) buffer_limit: u64,
    pub(crate) allocated: u64,
    pub(crate) process_footprint: u64,
    pub(crate) swap_used: u64,
}

impl Sample {
    pub(crate) fn read(d: &MlxDevice) -> Result<Self> {
        let mut system = sysinfo::System::new();
        system.refresh_memory();
        let metal = d.metal_device();
        Ok(Self {
            registry: d.registry_id(),
            page: page_size()?,
            physical: system.total_memory(),
            available: system.available_memory(),
            recommended: metal.recommended_max_working_set_size(),
            buffer_limit: metal.max_buffer_length() as u64,
            allocated: metal.current_allocated_size() as u64,
            process_footprint: resident_memory::process_footprint_bytes()?,
            swap_used: system.used_swap(),
        })
    }
}

fn page_size() -> Result<u64> {
    // SAFETY: sysconf reads a process-wide property and takes no pointers.
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
    ensure!(page.is_power_of_two(), "invalid Inkling host page size");
    Ok(page)
}

#[derive(Debug, Serialize)]
struct Limits {
    reserve: u64,
    other: u64,
    host_remaining: u64,
    working_set_remaining: u64,
}

impl Limits {
    fn new(live: Sample, other: u64) -> Self {
        // The ledger withholds even unmaterialized promises. Do not try to
        // credit the unknown part already reflected in the live readings.
        // Leave one eighth of physical memory to the OS and other processes,
        // rounded up conservatively. This retains the former 16 GiB margin on
        // 128 GiB machines without imposing that machine's capacity elsewhere.
        let reserve = live.physical.div_ceil(8);
        Self {
            reserve,
            other,
            host_remaining: live
                .physical
                .min(live.available)
                .saturating_sub(reserve)
                .saturating_sub(other),
            working_set_remaining: live
                .recommended
                .saturating_sub(live.allocated)
                .saturating_sub(other),
        }
    }

    fn check(&self, live: Sample, plan: &Plan) -> Result<()> {
        ensure!(live.page == plan.page, "Inkling page size changed");
        ensure!(
            plan.largest_buffer <= live.buffer_limit,
            "Inkling buffer {} exceeds maxBufferLength {}",
            plan.largest_buffer,
            live.buffer_limit
        );
        ensure!(
            plan.charge <= self.host_remaining,
            "Inkling charge {} exceeds available unified memory {} after reserve {} and other commitments {}",
            plan.charge, self.host_remaining, self.reserve, self.other
        );
        ensure!(
            plan.charge <= self.working_set_remaining,
            "Inkling charge {} exceeds remaining live working set {}",
            plan.charge,
            self.working_set_remaining
        );
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Report {
    schema: &'static str,
    identity: String,
    pub(super) arithmetic: &'static str,
    qualified: bool,
    pub(crate) before: Sample,
    limits: Limits,
    pub(crate) plan: Plan,
    #[serde(skip)]
    swap_warned: Cell<bool>,
}

#[derive(Debug, Serialize)]
pub(crate) struct Observation {
    sample: Sample,
    metal_growth: u64,
    footprint_growth: u64,
    swap_growth: u64,
}

impl Report {
    /// Call at settled boundaries, not per dispatch. The two growth readings
    /// overlap on unified memory. Neither measures this graph in isolation.
    pub(crate) fn observe(&self, sample: Sample) -> Result<Observation> {
        ensure!(
            sample.registry == self.before.registry && sample.page == self.before.page,
            "Inkling observation device or page mismatch"
        );
        let observed = Observation {
            sample,
            metal_growth: sample.allocated.saturating_sub(self.before.allocated),
            footprint_growth: sample
                .process_footprint
                .saturating_sub(self.before.process_footprint),
            swap_growth: sample.swap_used.saturating_sub(self.before.swap_used),
        };
        let growth = observed.metal_growth.max(observed.footprint_growth);
        ensure!(
            growth <= self.plan.charge,
            "Inkling observed growth {growth} exceeded commitment {}: {observed:?}",
            self.plan.charge
        );
        // Swap belongs to the whole host, not this model. Another process
        // must not turn a successful placement or request into a refusal.
        if observed.swap_growth != 0 && !self.swap_warned.replace(true) {
            tracing::warn!(
                swap_growth_bytes = observed.swap_growth,
                "Inkling system swap grew; continuing within the admitted memory budget"
            );
        }
        Ok(observed)
    }
}

/// Retain with the bank until the last dependent lane and checkpoint have
/// released their buffers. Failed placement unwinds the same reservation.
#[derive(Debug)]
pub(super) struct Lease {
    pub(super) report: Report,
    reservation: Reservation,
}

/// The serial worker loads and runs the bank on one queue. Keep a loading
/// claim until its final staged residency removals have actually committed.
/// A host checkpoint can outlive that queue and retains the other claim.
pub(super) struct Queue<'a> {
    device: Cell<Option<&'a MlxDevice>>,
    claim: Option<resident_memory::LoadingClaim>,
}

impl<'a> Queue<'a> {
    pub(super) fn new(device: &'a MlxDevice, lease: Option<&Lease>) -> Self {
        Self {
            device: Cell::new(Some(device)),
            claim: lease.map(|l| l.reservation.loading_claim()),
        }
    }
}

// Keep the shared queue alive until the scheduler has returned. A failed
// generation cannot even submit the normal empty residency fence. The
// loading claim then strands the full charge until the process exits.
pub(crate) fn serve<'a>(
    targets: Vec<super::Target<'a>>,
    run: impl FnOnce(Vec<super::Target<'a>>) -> Result<()>,
) -> Result<()> {
    let bank = Rc::clone(&targets[0].bank);
    bank._queue.supervise(|| run(targets))
}

impl Queue<'_> {
    fn supervise(&self, run: impl FnOnce() -> Result<()>) -> Result<()> {
        let device = self.device.take();
        run()?;
        self.device.set(device);
        Ok(())
    }
}

impl Drop for Queue<'_> {
    fn drop(&mut self) {
        let settled = match self.device.get() {
            Some(device) => mlx_native::metal::objc::rc::autoreleasepool(|| {
                crate::inference::device_settle::settle_or_record(device)
            }),
            None => Err(anyhow::anyhow!(
                "Inkling worker failed; device queue retired"
            )),
        };
        if let Some(claim) = self.claim.take() {
            claim.conclude(settled);
        }
    }
}

pub(super) enum Route {
    Serial,
    Calibration,
    Bundled,
    Serving {
        queue: usize,
        glp: Option<super::steering::Plan>,
    },
}

pub(super) fn reserve(
    d: &MlxDevice,
    path: &Path,
    set: &VerifiedSet,
    capacity: usize,
    slots: usize,
    route: &Route,
) -> Result<Lease> {
    let mut plan = Plan::for_set(
        set,
        capacity,
        slots,
        page_size()?,
        matches!(route, Route::Bundled),
    )?;
    if let Route::Serving { queue, .. } = route {
        plan.add_vision(*queue)?;
    }
    if matches!(
        route,
        Route::Calibration | Route::Serving { glp: Some(_), .. }
    ) {
        plan.add_glp()?;
    }
    acquire(
        resident_memory::process(),
        path,
        &set.identity,
        plan,
        || Sample::read(d),
    )
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PublicGeometry {
    pub(crate) capacity: usize,
    pub(crate) slots: usize,
}

/// Select from tensor metadata and a live device/host sample, before hashing
/// or placing weights. Configured/CLI dimensions are never reduced. Otherwise
/// prefer at most 8192 tokens with the configured scheduler's slot preference:
/// reduce implicit slots first, then implicit context only if necessary.
/// This probe places no buffers and retains no commitment; reserve_public
/// resamples transactionally before any allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_public_geometry(
    d: &MlxDevice,
    path: &Path,
    file: &GgufFile,
    maximum_context: usize,
    desired_context: usize,
    context_explicit: bool,
    desired_slots: usize,
    slots_explicit: bool,
    queue: usize,
    has_glp: bool,
    projector: Option<&GgufFile>,
    kv_ceiling: Option<u64>,
) -> Result<PublicGeometry> {
    super::load::public::validate(file)?;
    let declared = usize::try_from(
        file.metadata_u32("inkling2_loop.context_length")
            .context("missing Inkling context maximum")?,
    )?;
    let maximum = maximum_context.min(declared).min(1 << 20);
    ensure!(maximum > 0 && desired_context > 0, "invalid Inkling context");
    ensure!((1..=8).contains(&desired_slots), "invalid Inkling slot count");
    let capacity = if context_explicit {
        ensure!(
            desired_context <= maximum,
            "requested Inkling context {desired_context} exceeds model maximum {maximum}"
        );
        desired_context
    } else {
        desired_context.min(8192).min(maximum)
    };
    let minimum_slots = if slots_explicit { desired_slots } else { 1 };
    let (geometry, probe) = resident_memory::process().admit(path, |other| -> Result<_> {
        let live = Sample::read(d)?;
        let limits = Limits::new(live, other);
        let bank = plan::Bank::public(file, live.page, live.buffer_limit)?;
        let build = |capacity, slots| -> Result<Plan> {
            let mut plan =
                Plan::public_from_bank(bank, capacity, slots, live.page, queue, projector)?;
            if has_glp {
                plan.add_glp()?;
            }
            Ok(plan)
        };
        let check = |plan: &Plan| -> Result<()> {
            limits.check(live, plan)?;
            if let Some(ceiling) = kv_ceiling {
                let actual = plan.fixed_kv_budget()?;
                ensure!(
                    actual <= ceiling,
                    "Inkling KV allocation {actual} exceeds KV budget {ceiling}"
                );
            }
            Ok(())
        };
        for slots in (minimum_slots..=desired_slots).rev() {
            let plan = build(capacity, slots)?;
            match check(&plan) {
                Ok(()) => {
                    return Ok((PublicGeometry { capacity, slots }, Commitment::default()));
                }
                Err(error) if context_explicit && slots == minimum_slots => return Err(error),
                Err(_) => (),
            }
        }
        // Preserve explicit slots while shrinking only an implicit context,
        // choosing the largest fitting token capacity.
        check(&build(1, minimum_slots)?)?;
        let (mut low, mut high) = (1, capacity);
        while low < high {
            let middle = low + (high - low).div_ceil(2);
            if check(&build(middle, minimum_slots)?).is_ok() {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        Ok((
            PublicGeometry { capacity: low, slots: minimum_slots },
            Commitment::default(),
        ))
    })?;
    drop(probe);
    Ok(geometry)
}

/// Inspect headers and tensor directories only. The lease precedes all public
/// file mappings, decoded uploads and lane allocations.
#[allow(clippy::too_many_arguments)]
pub(super) fn reserve_public(
    d: &MlxDevice,
    path: &Path,
    file: &GgufFile,
    identity: &str,
    capacity: usize,
    slots: usize,
    queue: usize,
    has_glp: bool,
    projector: Option<&GgufFile>,
    kv_ceiling: Option<u64>,
) -> Result<Lease> {
    let mut plan = Plan::for_public(
        file,
        capacity,
        slots,
        page_size()?,
        d.metal_device().max_buffer_length(),
        queue,
        projector,
    )?;
    if let Some(ceiling) = kv_ceiling {
        let actual = plan.fixed_kv_budget()?;
        ensure!(
            actual <= ceiling,
            "Inkling KV allocation {actual} exceeds KV budget {ceiling}"
        );
    }
    if has_glp {
        plan.add_glp()?;
    }
    let mut lease = acquire(resident_memory::process(), path, identity, plan, || {
        Sample::read(d)
    })?;
    lease.report.arithmetic = "inkling2-public-gguf-v1";
    Ok(lease)
}

pub(super) fn reserve_overlay(
    d: &MlxDevice,
    path: &Path,
    set: &VerifiedSet,
    overlay: &super::profile::Overlay,
    identity: &str,
    capacity: usize,
) -> Result<Lease> {
    let plan = Plan::for_overlay(set, overlay, capacity, page_size()?)?;
    let mut lease = acquire(resident_memory::process(), path, identity, plan, || {
        Sample::read(d)
    })?;
    lease.report.arithmetic = super::profile::ARITHMETIC;
    Ok(lease)
}

fn acquire(
    ledger: &Arc<Ledger>,
    path: &Path,
    identity: &str,
    plan: Plan,
    mut sample: impl FnMut() -> Result<Sample>,
) -> Result<Lease> {
    let commitment = plan.owners.commitment()?;
    let ((before, limits), reservation) = ledger.admit(path, |other| -> Result<_> {
        // Resample after any teardown wait and on every competing reservation.
        let before = sample()?;
        let limits = Limits::new(before, other);
        limits.check(before, &plan)?;
        Ok(((before, limits), commitment))
    })?;
    Ok(Lease {
        report: Report {
            schema: "hf2q.inkling2_loop.admission.v1",
            identity: identity.to_owned(),
            arithmetic: experts::CONTROL,
            qualified: false,
            swap_warned: Cell::new(false),
            before,
            limits,
            plan,
        },
        reservation,
    })
}
