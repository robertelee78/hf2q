//! ADR-070 G2 resource admission for the serial experimental graph. Neither
//! a reservation nor a sample is a B3 run, high-water mark or qualification.
mod plan;

use super::{experts, wide::Reading, VerifiedSet};
use crate::serve::resident_memory::{self, Ledger, Reservation};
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
            available: crate::core::hardware::available_memory_bytes(&system),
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
            "Inkling buffer {} exceeds maxBufferLength {} by {} bytes",
            plan.largest_buffer,
            live.buffer_limit,
            plan.largest_buffer.saturating_sub(live.buffer_limit)
        );
        ensure!(
            plan.charge <= self.host_remaining,
            "Inkling charge {} exceeds available unified memory {} by {} bytes after reserve {} and other commitments {}",
            plan.charge, self.host_remaining, plan.charge.saturating_sub(self.host_remaining), self.reserve, self.other
        );
        ensure!(
            plan.charge <= self.working_set_remaining,
            "Inkling charge {} exceeds remaining live working set {} by {} bytes",
            plan.charge,
            self.working_set_remaining,
            plan.charge.saturating_sub(self.working_set_remaining)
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
    let mut plan = Plan::for_set(set, capacity, slots, page_size()?)?;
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
pub(crate) struct PublicRequest {
    pub(crate) capacity: usize,
    pub(crate) context_explicit: bool,
    pub(crate) slots: usize,
    pub(crate) slots_explicit: bool,
    pub(crate) queue: usize,
    pub(crate) kv_ceiling: Option<u64>,
}

/// Immutable directory accounting, prepared before persistent identity hashing.
/// It is not a reservation and never samples available memory.
pub(crate) struct PublicPreflight<'a> {
    pub(super) file: &'a GgufFile,
    bank: plan::Bank,
    drafter: Option<plan::Drafter>,
    drafter_required: bool,
    buffer_limit: u64,
    page: u64,
    registry: u64,
    request: PublicRequest,
}

impl<'a> PublicPreflight<'a> {
    pub(crate) fn new(
        d: &MlxDevice,
        file: &'a GgufFile,
        mut request: PublicRequest,
    ) -> Result<Self> {
        super::load::public::validate(file)?;
        let maximum = usize::try_from(
            file.metadata_u32("inkling2_loop.context_length")
                .context("missing Inkling context maximum")?,
        )?
        .min(1 << 20);
        ensure!(
            maximum > 0 && request.capacity > 0,
            "invalid Inkling context"
        );
        ensure!(
            (1..=8).contains(&request.slots),
            "invalid Inkling slot count"
        );
        ensure!(request.queue > 0, "Inkling queue capacity must be positive");
        if request.context_explicit {
            ensure!(
                request.capacity <= maximum,
                "requested Inkling context {} exceeds model maximum {maximum}",
                request.capacity
            );
        } else {
            request.capacity = request.capacity.min(maximum) / 1024 * 1024;
            ensure!(
                request.capacity >= 8192,
                "Inkling implicit context requires a usable floor of 8192 tokens; model/request maximum is {maximum}"
            );
        }
        let page = page_size()?;
        let bank = plan::Bank::public(file, page, d.metal_device().max_buffer_length())?;
        Ok(Self {
            file,
            bank,
            drafter: None,
            drafter_required: false,
            buffer_limit: d.metal_device().max_buffer_length(),
            page,
            registry: d.registry_id(),
            request,
        })
    }

    pub(crate) fn with_drafter(mut self, file: &GgufFile, required: bool) -> Result<Self> {
        self.drafter = Some(plan::Drafter::read(file, self.page, self.buffer_limit)?);
        self.drafter_required = required;
        Ok(self)
    }

    pub(crate) fn weight_identity(&self) -> Result<String> {
        super::load::public::identity(self.file)
    }
}

#[derive(Debug)]
pub(crate) struct PublicGeometry {
    pub(crate) capacity: usize,
    pub(crate) slots: usize,
    pub(crate) eager_kv_bytes: u64,
    pub(crate) checkpoint_bytes: u64,
    pub(crate) total_bytes: u64,
    pub(crate) host_budget_bytes: u64,
    pub(crate) metal_budget_bytes: u64,
    pub(crate) projector: bool,
    pub(crate) projector_dropped: bool,
    pub(crate) drafter_dropped: bool,
    pub(crate) drafter_constraint: Option<String>,
    pub(crate) reason: &'static str,
    pub(crate) constraint: Option<String>,
}

/// Fit and commit the selected plan in the same live ledger transaction.
/// A competing admission may repeat metadata arithmetic and the live sample,
/// but no weights or lane buffers are allocated until this lease is retained.
#[allow(clippy::too_many_arguments)]
pub(super) fn reserve_public(
    d: &MlxDevice,
    path: &Path,
    preflight: PublicPreflight<'_>,
    identity: &str,
    has_glp: bool,
    projector: Option<&GgufFile>,
    automatic_projector: bool,
    reading: Reading,
) -> Result<(Lease, PublicGeometry)> {
    let request = preflight.request;
    // The wide kernels read the history in blocks of 64 rows.
    let wide = reading != Reading::Narrow && request.capacity >= 64;
    let tall = reading == Reading::Tiles && preflight.bank.tiles;
    let minimum_slots = if request.slots_explicit {
        request.slots
    } else {
        1
    };
    let floor = if request.context_explicit {
        request.capacity
    } else {
        8192
    };
    let priority = if request.context_explicit {
        request.capacity
    } else {
        request.capacity.min(131_072)
    };
    let ((before, limits, plan, selected_projector, constraint, drafter_constraint), reservation) =
        resident_memory::process().admit(path, |other| -> Result<_> {
            let live = Sample::read(d)?;
            ensure!(
                live.registry == preflight.registry && live.page == preflight.page,
                "Inkling preflight device or page mismatch"
            );
            let limits = Limits::new(live, other);
            let check = |plan: &Plan| -> Result<()> {
                limits.check(live, plan)?;
                if let Some(ceiling) = request.kv_ceiling {
                    let actual = plan.fixed_kv_budget()?;
                    ensure!(
                        actual <= ceiling,
                        "Inkling KV allocation {actual} exceeds KV budget {ceiling} by {} bytes",
                        actual.saturating_sub(ceiling)
                    );
                }
                Ok(())
            };
            let build = |projector, rows, drafter, capacity, slots| -> Result<Plan> {
                let mut plan = Plan::public_from_bank(
                    preflight.bank,
                    capacity,
                    slots,
                    live.page,
                    request.queue,
                    projector,
                    rows,
                )?;
                if has_glp {
                    plan.add_glp()?;
                }
                if let Some(resources) = drafter {
                    plan.add_drafter(resources)?;
                }
                Ok(plan)
            };
            let fit_rows = |projector, rows, drafter| -> Result<(Plan, Option<String>)> {
                let build = |capacity, slots| build(projector, rows, drafter, capacity, slots);
                let requested = build(request.capacity, request.slots)?;
                let constraint = match check(&requested) {
                    Ok(()) => return Ok((requested, None)),
                    Err(error) => error.to_string(),
                };
                // Keep the highest preferred concurrency that can provide at
                // least 128K per slot, before considering longer contexts at
                // fewer slots. Explicit dimensions are never changed.
                let mut selected_slots = minimum_slots;
                for slots in (minimum_slots..=request.slots).rev() {
                    if priority == request.capacity && slots == request.slots {
                        continue; // The requested shape was already checked.
                    }
                    let candidate = build(priority, slots)?;
                    if check(&candidate).is_ok() {
                        if priority == request.capacity {
                            return Ok((candidate, Some(constraint)));
                        }
                        selected_slots = slots;
                        break;
                    }
                }
                if selected_slots != request.slots {
                    let full = build(request.capacity, selected_slots)?;
                    if check(&full).is_ok() {
                        return Ok((full, Some(constraint)));
                    }
                }
                // Only an implicit context can shrink. This also supplies the
                // actual byte shortfall if even the usable floor cannot fit.
                let minimum = build(floor, selected_slots)?;
                check(&minimum).with_context(|| {
                    format!("Inkling cannot fit context {floor}, slots {selected_slots}")
                })?;
                let (mut low, mut high) = (floor, request.capacity);
                while low < high {
                    let middle = low + (high - low).div_ceil(2);
                    if check(&build(middle, selected_slots)?).is_ok() {
                        low = middle;
                    } else {
                        high = middle - 1;
                    }
                }
                Ok((build(low / 1024 * 1024, selected_slots)?, Some(constraint)))
            };
            // A wide prompt tile takes memory from the implicit context, but
            // never a slot, nor context below the long-context priority. A
            // smaller machine gets a narrower tile instead of a refusal.
            let fit = |projector| -> Result<(Plan, Option<String>)> {
                if !wide {
                    return fit_rows(projector, None, None);
                }
                let [wider @ .., narrow] = super::Target::WIDE_ROWS;
                let base = fit_rows(projector, Some(narrow), None)?;
                for rows in wider {
                    if rows > super::sequence::Half::BATCH && !tall {
                        continue;
                    }
                    if let Ok(fitted) = fit_rows(projector, Some(rows), None) {
                        if fitted.0.slots == base.0.slots
                            && fitted.0.capacity >= base.0.capacity.min(priority)
                        {
                            return Ok(fitted);
                        }
                    }
                }
                Ok(base)
            };
            let ((mut plan, mut constraint), selected_projector) = match fit(projector) {
                Ok(fitted) => (fitted, projector.is_some()),
                // Retain an automatic projector whenever a usable shape fits.
                // Drop it only before refusing the floor, never after placement.
                Err(error) if automatic_projector && projector.is_some() => {
                    let fitted = fit(None)?;
                    crate::serve::images_line::off(&format!("no room for the projector: {error:#}"));
                    (fitted, false)
                }
                Err(error) => return Err(error),
            };
            // The drafter takes memory by the same rule: it may shorten the
            // implicit context down to the long-context priority, but costs
            // neither a slot nor a plain prompt tile.
            let mut drafter_constraint = None;
            if preflight.drafter.is_some() {
                let projector = projector.filter(|_| selected_projector);
                let (widest, slots) = (plan.widest_rows, plan.slots);
                let shortest = plan.capacity.min(priority);
                // A wider tile gives way to it, down to a plain one.
                let widths = super::Target::WIDE_ROWS.into_iter();
                let widths = widths
                    .filter(|&n| n == widest || (super::Target::PLAIN_ROWS..widest).contains(&n))
                    .map(Some);
                let widths = if plan.reading == Reading::Narrow {
                    vec![None]
                } else {
                    widths.collect::<Vec<_>>()
                };
                for rows in widths {
                    let least = build(projector, rows, preflight.drafter, shortest, slots)?;
                    match check(&least) {
                        Ok(()) => {
                            (plan, constraint) = fit_rows(projector, rows, preflight.drafter)?;
                            drafter_constraint = None;
                            break;
                        }
                        Err(error) => drafter_constraint = Some(error.to_string()),
                    }
                }
            }
            if let Some(reason) = &drafter_constraint {
                ensure!(
                    !preflight.drafter_required,
                    "Inkling required drafter cannot fit: {reason}"
                );
            }
            if plan.reading != Reading::Narrow {
                plan.reading = reading;
                plan.tall = tall;
            }
            let commitment = plan.owners.commitment()?;
            Ok((
                (live, limits, plan, selected_projector, constraint, drafter_constraint),
                commitment,
            ))
        })?;
    let reason = if plan.capacity == request.capacity && plan.slots == request.slots {
        "full requested shape fits"
    } else if request.context_explicit {
        "reduced implicit slots to preserve explicit context"
    } else if plan.slots == request.slots {
        "largest fitting context at preferred concurrency"
    } else if plan.capacity >= priority {
        "reduced implicit slots to preserve long-context priority"
    } else {
        "implicit slots exhausted before shortening context"
    };
    let geometry = PublicGeometry {
        capacity: plan.capacity,
        slots: plan.slots,
        eager_kv_bytes: plan.fixed_kv_budget()?,
        checkpoint_bytes: plan.owners.checkpoints,
        total_bytes: plan.charge,
        host_budget_bytes: limits.host_remaining,
        metal_budget_bytes: limits.working_set_remaining,
        projector: selected_projector,
        projector_dropped: projector.is_some() && !selected_projector,
        drafter_dropped: drafter_constraint.is_some(),
        drafter_constraint,
        reason,
        constraint,
    };
    Ok((
        Lease {
            report: Report {
                schema: "hf2q.inkling2_loop.admission.v1",
                identity: identity.to_owned(),
                // Part of the key of a saved conversation. The wide kernels
                // round differently, so neither route may resume the other's.
                arithmetic: match plan.reading {
                    Reading::Narrow => "inkling2-public-gguf-v3",
                    Reading::Wide => "inkling2-public-gguf-v6-wide",
                    Reading::Tiles => "inkling2-public-gguf-v7-wide-tiles",
                },
                qualified: false,
                swap_warned: Cell::new(false),
                before,
                limits,
                plan,
            },
            reservation,
        },
        geometry,
    ))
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
            arithmetic: super::Target::ARITHMETIC,
            qualified: false,
            swap_warned: Cell::new(false),
            before,
            limits,
            plan,
        },
        reservation,
    })
}
