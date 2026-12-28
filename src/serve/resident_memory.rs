//! What the engines of this process have committed of the host's memory, and
//! how a load is admitted against it.
//!
//! # The bounds of an admission
//!
//! A load that selects memory-carrying routes (a DFlash2 drafter, prepared
//! planes, retained scratch) may take them only within
//! (`dflash2_policy::memory_verdict`):
//!
//! ```text
//! present = available now - charged engines - model file - KV budget - reserve
//! budget  = physical      - charged engines - model file - KV budget - reserve
//! ```
//!
//! and it takes the smaller. *Charged engines* is every commitment in this
//! ledger: an engine's whole claim (model file, KV budget, drafter, planes,
//! scratch), allocated or not. *Available now* is what the host reports
//! free, inactive or purgeable at the decision.
//!
//! Canonical main experts have disjoint ownership phases: raw+prepared before
//! KV/drafter/cache provisioning, then source-free weights with boot KV/drafter
//! load, then weights with the unchanged KV promise and execution scratch.
//! Admission reserves their maximum. Only checked producer completion and
//! source-registration retirement let `promote_canonical` replace that startup
//! charge with the actual retained bound. The file floor, other weights and MTP
//! are never credited away; kernel page reclamation is still governed by the
//! unchanged host-present bound below.
//!
//! Why every term is in the present bound. What is available now is still
//! owed, later, to everything that has been promised memory and has not
//! taken it: the incoming model's file and its KV budget, and the part of
//! each charged engine's commitment that it has not allocated yet (a KV
//! cache it has not filled, planes it prepares on first use, scratch).
//! Scheduler admission later honors those promises without asking the host
//! again, so the load must leave room for all of them now. The ledger knows
//! what each engine was promised, not how much of it the engine has
//! materialized, so the whole of every commitment is subtracted. The part an
//! engine has already allocated is then counted twice (it is also missing
//! from what is available), which errs on the safe side and by at most the
//! engines' resident size; no estimate of that size is attempted.
//!
//! What is available now also excludes, by itself, everything anybody holds
//! at the decision whatever the ledger says: memory of a torn-down engine
//! that the kernel has not reclaimed yet, buffers a command still running
//! holds, the allocator's cache, and every other process. On an idle host
//! the two bounds are equal; otherwise the present bound is the smaller, so
//! other programs' memory lowers what a load may take. The budget remains as
//! the bound that does not depend on a reading. Neither covers another
//! process that grows after the decision; the reserve is the only margin for
//! that.
//!
//! # Why an admission cannot race
//!
//! - **Against another admission.** The decision and its reservation are
//!   one transaction ([`Ledger::admit`]): the commitment is reserved only if
//!   the charged total has not grown since the decision read it, else the
//!   decision is made again. Two loads, through one pool or through
//!   independent ones, are never both decided against the same total. The
//!   later of two loads sees the earlier one charged in full from the
//!   moment it was admitted, before it has allocated anything.
//! - **Against a teardown.** A reservation stays charged until its engine's
//!   teardown has completed, so a decision that overlaps a teardown counts
//!   the engine in full. An admission also waits for every teardown that is
//!   in progress before it decides ([`TeardownMarker`]), so that it reads
//!   the host's available memory after the engine has let go and not in the
//!   middle. A teardown that does not end does not block loads for good: the
//!   wait is bounded, and the engine stays charged.
//! - **Against a running engine that allocates.** Those allocations are
//!   inside the engine's charge, and the whole charge is withheld from both
//!   bounds before the engine makes them.
//!
//! # Who releases a reservation
//!
//! A reservation is owned by whoever owns the model's buffers. While a load
//! is in progress that is the loading thread; `Engine::spawn*` then gives it
//! to the worker thread with the model, and it is released by the worker's
//! teardown alone (`WorkerTeardown` in `serve::api::engine_supervisor`):
//! after the model is dropped, the thread's GPU caches are dropped, the
//! thread has terminated and every queue the model's threads encoded on is
//! settled (`inference::device_settle`). Dropping the last `Engine` handle
//! does not release it: an evicted engine whose worker is still tearing
//! down, or is wedged inside Metal, still holds its memory and is still
//! charged, and a teardown that fails leaves it charged for good
//! ([`Reservation::strand`]). The loading thread keeps a claim of its own
//! ([`LoadingClaim`]) until it has given back what it held for the model:
//! the commitment leaves the ledger only when the worker's teardown and the
//! loading thread's cleanup have both succeeded, in whichever order they
//! end. An entry that has left the ledger is never put back.
//!
//! The kernel returns the pages of released buffers on its own, some time
//! after user space has let go. The ledger does not claim to know when: the
//! present bound is what keeps those bytes from being handed out, because
//! they are not in what the host reports available.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::Duration;

/// What one engine holds resident, by component.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Commitment {
    /// The GGUF's weights.
    pub(crate) model_file_bytes: u64,
    /// The configured aggregate KV budget; zero when none is configured.
    pub(crate) kv_budget_bytes: u64,
    /// The DFlash2 drafter checkpoint.
    pub(crate) drafter_bytes: u64,
    /// Prepared planes of the fast routes.
    pub(crate) plane_bytes: u64,
    /// Scratch the fast routes retain between steps.
    pub(crate) scratch_bytes: u64,
    /// Header-bound phase plan; replaced only by checked source-free promotion.
    pub(crate) canonical: CanonicalCommitment,
}

/// Main expert conversion is disjoint from KV/drafter/cache materialization.
/// These are allocation ownership bounds, not a claim of physical reclamation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct CanonicalCommitment {
    pub(crate) raw_bytes: u64,
    pub(crate) prepared_bytes: u64,
    /// Header upper bound retained for startup diagnostics after promotion.
    pub(crate) startup_prepared_bytes: u64,
    /// Main expert planes already included in `Commitment::plane_bytes`.
    pub(crate) routed_prepared_bytes: u64,
    pub(crate) boot_kv_bytes: u64,
    pub(crate) drafter_load_bytes: u64,
    pub(crate) drafter_run_bytes: u64,
}

impl Commitment {
    /// Peak of the disjoint raw preparation and source-free retained phases.
    pub(crate) fn total(&self) -> u64 {
        if self.canonical.startup_prepared_bytes == 0 {
            return self.raw_total();
        }
        self.startup_total().max(self.retained_total())
    }

    fn raw_total(&self) -> u64 {
        [
            self.model_file_bytes,
            self.kv_budget_bytes,
            self.drafter_bytes,
            self.plane_bytes,
            self.scratch_bytes,
        ]
        .into_iter()
        .fold(0, u64::saturating_add)
    }

    pub(crate) fn startup_total(&self) -> u64 {
        self.model_file_bytes.saturating_add(self.canonical.startup_prepared_bytes)
    }

    pub(crate) fn retained_total(&self) -> u64 {
        let canonical = self.canonical;
        if canonical.startup_prepared_bytes == 0 {
            return self.raw_total();
        }
        // Retire only the converted source allocation. Preserve the file
        // floor and all non-main products, including the separate MTP domain.
        let weights = self.model_file_bytes.max(
            self.model_file_bytes.saturating_sub(canonical.raw_bytes)
                .saturating_add(canonical.prepared_bytes),
        );
        let other_planes = self.plane_bytes.saturating_sub(canonical.routed_prepared_bytes);
        let load = canonical.boot_kv_bytes.saturating_add(canonical.drafter_load_bytes);
        let run = self.kv_budget_bytes.max(canonical.boot_kv_bytes).saturating_add(self.scratch_bytes)
            .saturating_add(canonical.drafter_run_bytes);
        weights.saturating_add(other_planes).saturating_add(load.max(run))
    }
}

struct Entry {
    /// The model the engine was loaded from, for diagnostics.
    model: PathBuf,
    commitment: Commitment,
    /// Earlier conversation states the engine may keep beside its commitment.
    earlier_state_bytes: u64,
    /// No retained-state credit until the producer has completed and its
    /// source registrations have actually been retired.
    canonical_promoted: bool,
    /// The thread that owns the model has begun to tear it down.
    tearing_down: bool,
    /// The reservation's owner has let go of it.
    owner_released: bool,
    /// The loading thread has not said yet whether it could give back what
    /// it held for the model ([`LoadingClaim`]).
    loading_claim: bool,
    /// The commitment is never released: a teardown or a loading cleanup
    /// failed.
    stranded: bool,
}

impl Entry {
    fn charged_bytes(&self) -> u64 {
        let committed = if self.canonical_promoted {
            self.commitment.retained_total()
        } else {
            self.commitment.total()
        };
        committed.saturating_add(self.earlier_state_bytes)
    }
}

#[derive(Default)]
struct Entries {
    next_id: u64,
    reserved: BTreeMap<u64, Entry>,
    /// Reservations whose teardown is in progress.
    tearing_down: usize,
}

impl Entries {
    fn total(&self) -> u64 {
        self.reserved
            .values()
            .map(Entry::charged_bytes)
            .fold(0, u64::saturating_add)
    }

    fn insert(&mut self, model: &Path, commitment: Commitment) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.reserved.insert(
            id,
            Entry {
                model: model.to_path_buf(),
                commitment,
                earlier_state_bytes: 0,
                canonical_promoted: false,
                tearing_down: false,
                owner_released: false,
                loading_claim: false,
                stranded: false,
            },
        );
        id
    }

    /// The teardown of `id`, if one was in progress, is over. Returns
    /// whether one was.
    fn end_teardown(&mut self, id: u64) -> bool {
        let was_tearing_down = self
            .reserved
            .get_mut(&id)
            .is_some_and(|entry| std::mem::take(&mut entry.tearing_down));
        if was_tearing_down {
            self.tearing_down -= 1;
        }
        was_tearing_down
    }

    /// Remove the entry of `id` if everyone who held it has let go of it
    /// cleanly: its owner released it, the loading thread has concluded, and
    /// neither stranded it. An entry is removed here and nowhere else, and a
    /// removed entry is never put back.
    fn release_if_unheld(&mut self, id: u64) {
        let unheld = self
            .reserved
            .get(&id)
            .is_some_and(|entry| entry.owner_released && !entry.loading_claim && !entry.stranded);
        if unheld {
            self.reserved.remove(&id);
        }
    }

    /// Strand the entry of `id` and say so.
    fn strand(&mut self, id: u64, reason: &str) {
        let Some(entry) = self.reserved.get_mut(&id) else {
            return;
        };
        if !std::mem::replace(&mut entry.stranded, true) {
            tracing::error!(
                model = %entry.model.display(),
                bytes = entry.charged_bytes(),
                reason,
                "engine memory stays reserved until the process restarts"
            );
        }
    }
}

/// How long an admission waits for teardowns in progress before it decides
/// with their engines still charged.
const ADMISSION_TEARDOWN_WAIT: Duration = Duration::from_secs(30);

/// The commitments of the engines of this process.
pub(crate) struct Ledger {
    entries: Mutex<Entries>,
    teardown_ended: Condvar,
    teardown_wait: Duration,
}

impl Ledger {
    pub(crate) fn new() -> Arc<Self> {
        Self::with_teardown_wait(ADMISSION_TEARDOWN_WAIT)
    }

    /// A ledger whose admissions wait at most `teardown_wait` for teardowns
    /// in progress.
    pub(crate) fn with_teardown_wait(teardown_wait: Duration) -> Arc<Self> {
        Arc::new(Self {
            entries: Mutex::default(),
            teardown_ended: Condvar::new(),
            teardown_wait,
        })
    }

    fn entries(&self) -> std::sync::MutexGuard<'_, Entries> {
        // The guarded state is plain bookkeeping, valid after any panic.
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Sum of every reservation's commitment.
    pub(crate) fn total(&self) -> u64 {
        self.entries().total()
    }

    /// Wait for the teardowns in progress to end, for at most the ledger's
    /// bound, and return the charged total.
    fn total_after_teardowns(&self, model: &Path) -> u64 {
        let entries = self.entries();
        if entries.tearing_down > 0 {
            tracing::info!(
                model = %model.display(),
                teardowns = entries.tearing_down,
                "load waits for engine teardowns in progress"
            );
        }
        let (entries, waited) = self
            .teardown_ended
            .wait_timeout_while(entries, self.teardown_wait, |entries| {
                entries.tearing_down > 0
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if waited.timed_out() {
            tracing::warn!(
                model = %model.display(),
                teardowns = entries.tearing_down,
                waited_s = self.teardown_wait.as_secs(),
                "engine teardowns did not end; the load is decided with their engines charged"
            );
        }
        entries.total()
    }

    /// Decide a load against what is charged and reserve what it decided,
    /// as one transaction, after the teardowns in progress have ended.
    ///
    /// `decide` receives the charged total and returns its decision with
    /// the commitment that decision needs. The commitment is reserved only
    /// if the charged total has not grown since `decide` read it; if
    /// another load reserved in between, `decide` runs again against the new
    /// total. A total that shrank leaves the decision valid, only more
    /// cautious than it had to be. `decide` runs without the ledger locked,
    /// so a slow decision (one that downloads a drafter) blocks no other
    /// load and no release.
    pub(crate) fn admit<T, E>(
        self: &Arc<Self>,
        model: &Path,
        mut decide: impl FnMut(u64) -> Result<(T, Commitment), E>,
    ) -> Result<(T, Reservation), E> {
        let mut resident = self.total_after_teardowns(model);
        loop {
            let (decision, commitment) = decide(resident)?;
            let mut entries = self.entries();
            let now = entries.total();
            if now <= resident {
                let id = entries.insert(model, commitment);
                drop(entries);
                return Ok((
                    decision,
                    Reservation {
                        ledger: Arc::clone(self),
                        id,
                    },
                ));
            }
            resident = now;
        }
    }

}

/// One engine's commitment; released when dropped.
pub(crate) struct Reservation {
    ledger: Arc<Ledger>,
    id: u64,
}

impl Reservation {
    /// What the thread that owns the engine's model uses to say that its
    /// teardown has begun.
    pub(crate) fn teardown_marker(&self) -> TeardownMarker {
        TeardownMarker {
            ledger: Arc::clone(&self.ledger),
            id: self.id,
        }
    }

    /// The loading thread's own claim on the commitment, taken before the
    /// reservation can move on with the model. While it is outstanding the
    /// commitment stays charged, whoever else lets go of it.
    pub(crate) fn loading_claim(&self) -> LoadingClaim {
        if let Some(entry) = self.ledger.entries().reserved.get_mut(&self.id) {
            entry.loading_claim = true;
        }
        LoadingClaim {
            ledger: Arc::clone(&self.ledger),
            id: self.id,
            concluded: false,
        }
    }

    /// Recheck an active loading claim and atomically preserve or grow its
    /// complete promise, excluding only this reservation from the charged sum.
    ///
    /// `decide` runs under the ledger lock. It may only take a cheap actual-device
    /// and physical-memory snapshot and perform checked resource arithmetic:
    /// no model, disk, network or other slow work, and no reentry into the ledger.
    /// Errors leave the promise unchanged; only canonical promotion may grant credit.
    pub(crate) fn revalidate_loading_commitment(
        &self,
        decide: impl FnOnce(u64, Commitment) -> anyhow::Result<Commitment>,
    ) -> anyhow::Result<Commitment> {
        let mut entries = self.ledger.entries();
        let entry = entries.reserved.get(&self.id)
            .ok_or_else(|| anyhow::anyhow!("loading reservation no longer exists"))?;
        anyhow::ensure!(
            entry.loading_claim
                && !entry.stranded
                && !entry.owner_released
                && !entry.tearing_down
                && !entry.canonical_promoted,
            "loading reservation is not owned by an active unpromoted load"
        );
        let current = entry.commitment;
        let other_bytes = entries.reserved.iter()
            .filter(|(id, _)| **id != self.id)
            .try_fold(0_u64, |total, (_, entry)| {
                total.checked_add(entry.charged_bytes())
                    .ok_or_else(|| anyhow::anyhow!("other resident commitments overflow"))
            })?;
        let commitment = decide(other_bytes, current)?;
        anyhow::ensure!(
            commitment.model_file_bytes >= current.model_file_bytes
                && commitment.kv_budget_bytes >= current.kv_budget_bytes
                && commitment.drafter_bytes >= current.drafter_bytes
                && commitment.plane_bytes >= current.plane_bytes
                && commitment.scratch_bytes >= current.scratch_bytes,
            "loading revalidation cannot reduce a committed component"
        );
        anyhow::ensure!(
            commitment.canonical == current.canonical,
            "loading revalidation cannot change the canonical phase plan"
        );
        entries.reserved.get_mut(&self.id)
            .expect("the ledger lock retains the active loading reservation")
            .commitment = commitment;
        Ok(commitment)
    }

    /// Charge the engine for the earlier conversation states it may keep:
    /// `bytes` of the total charged so far, with no load admitted in between.
    pub(crate) fn add_earlier_states(&self, bytes: impl FnOnce(u64) -> u64) -> u64 {
        let mut entries = self.ledger.entries();
        let bytes = bytes(entries.total());
        if let Some(entry) = entries.reserved.get_mut(&self.id) {
            entry.earlier_state_bytes = bytes;
        }
        bytes
    }

    /// Accept only the completed producer's actual metadata, before KV,
    /// drafter or GPU-cache provisioning. A mismatch leaves the full startup
    /// charge intact; callers fail the load rather than borrowing early credit.
    pub(crate) fn promote_canonical(
        &self,
        raw_bytes: u64,
        prepared_bytes: u64,
    ) -> anyhow::Result<Commitment> {
        let mut entries = self.ledger.entries();
        let entry = entries.reserved.get_mut(&self.id)
            .ok_or_else(|| anyhow::anyhow!("canonical reservation no longer exists"))?;
        anyhow::ensure!(
            !entry.stranded && !entry.owner_released && !entry.tearing_down,
            "canonical reservation is not owned by an active load"
        );
        anyhow::ensure!(!entry.canonical_promoted, "canonical reservation already promoted");
        let planned = entry.commitment;
        let expected = planned.canonical;
        anyhow::ensure!(
            raw_bytes <= expected.raw_bytes
                && prepared_bytes <= expected.prepared_bytes
                && prepared_bytes >= raw_bytes
                && prepared_bytes - raw_bytes
                    <= expected.prepared_bytes.saturating_sub(expected.raw_bytes)
                && (raw_bytes != 0 || prepared_bytes == 0),
            "completed canonical expert bytes exceed the admitted header bound"
        );
        let mut completed = planned;
        completed.canonical.raw_bytes = raw_bytes;
        completed.canonical.prepared_bytes = prepared_bytes;
        anyhow::ensure!(
            completed.retained_total() <= planned.total(),
            "completed canonical retained ownership exceeds the startup reservation"
        );
        entry.commitment = completed;
        entry.canonical_promoted = true;
        Ok(completed)
    }

    /// Keep the commitment charged for the rest of the process: the teardown
    /// of the engine it stands for failed, so its memory cannot be taken to
    /// be free. `reason` is logged with the model.
    pub(crate) fn strand(self, reason: &str) {
        self.ledger.entries().strand(self.id, reason);
        // Dropping it ends the teardown; a stranded entry is not removed.
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut entries = self.ledger.entries();
        let ended = entries.end_teardown(self.id);
        if let Some(entry) = entries.reserved.get_mut(&self.id) {
            entry.owner_released = true;
        }
        entries.release_if_unheld(self.id);
        drop(entries);
        if ended {
            self.ledger.teardown_ended.notify_all();
        }
    }
}

impl std::fmt::Debug for Reservation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Reservation")
            .field("id", &self.id)
            .finish()
    }
}

/// The loading thread's claim on an engine's commitment
/// ([`Reservation::loading_claim`]).
///
/// The loading thread held the model while it loaded and provisioned it, and
/// may still hold memory for it (a GPU cache it primed, a queue it encoded
/// on) after the reservation has moved on to the worker with the model.
/// The worker can be torn down before the loading thread has cleaned up: a
/// warmup that fails joins the worker's teardown first. So the commitment is
/// released only when both have let go cleanly, in either order, and the
/// entry stays in the ledger, charged, until then.
pub(crate) struct LoadingClaim {
    ledger: Arc<Ledger>,
    id: u64,
    concluded: bool,
}

impl LoadingClaim {
    /// The loading thread is done with the model. `settled` says whether it
    /// could give back what it held for it; if it could not, the commitment
    /// is stranded.
    pub(crate) fn conclude(mut self, settled: anyhow::Result<()>) {
        self.finish(settled);
    }

    fn finish(&mut self, settled: anyhow::Result<()>) {
        if std::mem::replace(&mut self.concluded, true) {
            return;
        }
        let mut entries = self.ledger.entries();
        if let Err(error) = settled {
            entries.strand(
                self.id,
                &format!(
                    "the loading thread could not give back what it held for the model: \
                     {error:#}"
                ),
            );
        }
        if let Some(entry) = entries.reserved.get_mut(&self.id) {
            entry.loading_claim = false;
        }
        entries.release_if_unheld(self.id);
    }
}

impl Drop for LoadingClaim {
    fn drop(&mut self) {
        // A loading thread that ends without concluding (it panicked) has
        // not shown that it gave anything back.
        self.finish(Err(anyhow::anyhow!(
            "the loading thread ended without concluding the load"
        )));
    }
}

/// What the loading thread does with an engine's commitment once the load
/// has ended, given whether the thread could give back what it held for the
/// model itself (`settled`).
///
/// `reservation` is still here when the load failed before a worker owned
/// the model; the model is dropped, and the reservation is released with the
/// claim. When the reservation has moved on with the model, the worker
/// releases it in its own time, before or after this. In both cases the
/// commitment leaves the ledger only once the reservation is released and
/// the claim has concluded with `Ok`.
pub(crate) fn conclude_load(
    reservation: Option<Reservation>,
    claim: LoadingClaim,
    settled: anyhow::Result<()>,
) {
    claim.conclude(settled);
    drop(reservation);
}

/// Marks the start of an engine's teardown. From [`Self::begin`] until the
/// reservation is released or stranded, new admissions wait
/// ([`Ledger::admit`]).
pub(crate) struct TeardownMarker {
    ledger: Arc<Ledger>,
    id: u64,
}

impl TeardownMarker {
    /// The thread that owns the model has stopped serving and is giving the
    /// model's memory back.
    pub(crate) fn begin(self) {
        let mut entries = self.ledger.entries();
        if let Some(entry) = entries.reserved.get_mut(&self.id) {
            if !std::mem::replace(&mut entry.tearing_down, true) {
                entries.tearing_down += 1;
            }
        }
    }
}

/// The process's physical footprint: what the kernel charges the process
/// for, GPU buffers included.
pub(crate) fn process_footprint_bytes() -> anyhow::Result<u64> {
    // SAFETY: `rusage_info_v4` is plain data, and `proc_pid_rusage` fills
    // the buffer of the flavor it is asked for.
    let mut info = unsafe { std::mem::zeroed::<libc::rusage_info_v4>() };
    let rc = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            (&mut info as *mut libc::rusage_info_v4).cast(),
        )
    };
    anyhow::ensure!(
        rc == 0,
        "proc_pid_rusage failed: {}",
        std::io::Error::last_os_error()
    );
    Ok(info.ri_phys_footprint)
}

/// How often the footprint is read while the kernel reclaims.
const RECLAIM_POLL: Duration = Duration::from_millis(5);
/// The footprint counts as quiet when it has not fallen for this many polls
/// in a row (100 ms).
const RECLAIM_QUIET_POLLS: u32 = 20;
/// A fall smaller than this between the start of a quiet stretch and a poll
/// is not a reclaim in progress.
const RECLAIM_TOLERANCE_BYTES: u64 = 64 << 20;
/// Polls after which the wait gives up (10 s).
const RECLAIM_LIMIT_POLLS: u32 = 2_000;

/// Give the kernel time to return the memory of buffers this process
/// released, before the loads that waited for a teardown read what the host
/// has available.
///
/// Releasing a Metal buffer is not the end of it: the kernel reclaims the
/// pages afterwards, on its own, and gives no handle to wait on. Measured on
/// the Qwen3.6 gate artifact, 15 to 28 GiB of a 40 GiB engine were still
/// charged to the process when every thread of the engine had terminated
/// and its queues were settled, and were gone 0.1 to 1 s later. This watches
/// the process footprint until [`RECLAIM_QUIET_POLLS`] consecutive polls are
/// none more than [`RECLAIM_TOLERANCE_BYTES`] below the first of them, and
/// reports whether it saw that within [`RECLAIM_LIMIT_POLLS`] polls.
///
/// It is a courtesy, not a proof, and nothing relies on it for safety. The
/// footprint is the whole process's: it cannot say that one engine's bytes
/// are back. A load that reads the host's available memory too early is
/// admitted to less than it could have had; what keeps it from being
/// admitted to more is the present bound of the admission (module
/// documentation).
pub(crate) fn await_kernel_reclaim() -> anyhow::Result<()> {
    quiet_footprint(process_footprint_bytes, std::thread::sleep)
}

fn quiet_footprint(
    mut footprint: impl FnMut() -> anyhow::Result<u64>,
    mut pause: impl FnMut(Duration),
) -> anyhow::Result<()> {
    let mut reference = footprint()?;
    let mut quiet = 0;
    for _ in 0..RECLAIM_LIMIT_POLLS {
        pause(RECLAIM_POLL);
        let now = footprint()?;
        if now.saturating_add(RECLAIM_TOLERANCE_BYTES) < reference {
            reference = now;
            quiet = 0;
        } else {
            quiet += 1;
            if quiet == RECLAIM_QUIET_POLLS {
                return Ok(());
            }
        }
    }
    anyhow::bail!(
        "the process footprint was still falling after {} s",
        (RECLAIM_POLL * RECLAIM_LIMIT_POLLS).as_secs()
    )
}

static PROCESS: LazyLock<Arc<Ledger>> = LazyLock::new(Ledger::new);

/// The ledger of this process.
pub(crate) fn process() -> &'static Arc<Ledger> {
    &PROCESS
}
