//! Immutable, per-engine publication of worker-owned Qwen pool observations.
//! Never owns a Metal resource and never claims physical bytes or a high-water.
use serde_json::{json, Value};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

const STALE_AFTER: Duration = Duration::from_secs(60);
const EXCLUDED: &[&str] = &[
    "kv_tq_mtp_caches_and_anchors",
    "gpu_cache_output_rings_and_hidden_parents",
    "idmm_scratch",
    "weight_pool",
    "direct_native_allocations",
    "other_worker_tls",
    "other_families",
    "driver_and_allocator_metadata",
];

#[derive(Default)]
pub(super) struct Store {
    owner: Option<ThreadId>,
    sequence: u64,
    status: &'static str,
    last: Option<Capture>,
}
struct Capture {
    sequence: u64,
    at: Instant,
    worker: String,
    slot: usize,
    slot_generation: u64,
    mode: &'static str,
    pool: Value,
}
impl Store {
    pub(super) fn bind(&mut self, owner: ThreadId) -> bool {
        if self.owner.is_some() {
            return false;
        }
        self.owner = Some(owner);
        self.status = "NeverObserved";
        true
    }
    pub(super) fn owns(&self, thread: ThreadId) -> bool {
        self.owner == Some(thread)
    }
    pub(super) fn invalidate(&mut self, reason: &'static str) {
        self.status = reason;
    }
    pub(super) fn publish(
        &mut self,
        owner: ThreadId,
        at: Instant,
        slot: usize,
        generation: u64,
        mode: &'static str,
        pool: Value,
    ) -> bool {
        if !self.owns(owner) {
            return false;
        }
        let Some(sequence) = self.sequence.checked_add(1) else {
            self.status = "SequenceOverflow";
            return false;
        };
        self.sequence = sequence;
        self.last = Some(Capture {
            sequence,
            at,
            worker: format!("{owner:?}"),
            slot,
            slot_generation: generation,
            mode,
            pool,
        });
        self.status = "ObservedAfterSuccessfulRequestDrain";
        true
    }
    pub(super) fn record_result(
        &mut self,
        owner: ThreadId,
        at: Instant,
        slot: usize,
        generation: u64,
        result: Result<(&'static str, Value), String>,
    ) {
        if !self.owns(owner) {
            return;
        }
        match result {
            Ok((mode, pool)) => {
                self.publish(owner, at, slot, generation, mode, pool);
            }
            Err(_) => self.invalidate("NativeCensusUnavailableLastObservationNotCurrent"),
        }
    }
    pub(super) fn view(&self, now: Instant, healthy: bool) -> Value {
        let last = self.last.as_ref().map(|c| {
            let age = now.checked_duration_since(c.at).unwrap_or_default();
            json!({"sequence": c.sequence, "capture_age_ms": age.as_millis(),
                "freshness": if age > STALE_AFTER { "StaleLastObservation" } else { "LastObservation" },
                "worker_thread": c.worker, "slot": c.slot, "slot_generation": c.slot_generation,
                "phase": "successful_request_completion_after_terminal_forward_readback",
                "pools": [{"name":"qwen35_decode_scratch", "mode":c.mode, "capacity":c.pool}]})
        });
        json!({"schema":"hf2q.worker-pool-census.v1", "status": if healthy {
                    if self.owner.is_none() { "WorkerNotRegistered" } else { self.status }
                } else { "WorkerFailedLastObservationNotCurrent" },
            "last_observation":last, "excluded_domains":EXCLUDED,
            "cross_pool_total":"Unavailable:no_cross_pool_identity_proof",
            "physical_residency":"Unavailable", "owners_outside_pool":"Unavailable",
            "lifetime_high_water":"Unavailable"})
    }
}

pub(super) fn unavailable(reason: &str) -> Value {
    json!({"schema":"hf2q.worker-pool-census.v1", "status":reason,
        "last_observation":null, "excluded_domains":EXCLUDED,
        "cross_pool_total":"Unavailable", "physical_residency":"Unavailable",
        "owners_outside_pool":"Unavailable", "lifetime_high_water":"Unavailable"})
}

pub(super) fn project(snapshot: mlx_native::PoolMemorySnapshot) -> Value {
    let count = |n: mlx_native::PoolRootCapacity| json!({"roots":n.roots,"bytes":n.bytes});
    json!({"retained_union":count(snapshot.retained), "free":count(snapshot.free),
        "issued":count(snapshot.issued), "residency_hint":count(snapshot.residency_hint),
        "labels_overlap":snapshot.labels_overlap,
        "units":"complete_metal_object_buffer_length_capacity_bytes",
        "label_totals_are_not_additive":true,
        "physical_residency":"Unavailable", "owners_outside_pool":"Unavailable",
        "lifetime_high_water":"Unavailable"})
}
