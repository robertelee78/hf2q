//! Requested CPU payload quota for ALL Hybrid anchor captures on a Gemma
//! worker with the full-input checkpoint active. Each worker thread owns its
//! own quota, so the per-worker fit check (`QuotaPlan`) is the whole story:
//! two activated Gemma engines in one process never draw on one budget.
//!
//! The quota also owns the worker's payload pool (host P3): a reserved
//! anchor's ring buffers return to it when the anchor drops, and the next
//! capture overwrites them instead of allocating and page-faulting a fresh
//! ~158 MB per slot per turn. Pooled bytes are bounded by the room the quota
//! leaves (`used + pooled <= limit`), so the worker never holds more CPU
//! payload than its plan already admits as live anchors, and refusal
//! decisions still depend on `used` alone.
use super::{GemmaHybridSlidingLayerAnchor, MultiSeqHybridKvBuffers};
use anyhow::{anyhow, Result};
use std::collections::BTreeMap;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex, MutexGuard, PoisonError,
};

pub const LIMIT: usize = 1536 * 1024 * 1024;
/// Live anchor generations per slot: the published/rollback checkpoint plus
/// the new capture constructed before the old one drops. Every capture site
/// replaces (never accumulates) the slot's anchor.
pub const GENERATIONS_PER_SLOT: usize = 2;
thread_local! {
    /// The calling worker's quota. A `Reservation` keeps its `Arc`, so a
    /// payload dropped on another thread still refunds the owning worker.
    static QUOTA: Arc<Quota> = Arc::new(Quota::new(LIMIT));
}
fn worker_quota() -> Arc<Quota> {
    QUOTA.with(Arc::clone)
}
struct Quota {
    used: AtomicUsize,
    limit: usize,
    pool: Mutex<PayloadPool>,
}
impl Quota {
    fn new(limit: usize) -> Self {
        Self {
            used: AtomicUsize::new(0),
            limit,
            pool: Mutex::new(PayloadPool::default()),
        }
    }
    fn lock_pool(&self) -> MutexGuard<'_, PayloadPool> {
        // Every pool mutation completes before it can unwind, so a poisoned
        // pool is still consistent.
        self.pool.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// Free pooled buffers until `used + pooled <= limit` again.
    fn trim_pool(&self) {
        let evicted = {
            let mut pool = self.lock_pool();
            let room = self.limit.saturating_sub(self.used.load(Ordering::Acquire));
            pool.trim(room)
        };
        drop(evicted);
    }
}
/// Recycled anchor payload buffers keyed by exact byte length. Contents are
/// stale; a capture overwrites every byte of a buffer it takes.
#[derive(Default)]
struct PayloadPool {
    by_len: BTreeMap<usize, Vec<Vec<u8>>>,
    bytes: usize,
}
impl PayloadPool {
    fn push(&mut self, buf: Vec<u8>) {
        self.bytes += buf.len();
        self.by_len.entry(buf.len()).or_default().push(buf);
    }
    fn take(&mut self, len: usize) -> Option<Vec<u8>> {
        let bucket = self.by_len.get_mut(&len)?;
        let buf = bucket.pop()?;
        if bucket.is_empty() {
            self.by_len.remove(&len);
        }
        self.bytes -= buf.len();
        Some(buf)
    }
    /// Evict largest buffers first until at most `room` bytes stay pooled.
    /// The caller frees the returned buffers outside the lock.
    fn trim(&mut self, room: usize) -> Vec<Vec<u8>> {
        let mut evicted = Vec::new();
        while self.bytes > room {
            let Some(mut bucket) = self.by_len.last_entry() else {
                break;
            };
            let Some(buf) = bucket.get_mut().pop() else {
                bucket.remove();
                continue;
            };
            if bucket.get().is_empty() {
                bucket.remove();
            }
            self.bytes -= buf.len();
            evicted.push(buf);
        }
        evicted
    }
}
#[derive(Debug, thiserror::Error)]
#[error("Gemma CPU anchor reservation refused: requested={requested} used={used} limit={limit}")]
pub struct ReservationError {
    requested: usize,
    used: usize,
    limit: usize,
}
pub struct Reservation {
    quota: Arc<Quota>,
    bytes: usize,
}
impl Drop for Reservation {
    fn drop(&mut self) {
        self.quota.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}
impl Reservation {
    /// A pooled payload buffer of exactly `len` bytes, if the worker has one.
    pub(super) fn take_payload(&self, len: usize) -> Option<Vec<u8>> {
        self.quota.lock_pool().take(len)
    }
    /// Offer one payload buffer of the anchor this lease pays for, while the
    /// lease is still held (before its refund). The pool keeps it only if
    /// `pooled` still fits the room left once this lease is refunded;
    /// otherwise the buffer is freed here.
    pub(super) fn recycle_payload(&self, buf: Vec<u8>) {
        let rejected = {
            let mut pool = self.quota.lock_pool();
            let others = self
                .quota
                .used
                .load(Ordering::Acquire)
                .saturating_sub(self.bytes);
            let room = self.quota.limit.saturating_sub(others);
            let fits = pool
                .bytes
                .checked_add(buf.len())
                .is_some_and(|pooled| pooled <= room);
            if fits && !buf.is_empty() {
                pool.push(buf);
                None
            } else {
                Some(buf)
            }
        };
        drop(rejected);
    }
}
fn acquire(quota: &Arc<Quota>, bytes: usize) -> Result<Reservation> {
    let mut used = quota.used.load(Ordering::Acquire);
    loop {
        let Some(next) = used.checked_add(bytes).filter(|next| *next <= quota.limit) else {
            return Err(ReservationError {
                requested: bytes,
                used,
                limit: quota.limit,
            }
            .into());
        };
        match quota
            .used
            .compare_exchange_weak(used, next, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                let reservation = Reservation {
                    quota: Arc::clone(quota),
                    bytes,
                };
                // The new lease shrinks the pool's room; free the excess
                // before the capture allocates anything.
                quota.trim_pool();
                return Ok(reservation);
            }
            Err(actual) => used = actual,
        }
    }
}
fn add(total: &mut usize, bytes: usize) -> Result<()> {
    *total = total
        .checked_add(bytes)
        .ok_or_else(|| anyhow!("Gemma anchor requested-byte overflow"))?;
    Ok(())
}
/// Worst-case requested bytes for every slot at two generations, computed
/// from the actual provisioned Hybrid scaffold before serving starts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuotaPlan {
    pub per_slot_bytes: usize,
    pub slots: usize,
    pub total_bytes: Option<usize>,
    pub limit: usize,
}
impl QuotaPlan {
    pub fn new(per_slot_bytes: usize, slots: usize, limit: usize) -> Self {
        Self {
            per_slot_bytes,
            slots,
            total_bytes: per_slot_bytes
                .checked_mul(GENERATIONS_PER_SLOT)
                .and_then(|bytes| bytes.checked_mul(slots)),
            limit,
        }
    }
    /// No in-domain capture can be refused when every slot holds its maximum
    /// generations at the longest admissible prompt ledger.
    pub fn fits(&self) -> bool {
        self.slots > 0 && self.total_bytes.is_some_and(|total| total <= self.limit)
    }
}
pub fn quota_plan(
    scaffold: &[MultiSeqHybridKvBuffers],
    max_prompt_len: usize,
) -> Result<QuotaPlan> {
    let slots = scaffold
        .first()
        .map(|layer| layer.n_seqs as usize)
        .ok_or_else(|| anyhow!("Gemma anchor quota plan needs a Hybrid scaffold"))?;
    let mut per_slot_bytes = 0;
    for slot in 0..slots {
        per_slot_bytes = per_slot_bytes.max(requested_bytes(scaffold, slot, max_prompt_len)?);
    }
    Ok(QuotaPlan::new(per_slot_bytes, slots, LIMIT))
}
fn requested_bytes(
    scaffold: &[MultiSeqHybridKvBuffers],
    slot: usize,
    prompt_len: usize,
) -> Result<usize> {
    let mut bytes = prompt_len
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| anyhow!("Gemma anchor token-ledger byte overflow"))?;
    add(
        &mut bytes,
        scaffold
            .len()
            .checked_mul(std::mem::size_of::<Option<GemmaHybridSlidingLayerAnchor>>())
            .ok_or_else(|| anyhow!("Gemma anchor layer metadata overflow"))?,
    )?;
    for layer in scaffold {
        let n = layer.n_seqs as usize;
        anyhow::ensure!(n > 0 && slot < n, "Gemma anchor budget invalid slot/count");
        if !layer.is_sliding {
            continue;
        }
        for buffer in [&layer.k, &layer.v_packed]
            .into_iter()
            .chain((layer.v_norms.byte_len() != 4).then_some(&layer.v_norms))
            .chain(layer.bf16_xlen_k.as_ref())
            .chain(layer.bf16_xlen_v.as_ref())
        {
            anyhow::ensure!(
                buffer.byte_len() % n == 0,
                "Gemma anchor budget indivisible slot bytes"
            );
            add(&mut bytes, buffer.byte_len() / n)?;
        }
    }
    add(
        &mut bytes,
        std::mem::size_of::<super::GemmaHybridSlotAnchor>(),
    )?;
    add(
        &mut bytes,
        std::mem::size_of::<Vec<u32>>() + std::mem::size_of::<Option<[u8; 32]>>(),
    )?;
    Ok(bytes)
}
pub(super) fn reserve(
    scaffold: &[MultiSeqHybridKvBuffers],
    slot: usize,
    prompt_len: usize,
) -> Result<Option<Reservation>> {
    if !crate::debug::investigation_env::gemma_full_input::worker_active() {
        return Ok(None);
    }
    acquire(
        &worker_quota(),
        requested_bytes(scaffold, slot, prompt_len)?,
    )
    .map(Some)
}
/// Whether captures of `requested` bytes each, reserved one after another on
/// top of `used`, all fit `limit`. Releases are not credited, so a `true`
/// holds for every release order (a joint cohort that frees every lane's old
/// anchor first, or serial admission that frees one before each capture).
pub fn serial_captures_fit(
    used: usize,
    limit: usize,
    requested: impl IntoIterator<Item = usize>,
) -> bool {
    requested
        .into_iter()
        .try_fold(used, |total, bytes| total.checked_add(bytes).filter(|t| *t <= limit))
        .is_some()
}
/// The ADR-063 Q4-GEMMA-COLD anchor pre-check: would this worker accept the
/// stable-boundary captures at `prompt_lens` (physical boundaries, FIFO), on
/// whichever slots they land, without any release? Always true while the
/// full-input quota is inactive (captures reserve nothing then).
pub fn boundary_captures_fit(
    scaffold: &[MultiSeqHybridKvBuffers],
    prompt_lens: impl IntoIterator<Item = usize>,
) -> Result<bool> {
    if !crate::debug::investigation_env::gemma_full_input::worker_active() {
        return Ok(true);
    }
    let slots = scaffold
        .first()
        .map(|layer| layer.n_seqs as usize)
        .ok_or_else(|| anyhow!("Gemma anchor pre-check needs a Hybrid scaffold"))?;
    let mut requested = Vec::new();
    for prompt_len in prompt_lens {
        let mut bytes = 0;
        for slot in 0..slots {
            bytes = bytes.max(requested_bytes(scaffold, slot, prompt_len)?);
        }
        requested.push(bytes);
    }
    let quota = worker_quota();
    Ok(serial_captures_fit(
        quota.used.load(Ordering::Acquire),
        quota.limit,
        requested,
    ))
}
