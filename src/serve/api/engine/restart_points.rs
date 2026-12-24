//! Earlier states of a conversation that a slot keeps beside its newest one,
//! shared by the Gemma and Qwen SlotAware workers.
//!
//! Agent clients rewrite the last few thousand tokens of a conversation, for
//! example to drop a file read that a newer one replaced. Sliding-window
//! rings and recurrent state cannot go back on their own, so the slot goes on
//! from the deepest saved state before the change. States are taken only
//! where a prompt read stops anyway, and they are the first thing to go when
//! the memory is needed.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use tokio::sync::mpsc::WeakSender;

use super::Request;
use crate::serve::{dflash2_policy, resident_memory};

/// Earlier states kept per slot, if the memory allows.
const MOST: usize = 4;

type Worker = (WeakSender<Request>, Arc<AtomicBool>);
static WORKERS: Mutex<Vec<Worker>> = Mutex::new(Vec::new());
static LOADS: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static DROP_THEM: Arc<AtomicBool> = Arc::default();
}

/// Called on a worker's thread, so that a later load can reach it.
pub(super) fn enter_worker(requests: WeakSender<Request>) {
    let entry = (requests, DROP_THEM.with(Arc::clone));
    WORKERS.lock().unwrap_or_else(PoisonError::into_inner).push(entry);
}

/// Whether a load asked this worker for the memory of its earlier states.
/// The worker clears the request with [`dropped`].
pub(super) fn asked_to_drop() -> bool {
    DROP_THEM.with(|flag| flag.load(Ordering::Acquire))
}

pub(super) fn dropped() {
    DROP_THEM.with(|flag| flag.store(false, Ordering::Release));
}

/// While it lives a model loads, and no worker keeps earlier states.
pub(in crate::serve) struct Load;

impl Load {
    pub(in crate::serve) fn begin() -> Self {
        LOADS.fetch_add(1, Ordering::AcqRel);
        let mut workers = WORKERS.lock().unwrap_or_else(PoisonError::into_inner);
        workers.retain(|(requests, _)| requests.strong_count() > 0);
        let asked = workers.clone();
        drop(workers);
        for (requests, flag) in &asked {
            flag.store(true, Ordering::Release);
            // An idle worker sleeps on its queue; a full queue is no sleep.
            if let Some(requests) = requests.upgrade() {
                let _ = requests.try_send(Request::RoomForLoad);
            }
        }
        // A busy worker looks between two GPU steps.
        let end = Instant::now() + Duration::from_secs(10);
        while Instant::now() < end
            && asked.iter().any(|(requests, flag)| {
                requests.strong_count() > 0 && flag.load(Ordering::Acquire)
            })
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        Self
    }
}

impl Drop for Load {
    fn drop(&mut self) {
        LOADS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Earlier states per slot at this moment: together they take at most a
/// quarter of what the loaded models and the system reserve leave, and none
/// is kept while a model loads or the Mac is short of memory.
pub(super) fn per_slot(state_bytes: usize, slots: usize) -> usize {
    let resident = resident_memory::process().total();
    let host = dflash2_policy::HostFacts::read(None, resident);
    let reserve = dflash2_policy::MEMORY_RESERVE_BYTES;
    if LOADS.load(Ordering::Acquire) > 0 || host.available_bytes < reserve {
        return 0;
    }
    let free = host.physical_bytes.saturating_sub(resident).saturating_sub(reserve);
    let all_slots = (state_bytes as u64).saturating_mul(slots as u64).max(1);
    usize::try_from(free / 4 / all_slots).map_or(MOST, |fit| fit.min(MOST))
}

/// Whether to take a state at `end` while a prompt is read up to `boundary`
/// in blocks of `block` tokens: one, two and four blocks before it.
pub(in crate::serve::api) fn wanted(end: usize, boundary: usize, block: usize) -> bool {
    block > 0 && end < boundary && matches!((boundary - end).div_ceil(block), 1 | 2 | 4)
}

/// Which of the ascending `lengths` to give up. The last one is the newest
/// and stays. Without a state, a change right after it is read again from the
/// state before it: least is lost where that is little beside what follows.
pub(in crate::serve::api) fn least_useful(lengths: &[usize]) -> Option<usize> {
    let (&newest, earlier) = lengths.split_last()?;
    let loss = |i: usize| {
        let before = if i == 0 { 0 } else { earlier[i - 1] };
        earlier[i].saturating_sub(before) as f64 / newest.saturating_sub(earlier[i]).max(1) as f64
    };
    (0..earlier.len()).min_by(|&a, &b| loss(a).total_cmp(&loss(b)))
}
