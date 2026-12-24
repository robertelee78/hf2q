//! Earlier states of a conversation that a slot keeps beside its newest one,
//! shared by the Gemma and Qwen SlotAware workers.
//!
//! Agent clients rewrite the last few thousand tokens of a conversation, for
//! example to drop a file read that a newer one replaced. Sliding-window
//! rings and recurrent state cannot go back on their own, so the slot goes on
//! from the deepest saved state before the change. States are taken only
//! where a prompt read stops anyway.

use std::cell::Cell;

use crate::serve::{dflash2_policy, resident_memory};

/// Earlier states kept per slot, if the memory allows.
const MOST: usize = 4;

/// What a worker's engine reserved: the bytes of one state, and how many
/// states each slot may keep.
#[derive(Clone, Copy)]
pub(super) struct Reserved {
    state_bytes: usize,
    per_slot: usize,
    charged: u64,
}

thread_local! {
    static RESERVED: Cell<Option<Reserved>> = const { Cell::new(None) };
}

/// Together the states take at most a quarter of what the loaded models and
/// the system reserve leave.
fn fitting(state_bytes: usize, slots: usize, host: &dflash2_policy::HostFacts) -> usize {
    let free = host
        .physical_bytes
        .saturating_sub(host.resident_bytes)
        .saturating_sub(dflash2_policy::MEMORY_RESERVE_BYTES);
    let all_slots = (state_bytes as u64).saturating_mul(slots as u64).max(1);
    usize::try_from(free / 4 / all_slots).map_or(MOST, |fit| fit.min(MOST))
}

/// The host, with everything the loaded models hold but `own` bytes.
fn host_without(own: u64) -> dflash2_policy::HostFacts {
    let resident = resident_memory::process().total().saturating_sub(own);
    dflash2_policy::HostFacts::read(None, resident)
}

/// Make the states of a loaded engine part of what it holds, so that later
/// loads are decided with them.
pub(super) fn reserve(
    state_bytes: usize,
    slots: usize,
    memory: Option<&resident_memory::Reservation>,
) -> Reserved {
    let mut per_slot = 0;
    let mut charge = |resident: u64| {
        per_slot = fitting(state_bytes, slots, &dflash2_policy::HostFacts::read(None, resident));
        (state_bytes * slots * per_slot) as u64
    };
    let charged = match memory {
        Some(memory) => memory.add_earlier_states(&mut charge),
        None => {
            charge(resident_memory::process().total());
            0
        }
    };
    tracing::debug!(state_bytes, slots, per_slot, "Earlier conversation states reserved");
    Reserved { state_bytes, per_slot, charged }
}

pub(super) fn enter_worker(reserved: Option<Reserved>) {
    RESERVED.set(reserved);
}

/// Earlier states per slot at this moment; none when the Mac is short of
/// memory. `None` if this worker reserved nothing.
pub(super) fn per_slot(slots: usize) -> Option<usize> {
    let reserved = RESERVED.get()?;
    let host = host_without(reserved.charged);
    Some(if host.available_bytes < dflash2_policy::MEMORY_RESERVE_BYTES {
        0
    } else {
        fitting(reserved.state_bytes, slots, &host).min(reserved.per_slot)
    })
}

/// Whether to take a state at `end` while a prompt is read up to `boundary`
/// in blocks of `block` tokens: one, two and four blocks before it.
pub(in crate::serve::api) fn wanted(end: usize, boundary: usize, block: usize) -> bool {
    block > 0 && end < boundary && matches!((boundary - end).div_ceil(block), 1 | 2 | 4)
}

/// Which of the ascending `lengths` to give up, except those that `stay`. The
/// last one is the newest and stays too. Without a state, a change right after
/// it is read again from the state before it: least is lost where that is
/// little beside what follows.
pub(in crate::serve::api) fn least_useful(
    lengths: &[usize],
    stay: impl Fn(usize) -> bool,
) -> Option<usize> {
    let (&newest, earlier) = lengths.split_last()?;
    let loss = |i: usize| {
        let before = if i == 0 { 0 } else { earlier[i - 1] };
        earlier[i].saturating_sub(before) as f64 / newest.saturating_sub(earlier[i]).max(1) as f64
    };
    (0..earlier.len()).filter(|&i| !stay(i)).min_by(|&a, &b| loss(a).total_cmp(&loss(b)))
}
