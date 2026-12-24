//! Earlier states of a conversation that a slot keeps beside its newest one,
//! shared by the Gemma and Qwen SlotAware workers.
//!
//! Agent clients rewrite the last few thousand tokens of a conversation, for
//! example to drop a file read that a newer one replaced. Sliding-window
//! rings and recurrent state cannot go back on their own, so the slot goes on
//! from the deepest saved state before the change. States are taken only
//! where a prompt read stops anyway.

use crate::serve::{dflash2_policy, resident_memory};

/// Earlier states kept per slot, if the memory allows.
const MOST: usize = 4;

/// Earlier states per slot on this Mac: together they take at most a quarter
/// of what the loaded models and the system reserve leave.
pub(super) fn per_slot(state_bytes: usize, slots: usize) -> usize {
    let resident = resident_memory::process().total();
    let host = dflash2_policy::HostFacts::read(None, resident);
    let free = host
        .physical_bytes
        .saturating_sub(resident)
        .saturating_sub(dflash2_policy::MEMORY_RESERVE_BYTES);
    let all_slots = (state_bytes as u64).saturating_mul(slots as u64).max(1);
    let kept = usize::try_from(free / 4 / all_slots).map_or(MOST, |fit| fit.min(MOST));
    tracing::info!(state_bytes, slots, kept, "Earlier conversation states per slot");
    kept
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
