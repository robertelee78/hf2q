//! Rows of the next window for each lane.
use anyhow::{ensure, Result};

/// Prompt rows of a window that also decodes, so that a long prompt does not
/// hold up the conversations that are being answered.
const MIXED: usize = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Demand {
    Idle,
    /// The last sampled token and the proposals after it.
    Decode(usize),
    Prefill(usize),
}

/// Decode rows first, then an even share for each prompt. A short prompt
/// leaves the rest of its share to the others. Prompt rows and proposals
/// never share a window.
pub fn allot(demand: &[Demand], capacity: usize) -> Result<[usize; 4]> {
    ensure!((1..=4).contains(&demand.len()), "invalid Qwen4 slot count");
    let mut rows = [0; 4];
    let mut prompts: Vec<(usize, usize)> = Vec::new();
    for (lane, &d) in demand.iter().enumerate() {
        if let Demand::Prefill(n) = d {
            ensure!(n != 0, "empty Qwen4 prefill");
            prompts.push((n, lane));
        }
    }
    for (row, &d) in rows.iter_mut().zip(demand) {
        if let Demand::Decode(n) = d {
            *row = if prompts.is_empty() { n } else { 1 };
        }
    }
    let decode: usize = rows.iter().sum();
    ensure!(
        capacity >= decode + prompts.len(),
        "Qwen4 window cannot progress every active slot"
    );
    let mut left = capacity - decode;
    if decode != 0 {
        left = left.min(MIXED);
    }
    prompts.sort_unstable();
    for (i, &(n, lane)) in prompts.iter().enumerate() {
        rows[lane] = n.min(left / (prompts.len() - i));
        left -= rows[lane];
    }
    Ok(rows)
}
