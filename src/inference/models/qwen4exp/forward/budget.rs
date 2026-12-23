//! Rows of the next window for each lane.
use anyhow::{ensure, Result};

/// Prompt rows of a window that also decodes, so that a long prompt does not
/// hold up the conversations that are being answered.
const MIXED: usize = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Demand {
    /// The last sampled token and the proposals after it.
    Decode(usize),
    Prefill(usize),
}

/// Decode rows first, then the prompt of lane `first`, then the other prompts,
/// shortest first: it is soon out of the way. Prompt rows and proposals never share a window.
pub fn allot(demand: &[Demand], first: Option<usize>, capacity: usize) -> Result<Vec<usize>> {
    let mut rows = vec![0; demand.len()];
    let mut prompts = Vec::new();
    for (lane, &d) in demand.iter().enumerate() {
        if let Demand::Prefill(n) = d {
            ensure!(n != 0, "empty Qwen4 prefill");
            prompts.push((first != Some(lane), n, lane));
        }
    }
    for (row, &d) in rows.iter_mut().zip(demand) {
        if let Demand::Decode(n) = d {
            *row = if prompts.is_empty() { n } else { 1 };
        }
    }
    let decode: usize = rows.iter().sum();
    ensure!(capacity > decode, "Qwen4 window cannot progress every slot");
    let mut left = capacity - decode;
    if decode != 0 {
        left = left.min(MIXED);
    }
    prompts.sort_unstable();
    for (_, n, lane) in prompts {
        rows[lane] = n.min(left);
        left -= rows[lane];
    }
    Ok(rows)
}
