//! Rows of the next window for each lane.
use super::SMALL;
use anyhow::{ensure, Result};

/// Prompt rows that are read at once while others are being answered.
const PIECE: usize = 256;

/// Windows for the answers between two such pieces.
const ANSWERS: usize = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Demand {
    /// The last sampled token and the proposals after it.
    Decode(usize),
    Prefill(usize),
}

/// A row must not depend on what else is running. In a small window it does
/// not, so answers never share one with a long prompt: they take turns.
///
/// `small` counts the small windows since the last large one. In a large one
/// the prompt of lane `first` comes first and then the others, shortest first:
/// it is soon out of the way.
pub fn allot(
    demand: &[Demand],
    first: Option<usize>,
    small: usize,
    capacity: usize,
) -> Result<Vec<usize>> {
    let mut rows = vec![0; demand.len()];
    let mut left = SMALL.min(capacity);
    let mut prompts = Vec::new();
    for (row, &d) in rows.iter_mut().zip(demand) {
        if let Demand::Decode(n) = d {
            ensure!((1..=left).contains(&n), "Qwen4 window cannot progress every slot");
            left -= n;
            *row = n;
        }
    }
    let answers = rows.iter().any(|&n| n != 0);
    for (lane, &d) in demand.iter().enumerate() {
        if let Demand::Prefill(n) = d {
            ensure!(n != 0, "empty Qwen4 prefill");
            if n <= left {
                left -= n;
                rows[lane] = n;
            } else {
                prompts.push((first != Some(lane), n, lane));
            }
        }
    }
    if prompts.is_empty() || small < ANSWERS && rows.iter().any(|&n| n != 0) {
        return Ok(rows);
    }
    rows.fill(0);
    let mut left = if answers { PIECE.min(capacity) } else { capacity };
    prompts.sort_unstable();
    for (_, n, lane) in prompts {
        rows[lane] = n.min(left);
        left -= rows[lane];
    }
    Ok(rows)
}
