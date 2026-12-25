//! Rows of the next window for each lane.
use super::SMALL;
use anyhow::{ensure, Result};

/// Prompt rows that are read at once while others are being answered. On an M5
/// Max, 1,024 rows stopped the answers for up to 0.45 seconds, 512 for 0.27.
const PIECE: usize = 512;

/// Attention answers the rows of a large window in groups of this size, from
/// the lane's first row on, and rounds by group.
pub const GROUP: usize = 4;

/// Windows for the answers between two such pieces.
const ANSWERS: usize = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Demand {
    /// The last sampled token and the proposals after it.
    Decode(usize),
    /// So many rows from this one on.
    Prefill(usize, usize),
}

/// How many of `rows` prompt rows to read at once where `room` fit. The same
/// prompt must not round differently because of what else is running, so a
/// part of it ends at a whole group, and neither the part nor the rest is a
/// small window. 0: not worth a part.
fn part(from: usize, rows: usize, room: usize) -> usize {
    if rows <= room {
        return rows;
    }
    let end = from + room.min(rows.saturating_sub(SMALL + 1));
    let n = (end - end % GROUP).saturating_sub(from);
    if n > SMALL { n } else { 0 }
}

/// In windows of up to `SMALL` rows no row depends on the others, larger ones
/// round differently. An answer must not depend on what else is running, so
/// answers never share a window with a long prompt: they take turns.
///
/// `answered` counts the windows with answers since the last one without. The
/// prompt of lane `first` comes first and then the others, shortest first: it
/// is soon out of the way.
pub fn allot(
    demand: &[Demand],
    first: Option<usize>,
    answered: usize,
    capacity: usize,
) -> Result<Vec<usize>> {
    let mut rows = vec![0; demand.len()];
    let mut prompts = Vec::new();
    let mut answers = Vec::new();
    for (lane, &d) in demand.iter().enumerate() {
        match d {
            Demand::Decode(n) => answers.push((n, lane)),
            Demand::Prefill(from, n) => prompts.push((first != Some(lane), n, lane, from)),
        }
    }
    prompts.sort_unstable();
    let mut left = SMALL.min(capacity);
    if !answers.is_empty() && (prompts.is_empty() || answered < ANSWERS) {
        for (n, lane) in answers {
            ensure!(n <= left, "Qwen4 window cannot progress every slot");
            rows[lane] = n;
            left -= n;
        }
    } else if prompts.first().is_some_and(|&(_, n, ..)| n > SMALL) {
        if answers.is_empty() {
            left = capacity;
        } else {
            left = PIECE.min(capacity);
            prompts.truncate(1);
        }
        prompts.retain(|&(_, n, ..)| n > SMALL);
        for (i, (_, n, lane, from)) in prompts.into_iter().enumerate() {
            rows[lane] = match part(from, n, left) {
                // Only a very small context has no room for a part.
                0 if i == 0 => n.min(left),
                n => n,
            };
            left -= rows[lane];
        }
        return Ok(rows);
    }
    // Short prompts come along where they fit.
    for (_, n, lane, _) in prompts {
        if n <= left {
            rows[lane] = n;
            left -= n;
        }
    }
    ensure!(rows.iter().any(|&n| n != 0), "empty Qwen4 window");
    Ok(rows)
}
