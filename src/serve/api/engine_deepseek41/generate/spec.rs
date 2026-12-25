//! DSpark target-draw matching. The drafter never draws
//! from the target sampler. A mismatch *is* the next canonical target token;
//! neither the discarded tail nor the selector can advance its RNG/grammar.
use super::*;
use crate::inference::models::deepseek4::flash1017::Draft;

pub(super) mod joint;
#[cfg(test)]
mod law;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Verified {
    pub(super) accepted: usize,
    pub(super) consumed: usize,
    pub(super) next: Option<u32>,
}

pub(super) fn verify_prefix(
    proposals: &[u32],
    mut draw: impl FnMut(usize) -> Result<(u32, bool)>,
) -> Result<Verified> {
    ensure!(
        proposals.len() <= 5,
        "DSpark supports at most five proposals"
    );
    for row in 0..=proposals.len() {
        let (target, terminal) = draw(row)?;
        let matched = proposals.get(row) == Some(&target);
        if terminal || !matched {
            return Ok(Verified {
                accepted: row + usize::from(matched),
                consumed: row + 1,
                next: (!terminal).then_some(target),
            });
        }
    }
    unreachable!("bonus row has no proposal")
}

/// Counts and times only, never token IDs or text. Copied rounds are separate.
#[derive(Default)]
struct Rounds {
    /// Rounds by number of guesses sent to the target.
    lengths: [usize; 6],
    /// Guesses proposed and accepted at each position after the seed.
    proposed_at: [usize; 5],
    accepted_at: [usize; 5],
    draft: std::time::Duration,
    verify: std::time::Duration,
}

impl Rounds {
    fn record(&mut self, depth: usize, accepted: usize) {
        self.lengths[depth] += 1;
        self.proposed_at[..depth].iter_mut().for_each(|n| *n += 1);
        self.accepted_at[..accepted].iter_mut().for_each(|n| *n += 1);
    }
}

// The pending token is not in the committed ledger yet. Match it and
// the preceding 23 IDs, requiring all five successors to be committed.
fn copy_proposals(history: &[u32], seed: u32) -> Option<&[u32]> {
    let history = &history[history.len().saturating_sub(65_536)..];
    let suffix = history.last_chunk::<23>()?;
    let mut end = history.len() - 5;
    while end >= 23 + 16 {
        // Check the last two IDs in parallel before comparing whole suffixes.
        let last = history[..end].last_chunk::<16>()?;
        let prev = history[..end - 1].last_chunk::<16>()?;
        let mut hit = false;
        for i in 0..16 {
            hit |= (last[i] == seed) & (prev[i] == suffix[22]);
        }
        if hit {
            for i in (end - 16..end).rev() {
                if history[i] == seed && &history[i - 23..i] == suffix {
                    return Some(&history[i + 1..i + 6]);
                }
            }
        }
        end -= 16;
    }
    let start = history[..end]
        .windows(24)
        .rposition(|w| w[23] == seed && &w[..23] == suffix)?;
    Some(&history[start + 24..start + 29])
}

#[test]
fn copies_use_the_newest_complete_match_in_the_retained_prefix() {
    let first: Vec<u32> = (1..=29).collect();
    let mut later = first.clone();
    later[28] = 0;
    let suffix = &first[..23];
    let mut history = [first.as_slice(), later.as_slice(), suffix].concat();
    assert_eq!(copy_proposals(&history, 24), Some(&later[24..]));
    assert_eq!(copy_proposals(&history, 25), None);
    history.truncate(first.len());
    history.extend_from_slice(suffix);
    assert_eq!(copy_proposals(&history, 24), Some(&first[24..]));
    history[29] = 0;
    assert_eq!(copy_proposals(&history, 24), None);
    assert_eq!(copy_proposals(&[1; 28], 1), None);
    assert_eq!(copy_proposals(&[1; 29], 1), Some(&[1; 5][..]));
    assert_eq!(copy_proposals(&[], 1), None);
}

#[test]
fn copy_search_respects_vector_edges_and_history_limit() {
    let run: Vec<u32> = (1..=29).collect();
    // The first four candidates are the scalar tail of a 65,536-token search.
    for start in [0, 3, 4, 19, 20] {
        let mut history = vec![0; 65_536];
        history[start..start + 29].copy_from_slice(&run);
        history[65_513..].copy_from_slice(&run[..23]);
        // A newer two-ID hit is not sufficient to accept this proposal.
        history[401..403].copy_from_slice(&[23, 24]);
        assert_eq!(copy_proposals(&history, 24), Some(&run[24..]));
        history.extend_from_slice(&run[..23]);
        assert_eq!(copy_proposals(&history, 24), None);
    }
}

/// Noise for a lone agent's guesses. The target always draws at full noise.
pub(in crate::serve::api) fn solo_dice(mut dice: Dice) -> Dice {
    dice.temperature *= super::super::policy::SOLO_NOISE;
    dice
}

// A prediction always runs the full drafter, even when fewer guesses fit
// the target's remaining completion or per-lane row budget.
fn proposal_depth(k: usize, remaining: usize, available: usize, lane_rows: usize) -> Result<usize> {
    ensure!(
        remaining > 0 && available > 0 && lane_rows > 0,
        "DSpark decode exceeded its token budget"
    );
    Ok(if available >= k {
        k.min(remaining - 1).min(available - 1).min(lane_rows - 1)
    } else {
        0
    })
}

#[test]
fn verification_never_borrows_another_slots_row_or_draws_past_the_budget() {
    for (remaining, available, rows, want) in [
        (50, 50, 1, 0),
        (50, 50, 3, 2),
        (3, 50, 6, 2),
        (1, 50, 6, 0),
        (50, 4, 6, 0),
        (50, 5, 6, 4),
        (50, 6, 512, 5),
    ] {
        assert_eq!(proposal_depth(5, remaining, available, rows).unwrap(), want);
    }
    assert!(proposal_depth(5, 0, 100, 6).is_err());
    assert!(proposal_depth(5, 1, 0, 6).is_err());
}
