//! ADR-070 D2b: serial, unconstrained greedy text control. No draft weights,
//! target speculation writes, shared histories, sampling or product routing.
//! A rejected suffix never reaches the target, even transiently. This is not
//! D3's joint verification/rollback protocol or a throughput optimization.
use super::forward::{Row, Target};
use crate::core::inkling_encoding::{EOS, TOKENS};
use crate::inference::spec_decode::ngram_proposer::{
    HistoryLookupConfig, HistoryLookupIndex, NgramConfig,
};
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use std::time::Instant;

pub mod external;
#[cfg(test)]
mod proof;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    Off,
    Prompt,
    Context,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Greedy,
    Sampled,
    Tree,
}

enum History {
    Off,
    // Immutable source followed by at most max_ngram generated query IDs.
    Prompt { tokens: Vec<u32>, source: usize },
    Context(HistoryLookupIndex),
}

/// One history per admitted request. Only the active method builds an index.
/// A new request, including a divergent continuation, needs a fresh history.
pub struct Proposer {
    history: History,
    remaining: usize,
}

impl Proposer {
    pub fn new(
        method: Method,
        policy: Policy,
        prompt: &[u32],
        capacity: usize,
        budget: usize,
    ) -> Result<Self> {
        ensure!(
            policy == Policy::Greedy,
            "Inkling copy requires linear greedy verification"
        );
        ensure!(!prompt.is_empty(), "empty Inkling prompt");
        ensure!(
            capacity <= 1 << 20 && prompt.len() <= capacity && budget <= capacity - prompt.len(),
            "context_length_exceeded"
        );
        ensure!(
            prompt.iter().all(|&id| id < TOKENS),
            "invalid Inkling prompt ID"
        );
        let history = match method {
            Method::Off => History::Off,
            Method::Prompt => {
                let mut tokens = Vec::with_capacity(
                    prompt.len() + NgramConfig::default_for_decode(capacity).max_ngram,
                );
                tokens.extend_from_slice(prompt);
                History::Prompt {
                    tokens,
                    source: prompt.len(),
                }
            }
            Method::Context => {
                let mut index = HistoryLookupIndex::new(HistoryLookupConfig::default_for_decode(
                    prompt.len() + budget,
                ));
                index.reset(prompt);
                History::Context(index)
            }
        };
        Ok(Self {
            history,
            remaining: budget,
        })
    }

    pub fn proposal(&self) -> Vec<u32> {
        if self.remaining == 0 {
            return Vec::new();
        }
        match &self.history {
            History::Off => Vec::new(),
            History::Context(index) => index.propose(),
            History::Prompt { tokens, source } => {
                // The rolling query may match across the prompt boundary.
                // Restrict the search itself, not just the returned IDs:
                // a longer cross-boundary match can hide a valid shorter one.
                let cfg = NgramConfig::default_for_decode(tokens.len() + self.remaining);
                let mut best = 0;
                let mut start = 0;
                let query = tokens.iter().rev().take(cfg.max_ngram);
                for end in 1..=(*source).min(tokens.len() - 1) {
                    let n = tokens[..end]
                        .iter()
                        .rev()
                        .zip(query.clone())
                        .take_while(|(a, b)| a == b)
                        .count();
                    if n > best {
                        best = n;
                        start = end;
                        if n == cfg.max_ngram {
                            break;
                        }
                    }
                }
                if best < cfg.min_ngram {
                    return Vec::new();
                }
                let count = cfg.k.min(self.remaining).min(*source - start);
                tokens[start..start + count].to_vec()
            }
        }
    }

    /// Append only the target's published prefix, never unverified proposals.
    pub fn extend_verified(&mut self, ids: &[u32]) -> Result<()> {
        ensure!(ids.len() <= self.remaining, "Inkling copy budget exceeded");
        ensure!(
            ids.iter().all(|&id| id < TOKENS),
            "invalid Inkling commit ID"
        );
        let stopped = ids.last() == Some(&EOS);
        ensure!(
            !ids[..ids.len() - usize::from(stopped)].contains(&EOS),
            "commit after EOS"
        );
        match &mut self.history {
            History::Off => {}
            History::Context(index) => index.extend_verified(ids),
            History::Prompt { tokens, source } => {
                let n = NgramConfig::default_for_decode(tokens.len()).max_ngram;
                for &id in ids {
                    if tokens.len() - *source == n {
                        let tail = &mut tokens[*source..];
                        tail.rotate_left(1);
                        tail[n - 1] = id;
                    } else {
                        tokens.push(id);
                    }
                }
            }
        }
        self.remaining = if stopped {
            0
        } else {
            self.remaining - ids.len()
        };
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    Off,
    Miss,
    Accepted,
    Correction,
    Bonus,
}

#[derive(Debug, Serialize)]
pub struct Step {
    pub id: u32,
    pub decision: Decision,
    /// Number already accepted in this proposal before deciding this ID.
    pub offset: usize,
    /// Charged only on the first row of an active lookup cycle.
    pub lookup_ns: Option<u128>,
    pub decision_ns: u128,
    pub target_ns: u128,
}

/// Exclusive borrow binds the actual target, next decision row and verified
/// request history. Drop the request before resetting/reassigning its lane.
pub struct Request<'lane, 'device> {
    target: &'lane mut Target<'device>,
    row: Row,
    proposer: Proposer,
    draft: Vec<u32>,
    pending: Option<usize>,
}

impl<'lane, 'device> Request<'lane, 'device> {
    pub fn start(
        target: &'lane mut Target<'device>,
        prompt: &[u32],
        budget: usize,
        method: Method,
        policy: Policy,
    ) -> Result<Self> {
        ensure!(target.position() == 0, "Inkling copy requires a cold lane");
        let capacity = target
            .admission()
            .context("unplaced Inkling target")?
            .plan
            .capacity;
        let proposer = Proposer::new(method, policy, prompt, capacity, budget)?;
        let row = target.prefill(prompt)?;
        Ok(Self {
            target,
            row,
            proposer,
            draft: Vec::new(),
            pending: None,
        })
    }

    pub fn target(&self) -> &Target<'device> {
        self.target
    }

    pub fn row(&self) -> &Row {
        &self.row
    }

    /// Complete proposal for the last step, including any rejected tail.
    pub fn draft(&self) -> &[u32] {
        &self.draft
    }

    /// Verify against the previous head, feed only the canonical ID, then
    /// publish the successor row. Full acceptance earns one ordinary bonus
    /// when there is room. EOS and output exhaustion cut even a live block.
    pub fn step(&mut self) -> Result<Option<Step>> {
        if self.proposer.remaining == 0 {
            return Ok(None);
        }
        let off = matches!(self.proposer.history, History::Off);
        let lookup_ns = if self.pending.is_none() && !off {
            let start = Instant::now();
            self.draft = self.proposer.proposal();
            Some(start.elapsed().as_nanos())
        } else {
            None
        };
        let start = Instant::now();
        let offset = self.pending.unwrap_or(0);
        let canonical = self.row.greedy() as u32;
        let (id, decision) = match self.draft.get(offset) {
            Some(&id) if id == canonical => (id, Decision::Accepted),
            Some(_) => (canonical, Decision::Correction),
            None if off => (canonical, Decision::Off),
            None if offset == 0 => (canonical, Decision::Miss),
            None => (canonical, Decision::Bonus),
        };
        let decision_ns = start.elapsed().as_nanos();
        let start = Instant::now();
        let row = self.target.token(id)?;
        let target_ns = start.elapsed().as_nanos();
        self.proposer.extend_verified(&[id])?;
        self.row = row;
        self.pending = (decision == Decision::Accepted).then_some(offset + 1);
        Ok(Some(Step {
            id,
            decision,
            offset,
            lookup_ns,
            decision_ns,
            target_ns,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earliest_prompt_and_latest_context_do_not_share_generated_sources() -> Result<()> {
        let key = [1, 2, 3, 4, 5, 6];
        let prompt = [&key[..], &[9, 8, 7], &key, &[12, 13, 14], &key].concat();
        let make = |method| Proposer::new(method, Policy::Greedy, &prompt, 64, 15);
        let mut lookup = make(Method::Prompt)?;
        let mut index = make(Method::Context)?;
        assert_eq!(lookup.proposal(), [9, 8, 7]);
        assert_eq!(index.proposal(), [12, 13, 14]);
        let suffix = [11, 22, 33, 44, 55, 66];
        for state in [&mut lookup, &mut index] {
            state.extend_verified(&suffix)?;
            state.extend_verified(&[101, 102])?;
            state.extend_verified(&suffix)?;
        }
        assert!(lookup.proposal().is_empty());
        assert_eq!(index.proposal(), [101]); // One position left.
        assert_eq!(make(Method::Context)?.proposal(), [12, 13, 14]);
        Ok(())
    }

    #[test]
    fn no_generated_continuation_leaks_across_prompt_boundary() -> Result<()> {
        let mut lookup = Proposer::new(Method::Prompt, Policy::Greedy, &[1, 2, 3, 4], 32, 16)?;
        lookup.extend_verified(&[1, 2, 3])?;
        assert_eq!(lookup.proposal(), [4]);
        lookup.extend_verified(&[4])?;
        assert!(lookup.proposal().is_empty());
        // [8,9,8] straddles the seam; [9,8] has a real prompt continuation.
        let mut overlap = Proposer::new(Method::Prompt, Policy::Greedy, &[9, 8, 7, 8, 9], 32, 16)?;
        overlap.extend_verified(&[8, 9, 8])?;
        assert_eq!(overlap.proposal(), [7, 8, 9]);
        Ok(())
    }

    #[test]
    fn invalid_spans_and_unproven_laws_fail_before_history_changes() -> Result<()> {
        for method in [Method::Prompt, Method::Context, Method::Off] {
            let make = |policy, ids: &[u32], budget| Proposer::new(method, policy, ids, 16, budget);
            for policy in [Policy::Sampled, Policy::Tree] {
                assert!(make(policy, &[1], 1).is_err());
            }
            assert!(make(Policy::Greedy, &[], 1).is_err());
            assert!(make(Policy::Greedy, &[TOKENS], 1).is_err());
            assert!(make(Policy::Greedy, &[1], usize::MAX).is_err());
            let mut p = make(Policy::Greedy, &[TOKENS - 1; 12], 4)?;
            let before = p.proposal();
            for bad in [&[9, TOKENS][..], &[EOS, 7], &[1; 5]] {
                assert!(p.extend_verified(bad).is_err());
                assert_eq!(p.proposal(), before);
            }
            p.extend_verified(&[EOS])?;
            assert!(p.proposal().is_empty());
            assert!(p.extend_verified(&[7]).is_err());
        }
        Ok(())
    }
}
