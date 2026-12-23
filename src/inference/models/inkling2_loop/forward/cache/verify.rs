//! The exclusive block borrows hide provisional row publications. Keep each
//! displaced trim point until even the last joint submission has succeeded.
use super::super::joint::{self, Width};
use super::*;
use std::mem;

const LANES: usize = 4;
pub(in super::super) const LIMIT: usize = 8;

pub struct Block<'a, 'd> {
    pub target: &'a mut Target<'d>,
    pub tokens: &'a [u32],
}

#[derive(Debug, PartialEq)]
pub enum Control {
    More,
    Stop,
    Length,
    Reject,
    Cancel,
}

#[derive(Debug, PartialEq, serde::Serialize)]
pub enum End {
    Full,
    Stop,
    Length,
    Mismatch,
    Cancelled,
    Fault(String),
}

#[derive(Debug, serde::Serialize)]
pub struct Verdict {
    pub retained: usize,
    pub end: End,
}

impl Verdict {
    fn after(offset: usize, decision: Result<Control>) -> Self {
        let (retained, end) = match decision {
            Ok(Control::More) => (offset + 1, End::Full),
            Ok(Control::Stop) => (offset + 1, End::Stop),
            Ok(Control::Length) => (offset + 1, End::Length),
            Ok(Control::Reject) => (offset, End::Mismatch),
            Ok(Control::Cancel) => (0, End::Cancelled),
            Err(error) => (0, End::Fault(format!("{error:#}"))),
        };
        Self { retained, end }
    }
}

struct Predecessor {
    previous: Option<[u8; 32]>,
    undo: Vec<u16>,
}

#[derive(Default)]
struct Journal {
    entered: bool,
    previous: Option<[u8; 32]>,
    displaced: Vec<Predecessor>,
}

impl Journal {
    fn begin(&mut self, t: &mut Target<'_>, token: u32) -> Result<()> {
        if self.entered {
            // The previous wave moved staging into the journal. Only another
            // live input needs a fresh buffer, never the single-row case.
            t.state.staging = allocate(t.state.undo.capacity())?;
        }
        t.begin_row(token, true)?;
        self.entered = true;
        self.previous = t.state.previous;
        Ok(())
    }

    fn record(&mut self, t: &mut Target<'_>) {
        // State::publish swapped undo and staging. The latter now owns the
        // exact predecessor's undo, including the one from before the block.
        self.displaced.push(Predecessor {
            previous: self.previous,
            undo: mem::take(&mut t.state.staging),
        });
    }

    fn rewind(&mut self, t: &mut Target<'_>, keep: usize) -> Result<()> {
        if !self.entered {
            return Ok(());
        }
        // A sibling can fail during begin, before joint::resume owns the wave.
        if t.pending.is_some() {
            t.cancel_row()?;
        }
        let state = &mut t.state;
        ensure!(!state.dirty, "unsettled Inkling submission; discard lane");
        while self.displaced.len() > keep {
            let position = t.cursor - 1;
            // A failed install must not expose a speculative tail as reusable.
            state.dirty = true;
            let prefix = state
                .previous
                .context("missing Inkling verify predecessor")?;
            install(&mut t.slots, position, true, &state.undo)?;
            let prior = self.displaced.pop().unwrap();
            state.staging = mem::replace(&mut state.undo, prior.undo);
            state.previous = prior.previous;
            state.prefix = prefix;
            t.cursor = position;
            state.dirty = false;
        }
        Ok(())
    }
}

fn plan(blocks: &[Block<'_, '_>]) -> Result<Vec<Verdict>> {
    ensure!(
        (1..=LANES).contains(&blocks.len()),
        "invalid Inkling verify width"
    );
    let mut bank = None;
    let mut verdicts = Vec::with_capacity(blocks.len());
    for Block { target, tokens } in blocks {
        ensure!(
            tokens.len() <= LIMIT,
            "Inkling verify block exceeds {LIMIT} inputs"
        );
        let end = if tokens.len() > target.capacity - target.cursor {
            End::Fault("Inkling context exhausted".into())
        } else if tokens.iter().any(|&id| id as usize >= target.valid) {
            End::Fault("padding or invalid Inkling token".into())
        } else {
            if !tokens.is_empty() {
                let owner = bank.get_or_insert(&target.bank);
                ensure!(
                    Rc::ptr_eq(owner, &target.bank),
                    "mixed Inkling verify banks"
                );
            }
            End::Full
        };
        verdicts.push(Verdict { retained: 0, end });
    }
    Ok(verdicts)
}

fn waves(
    blocks: &mut [Block<'_, '_>],
    journals: &mut [Journal],
    verdicts: &mut [Verdict],
    mut decide: impl FnMut(usize, usize, &Row) -> Result<Control>,
    mut receipt: impl FnMut(&[usize], &Width),
) -> Result<()> {
    let mut indices = [0; LANES];
    for offset in 0..LIMIT {
        let mut lanes = Vec::new();
        for (i, block) in blocks.iter_mut().enumerate() {
            if verdicts[i].end != End::Full || offset >= block.tokens.len() {
                continue;
            }
            journals[i].begin(block.target, block.tokens[offset])?;
            indices[lanes.len()] = i;
            lanes.push(&mut *block.target);
        }
        if lanes.is_empty() {
            break;
        }
        let active = &indices[..lanes.len()];
        let step = joint::resume(&mut lanes, usize::MAX, None)?;
        let Poll::Ready(rows) = step.rows else {
            unreachable!("unbounded joint step must finish");
        };
        // Record every publication before any lane can request a rewind.
        for (&i, target) in active.iter().zip(lanes) {
            journals[i].record(target);
        }
        receipt(active, &step.width);
        for (&i, row) in active.iter().zip(rows) {
            let verdict = Verdict::after(offset, decide(i, offset, &row));
            if verdict.retained < journals[i].displaced.len() {
                journals[i].rewind(blocks[i].target, verdict.retained)?;
            }
            verdicts[i] = verdict;
        }
    }
    Ok(())
}

/// Decide on one input at a time, using the original block index and zero-based
/// offset. Stage sampler and grammar changes separately: publish only the
/// returned prefixes, and none on a shared error. Receipts describe work, not
/// acceptance. Empty blocks are inactive and return `Full` with zero retained.
pub fn verify(
    blocks: &mut [Block<'_, '_>],
    decide: impl FnMut(usize, usize, &Row) -> Result<Control>,
    receipt: impl FnMut(&[usize], &Width),
) -> Result<Vec<Verdict>> {
    let mut verdicts = plan(blocks)?;
    let mut journals: [Journal; LANES] = std::array::from_fn(|_| Journal::default());
    if let Err(mut error) = waves(blocks, &mut journals, &mut verdicts, decide, receipt) {
        // A failure restoring one owner must not strand its neighbors, even
        // those that stopped or accepted their entire block in an earlier wave.
        for (i, block) in blocks.iter_mut().enumerate() {
            if let Err(rollback) = journals[i].rewind(block.target, 0) {
                error = error.context(format!("Inkling lane {i} rollback failed: {rollback:#}"));
            }
        }
        return Err(error);
    }
    for (block, mut journal) in blocks.iter_mut().zip(journals) {
        if let Some(spare) = journal.displaced.pop() {
            block.target.state.staging = spare.undo;
        }
    }
    Ok(verdicts)
}
