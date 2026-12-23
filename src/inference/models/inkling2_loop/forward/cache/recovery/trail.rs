//! The anchor stays at a conversation's first prompt. A few newer positions
//! follow the conversation, so that a cancelled turn or a changed last message
//! goes on near the end instead of reading everything since that prompt again.
use super::*;

/// The end of the last turn and the end of the last long prompt.
pub(in super::super) const TRAIL: usize = 2;
/// Reading fewer tokens again costs less than another copy of the rings.
const STEP: usize = 512;

impl Ledger {
    /// The furthest trail position inside the first `common` tokens.
    pub(super) fn reach(&self, common: usize) -> usize {
        let positions = self.trail.iter().map(Anchor::position);
        positions.filter(|&p| p <= common).max().unwrap_or(0)
    }

    pub(super) fn nearest(&self, position: usize) -> Option<&Anchor> {
        let trail = self.trail.iter().find(|a| a.position() == position);
        trail.or(self.anchor.as_ref())
    }

    pub(super) fn trail_bytes(&self) -> usize {
        self.trail.iter().map(Anchor::bytes).sum()
    }
}

impl Recovery {
    /// Save the settled position `t` is at, unless one just before it exists.
    /// Positions after it borrow global rows this lane is about to replace.
    /// The caller adds the result once `ids` of the ledger reach that far.
    pub(super) fn mark(&mut self, t: &Target<'_>) -> Result<Option<Anchor>> {
        let free = self.payload_quota(t, 0);
        let Some(ledger) = &mut self.committed else {
            return Ok(None);
        };
        ledger.trail.retain(|a| a.position() <= t.cursor);
        let Some(anchor) = &ledger.anchor else {
            return Ok(None);
        };
        let last = ledger.trail.last().unwrap_or(anchor).position();
        if t.cursor < last + STEP || t.state.previous.is_none() {
            return Ok(None);
        }
        let root = anchor.bytes();
        if ledger.trail.len() == TRAIL {
            ledger.trail.remove(0);
        }
        // Leave as much again for the cue and prompt journals of this turn.
        let free = free.saturating_sub(2 * root + ledger.trail_bytes());
        Anchor::capture(t, free)
    }
}

impl Turn<'_, '_> {
    /// A cancelled or cut turn keeps the prompt it read, never what it wrote.
    pub(crate) fn keep_prompt(&mut self) -> Result<()> {
        let (Some(pending), Some(session)) = (self.pending.take(), self.session) else {
            return Ok(());
        };
        let old = self.owner.committed.take();
        let (anchor, trail, anchor_publication) = match old {
            Some(mut old) if self.receipt.preserved => {
                old.trail.extend(pending.mark);
                (old.anchor, old.trail, old.anchor_publication)
            }
            _ => (self.anchor.take(), Vec::new(), None),
        };
        if anchor.is_some() {
            self.owner.committed = Some(Ledger {
                session,
                lineage: Rc::clone(&self.target.state.lineage),
                ids: pending.ids,
                media: std::mem::take(&mut self.media),
                live: self.expected,
                publication: None,
                anchor_publication,
                anchor,
                trail,
                prompt_undo: None,
                canonical_cue: false,
            });
        }
        Ok(())
    }
}
