//! The anchor stays at a conversation's first prompt. A few newer positions
//! follow the conversation, so that a cancelled turn or a changed last message
//! goes on near the end instead of reading everything since that prompt again.
use super::*;

/// The end of the last turn and the end of the last long prompt.
pub(in super::super) const TRAIL: usize = 2;
/// Reading fewer tokens again costs less than another copy of the rings.
pub(super) const STEP: usize = 512;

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
    /// Leaves room for the cue and prompt journals of the turn.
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
        if t.cursor < last + STEP {
            return Ok(None);
        }
        // The oldest position goes only if the new one will take its place.
        let full = ledger.trail.len() == TRAIL;
        let oldest = ledger.trail.first().filter(|_| full);
        let kept = ledger.trail_bytes() - oldest.map_or(0, Anchor::bytes);
        let free = free.saturating_sub(2 * anchor.bytes() + kept);
        if t.state.previous.is_none() || Anchor::charge(t)? > free {
            return Ok(None);
        }
        if full {
            ledger.trail.remove(0);
        }
        Anchor::capture(t, free)
    }
}

impl Turn<'_, '_> {
    /// The end of a new prompt whose own anchor is before its last message or
    /// its first image. The same prompt may come again.
    pub(super) fn mark(&self) -> Result<Option<Anchor>> {
        let t = &*self.target;
        let Some(anchor) = &self.anchor else {
            return Ok(None);
        };
        if t.state.previous.is_none() {
            return Ok(None);
        }
        let free = self.owner.payload_quota(t, self.media.capacity());
        Anchor::capture(t, free.saturating_sub(2 * anchor.bytes()))
    }

    /// Give up the oldest optional position for the journals of this turn.
    pub(super) fn drop_mark(&mut self) -> bool {
        if let Some(ledger) = &mut self.owner.committed {
            if !ledger.trail.is_empty() {
                ledger.trail.remove(0);
                return true;
            }
        }
        self.pending
            .as_mut()
            .is_some_and(|p| p.mark.take().is_some())
    }

    /// A cancelled or cut turn keeps the prompt it read, never what it wrote.
    pub(crate) fn keep_prompt(&mut self) -> Result<()> {
        let (Some(pending), Some(session)) = (self.pending.take(), self.session) else {
            return Ok(());
        };
        let old = self.owner.committed.take();
        let (anchor, opening, mut trail, anchor_publication) = match old {
            Some(old) if self.receipt.preserved => {
                let displaced = self.displaces.then_some(self.receipt.prompt);
                let opening = displaced.unwrap_or(old.opening);
                (old.anchor, opening, old.trail, old.anchor_publication)
            }
            _ => (self.anchor.take(), self.receipt.prompt, Vec::new(), None),
        };
        trail.extend(pending.mark);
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
                opening,
                trail,
                prompt_undo: None,
                canonical_cue: false,
            });
        }
        Ok(())
    }
}
