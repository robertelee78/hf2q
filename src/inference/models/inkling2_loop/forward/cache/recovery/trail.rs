//! The anchor stays at a conversation's first prompt. A few other positions
//! follow the conversation, so that a changed last message, a cancelled turn or
//! an earlier tool result that the client shortens goes on near the change
//! instead of reading everything since that prompt again.
use super::*;

/// The end of the last turn, the end of the last long prompt, and positions
/// before them, denser towards the end.
pub(in super::super) const TRAIL: usize = 6;
/// From here on every position takes the same memory.
const RINGS: usize = 1024;
/// Before the end of a long read. A client that shortens an earlier tool result
/// does so near the end, where little of its own cache is lost.
const INSIDE: [usize; 4] = [8192, 4096, 2048, 1024];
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

impl Turn<'_, '_> {
    /// How many positions beside the anchor fit, with room for the journals of
    /// the turn.
    fn room(&self) -> Result<usize> {
        let free = self.owner.payload_quota(self.target, self.media.capacity());
        let fit = free / Anchor::charge(self.target)?;
        Ok(fit.saturating_sub(2).min(TRAIL))
    }

    fn parent(&self) -> Option<usize> {
        let ledger = self.owner.committed.as_ref();
        let anchor = self.anchor.as_ref();
        let anchor = anchor.or_else(|| ledger?.anchor.as_ref());
        anchor.map(Anchor::position)
    }

    /// Everything kept beside the anchor, in order.
    fn marks(&self) -> Vec<usize> {
        let trail = self.owner.committed.iter().flat_map(|l| &l.trail);
        trail.chain(&self.points).map(Anchor::position).collect()
    }

    /// Drop the position whose loss costs least: what is then read again,
    /// against what is read again anyway for a change just after it. Never the
    /// newest, which a changed last message needs.
    fn thin(&mut self) -> bool {
        let marks = self.marks();
        let Some((_, older)) = marks.split_last() else {
            return false;
        };
        let cost = |p: usize| {
            let kept = marks.iter().copied().chain(self.parent());
            let before = kept.filter(|&q| q < p).max().unwrap_or(0);
            (p - before) as f64 / (self.target.cursor - p).max(1) as f64
        };
        let least = |a: &&usize, b: &&usize| cost(**a).total_cmp(&cost(**b));
        let Some(&spare) = older.iter().min_by(least) else {
            return false;
        };
        if let Some(ledger) = &mut self.owner.committed {
            ledger.trail.retain(|a| a.position() != spare);
        }
        self.points.retain(|a| a.position() != spare);
        true
    }

    /// Save the settled position, unless one less than `step` before it exists.
    pub(super) fn mark(&mut self, step: usize) -> Result<Option<Anchor>> {
        let at = self.target.cursor;
        let last = self.marks().last().copied().max(self.parent());
        if self.session.is_none()
            || self.target.state.previous.is_none()
            || last.is_some_and(|last| at < last + step)
        {
            return Ok(None);
        }
        let room = self.room()?;
        while self.marks().len() >= room {
            if room == 0 || !self.thin() {
                return Ok(None);
            }
        }
        Anchor::capture(self.target, usize::MAX, self.fresh.take())
    }

    /// Whether the border at the start of `near` is the last one before one of
    /// the distances `INSIDE`.
    pub(super) fn wanted_inside(&self, near: std::ops::Range<usize>) -> bool {
        let passed = INSIDE
            .iter()
            .filter_map(|d| self.receipt.prompt.checked_sub(*d));
        near.start >= RINGS && passed.into_iter().any(|p| near.contains(&p))
    }

    /// Keep the last borders of a long read before the distances `INSIDE`.
    /// They count only when the turn does. The rings must be full, so that no
    /// later position takes more, and the end of the prompt needs a place too.
    pub(super) fn mark_inside(&mut self, rows: usize) -> Result<()> {
        let (at, end) = (self.target.cursor, self.receipt.prompt);
        let tile = self.target.joined;
        let next = at + tile.unwrap_or_else(|| self.target.cut(at, rows));
        if at > self.receipt.cached && self.wanted_inside(self.near(at, rows)) && self.room()? > 1 {
            let point = self.mark(STEP)?;
            self.points.extend(point);
        }
        // The end of a long read is kept as well.
        let long = end >= self.receipt.cached + STEP && end >= RINGS;
        let rest = (at + rows).saturating_sub(next);
        let soon = rest > 0 && self.wanted_inside(self.near(next, rest)) || (next >= end && long);
        if self.session.is_some() && soon {
            let bytes = Anchor::extent(self.target, next.min(end))?;
            self.fresh.get_or_insert_with(|| Fresh::start(bytes));
        }
        Ok(())
    }

    /// Give up the oldest optional position for the journals of this turn.
    pub(super) fn drop_mark(&mut self) -> bool {
        if let Some(ledger) = &mut self.owner.committed {
            if !ledger.trail.is_empty() {
                ledger.trail.remove(0);
                return true;
            }
        }
        if !self.points.is_empty() {
            self.points.remove(0);
            return true;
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
        trail.append(&mut self.points);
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
