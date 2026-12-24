//! An empty native thought has no representation in returned chat history.
//! The next rendered turn can echo ASSISTANT but not the following THINK.
//! Keep that live boundary, not a second committed checkpoint. Cue capture
//! borrows only unused bytes of the K1 grant. Deferred persistence may retain
//! the prompt journal under the same charge until the next lane mutation.
use super::*;
use crate::core::inkling_encoding::{ASSISTANT, END, THINK};

pub(super) struct Cue {
    at: usize,
    until: usize,
    prefix: Hash,
    data: MmapMut,
}

impl Turn<'_, '_> {
    fn cue_quota(&self) -> Option<usize> {
        let ledger = self.owner.committed.as_ref();
        let anchor = self.anchor.as_ref();
        let anchor = anchor.or_else(|| ledger?.anchor.as_ref())?;
        let mark = self.pending.as_ref().and_then(|p| p.mark.as_ref());
        let marks = self.points.iter().chain(mark).map(Anchor::bytes);
        let retained =
            anchor.bytes() + ledger.map_or(0, Ledger::trail_bytes) + marks.sum::<usize>();
        Some(
            self.owner
                .payload_quota(self.target, self.media.capacity())
                .saturating_sub(retained),
        )
    }

    /// The next committed row replaces the prompt's destructive undo.
    /// Save just that journal when the latest archived prompt might need it.
    pub(crate) fn retain_prompt_undo(&mut self) -> Result<()> {
        if self.owner.archive.is_none()
            || self
                .anchor
                .as_ref()
                .is_some_and(|a| a.position() == self.receipt.prompt)
        {
            return Ok(());
        }
        let Some(free) = self.cue_quota() else {
            return Ok(());
        };
        let t = &*self.target;
        ensure!(
            t.cursor == self.receipt.prompt && t.prefix_key() == self.expected,
            "wrong Inkling prompt undo boundary"
        );
        let src = bytemuck::cast_slice(&t.state.undo);
        if !src.is_empty() && image::charge(t, src.len())? <= free {
            let mut data = MmapMut::map_anon(src.len())?;
            data.copy_from_slice(src);
            self.pending
                .as_mut()
                .context("missing Inkling prompt")?
                .prompt_undo = Some(data);
        }
        Ok(())
    }

    /// This boundary comes before the optional positions near the end and,
    /// after those, before the prompt journal that only the disk needs.
    pub(crate) fn retain_cue(&mut self, max_tokens: usize) -> Result<()> {
        while !self.capture_cue(max_tokens)? {
            if self.drop_mark() {
                continue;
            }
            let pending = self.pending.as_mut().context("missing Inkling prompt")?;
            if pending.prompt_undo.take().is_none() {
                break;
            }
        }
        Ok(())
    }

    fn capture_cue(&mut self, max_tokens: usize) -> Result<bool> {
        let Some(free) = self.cue_quota() else {
            return Ok(true);
        };
        let pending = self.pending.as_mut().context("missing Inkling prompt")?;
        let t = &*self.target;
        ensure!(
            t.cursor == self.receipt.prompt + 1
                && t.prefix_key() == extend(self.expected, ASSISTANT),
            "wrong Inkling assistant cue"
        );
        let until = self.receipt.prompt + max_tokens;
        let journal = pending.prompt_undo.as_ref().map(|data| data.len());
        let journal = journal.map_or(Ok(0), |n| image::charge(t, n))?;
        let free = free.saturating_sub(journal);
        pending.cue = Cue::capture(t, until, free)?;
        Ok(pending.cue.is_some())
    }
}

impl Cue {
    pub(super) fn capture(t: &Target<'_>, until: usize, free: usize) -> Result<Option<Self>> {
        let at = t.cursor;
        ensure!(
            at < until && until <= t.capacity,
            "invalid Inkling cue extent"
        );
        let layout = Layout::at(t, at)?;
        let ranges = || t.slots.iter().flat_map(|s| s.overwritten(at, until));
        let n = ranges().flatten().try_fold(t.state.undo.len(), |n, r| {
            n.checked_add(r.len()).context("Inkling cue undo overflow")
        })?;
        let bytes = n.checked_mul(2).context("Inkling cue byte extent")?;
        if image::charge(t, bytes)? > free {
            return Ok(None);
        }
        let mut data = MmapMut::map_anon(bytes)?;
        let mut dest: &mut [u16] = bytemuck::cast_slice_mut(&mut data[..]);
        for (plane, bands) in layout.planes(t)?.into_iter().zip(ranges()) {
            for band in bands {
                let (out, rest) = dest.split_at_mut(band.len());
                out.copy_from_slice(&plane[band]);
                dest = rest;
            }
        }
        dest.copy_from_slice(&t.state.undo);
        Ok(Some(Self {
            at,
            until,
            prefix: t.prefix_key(),
            data,
        }))
    }

    pub(super) fn restore(self, t: &mut Target<'_>, before: Hash, generated: &[u32]) -> Result<()> {
        ensure!(
            generated.starts_with(&[ASSISTANT, THINK, END])
                && self.prefix == extend(before, ASSISTANT)
                && (self.at..=self.until).contains(&t.cursor),
            "wrong Inkling empty thought boundary"
        );
        // Bind every mutable view before touching the first ring. The slots
        // have fixed geometry for the entire exclusive transaction.
        let mut dest = Vec::with_capacity(t.slots.len() * 6);
        let mut ranges = Vec::with_capacity(t.slots.len() * 6);
        for slot in &mut t.slots {
            ranges.extend(slot.overwritten(self.at, self.until));
            slot.destinations(self.at, false, &mut dest)?;
        }
        let mut src: &[u16] = bytemuck::cast_slice(&self.data[..]);
        ensure!(dest.len() == ranges.len(), "incomplete Inkling cue planes");
        for (plane, bands) in dest.into_iter().zip(ranges) {
            for band in bands {
                let (values, rest) = src.split_at(band.len());
                plane[band].copy_from_slice(values);
                src = rest;
            }
        }
        for slot in &mut t.slots {
            slot.settle(self.at);
        }
        t.state.undo.clear();
        t.state.undo.extend_from_slice(src);
        t.state.previous = Some(before);
        t.state.prefix = self.prefix;
        t.state.lineage = Rc::new(());
        t.cursor = self.at;
        Ok(())
    }
}
