//! An empty native thought has no representation in returned chat history.
//! The next rendered turn can echo ASSISTANT but not the following THINK.
//! Keep that live boundary, not a second committed checkpoint. The pending
//! undo borrows only unused bytes of the K1 grant and dies with this turn.
use super::*;
use crate::core::inkling_encoding::{ASSISTANT, END, THINK};

pub(super) struct Cue {
    at: usize,
    until: usize,
    prefix: Hash,
    data: MmapMut,
}

impl Turn<'_, '_> {
    pub(crate) fn retain_cue(&mut self, max_tokens: usize) -> Result<()> {
        let pending = self.pending.as_mut().context("missing Inkling prompt")?;
        // A fresh archived prompt needs the divergent-return path to spill
        // the live branch and persist the next prompt for reload. If spill
        // fails, retain() keeps the original parent and we need the cue again.
        if self.anchor.is_some() && self.owner.archive.is_some() && self.media.is_empty() {
            return Ok(());
        }
        let parent = self.anchor.as_ref().or_else(|| {
            self.owner
                .committed
                .as_ref()
                .and_then(|l| l.anchor.as_ref())
        });
        let Some(parent) = parent else { return Ok(()) };
        let t = &*self.target;
        ensure!(
            t.cursor == self.receipt.prompt + 1
                && t.prefix_key() == extend(self.expected, ASSISTANT),
            "wrong Inkling assistant cue"
        );
        let free = self
            .owner
            .payload_quota(t, self.media.capacity())
            .saturating_sub(parent.bytes());
        pending.cue = Cue::capture(t, self.receipt.prompt + max_tokens, free)?;
        Ok(())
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
