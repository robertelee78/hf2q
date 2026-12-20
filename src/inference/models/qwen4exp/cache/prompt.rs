//! A live mark borrows its immutable prefix from the same append lineage.
//! Unlike a portable image it cannot be imported, forked or used after reset.
pub(super) mod archive;

use super::{Cache, Progress, Ticket};
use anyhow::{ensure, Context, Result};

#[derive(Default)]
pub(crate) struct Prompt {
    saved: Option<(Ticket, Progress)>,
    bytes: Vec<u8>,
}

impl Prompt {
    fn progress(&self, cache: &Cache) -> Option<Progress> {
        let (ticket, progress) = self.saved?;
        (ticket.owner == cache.ticket.owner && ticket.branch == cache.ticket.branch)
            .then_some(progress)
    }

    pub(crate) fn rows(&self, cache: &Cache) -> Option<usize> {
        self.progress(cache).map(|p| p.target.physical)
    }

    pub(crate) fn save(&mut self, cache: &Cache, limit: usize) -> Result<()> {
        let size = cache.plan.prompt_bytes()?;
        ensure!(size <= limit, "Qwen4 prompt mark exceeds admission");
        // An exact prompt repeat replays only the last token. Rewinding has
        // already restored precisely the mark that the worker wants to save.
        if self.saved.is_some_and(|(ticket, _)| ticket == cache.ticket) {
            return Ok(());
        }
        self.saved = None;
        self.bytes.clear();
        self.bytes.try_reserve_exact(size - size_of::<Self>())?;
        for (i, plane) in cache.plan.planes().iter().enumerate() {
            let range = plane.undo(cache.progress);
            if !range.is_empty() {
                self.bytes.extend_from_slice(&cache.visible(i)?[range]);
            }
        }
        self.saved = Some((cache.ticket, cache.progress));
        Ok(())
    }

    /// A rewind normally invalidates every other mark. Carry only a known
    /// prefix on this same append lineage across the branch change.
    pub(crate) fn rewind_preserving(&mut self, cache: &mut Cache, older: &mut Self) -> Result<()> {
        let prefix = older.saved.filter(|_| older.progress(cache).is_some());
        self.rewind(cache)?;
        if let Some((mut ticket, p)) = prefix {
            if p.target.physical <= cache.progress.target.physical
                && p.mtp.physical <= cache.progress.mtp.physical
            {
                // Retain the original revision: save() must not mistake
                // the older bytes for the state we just restored.
                ticket.branch = cache.ticket.branch;
                older.saved = Some((ticket, p));
            }
        }
        Ok(())
    }

    pub(crate) fn rewind(&mut self, cache: &mut Cache) -> Result<()> {
        let progress = self.progress(cache).context("stale Qwen4 prompt mark")?;
        let planes = cache.plan.planes.clone();
        // All mappings and ticket checks precede the first write. The same
        // immutable plan and saved cursors define both ends of every copy.
        let mut dst = cache.destinations()?;
        let mut bytes = self.bytes.as_slice();
        for (plane, data) in planes.iter().zip(&mut dst.slices) {
            let range = plane.undo(progress);
            if !range.is_empty() {
                let (src, rest) = bytes.split_at(range.len());
                data[range].copy_from_slice(src);
                bytes = rest;
            }
        }
        dst.rebranch(progress);
        self.saved = Some((cache.ticket, progress));
        Ok(())
    }
}
