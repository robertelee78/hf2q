//! In-place branch points. Rows before each plane's mutable tail are immutable
//! until replacement or an earlier rewind, both of which discard descendants.
use super::{Cache, Plan, Progress};
use anyhow::{ensure, Context, Result};
use std::sync::Arc;

pub(super) struct Boundary {
    progress: Progress,
    bytes: Vec<u8>,
}

impl Plan {
    pub(crate) const PREFIX_PAGE: usize = 128;

    pub(crate) fn boundary_count(capacity: usize) -> usize {
        // A complete page, a distinct replay boundary, and the final token.
        1 + usize::from(capacity >= Self::PREFIX_PAGE + 2)
    }
}

impl Cache {
    pub(super) fn boundary_storage(&self) -> usize {
        self.boundaries.iter().map(|b| b.bytes.capacity()).sum()
    }

    pub(crate) fn checkpoint(&mut self, limit: usize) -> Result<()> {
        let progress = self.progress;
        if self
            .boundaries
            .last()
            .is_some_and(|b| b.progress == progress)
        {
            return Ok(());
        }
        let size = self.plan.boundary_bytes();
        let count = Plan::boundary_count(self.capacity);
        ensure!(size * count <= limit, "Qwen4 rewind exceeds admission");
        let mut bytes = if self.boundaries.len() == count {
            let mut recycled = self.boundaries.remove(0).bytes;
            recycled.clear();
            recycled
        } else {
            self.boundaries.try_reserve_exact(1)?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(size)?;
            bytes
        };
        for (&plane, storage) in self.plan.planes().iter().zip(&self.storage) {
            let range = plane.mutable_tail(progress);
            if !range.is_empty() {
                bytes.extend_from_slice(
                    storage
                        .read()?
                        .get(range)
                        .context("short Qwen4 rewind plane")?,
                );
            }
        }
        self.boundaries.push(Boundary { progress, bytes });
        Ok(())
    }

    /// Return zero on a miss; the caller must start a fresh slot in that case.
    pub(crate) fn rewind(&mut self, prefix: usize) -> Result<usize> {
        let live = self.progress.target.physical;
        if live <= prefix {
            return Ok(live);
        }
        let Some(index) = self
            .boundaries
            .iter()
            .rposition(|b| b.progress.target.physical <= prefix)
        else {
            return Ok(0);
        };
        let planes = Arc::clone(&self.plan.planes);
        let mut dst = self.destinations()?;
        let mark = &dst.boundaries[index];
        let progress = mark.progress;
        let mut offset = 0;
        for (&plane, target) in planes.iter().zip(&mut dst.slices) {
            let range = plane.mutable_tail(progress);
            let end = offset + range.len();
            target[range].copy_from_slice(&mark.bytes[offset..end]);
            offset = end;
        }
        dst.boundaries.truncate(index + 1);
        dst.publish(progress);
        Ok(progress.target.physical)
    }
}
