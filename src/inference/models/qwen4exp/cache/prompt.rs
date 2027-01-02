//! Most planes of a conversation only grow. A recurrent state, a convolution
//! tail and an open QSA block are overwritten by the next token, so a
//! conversation can resume only at its end or where a mark saved them.
pub(super) mod archive;

use super::{Cache, Component, Plan, Progress, Stream, Token};
use anyhow::{ensure, Result};
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct Mark {
    progress: Progress,
    bytes: Arc<Vec<u8>>,
    /// The start or end of a user's turn. Tool steps inside one are dropped first.
    pub turn: bool,
}

impl Mark {
    pub(crate) fn rows(&self) -> usize {
        self.progress.target.physical
    }
}

/// The rows and marks of a conversation that no slot holds at the moment.
/// Its last mark is its end.
pub(crate) struct Stash {
    planes: Vec<Vec<u8>>,
    pub marks: Vec<Mark>,
}

impl Stash {
    pub(crate) fn planes(&self) -> Vec<&[u8]> {
        self.planes.iter().map(Vec::as_slice).collect()
    }

    pub(crate) fn bytes(&self) -> usize {
        self.planes.iter().map(Vec::len).sum::<usize>()
            + self.marks.iter().map(|m| m.bytes.len()).sum::<usize>()
    }
}

/// The token rows among the planes of a conversation.
pub(crate) fn ledger<'a>(plan: &Plan, planes: &[&'a [u8]]) -> &'a [u8] {
    plan.planes()
        .iter()
        .position(|p| p.component == Component::Positions(Stream::Target))
        .map_or(&[], |i| planes[i])
}

/// Whether the first `rows` rows of a ledger name their last picture in full.
/// Each row of a picture holds an eighth of its digest.
pub(crate) fn whole(ledger: &[u8], rows: usize) -> bool {
    let picture = |row: &&[u8]| Token::parse(row).is_ok_and(|t| t.media != 0);
    let last = ledger[..rows * Token::BYTES].rchunks_exact(Token::BYTES);
    matches!(last.take(8).take_while(picture).count(), 0 | 8)
}

impl Cache {
    pub(crate) fn planes(&self) -> Result<Vec<&[u8]>> {
        (0..self.storage.len()).map(|i| self.visible(i)).collect()
    }

    pub(crate) fn mark(&self, turn: bool) -> Result<Mark> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.plan.prompt_bytes()?)?;
        for (i, plane) in self.plan.planes().iter().enumerate() {
            bytes.extend_from_slice(&self.visible(i)?[plane.undo(self.progress)]);
        }
        Ok(Mark {
            progress: self.progress,
            bytes: Arc::new(bytes),
            turn,
        })
    }

    /// The same for rows that a window is about to add. `state` appends what a
    /// component holds after them.
    pub(in super::super) fn mark_at(
        &self,
        progress: Progress,
        mut state: impl FnMut(Component, &mut Vec<u8>) -> Result<()>,
    ) -> Result<Mark> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.plan.prompt_bytes()?)?;
        for plane in self.plan.planes() {
            let end = bytes.len() + plane.undo(progress).len();
            if end > bytes.len() {
                state(plane.component, &mut bytes)?;
            }
            ensure!(bytes.len() == end, "wrong Qwen4 {:?} state length", plane.component);
        }
        Ok(Mark { progress, bytes: Arc::new(bytes), turn: false })
    }

    /// Only for a mark of the rows this cache holds.
    pub(crate) fn rewind(&mut self, mark: &Mark) -> Result<()> {
        ensure!(
            mark.rows() <= self.progress.target.physical,
            "Qwen4 mark is ahead of its conversation"
        );
        self.resume(None, mark)
    }

    /// Replace everything here by another conversation's rows up to `mark`.
    pub(crate) fn adopt(&mut self, planes: &[&[u8]], mark: &Mark) -> Result<()> {
        ensure!(
            planes.len() == self.storage.len() && mark.rows() <= self.capacity,
            "Qwen4 conversation does not fit this slot"
        );
        self.resume(Some(planes), mark)
    }

    fn resume(&mut self, planes: Option<&[&[u8]]>, mark: &Mark) -> Result<()> {
        let plan = self.plan.planes.clone();
        let mut dst = self.destinations()?;
        if let Some(planes) = planes {
            let settled = |i: usize| plan[i].undo(mark.progress).start;
            ensure!(
                (0..plan.len()).all(|i| planes[i].len() >= settled(i)),
                "short Qwen4 conversation"
            );
            dst.slices.par_iter_mut().enumerate().for_each(|(i, out)| {
                let n = settled(i);
                out[..n].copy_from_slice(&planes[i][..n]);
            });
        }
        let mut bytes = mark.bytes.as_slice();
        for (plane, out) in plan.iter().zip(&mut dst.slices) {
            let range = plane.undo(mark.progress);
            let (src, rest) = bytes.split_at(range.len());
            out[range].copy_from_slice(src);
            bytes = rest;
        }
        dst.rebranch(mark.progress);
        Ok(())
    }

    /// Memory that `stash` takes with these marks, at most.
    pub(crate) fn stash_bytes(&self, marks: &[Mark]) -> Result<usize> {
        let marks = marks.iter().map(|m| m.bytes.len()).sum::<usize>();
        let live = self.planes()?.into_iter().map(<[u8]>::len).sum::<usize>();
        Ok(live + marks)
    }

    /// Copy up to `most` bytes for a later `stash`. False if none are left.
    pub(crate) fn copy_ahead(&self, copy: &mut Vec<Vec<u8>>, most: usize) -> Result<bool> {
        copy.resize_with(self.storage.len(), Vec::new);
        for ((plane, src), out) in self.plan.planes().iter().zip(self.planes()?).zip(copy) {
            let end = plane.undo(self.progress).start;
            if out.len() < end {
                out.try_reserve_exact(end - out.len())?;
                out.extend_from_slice(&src[out.len()..end.min(out.len() + most)]);
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// What a copy can keep when this conversation goes on: rows that do not
    /// change any more.
    pub(crate) fn settled(&self, copy: &mut [Vec<u8>]) {
        for (plane, out) in self.plan.planes().iter().zip(copy) {
            let end = plane.undo(self.progress).start;
            // It may have room for more than has been copied yet.
            out.truncate(end);
            out.shrink_to(end);
        }
    }

    /// `copy` is what `copy_ahead` has copied of these rows, or empty. `old`: a
    /// forgotten conversation, whose memory is ready to be written.
    pub(crate) fn stash(&self, mut marks: Vec<Mark>, mut copy: Vec<Vec<u8>>, old: Option<Stash>) -> Result<Stash> {
        copy.resize_with(self.storage.len(), Vec::new);
        for (out, mut old) in copy.iter_mut().zip(old.into_iter().flat_map(|old| old.planes)) {
            if out.is_empty() {
                old.clear();
                *out = old;
            }
        }
        let live = self.planes()?;
        let planes = self.plan.planes().par_iter().zip(live).zip(copy);
        let planes = planes
            .map(|((plane, src), mut out)| {
                let end = plane.undo(self.progress).start;
                out.try_reserve_exact(end - out.len())?;
                out.extend_from_slice(&src[out.len()..end]);
                out.shrink_to(end);
                Ok(out)
            })
            .collect::<Result<_>>()?;
        if marks.last().is_none_or(|m| m.progress != self.progress) {
            marks.push(self.mark(false)?);
        }
        Ok(Stash { planes, marks })
    }
}
