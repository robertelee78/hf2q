//! The disk image partitions the existing G1 planes at complete QSA groups.
//! Full pages never contain a provisional pool or a recurrent state. The
//! remainder and both undo journals belong to a single turn publication.
use super::{Cache, Prompt};
use crate::inference::models::qwen4exp::cache::{
    transaction::validate, Component, Cursor, Fingerprint, Plan, Plane, Progress, Stream, Token,
};
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    ops::Range,
};

pub(super) const PAGE: usize = 1024;
pub(super) const CUTS: usize = 3;

// Every stream is contiguous and valid. The draft block's trails by a row.
// Size from the plan, never lengths chosen by a disk plane. Recompute all
// real cursors (including lookback) from the restored position ledger.
fn shape(plan: &Plan, n: usize) -> Progress {
    let cursor = |n| Cursor {
        physical: n,
        valid: n,
        segment_valid: n,
        ..Cursor::default()
    };
    Progress {
        target: cursor(n),
        mtp: cursor(if plan.mtp { n.saturating_sub(1) } else { 0 }),
    }
}

#[derive(Clone, Copy)]
pub(super) struct Part {
    start: Progress,
    end: Progress,
    tail: bool,
}

impl Part {
    pub(super) fn page(plan: &Plan, i: usize) -> Self {
        Self {
            start: shape(plan, i * PAGE),
            end: shape(plan, (i + 1) * PAGE),
            tail: false,
        }
    }

    pub(super) fn tail(plan: &Plan, n: usize) -> Self {
        Self {
            start: shape(plan, n / PAGE * PAGE),
            end: shape(plan, n),
            tail: true,
        }
    }

    fn range(self, p: Plane) -> Range<usize> {
        let last = p.undo(self.end);
        p.undo(self.start).start..if self.tail { last.end } else { last.start }
    }

    pub(super) fn bytes(self, plan: &Plan) -> usize {
        plan.planes().iter().map(|&p| self.range(p).len()).sum()
    }

    pub(super) fn emit(self, cache: &Cache, dst: &mut impl Write) -> Result<()> {
        for (i, &p) in cache.plan.planes().iter().enumerate() {
            let range = self.range(p);
            if !range.is_empty() {
                dst.write_all(&cache.visible(i)?[range])?;
            }
        }
        Ok(())
    }

    pub(super) fn fill(self, cache: &mut Cache, src: &mut impl Read) -> Result<()> {
        ensure!(
            cache.progress == Progress::default() && self.end.target.physical <= cache.capacity,
            "Qwen4 restore requires unpublished storage"
        );
        for (plane, &p) in cache.storage.iter_mut().zip(cache.plan.planes()) {
            let range = self.range(p);
            if !range.is_empty() {
                let dst = &mut plane.write()?[range];
                src.read_exact(dst)?;
                validate(p, self.end, dst)?;
            }
        }
        Ok(())
    }
}

pub(super) fn check_plan(plan: &Plan) -> Result<()> {
    ensure!(!plan.packed, "incompatible Qwen4 archive plan");
    Ok(())
}

// Prefix hashes only select a candidate. The owner still walks every ID
// before giving the request credit, after authenticating the entire image.
pub(super) fn prefixes(ledger: &[u8], cuts: [usize; CUTS]) -> Result<[Fingerprint; CUTS]> {
    let mut result = [[0; 32]; CUTS];
    let mut order = [0, 1, 2];
    order.sort_unstable_by_key(|&i| cuts[i]);
    let mut h = Sha256::new();
    let mut pos = 0;
    for i in order {
        let end = cuts[i] * Token::BYTES;
        for row in ledger
            .get(pos..end)
            .context("short Qwen4 archive ledger")?
            .chunks_exact(Token::BYTES)
        {
            h.update(&row[..4]);
        }
        pos = end;
        result[i] = h.clone().finalize().into();
    }
    Ok(result)
}

pub(super) fn ledger(cache: &Cache) -> Result<&[u8]> {
    cache.read(Component::Positions(Stream::Target))
}

pub(super) fn undo_bytes(plan: &Plan, n: usize) -> usize {
    plan.planes().iter().map(|p| p.undo(shape(plan, n)).len()).sum()
}

pub(super) fn read_mark(
    src: &mut impl Read,
    plan: &Plan,
    mark: &mut Prompt,
    n: usize,
) -> Result<()> {
    mark.saved = None;
    mark.bytes.clear();
    let len = undo_bytes(plan, n);
    mark.bytes.try_reserve_exact(len)?;
    mark.bytes.resize(len, 0);
    src.read_exact(&mut mark.bytes)?;
    let mut bytes = &mark.bytes[..];
    for &p in plan.planes() {
        let (slice, rest) = bytes.split_at(p.undo(shape(plan, n)).len());
        validate(p, shape(plan, n), slice)?;
        bytes = rest;
    }
    Ok(())
}

/// Authentication and the last fallible ledger walk precede publication.
/// A restored mark is an ancestor, not a snapshot of the new live revision.
pub(super) fn publish(
    cache: &mut Cache,
    marks: [&mut Prompt; 2],
    cuts: [usize; CUTS],
    ids: [Fingerprint; CUTS],
    spans: &[crate::core::qwen4_encoding::Span],
) -> Result<()> {
    let mut cursors = [Progress::default(); CUTS];
    let mut current = Progress::default();
    let mtp = cache.plan.mtp;
    let mut before = None;
    let index = cache.index(Component::Positions(Stream::Target))?;
    let ledger = &cache.storage[index].read()?[..cuts[0] * Token::BYTES];
    ensure!(prefixes(ledger, cuts)? == ids, "wrong Qwen4 archive prefix");
    for (i, row) in ledger.chunks_exact(Token::BYTES).enumerate() {
        let token = Token::parse(row)?;
        ensure!(
            token.valid
                && token.segment == 0
                && token.absolute as usize == i
                && token.rope == crate::core::qwen4_encoding::Span::rope(spans, i),
            "incompatible Qwen4 position"
        );
        current.target.push(token, false)?;
        if let Some(before) = before.replace(token).filter(|_| mtp) {
            current.mtp.push(before, false)?;
        }
        for (dst, n) in cursors.iter_mut().zip(cuts) {
            if n == i + 1 {
                *dst = current;
            }
        }
    }
    let previous = cache.ticket.revision;
    cache.destinations()?.rebranch(current);
    for (mark, cursor) in marks.into_iter().zip(&cursors[1..]) {
        if cursor.target.physical != 0 {
            let mut ticket = cache.ticket;
            ticket.revision = previous;
            mark.saved = Some((ticket, *cursor));
        }
    }
    Ok(())
}
