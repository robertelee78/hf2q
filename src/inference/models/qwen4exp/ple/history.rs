use super::super::cache::{Payload, Prepared, Request};
use super::{check, Batch, Cache, Component, Ticket, Token, HEADS, TAIL};
use anyhow::{ensure, Result};
use std::sync::atomic::AtomicBool;

/// Borrowed staging only. A G1 ticket fences both the source of the lookback
/// and the destination of every staged boundary. Dropping this publishes nothing.
pub struct Pending<'a> {
    ticket: Ticket,
    tokens: &'a [Token],
    hashes: &'a [[u64; HEADS]],
    tails: &'a [u8],
    boundaries: &'a [usize],
    cancel: &'a AtomicBool,
    recurrent: &'a mut [(usize, mlx_native::MlxBuffer)],
}

impl<'a> Batch<'a> {
    /// Channel-major, oldest first. Empty denotes nine zero positions at a
    /// fresh sequence. EOS masks hash context, not the learned convolution.
    pub fn history<'c>(&self, cache: &'c Cache) -> Result<&'c [u8]> {
        ensure!(cache.ticket() == self.ticket, "stale Qwen4 PLE history");
        if self.tokens[0].segment != cache.progress().target.segment {
            return Ok(&[]);
        }
        cache.read(Component::PleConvolution)
    }

    /// Normalized gated values are the settled `[T,4H]` producer, in G1's
    /// precision. Keep source bits, not the convolved output or gated values.
    /// Each cumulative physical end is an exact permitted speculative cut.
    pub fn roll(
        self,
        cache: &Cache,
        normalized: &[u8],
        boundaries: &'a [usize],
    ) -> Result<Pending<'a>> {
        check(self.cancel)?;
        let initial = self.history(cache)?;
        let channels = 4 * self.values.len() / self.tokens.len();
        let plane = cache
            .plan()
            .planes()
            .iter()
            .find(|p| p.component == Component::PleConvolution)
            .expect("checked at gather");
        let stride = plane.row_bytes;
        let word = stride / (channels * TAIL);
        ensure!(
            normalized.len() == self.tokens.len() * channels * word,
            "wrong Qwen4 PLE normalized span"
        );
        ensure!(
            boundaries.len() <= self.tails.len() / stride
                && boundaries.first().is_some_and(|&n| n > 0)
                && boundaries.last() == Some(&self.tokens.len())
                && boundaries.windows(2).all(|w| w[0] < w[1]),
            "invalid or excessive Qwen4 PLE rollback boundaries"
        );
        // Carry indices, not a second cache. Only materialize the nine rows at
        // an actual rollback boundary; packed segments cannot inherit a tail.
        let mut keep = [None; TAIL];
        let mut old = if initial.is_empty() { 0 } else { TAIL };
        let mut segment = self.tokens[0].segment;
        let mut first = 0;
        for (&end, out) in boundaries.iter().zip(self.tails.chunks_exact_mut(stride)) {
            check(self.cancel)?;
            for i in first..end {
                let token = self.tokens[i];
                if token.segment != segment {
                    keep.fill(None);
                    old = 0;
                    segment = token.segment;
                }
                if token.valid {
                    keep.rotate_left(1);
                    keep[TAIL - 1] = Some(i);
                    old = old.saturating_sub(1);
                }
            }
            for (ch, dst) in out.chunks_exact_mut(TAIL * word).enumerate() {
                if old != 0 {
                    let stop = (ch + 1) * TAIL * word;
                    dst[..old * word].copy_from_slice(&initial[stop - old * word..stop]);
                }
                for (source, cell) in keep[old..]
                    .iter()
                    .zip(dst[old * word..].chunks_exact_mut(word))
                {
                    if let Some(i) = source {
                        let at = (i * channels + ch) * word;
                        cell.copy_from_slice(&normalized[at..at + word]);
                    } else {
                        cell.fill(0);
                    }
                }
            }
            first = end;
        }
        Ok(Pending {
            ticket: self.ticket,
            tokens: self.tokens,
            hashes: self.hashes,
            tails: &self.tails[..boundaries.len() * stride],
            boundaries,
            cancel: self.cancel,
            recurrent: &mut [],
        })
    }
}

impl<'a> Pending<'a> {
    pub(in super::super) fn exchange(
        mut self,
        rows: &'a mut [(usize, mlx_native::MlxBuffer)],
    ) -> Self {
        self.recurrent = rows;
        self
    }

    /// A producer failure drops the *entire* transaction. G1 alone publishes
    /// accepted tokens, original-ID lookback, all other planes and the tails.
    /// `draft` is empty or supplies the exact MTP span paired with each step.
    pub fn prepare<'c>(
        self,
        slot: &'c mut Cache,
        draft: &[&[Token]],
        pending_limit: usize,
        retain: usize,
        mut other: impl FnMut(usize, Request) -> Result<Payload<'a>>,
    ) -> Result<Prepared<'c, 'a>> {
        ensure!(
            draft.is_empty() || draft.len() == self.boundaries.len(),
            "unpaired PLE/MTP boundaries"
        );
        let mut tx = slot
            .transaction(self.ticket, pending_limit)?
            .exchange(self.recurrent)?;
        let mut first = 0;
        for (step, &end) in self.boundaries.iter().enumerate() {
            check(self.cancel)?;
            let hashes = bytemuck::cast_slice(&self.hashes[first..end]);
            let stride = self.tails.len() / self.boundaries.len();
            let tail = &self.tails[step * stride..(step + 1) * stride];
            tx.stage(
                &self.tokens[first..end],
                draft.get(step).copied().unwrap_or_default(),
                |request| match request.plane.component {
                    Component::PleHashes => Ok(Payload::Host(hashes)),
                    Component::PleConvolution => Ok(Payload::Host(tail)),
                    _ => other(step, request),
                },
            )?;
            first = end;
        }
        let prepared = tx.prepare(retain)?;
        check(self.cancel)?;
        Ok(prepared)
    }
}
