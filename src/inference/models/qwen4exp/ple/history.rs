use super::super::cache::{Payload, Prepared, Request, Spare};
use super::{check, Batch, Cache, Component, Ticket, Token, HEADS, TAIL};
use anyhow::{ensure, Result};
use std::sync::atomic::AtomicBool;

/// Borrowed staging only. A G1 ticket fences both the source of the lookback
/// and the destination of every staged boundary. Dropping this publishes nothing.
pub struct Pending<'a> {
    ticket: Ticket,
    tokens: &'a [Token],
    hashes: &'a [[u64; HEADS]],
    tail: &'a [u8],
    cancel: &'a AtomicBool,
    spares: Vec<Spare<'a>>,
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
    /// Only the first `keep` rows of the window become history. None: the
    /// device already wrote the next history, and it comes with `exchange`.
    pub fn roll(
        mut self,
        cache: &Cache,
        normalized: Option<&[u8]>,
        keep: usize,
    ) -> Result<Pending<'a>> {
        check(self.cancel)?;
        ensure!(
            (1..=self.tokens.len()).contains(&keep)
                && self.tokens.iter().all(|t| t.valid && t.segment == 0),
            "wrong Qwen4 PLE span"
        );
        let Some(normalized) = normalized else {
            return Ok(self.pend(&[], keep));
        };
        let initial = self.history(cache)?;
        let channels = 4 * self.values.len() / self.tokens.len();
        let normalized: &[f32] = bytemuck::cast_slice(normalized);
        ensure!(
            normalized.len() == self.tokens.len() * channels,
            "wrong Qwen4 PLE normalized span"
        );
        let initial: &[f32] = bytemuck::cast_slice(initial);
        let tails = std::mem::take(&mut self.tails);
        let tails = &mut tails[..channels * TAIL * 4];
        let old = TAIL.saturating_sub(keep);
        let first = keep.saturating_sub(TAIL);
        for (ch, dst) in bytemuck::cast_slice_mut::<u8, f32>(tails)
            .chunks_exact_mut(TAIL)
            .enumerate()
        {
            let (kept, new) = dst.split_at_mut(old);
            if initial.is_empty() {
                kept.fill(0.0);
            } else {
                kept.copy_from_slice(&initial[(ch + 1) * TAIL - old..][..old]);
            }
            for (cell, row) in new.iter_mut().zip(first..) {
                *cell = normalized[row * channels + ch];
            }
        }
        Ok(self.pend(tails, keep))
    }

    fn pend(self, tail: &'a [u8], keep: usize) -> Pending<'a> {
        Pending {
            ticket: self.ticket,
            tokens: &self.tokens[..keep],
            hashes: &self.hashes[..keep],
            tail,
            cancel: self.cancel,
            spares: Vec::new(),
        }
    }
}

impl<'a> Pending<'a> {
    pub(in super::super) fn exchange(mut self, spares: Vec<Spare<'a>>) -> Self {
        self.spares = spares;
        self
    }

    /// A producer failure drops the *entire* transaction. G1 alone publishes
    /// accepted tokens, original-ID lookback, all other planes and the tails.
    /// `draft` holds the rows of the native draft block that go with them.
    pub fn prepare<'c>(
        self,
        slot: &'c mut Cache,
        draft: &[Token],
        pending_limit: usize,
        mut other: impl FnMut(Request) -> Result<Payload<'a>>,
    ) -> Result<Prepared<'c, 'a>> {
        let mut tx = slot
            .transaction(self.ticket, pending_limit)?
            .exchange(self.spares)?;
        let hashes = bytemuck::cast_slice(self.hashes);
        tx.stage(self.tokens, draft, |request| match request.plane.component {
            Component::PleHashes => Ok(Payload::Host(hashes)),
            Component::PleConvolution => Ok(Payload::Host(self.tail)),
            _ => other(request),
        })?;
        let prepared = tx.prepare(self.tokens.len())?;
        check(self.cancel)?;
        Ok(prepared)
    }
}
