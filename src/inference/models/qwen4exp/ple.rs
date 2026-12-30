//! ADR-069 L1. The immutable table is model-owned. All history comes from the
//! target cache, including the original IDs under any image/video embeddings.

mod admission;
mod history;
mod storage;

use super::cache::{Cache, Component, Cursor, Precision, Ticket, Token};
use super::files::{integers, Files, Stored};
use anyhow::{ensure, Context, Result};
use mlx_native::{GgufFile, MlxDevice};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub(crate) use admission::Capacity;
pub use admission::{Budget, Charge, Envelope, Placement};
pub use history::Pending;
pub use storage::Timing;

pub(crate) const TABLE: &str = "per_layer_token_embd.weight";
const HEADS: usize = 16;
const EOS: u32 = 248044;
pub(super) const TAIL: usize = 9;

/// The metadata that decides which rows of the table a token reads.
pub(crate) const CONTROLS: [&str; 3] = [
    "qwen4exp.ple.layer_multipliers",
    "qwen4exp.ple.head_vocab_sizes",
    "qwen4exp.ple.head_offsets",
];

struct Hash {
    multipliers: [u64; 3],
    sizes: [u64; HEADS],
    offsets: [u64; HEADS],
}

fn controls<const N: usize>(gguf: &GgufFile, key: &str) -> Result<[u64; N]> {
    integers(gguf, key)?
        .try_into()
        .map_err(|v: Vec<u64>| anyhow::anyhow!("{key} has {} values, expected {N}", v.len()))
}

impl Hash {
    /// Without a table every token reads row 0 of nothing.
    const NONE: Self = Self { multipliers: [0; 3], sizes: [1; HEADS], offsets: [0; HEADS] };

    fn read(gguf: &GgufFile) -> Result<Self> {
        Ok(Self {
            multipliers: controls(gguf, CONTROLS[0])?,
            sizes: controls(gguf, CONTROLS[1])?,
            offsets: controls(gguf, CONTROLS[2])?,
        })
    }

    fn extent(&self) -> Result<usize> {
        let mut end = 0u64;
        for (&offset, &size) in self.offsets.iter().zip(&self.sizes) {
            ensure!(
                size != 0 && offset == end,
                "noncontiguous Qwen4 PLE vocabulary"
            );
            end = end
                .checked_add(size)
                .context("Qwen4 PLE vocabulary overflow")?;
        }
        Ok(end.try_into()?)
    }

    fn select(&self, from: Cursor, tokens: &[Token], rows: &mut [[u64; HEADS]]) -> Result<()> {
        let [a, b, c] = self.multipliers;
        let [mut older, mut previous] = from.lookback;
        let mut segment = from.segment;
        for (i, (token, dst)) in tokens.iter().zip(rows).enumerate() {
            ensure!(
                token.id < 248320,
                "invalid Qwen4 PLE token {i}: {}",
                token.id
            );
            if segment != token.segment {
                segment = token.segment;
                previous = EOS;
            }
            // Mask *preceding* EOS, not current EOS and not the chat end ID.
            if previous == EOS {
                older = EOS;
            }
            let id = if token.valid { token.id } else { EOS };
            let pair = (u64::from(id) * a) ^ (u64::from(previous) * b);
            let triple = pair ^ (u64::from(older) * c);
            for (h, row) in dst.iter_mut().enumerate() {
                let hash = if h < HEADS / 2 { pair } else { triple };
                *row = self.offsets[h] + hash % self.sizes[h];
            }
            older = previous;
            previous = id;
        }
        Ok(())
    }
}

/// The rows of the n-gram table in whatever type the file stores them.
/// No pathname, full-model mapping or new tokenizer is needed for subsequent I/O.
pub struct Descriptor {
    /// None: the model was made without one.
    table: Option<Stored>,
    rows: usize,
    width: usize,
    hash: Hash,
    identity: [u8; 32],
}

/// Rows the token hashes of this model can reach.
pub(crate) fn rows_needed(gguf: &GgufFile) -> Result<usize> {
    Hash::read(gguf)?.extent()
}

impl Descriptor {
    pub(crate) fn from_set(set: &Files) -> Result<Self> {
        let gguf = set.text();
        let width = 128;
        if !gguf.has_table() {
            let identity = set.identity();
            return Ok(Self { table: None, rows: 0, width, hash: Hash::NONE, identity });
        }
        let hash = Hash::read(gguf)?;
        let active = hash.extent()?;
        let rows = gguf
            .tensor_info(TABLE)
            .and_then(|info| info.shape.first().copied())
            .with_context(|| format!("{TABLE} is missing"))?;
        ensure!(
            rows >= active,
            "{TABLE} has {rows} rows, but its vocabulary needs {active}"
        );
        Ok(Self {
            table: Some(gguf.stored(TABLE, rows, width)?),
            rows,
            width,
            hash,
            identity: set.identity(),
        })
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub fn embedding_width(&self) -> usize {
        HEADS * self.width
    }

    /// Explicit placement for a comparison arm or operator override. Admission
    /// precedes the first payload read or allocation, including on retry.
    pub fn load(
        &self,
        placement: Placement,
        envelope: Envelope,
        device: Option<&MlxDevice>,
        cancel: &AtomicBool,
    ) -> Result<Reader<'_>> {
        let charge = self.admit(placement, envelope)?;
        check(cancel)?;
        let storage = storage::Storage::load(self, placement, envelope, device, cancel)?;
        let hashes = filled(envelope.tokens, [0; HEADS])?;
        let values = filled(envelope.tokens * self.embedding_width(), 0)?;
        let tails = filled(charge.pending_history_bytes, 0)?;
        check(cancel)?;
        Ok(Reader {
            source: self,
            storage,
            hashes,
            values,
            tails,
            charge,
        })
    }
}

fn check(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Acquire), "Qwen4 PLE cancelled");
    Ok(())
}

fn filled<T: Copy>(n: usize, value: T) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(n)?;
    result.resize(n, value);
    Ok(result)
}

/// One bounded workspace per active reader. A borrow spans gather through G1
/// publication; no second batch can overwrite pending hashes or rollback tails.
pub struct Reader<'d> {
    source: &'d Descriptor,
    storage: storage::Storage,
    hashes: Vec<[u64; HEADS]>,
    values: Vec<u16>,
    tails: Vec<u8>,
    charge: Charge,
}

pub struct Batch<'a> {
    tokens: &'a [Token],
    hashes: &'a [[u64; HEADS]],
    values: &'a [u16],
    width: usize,
    tails: &'a mut [u8],
    ticket: Ticket,
    cancel: &'a AtomicBool,
    timing: Timing,
}

/// A batch whose values the graph has taken. The reader is free for other
/// lanes until `Reader::resume`.
pub(super) struct Held {
    hashes: Vec<[u64; HEADS]>,
    ticket: Ticket,
    timing: Timing,
}

impl Reader<'_> {
    pub fn charge(&self) -> Charge {
        self.charge
    }

    fn select(&mut self, cache: &Cache, tokens: &[Token], offset: usize) -> Result<()> {
        let from = cache.progress().target;
        ensure!(
            self.source.identity == cache.plan().model_set(),
            "foreign Qwen4 PLE model set"
        );
        ensure!(
            !tokens.is_empty()
                && tokens.len() <= self.hashes.len() - offset
                && tokens.len() <= cache.capacity() - from.physical,
            "Qwen4 PLE batch exceeds admitted window"
        );
        let plane = cache
            .plan()
            .planes()
            .iter()
            .find(|p| p.component == Component::PleConvolution)
            .context("missing G1 PLE plane")?;
        ensure!(
            plane.row_bytes == self.charge.history_bytes
                && plane.precision == Some(Precision::F32),
            "Qwen4 PLE cache geometry or precision mismatch"
        );
        self.source.hash.select(
            from,
            tokens,
            &mut self.hashes[offset..offset + tokens.len()],
        )
    }

    /// Start to bring the table rows of `ahead`, the tokens after `read`, into
    /// memory. A window reads them the same way if this fails or comes late.
    pub(super) fn prefetch(&self, read: &[Token], ahead: &[Token]) {
        let Some(first) = ahead.first() else {
            return;
        };
        let mut from = Cursor { segment: first.segment, ..Cursor::default() };
        let id = |t: &Token| if t.valid { t.id } else { EOS };
        for token in &read[read.len().saturating_sub(2)..] {
            from.lookback = [from.lookback[1], id(token)];
        }
        let mut rows = vec![[0; HEADS]; ahead.len()];
        if self.source.hash.select(from, ahead, &mut rows).is_ok() {
            self.storage.prefetch(self.source, rows);
        }
    }

    /// One physical gather, with independent lookbacks and one pending
    /// boundary per lane. No additional resident table or tail allocation.
    pub(super) fn gather_lanes<'a>(
        &'a mut self,
        lanes: &[(&Cache, &'a [Token])],
        stop: &'a AtomicBool,
        layer: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<Batch<'a>>> {
        let start = Instant::now();
        check(stop)?;
        ensure!(
            !lanes.is_empty() && lanes.len() <= self.charge.envelope.boundaries,
            "Qwen4 PLE lane count exceeds pending admission"
        );
        let mut total = 0;
        for &(cache, tokens) in lanes {
            self.select(cache, tokens, total)?;
            total += tokens.len();
        }
        let width = self.source.embedding_width();
        let hashes = &self.hashes[..total];
        let values = &mut self.values[..total * width];
        let timing = self
            .storage
            .gather(self.source, hashes, values, stop, start, layer)?;
        check(stop)?;
        let mut batches = Vec::with_capacity(lanes.len());
        let mut offset = 0;
        for (&(cache, tokens), tails) in lanes
            .iter()
            .zip(self.tails.chunks_exact_mut(self.charge.history_bytes))
        {
            let end = offset + tokens.len();
            batches.push(Batch {
                tokens,
                hashes: &hashes[offset..end],
                values: &values[offset * width..end * width],
                width,
                tails,
                ticket: cache.ticket(),
                cancel: stop,
                // Wall and transfer figures belong to the entire gather.
                timing,
            });
            offset = end;
        }
        Ok(batches)
    }

    /// The batches of a window again, for the same tokens, without values.
    pub(super) fn resume<'a>(
        &'a mut self,
        held: &'a [Held],
        tokens: impl Iterator<Item = &'a [Token]>,
        stop: &'a AtomicBool,
    ) -> Vec<Batch<'a>> {
        let width = self.source.embedding_width();
        held.iter()
            .zip(tokens)
            .zip(self.tails.chunks_exact_mut(self.charge.history_bytes))
            .map(|((held, tokens), tails)| Batch {
                tokens,
                hashes: &held.hashes,
                values: &[],
                width,
                tails,
                ticket: held.ticket,
                cancel: stop,
                timing: held.timing,
            })
            .collect()
    }

    /// Run independent, settled layer work while an SSD gather is in flight.
    /// Every return path (including a failed layer) joins that scoped reader.
    pub fn gather<'a>(
        &'a mut self,
        cache: &Cache,
        tokens: &'a [Token],
        cancel: &'a AtomicBool,
        layer: impl FnOnce() -> Result<()>,
    ) -> Result<Batch<'a>> {
        let start = Instant::now();
        check(cancel)?;
        self.select(cache, tokens, 0)?;
        let hashes = &self.hashes[..tokens.len()];
        let values = &mut self.values[..tokens.len() * self.source.embedding_width()];
        let timing = self
            .storage
            .gather(self.source, hashes, values, cancel, start, layer)?;
        check(cancel)?;
        Ok(Batch {
            tokens,
            hashes,
            values,
            width: self.source.embedding_width(),
            tails: &mut self.tails,
            ticket: cache.ticket(),
            cancel,
            timing,
        })
    }
}

impl Batch<'_> {
    pub(super) fn hold(self) -> Held {
        Held { hashes: self.hashes.to_vec(), ticket: self.ticket, timing: self.timing }
    }

    pub fn hashes(&self) -> &[[u64; HEADS]] {
        self.hashes
    }

    /// Token-major, order-major, head-major BF16 words, no F16 conversion.
    pub fn bf16_bits(&self) -> &[u16] {
        self.values
    }

    pub fn timing(&self) -> Timing {
        self.timing
    }
}
