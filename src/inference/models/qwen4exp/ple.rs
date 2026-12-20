//! ADR-069 L1. The immutable table is model-owned. All history comes from the
//! target cache, including the original IDs under any image/video embeddings.

mod admission;
mod history;
#[cfg(test)]
mod replay;
mod storage;
#[cfg(test)]
pub(crate) mod tests;

use super::cache::{Cache, Component, Cursor, Ticket, Token};
use crate::convert::arch::qwen4exp::VerifiedSet;
use crate::input::config_parser::qwen4::PLE_LAYER;
use anyhow::{ensure, Context, Result};
use mlx_native::{gguf::MetadataValue, GgmlType, GgufFile, MlxDevice};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub(crate) use admission::Capacity;
pub use admission::{Budget, Charge, Comparison, Envelope, Measurement, Placement};
pub use history::Pending;
pub use storage::Timing;

pub(crate) const TABLE: &str = "per_layer_token_embd.weight";
const HEADS: usize = 16;
const EOS: u32 = 248044;
const TAIL: usize = 9;

struct Hash {
    multipliers: [u64; 3],
    sizes: [u64; HEADS],
    offsets: [u64; HEADS],
}

fn controls<const N: usize>(gguf: &GgufFile, key: &str) -> Result<[u64; N]> {
    let Some(MetadataValue::Array(values)) = gguf.metadata(key) else {
        anyhow::bail!("missing Qwen4 {key}")
    };
    ensure!(values.len() == N, "wrong Qwen4 {key} count");
    let mut result = [0; N];
    for (out, value) in result.iter_mut().zip(values) {
        let MetadataValue::Uint64(n) = value else {
            anyhow::bail!("expected Qwen4 U64 {key}")
        };
        *out = *n;
    }
    Ok(result)
}

impl Hash {
    fn read(gguf: &GgufFile) -> Result<Self> {
        // C1/C2 check the exact primes, SplitMix constants for PLE ordinal 0,
        // and configuration ID 2. Read those controls, never regenerate them.
        ensure!(
            matches!(gguf.metadata("qwen4exp.ple.layers"), Some(MetadataValue::Array(layers))
            if matches!(layers.as_slice(), [MetadataValue::Int32(i)] if *i == PLE_LAYER as i32)),
            "Qwen4 requires zero-based PLE decoder {PLE_LAYER}"
        );
        Ok(Self {
            multipliers: controls(gguf, "qwen4exp.ple.layer_multipliers")?,
            sizes: controls(gguf, "qwen4exp.ple.head_vocab_sizes")?,
            offsets: controls(gguf, "qwen4exp.ple.head_offsets")?,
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

/// Cloned from the owning physical member after complete split-set verification.
/// No pathname, full-model mapping or new tokenizer is needed for subsequent I/O.
pub struct Descriptor {
    file: File,
    start: u64,
    rows: usize,
    width: usize,
    codec: GgmlType,
    hash: Hash,
    identity: [u8; 32],
}

impl Descriptor {
    fn row_bytes(&self) -> usize {
        self.width / self.codec.block_values() as usize * self.codec.block_bytes() as usize
    }

    pub fn open(manifest: &Path) -> Result<Self> {
        Self::from_set(&VerifiedSet::open(manifest)?)
    }

    pub(crate) fn from_set(set: &VerifiedSet) -> Result<Self> {
        let gguf = set.text();
        let table = gguf.tensor_source(TABLE)?;
        let info = table.tensor_info();
        let [rows, width] = info.shape[..] else {
            anyhow::bail!("Qwen4 PLE table must have rank two")
        };
        let hash = Hash::read(gguf)?;
        let active = hash.extent()?;
        let range = table.range();
        let codec = info.ggml_type;
        let precision = match (codec, width) {
            (GgmlType::BF16, 1 | 128) => "BF16",
            (GgmlType::Q8_0, 128) => "Q8_0",
            _ => anyhow::bail!("unsupported Qwen4 PLE storage or width"),
        };
        let row_bytes = width / codec.block_values() as usize * codec.block_bytes() as usize;
        ensure!(
            gguf.metadata_string("hf2q.qwen4.table_precision") == Some(precision)
                && gguf.metadata_u32("qwen4exp.embedding_length") == Some((width * HEADS) as u32)
                && active.next_multiple_of(512) == rows
                && range.end - range.start == (rows * row_bytes) as u64,
            "invalid Qwen4 PLE layout"
        );
        Ok(Self {
            file: table.try_clone_file()?,
            start: range.start,
            rows,
            width,
            codec,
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
    tails: &'a mut [u8],
    ticket: Ticket,
    cancel: &'a AtomicBool,
    timing: Timing,
    // SSD reads are joined before this borrow escapes. Share the admitted
    // workers with the row-local CPU router, not a second set of stacks.
    pub(super) workers: Option<&'a rayon::ThreadPool>,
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
                && plane.precision == Some(self.charge.envelope.precision),
            "Qwen4 PLE cache geometry or precision mismatch"
        );
        self.source.hash.select(
            from,
            tokens,
            &mut self.hashes[offset..offset + tokens.len()],
        )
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
                tails,
                ticket: cache.ticket(),
                cancel: stop,
                // Wall and transfer figures belong to the entire gather.
                timing,
                workers: None,
            });
            offset = end;
        }
        Ok(batches)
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
            tails: &mut self.tails,
            ticket: cache.ticket(),
            cancel,
            timing,
            workers: match &self.storage {
                storage::Storage::SsdPrefetch(pool) => Some(pool),
                _ => None,
            },
        })
    }
}

impl Batch<'_> {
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
