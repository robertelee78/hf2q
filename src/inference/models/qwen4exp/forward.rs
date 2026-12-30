//! ADR-069 G2/G3/D2. The Qwen4 graph. One call packs a window of rows for
//! each lane: prompt rows, or the last token of a conversation and the rows
//! proposed to follow it. The caller samples the target's rows one after the
//! other, and only the rows up to the first difference are kept.
mod block;
mod budget;
mod experts;
mod gpu;
mod load;
mod steer;

use super::{
    cache::{Cache, Component, Mark, Payload, Stream, Token},
    files::{Descriptor, Stored},
    layout::VOCAB,
    ple,
};
use crate::inference::glp::flash1017::AdmittedStandard;
use crate::input::config_parser::qwen4::{IMAGE_ID, LAYERS, PLE_LAYER, VIDEO_ID};
use crate::serve::sampler_pure::best;
use anyhow::{ensure, Context, Result};
use block::{Run, Scratch, Span, Streams};
pub use budget::{allot, Demand, Pace, GROUP, PIECE};
pub use gpu::matrix_units;
use gpu::{Gpu, Size, SMALL};
use half::bf16;
use load::{Block, Lin};
pub use load::{Refusal, Source};
use mlx_native::{DType, MlxBuffer as B, MlxDevice};
use rayon::prelude::*;
use std::{
    cell::RefCell,
    collections::HashMap,
    ops::Range,
    sync::atomic::{AtomicBool, Ordering},
};

/// Rows of all lanes in one window.
pub const WINDOW: usize = 4096;
/// The same for one prompt that nobody waits beside, where memory allows it.
pub const LONG: usize = 2 * WINDOW;
/// Most rows of one window that something is sampled from.
pub const EMITTED: usize = SMALL;
/// Rows a lane can propose at once.
pub const PROPOSALS: usize = 7;

/// Likeliest tokens of a draft. Those from the small output matrix are scored
/// exactly.
const NEAR: usize = 8;

/// Drafts look for these tokens only, which saves most of the time that reading
/// the small output matrix takes. Token numbers follow how common a token was
/// when the vocabulary was made: 99.99% of the tokens in recorded coding
/// sessions are among them. The last ones are marks such as the start of a tool
/// call. Once one of the last `RECENT` tokens is another one, as in Chinese
/// text, drafts read the whole matrix.
const COMMON: [Range<usize>; 2] = [0..96 << 10, VOCAB - 288..VOCAB];
const RECENT: usize = 32;

/// Drafting ends with the token that makes it less likely than this that all
/// proposals hold.
const SURE: f32 = 0.85;

const QSA: usize = LAYERS / 4;
const ATTN: [&str; 3] = [
    "hc_attn_norm.weight",
    "hc_attn_down_inject.weight",
    "hc_attn_up.weight",
];
const FFN: [&str; 3] = [
    "hc_ffn_norm.weight",
    "hc_ffn_down_inject.weight",
    "hc_ffn_up.weight",
];
const OUTPUT: [&str; 3] = [
    "output_hc_norm.weight",
    "output_hc_down.weight",
    "output_hc_up.weight",
];
const DRAFT: [&str; 3] = [
    "nextn.hc_head_norm.weight",
    "nextn.hc_head_down.weight",
    "nextn.hc_head_up.weight",
];

/// The matrices that read "mixed" after ATTN, in the attention and in the
/// DeltaNet layers, and after FFN.
const QSA_IN: [&str; 2] = ["heads", "index"];
const DELTA_IN: [&str; 2] = ["attn_qkv_gate.weight", "ssm_beta_alpha.weight"];
const FFN_IN: [&str; 2] = ["router", "ffn_gate_up_shexp.weight"];

pub struct Graph<'d> {
    gpu: Gpu<'d>,
    scratch: Scratch,
    /// For the short windows between two parts of a long one.
    beside: Scratch,
    open: Option<Window>,
    /// The next long window keeps F32 between its steps.
    exact: bool,
    parts: bool,
    descriptor: Descriptor,
    blocks: Vec<Block>,
    head: Block,
    /// None when memory is short: drafts then read the full output matrix.
    sketch: Option<Lin>,
    draft: Option<Block>,
    glp: Option<steer::Steering>,
    /// The mean of the streams after each layer from layer 1 on, at the last
    /// row of a window, while `hf2q calibrate` looks.
    seen: Option<RefCell<Vec<Vec<f32>>>>,
    /// Token rows in the file's own storage type, widened per lookup.
    embedding: Stored,
    table: memmap2::Mmap,
    weight_bytes: usize,
    paired: bool,
}

/// Soft rows in original placeholder order for this window only. They never
/// replace the IDs used for history, n-gram lookup or position tracking.
#[derive(Clone, Copy, Default)]
pub struct Media<'a> {
    pub image: &'a [f32],
    pub video: &'a [f32],
}

pub struct Lane<'a> {
    pub slot: &'a mut Cache,
    pub tokens: &'a [Token],
    pub media: Media<'a>,
    pub pending_limit: usize,
    /// None for prompt rows that nothing is sampled from. Otherwise how many
    /// of the last rows are proposals.
    pub proposed: Option<usize>,
    /// How many tokens to propose for the next window at most.
    pub draft: usize,
    /// Return a mark after so many rows, see `Graph::keeps`; 0: none.
    pub keep: usize,
    /// The prompt rows that the next window is likely to read.
    pub ahead: &'a [Token],
}

/// A window between two parts. What it has computed is in the scratch; the
/// conversations do not have it before its end.
struct Window {
    spans: Vec<Span>,
    /// The draft block's rows.
    trail: Vec<Span>,
    held: Vec<ple::Held>,
    x: Streams,
    /// The next layer.
    layer: usize,
}

#[derive(Default)]
pub struct Kept {
    /// Rows of the window that are now part of the conversation.
    pub rows: usize,
    /// Proposals to follow the last sampled token.
    pub proposals: Vec<u32>,
    /// They came from `sample`.
    pub copied: bool,
    /// Of the row that `Lane::keep` asked for.
    pub(crate) mark: Option<Mark>,
}

/// A number of these lanes was too large. Nothing of the window was sampled or
/// published; it can run again, see `Graph::again`, or without these lanes.
#[derive(Debug, thiserror::Error)]
#[error("a number in the Qwen4 model became too large")]
pub struct Overflow(pub Vec<usize>);

#[derive(Debug, thiserror::Error)]
#[error("Qwen4 cohort cancelled before publication")]
pub struct Cancelled;

fn check(stop: &AtomicBool) -> Result<()> {
    ensure!(!stop.load(Ordering::Acquire), Cancelled);
    Ok(())
}

fn bytes_of(b: &B, first: usize, n: usize) -> Result<&[u8]> {
    Ok(bytemuck::cast_slice(&b.as_logical_slice::<f32>()?[first..first + n]))
}

fn embed(decoder: &Stored, table: &[u8], id: u32, out: &mut [f32]) -> Result<()> {
    let start = id as usize * decoder.row_bytes;
    let raw = table.get(start..start + decoder.row_bytes).context(Refusal::History)?;
    decoder.decode(raw, out)
}

fn common(id: u32) -> bool {
    COMMON.iter().any(|ids| ids.contains(&(id as usize)))
}

/// Replace the scores in `near` by exact ones.
fn rescore(full: &Lin, x: &[f32], near: &mut [(usize, f32)]) -> Result<()> {
    let mut row = vec![0.; full.width];
    for (id, score) in near {
        full.row(*id, &mut row)?;
        let mut sums = [0_f32; 16];
        for (a, b) in row.chunks_exact(16).zip(x.chunks_exact(16)) {
            for i in 0..16 {
                sums[i] += a[i] * b[i];
            }
        }
        *score = sums.iter().sum();
    }
    Ok(())
}

/// The token of `near` with the largest score, the first among equals, and how
/// likely it is among them.
fn likeliest(near: &[(usize, f32)]) -> (usize, f32) {
    let mut top = (0, f32::NEG_INFINITY);
    for &(id, score) in near {
        if score > top.1 || (score == top.1 && id < top.0) {
            top = (id, score);
        }
    }
    let all: f32 = near.iter().map(|n| (n.1 - top.1).exp()).sum();
    (top.0, 1.0 / all)
}

impl Graph<'_> {
    /// Steer every window from now on, or none.
    pub(crate) fn steer(&mut self, glp: Option<&AdmittedStandard>) -> Result<()> {
        self.glp = glp.map(|glp| steer::Steering::new(glp, self.gpu.device)).transpose()?;
        Ok(())
    }

    /// Start or stop looking at the layers; returns what was seen until now.
    pub(crate) fn observe(&mut self, on: bool) -> Vec<Vec<f32>> {
        std::mem::replace(&mut self.seen, on.then(RefCell::default))
            .map(RefCell::into_inner)
            .unwrap_or_default()
    }

    /// Before the first window: the most rows that memory was reserved for, and
    /// whether that has room for the short windows between two parts.
    pub fn widen(&mut self, rows: usize, parts: bool) -> Result<()> {
        self.scratch.most = rows;
        self.parts = parts;
        if parts {
            self.beside.reserve(self.gpu.device, SMALL, 3, self.gpu.joined)?;
        }
        Ok(())
    }

    /// Whether other lanes can run between the parts of a long window.
    pub fn parts(&self) -> bool {
        self.parts
    }

    /// Whether a window of one lane can keep the state after one of its rows,
    /// from `EMITTED` + 1 on, so that a mark there needs no window of its own.
    pub fn keeps(&self) -> bool {
        self.gpu.tensor
    }

    /// The next layer of the window that `part` has begun.
    pub fn reached(&self) -> usize {
        self.open.as_ref().map_or(0, |w| w.layer)
    }

    /// Forget the window that `part` has begun. Its lanes are as before it.
    pub fn abandon(&mut self) {
        self.open = None;
        self.exact = false;
    }

    /// Unpack the matrices that long windows multiply. The product then waits
    /// for no unpacking; its bits stay the same.
    fn open_matrices(&mut self) -> Result<()> {
        let device = self.gpu.device;
        let mut pass = self.gpu.pass()?;
        for lin in self.blocks.iter_mut().chain(&mut self.draft).flat_map(Block::matrices) {
            if load::opens(lin.ty, lin.rows, lin.width) {
                // Also those that have a matrix for each stream.
                let count = lin.data.data_byte_len() / lin.ty.block_bytes() as usize * 32;
                let wide = device.alloc_buffer(count * 2, DType::F16, vec![count])?;
                pass.run("q4_open_q8_tensor", [0], &[(1, &lin.data, 0), (2, &wide, 0)], Size::Threads(count / 32, 1, 256))?;
                lin.wide = Some(wide);
            }
        }
        pass.send()?;
        pass.wait(usize::MAX)
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// The input rows of a window, and the same in each of the four streams.
    /// The GPU waits for this, so several cores share a long window.
    fn embeddings(&mut self, lanes: &[Lane<'_>], rows: usize) -> Result<()> {
        let [Some(out), Some(streams)] = self.scratch.b.get_disjoint_mut(["embeds", "x0"]) else {
            anyhow::bail!("Qwen4 scratch");
        };
        let out = &mut out.as_logical_mut_slice::<f32>()?[..rows * 2048];
        let streams = &mut streams.as_logical_mut_slice::<f32>()?[..rows * 4 * 2048];
        let mut sources = Vec::with_capacity(rows);
        for lane in lanes {
            let (mut images, mut videos) = (lane.media.image, lane.media.video);
            for token in lane.tokens {
                let soft = match token.id {
                    IMAGE_ID => &mut images,
                    VIDEO_ID => &mut videos,
                    id => {
                        sources.push((id, None));
                        continue;
                    }
                };
                ensure!(self.paired && soft.len() >= 2048, Refusal::Media);
                let (row, rest) = soft.split_at(2048);
                *soft = rest;
                sources.push((token.id, Some(row)));
            }
            ensure!(images.is_empty() && videos.is_empty(), Refusal::Media);
        }
        let (decoder, table) = (&self.embedding, &self.table[..]);
        sources
            .par_iter()
            .zip(out.par_chunks_exact_mut(2048))
            .zip(streams.par_chunks_exact_mut(4 * 2048))
            .with_min_len(SMALL)
            .try_for_each(|((&(id, soft), out), streams)| {
                if let Some(row) = soft {
                    ensure!(row.iter().all(|v| v.is_finite()), Refusal::Media);
                    out.copy_from_slice(row);
                } else {
                    embed(decoder, table, id, out)?;
                }
                streams.chunks_exact_mut(2048).for_each(|s| s.copy_from_slice(out));
                Ok(())
            })
    }

    /// Whether `step` can run this lane. Nothing has changed if not.
    pub fn validate(&self, lane: &Lane<'_>) -> Result<()> {
        let progress = lane.slot.progress();
        let mut cursor = progress.target;
        ensure!(
            self.descriptor.model_set == lane.slot.plan().model_set()
                && !lane.tokens.is_empty()
                && lane.tokens.len() <= lane.slot.capacity() - cursor.physical
                && lane.proposed.is_none_or(|n| n < lane.tokens.len() && n <= PROPOSALS)
                && lane.slot.plan().drafts() == self.draft.is_some()
                && (self.draft.is_none()
                    || progress.mtp.physical == cursor.physical.saturating_sub(1)),
            Refusal::History
        );
        for &token in lane.tokens {
            ensure!(
                token.valid && token.segment == 0 && token.absolute as usize == cursor.physical,
                Refusal::History
            );
            cursor.push(token, false).context(Refusal::History)?;
        }
        Ok(())
    }

    /// Run one window for every lane and keep what `sample` agrees with. It
    /// gets the logits of one row and returns the token that follows and any
    /// proposals after it, or None when this lane has ended. Nothing is
    /// published before all lanes are ready, and nothing at all after an error.
    ///
    /// Between two parts of a long window this runs short ones of other lanes.
    pub fn step(
        &mut self,
        lanes: &mut [Lane<'_>],
        table: &mut ple::Reader<'_>,
        stop: &AtomicBool,
        sample: &mut dyn FnMut(usize, &mut [f32]) -> Result<Option<(u32, Vec<u32>)>>,
    ) -> Result<Vec<Kept>> {
        let open = self.open.take();
        if open.is_some() {
            ensure!(lanes.iter().map(|l| l.tokens.len()).sum::<usize>() <= SMALL, Refusal::History);
            std::mem::swap(&mut self.scratch, &mut self.beside);
        }
        let mut kept = self.part(lanes, table, stop, sample, LAYERS);
        let rows = lanes.iter().map(|l| l.tokens.len()).sum();
        if kept.as_ref().is_err_and(|e| e.is::<Overflow>()) && self.again(rows) {
            kept = self.part(lanes, table, stop, sample, LAYERS);
        }
        if open.is_some() {
            std::mem::swap(&mut self.scratch, &mut self.beside);
            self.open = open;
        }
        kept?.context("Qwen4 window not finished")
    }

    /// Whether a window of so many rows that ended with `Overflow` is worth
    /// another try: this one keeps F32 between its steps.
    pub fn again(&mut self, rows: usize) -> bool {
        self.exact = rows > SMALL && self.gpu.tensor && !self.exact;
        self.exact
    }

    /// Like `step`, but only up to layer `until`. Below `LAYERS` the result is
    /// None, and the next call goes on with the same lanes and tokens.
    pub fn part(
        &mut self,
        lanes: &mut [Lane<'_>],
        table: &mut ple::Reader<'_>,
        stop: &AtomicBool,
        sample: &mut dyn FnMut(usize, &mut [f32]) -> Result<Option<(u32, Vec<u32>)>>,
        until: usize,
    ) -> Result<Option<Vec<Kept>>> {
        check(stop)?;
        ensure!((1..=4).contains(&lanes.len()), Refusal::History);
        let open = self.open.take();
        let mut spans = Vec::with_capacity(lanes.len());
        let mut rows = 0;
        for (i, lane) in lanes.iter().enumerate() {
            self.validate(lane)?;
            let n = lane.tokens.len();
            spans.push(Span::new(i, rows, n, lane.slot.progress().target.physical));
            rows += n;
        }
        ensure!(
            rows <= LONG
                && (rows <= SMALL || lanes.iter().all(|l| l.proposed.unwrap_or(0) == 0)),
            Refusal::History
        );
        let keep = lanes[0].keep;
        ensure!(
            keep == 0 || (lanes.len() == 1 && self.keeps() && keep > SMALL && keep < rows),
            Refusal::History
        );
        if let Some(open) = &open {
            let same = |(a, b): (&Span, &Span)| (a.rows, a.prefix) == (b.rows, b.prefix);
            ensure!(
                open.spans.len() == spans.len() && open.spans.iter().zip(&spans).all(same),
                Refusal::History
            );
        } else {
            let device = self.gpu.device;
            self.scratch.reserve(device, rows, lanes.len().max(1 + usize::from(keep != 0)), self.gpu.joined)?;
            self.scratch.keep = keep;
            self.scratch.sheet(device, &spans, self.gpu.tensor)?;
            if let Some(glp) = &self.glp {
                self.scratch.steering(device, rows, glp.rank)?;
            }
            self.scratch.write("broken", 0, &vec![0u32; 2 * rows])?;
            self.embeddings(lanes, rows)?;
            for (lane, &span) in lanes.iter().zip(&spans) {
                for layer in (0..QSA).map(|i| 4 * i + 3) {
                    self.scratch.open(lane.slot, layer, span)?;
                }
            }
        }
        let caches: Vec<&Cache> = lanes.iter().map(|l| &*l.slot).collect();
        let inputs: Vec<_> = lanes.iter().map(|l| (&*l.slot, l.tokens)).collect();
        // Rows that something is sampled from, in lane order.
        let emit: Vec<_> = lanes
            .iter()
            .zip(&spans)
            .map(|(l, s)| {
                l.proposed
                    .map_or(0..0, |n| s.start + s.rows - 1 - n..s.start + s.rows)
            })
            .collect();
        let mut pass = self.gpu.pass()?;
        pass.f16 &= !self.exact;
        let blocks = &self.blocks;
        // A model pruned of its n-gram table has no matrices for it either.
        let ngrams = blocks[PLE_LAYER].has("ple_key_value");
        let Window { trail, held, mut x, layer: first, .. } = if let Some(open) = open {
            open
        } else {
            let mut x = Streams::new("x0");
            // Only the first layer is independent of the n-gram rows.
            let batches = {
                let glp = self.glp.as_ref();
                let seen = self.seen.as_ref();
                let scratch = &mut self.scratch;
                table.gather_lanes(&inputs, stop, || {
                    Run { pass: &mut pass, s: scratch, caches: &caches, spans: &spans, rows, phase: 0, flags: 0, glp, seen }
                        .layer(&blocks[0], 0, &mut x)?;
                    pass.send()?;
                    // The first layer, which runs meanwhile, reads none of this.
                    scratch.phases(0, lanes.iter().flat_map(|l| l.tokens.iter().copied()))
                })?
            };
            if ngrams {
                let plane = self.scratch.b.get_mut("ngram").context("Qwen4 scratch")?;
                let mut out = &mut plane.as_logical_mut_slice::<f32>()?[..];
                for batch in &batches {
                    let bits = batch.bf16_bits();
                    let (part, rest) = std::mem::take(&mut out).split_at_mut(bits.len());
                    let rows = part.par_chunks_mut(2048).zip(bits.par_chunks(2048));
                    rows.with_min_len(SMALL).for_each(|(out, bits)| {
                        for (out, &v) in out.iter_mut().zip(bits) {
                            *out = bf16::from_bits(v).to_f32();
                        }
                    });
                    out = rest;
                }
            }
            let held = batches.into_iter().map(ple::Batch::hold).collect();

            // The draft block trails by one row: it reads a row's last streams
            // together with the token after it.
            let mut trail = Vec::new();
            if self.draft.is_some() {
                let mut start = 0;
                for (lane, span) in lanes.iter().zip(&spans) {
                    let n = span.rows - usize::from(span.prefix == 0);
                    let t = Span::new(span.lane, start, n, span.prefix.saturating_sub(1));
                    self.scratch.open(lane.slot, LAYERS, t)?;
                    if span.prefix != 0 {
                        let last = bytemuck::pod_collect_to_vec::<u8, f32>(lane.slot.read(Component::PreMixer)?);
                        self.scratch.write("first", span.lane * 8192, &last)?;
                    }
                    let before = match span.prefix {
                        0 => None,
                        _ => lane.slot.positions(Stream::Target)?.last().transpose()?,
                    };
                    let positions = before.into_iter().chain(lane.tokens.iter().copied());
                    self.scratch.phases(rows + start, positions.take(n))?;
                    start += n;
                    trail.push(t);
                }
            }
            Window { spans: spans.clone(), trail, held, x, layer: 1 }
        };
        let s = &self.scratch;
        let mut run = Run { pass: &mut pass, s, caches: &caches, spans: &spans, rows, phase: 0, flags: 0, glp: self.glp.as_ref(), seen: self.seen.as_ref() };
        for (layer, block) in blocks.iter().enumerate().take(until).skip(first) {
            if layer == PLE_LAYER && ngrams {
                run.ngrams(block, &mut x)?;
            }
            run.layer(block, layer, &mut x)?;
            // Keep the GPU busy while the rest is encoded.
            if (layer - first) % 8 == 0 {
                run.pass.send()?;
            }
        }
        if until < LAYERS {
            pass.send()?;
            pass.wait(usize::MAX)?;
            drop(pass);
            self.open = Some(Window { spans, trail, held, x, layer: until.max(first) });
            return Ok(None);
        }
        let emitted: usize = emit.iter().map(|r| r.len()).sum();
        if emitted != 0 {
            let output = self.head.get("output.weight")?;
            // The head reads every row, but only some of them are used.
            run.flags = rows;
            run.read(&self.head, OUTPUT, &mut x, run.pass.cut(&[output], emitted))?;
            run.flags = 0;
            let mut at = 0;
            let mut ranges = emit.iter().filter(|r| !r.is_empty()).cloned().peekable();
            while let Some(mut range) = ranges.next() {
                while let Some(next) = ranges.next_if(|r| r.start == range.end) {
                    range.end = next.end;
                }
                let n = range.len();
                run.pass.lin(
                    output,
                    &s.b["mixed"].slice_view((range.start * 2048 * 4) as u64, n * 2048),
                    &s.b["logits"].slice_view((at * VOCAB * 4) as u64, n * VOCAB),
                    n,
                )?;
                at += n;
            }
        } else {
            // Also without a reader: "q4_broken" then finds the same rows
            // whether or not another lane ends its prompt here.
            run.settle(&mut x, None, 0, false)?;
        }
        let hidden = x.at;
        run.pass.barrier();
        run.pass.run("q4_broken", [0], &[(1, &s.b[hidden], 0), (2, &s.b["broken"], 0)], Size::Groups(rows, 1, 256))?;
        run.pass.send()?;
        let target = run.pass.sent();
        let trailing: usize = trail.iter().map(|t| t.rows).sum();
        if let (Some(w), 1..) = (&self.draft, trailing) {
            // Its keys and values are saved without a check like "q4_broken",
            // so nothing in it may be too large: its rows stay F32.
            // The projection takes four rows for each token. They are normalized
            // first, so F16 holds them.
            let fuse = w.get("nextn.eh_proj.weight")?;
            let half = run.pass.halves(fuse, 4 * trailing);
            run.pass.f16 = false;
            let cut = [run.pass.cut(&[fuse], 4 * trailing) != 0, half];
            for (span, t) in spans.iter().zip(&trail) {
                let mut row = t.start;
                if span.prefix != 0 {
                    let first = (&s.b["first"], span.lane);
                    run.fuse(w, (&s.b["embeds"], span.start), first, row, 1, cut)?;
                    row += 1;
                }
                if span.rows > 1 {
                    let from = (&s.b[hidden], span.start);
                    run.fuse(w, (&s.b["embeds"], span.start + 1), from, row, span.rows - 1, cut)?;
                }
            }
            let mut x = Streams::new(x.other());
            run.pass.barrier();
            if half {
                run.pass.lin_half(fuse, &s.b["fused"], &s.b[x.at], 4 * trailing)?;
            } else {
                run.pass.lin(fuse, &s.b["fused"], &s.b[x.at], 4 * trailing)?;
            }
            let mut run = Run {
                pass: &mut *run.pass,
                spans: &trail,
                rows: trailing,
                phase: rows,
                ..run
            };
            run.read(w, ATTN, &mut x, run.pass.cut(&w.all(QSA_IN)?, trailing))?;
            run.heads(w, LAYERS, false)?;
            run.pass.send()?;
        }
        if let [lane] = &*lanes {
            table.prefetch(lane.tokens, lane.ahead);
        }
        // The caller samples while the draft block catches up.
        pass.wait(target)?;
        check(stop)?;
        let logits = s.b["logits"].as_logical_slice::<f32>()?;
        let flags = s.b["broken"].as_logical_slice::<u32>()?;
        // Rows with a number that is too large. The head's own flags only count
        // for the rows it is used for.
        let mut bad: Vec<bool> = flags[..rows].iter().map(|&v| v != 0).collect();
        for (at, row) in emit.iter().cloned().flatten().enumerate() {
            bad[row] |= flags[rows + row] != 0 || !logits[at * VOCAB].is_finite();
        }
        // Every row up to the first one that is sampled is needed or saved.
        // Those after it are proposals, which may be wrong.
        let needed = |s: &Span, sampled: &Range<usize>| match sampled.is_empty() {
            true => s.start + s.rows,
            false => sampled.start + 1,
        };
        let broken: Vec<_> = (0..spans.len())
            .filter(|&i| bad[spans[i].start..needed(&spans[i], &emit[i])].contains(&true))
            .collect();
        ensure!(broken.is_empty(), Overflow(broken));
        if rows > SMALL {
            self.exact = false;
        }
        let mut kept = Vec::with_capacity(lanes.len());
        let mut next = Vec::with_capacity(lanes.len());
        let logits = self.scratch.b.get_mut("logits").context("Qwen4 scratch")?;
        let mut logits = logits.as_logical_mut_slice::<f32>()?.chunks_exact_mut(VOCAB);
        for (i, (lane, range)) in lanes.iter().zip(&emit).enumerate() {
            let mut last = None;
            let mut n = lane.tokens.len() - range.len();
            let mut open = true;
            let mut proposals = Vec::new();
            for row in logits.by_ref().take(range.len()) {
                if open {
                    let next = sample(i, row)?;
                    last = next.as_ref().map(|n| n.0);
                    proposals = next.map_or_else(Vec::new, |n| n.1);
                    n += 1;
                    // A broken proposal counts as a wrong one. If it was right,
                    // the next window needs its row and finds it there.
                    open = last.is_some()
                        && lane.tokens.get(n).map(|t| t.id) == last
                        && !bad[spans[i].start + n];
                }
            }
            next.push(last);
            kept.push(Kept {
                rows: if range.is_empty() { lane.tokens.len() } else { n },
                copied: !proposals.is_empty(),
                proposals,
                mark: None,
            });
        }
        drop(logits);
        pass.wait(usize::MAX)?;
        drop(pass);

        // What the cache takes from the scratch, before drafting reuses it.
        let mut stages = Vec::with_capacity(lanes.len());
        for (i, (lane, span)) in lanes.iter().zip(&spans).enumerate() {
            let n = kept[i].rows;
            let end = span.prefix + n;
            let mut stage = Stage::default();
            for layer in (0..QSA).map(|i| 4 * i + 3) {
                stage.tails.push(self.scratch.tail(layer, *span, end)?);
            }
            if let Some(t) = trail.get(i) {
                stage.tails.push(self.scratch.tail(LAYERS, *t, end - 1)?);
                if span.prefix != 0 {
                    let last = lane.slot.positions(Stream::Target)?.last();
                    stage.trail.push(last.context(Refusal::History)??);
                }
                stage.trail.extend_from_slice(&lane.tokens[..n - 1]);
                let row = (span.start + n - 1) * 8192;
                let row = self.scratch.b[hidden].as_logical_slice::<f32>()?[row..row + 8192].to_vec();
                stage.last.clone_from(&row);
                stage.hidden = row;
            }
            stages.push(stage);
        }
        if keep != 0 {
            kept[0].mark = Some(self.mark(&lanes[0], spans[0], trail.first().copied(), hidden)?);
        }
        let mut lead = Vec::new();
        for (i, (lane, span)) in lanes.iter().zip(&spans).enumerate() {
            let end = span.prefix + kept[i].rows;
            let draft = if kept[i].copied { 0 } else { lane.draft };
            let depth = draft.min(PROPOSALS).min(lane.slot.capacity() - end);
            if let (Some(id), Some(t), 1..) = (next[i], trail.get(i), depth) {
                let mut cursor = lane.slot.progress().target;
                for &token in &lane.tokens[..kept[i].rows] {
                    cursor.push(token, false)?;
                }
                let held = lane.slot.positions(Stream::Target)?;
                let old = held.len().saturating_sub(RECENT);
                let mut plain = common(id) && lane.tokens[..kept[i].rows].iter().all(|t| common(t.id));
                for token in held.skip(old) {
                    plain &= common(token?.id);
                }
                lead.push(Lead {
                    lane: i,
                    id,
                    plain,
                    depth,
                    sure: 1.0,
                    row: Span { rows: 1, prefix: end - 1, ..*t },
                    token: lane.tokens[kept[i].rows - 1],
                    next_rope: cursor.next_rope,
                    hidden: std::mem::take(&mut stages[i].hidden),
                });
            }
        }
        let undo: Vec<_> = spans
            .iter()
            .zip(&kept)
            .filter(|(s, k)| k.rows < s.rows)
            .map(|(s, k)| (*s, k.rows))
            .collect();
        for (lane, proposals) in self.propose(&caches, &undo, lead, stop)? {
            kept[lane].proposals = proposals;
        }

        let mut states = std::mem::take(&mut self.scratch.states);
        let s = &self.scratch;
        let mut ready = Vec::with_capacity(lanes.len());
        let batches = table.resume(&held, lanes.iter().map(|l| l.tokens), stop);
        for (((((lane, span), batch), stage), state), kept) in lanes
            .iter_mut()
            .zip(&spans)
            .zip(batches)
            .zip(&stages)
            .zip(&mut states)
            .zip(&kept)
        {
            // One row is always kept: its convolution tails are in the spares too.
            let one = span.rows == 1;
            let spares = state
                .iter_mut()
                .filter(|(c, _)| one || matches!(c, Component::Recurrent(_)))
                .map(|(c, b)| (*c, b))
                .collect();
            let normalized = if one {
                None
            } else {
                Some(bytes_of(&s.b["normalized"], span.start * 8192, span.rows * 8192)?)
            };
            let tail = if rows <= SMALL { span.start + kept.rows - 1 } else { span.lane };
            let pending = batch.roll(lane.slot, normalized, kept.rows)?;
            ready.push(pending.exchange(spares).prepare(
                lane.slot,
                &stage.trail,
                lane.pending_limit,
                |request| {
                    Ok(match request.plane.component {
                        Component::Keys(_) | Component::Values(_) | Component::Pools(_) => {
                            Payload::Placed
                        }
                        Component::Convolution(i) => {
                            Payload::Host(bytes_of(&s.tails[i - i / 4], tail * 32768, 32768)?)
                        }
                        Component::RawTail(i) => Payload::Host(&stage.tails[i / 4]),
                        Component::PreMixer => Payload::Host(bytemuck::cast_slice(&stage.last)),
                        _ => return Err(Refusal::History.into()),
                    })
                },
            )?);
        }
        check(stop)?;
        for lane in ready {
            lane.publish();
        }
        self.scratch.states = states;
        Ok(Some(kept))
    }

    /// The mark after `Lane::keep` rows of the window that has just run.
    fn mark(&self, lane: &Lane<'_>, span: Span, trail: Option<Span>, hidden: &str) -> Result<Mark> {
        let (s, n) = (&self.scratch, lane.keep);
        let mut progress = lane.slot.progress();
        // The draft block trails by one row.
        let before = match span.prefix {
            0 => None,
            _ => lane.slot.positions(Stream::Target)?.last().transpose()?,
        };
        for &token in &lane.tokens[..n] {
            progress.target.push(token, false)?;
        }
        if trail.is_some() {
            for token in before.into_iter().chain(lane.tokens[..n - 1].iter().copied()) {
                progress.mtp.push(token, false)?;
            }
        }
        let end = span.prefix + n;
        lane.slot.mark_at(progress, |component, out| {
            match component {
                Component::Recurrent(i) => out.extend_from_slice(bytes_of(s.kept(i)?.0, 0, 32 * 128 * 128)?),
                Component::Convolution(i) => {
                    let (tails, at) = s.kept(i)?.1;
                    out.extend_from_slice(bytes_of(tails, at, 32768)?);
                }
                Component::RawTail(LAYERS) => {
                    out.extend_from_slice(&s.tail(LAYERS, trail.context(Refusal::History)?, end - 1)?);
                }
                Component::RawTail(i) => out.extend_from_slice(&s.tail(i, span, end)?),
                Component::PreMixer => {
                    out.extend_from_slice(bytes_of(&s.b[hidden], (span.start + n - 1) * 8192, 8192)?);
                }
                Component::PleConvolution => {
                    let rows = &s.b["normalized"].as_logical_slice::<f32>()?[(span.start + n - ple::TAIL) * 8192..];
                    let rows: [&[f32]; ple::TAIL] = std::array::from_fn(|i| &rows[i * 8192..][..8192]);
                    for channel in 0..8192 {
                        out.extend_from_slice(bytemuck::bytes_of(&rows.map(|row| row[channel])));
                    }
                }
                _ => return Err(Refusal::History.into()),
            }
            Ok(())
        })
    }

    /// Restore the recurrent states of partly kept windows, and let the draft
    /// block continue each lane from its last kept row. Draft rows are
    /// written past the rows that the cache holds, so the next window
    /// replaces them.
    fn propose(
        &mut self,
        caches: &[&Cache],
        undo: &[(Span, usize)],
        mut lead: Vec<Lead>,
        stop: &AtomicBool,
    ) -> Result<Vec<(usize, Vec<u32>)>> {
        let mut found: Vec<_> = lead.iter().map(|l| (l.lane, Vec::new())).collect();
        let full = self.head.get("output.weight")?;
        let parts: Vec<_> = match &self.sketch {
            Some(sketch) if lead.iter().all(|l| l.plain) => {
                COMMON.map(|ids| (ids.start, sketch.part(ids))).into()
            }
            Some(sketch) => vec![(0, sketch.part(0..VOCAB))],
            None => vec![(0, full.part(0..VOCAB))],
        };
        let mut undo = undo;
        for step in 0.. {
            if undo.is_empty() && lead.is_empty() {
                break;
            }
            check(stop)?;
            let mut spans = Vec::with_capacity(lead.len());
            for (row, l) in lead.iter().enumerate() {
                spans.push(Span { start: row, ..l.row });
                let mut embedding = vec![0.0; 2048];
                embed(&self.embedding, &self.table, l.id, &mut embedding)?;
                self.scratch.write("embeds", row * 2048, &embedding)?;
                self.scratch.write("carry", row * 8192, &l.hidden)?;
                self.scratch.phases(row, std::iter::once(l.token))?;
            }
            self.scratch.sheet(self.gpu.device, &spans, self.gpu.tensor)?;
            let s = &self.scratch;
            let rows = lead.len();
            let mut pass = self.gpu.pass()?;
            let mut run = Run { pass: &mut pass, s, caches, spans: &spans, rows, phase: 0, flags: 0, glp: self.glp.as_ref(), seen: self.seen.as_ref() };
            for (span, rows) in std::mem::take(&mut undo) {
                run.rewind(*span, *rows)?;
            }
            let mut x = Streams::new("x0");
            if let (Some(w), 1..) = (&self.draft, rows) {
                run.fuse(w, (&s.b["embeds"], 0), (&s.b["carry"], 0), 0, rows, [false; 2])?;
                run.pass.barrier();
                run.pass.lin(w.get("nextn.eh_proj.weight")?, &s.b["fused"], &s.b["x0"], 4 * rows)?;
                run.layer(w, LAYERS, &mut x)?;
                run.read(w, DRAFT, &mut x, 0)?;
                let mut at = 0;
                for (_, part) in &parts {
                    let logits = s.b["logits"].slice_view((at * 4) as u64, rows * part.rows);
                    run.pass.lin(part, &s.b["mixed"], &logits, rows)?;
                    at += rows * part.rows;
                }
            }
            pass.send()?;
            pass.wait(usize::MAX)?;
            drop(pass);
            let logits = s.b["logits"].as_logical_slice::<f32>()?;
            let hidden = s.b[x.at].as_logical_slice::<f32>()?;
            for (row, l) in lead.iter_mut().enumerate() {
                let mut near = Vec::with_capacity(NEAR * parts.len());
                let mut at = 0;
                for (first, part) in &parts {
                    let found = best(&logits[at + row * part.rows..][..part.rows], NEAR);
                    near.extend(found.into_iter().map(|(id, score)| (first + id, score)));
                    at += rows * part.rows;
                }
                near.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                near.truncate(NEAR);
                if self.sketch.is_some() {
                    let x = &s.b["mixed"].as_logical_slice::<f32>()?[row * 2048..][..2048];
                    rescore(full, x, &mut near)?;
                }
                let (id, likely) = likeliest(&near);
                let id = id as u32;
                if matches!(id, IMAGE_ID | VIDEO_ID) {
                    // A placeholder without a picture is never an answer.
                    l.depth = 0;
                    continue;
                }
                let (_, list) = found
                    .iter_mut()
                    .find(|(lane, _)| *lane == l.lane)
                    .context("Qwen4 draft lane")?;
                list.push(id);
                l.id = id;
                l.sure *= likely;
                l.depth = if l.sure >= SURE { l.depth - 1 } else { 0 };
                l.row.prefix += 1;
                l.token.rope = [l.next_rope + step; 3];
                l.hidden.copy_from_slice(&hidden[row * 8192..][..8192]);
            }
            lead.retain(|l| l.depth != 0);
        }
        Ok(found)
    }
}

#[derive(Default)]
struct Stage {
    tails: Vec<Vec<u8>>,
    trail: Vec<Token>,
    last: Vec<f32>,
    hidden: Vec<f32>,
}

struct Lead {
    lane: usize,
    id: u32,
    /// All its last tokens are in `COMMON`.
    plain: bool,
    depth: usize,
    /// How likely all its proposals hold.
    sure: f32,
    /// The draft row of the last kept token.
    row: Span,
    token: Token,
    next_rope: u32,
    hidden: Vec<f32>,
}
