//! The model's own draft block, DSpark, from its separate file.
//!
//! It reads four rows of the writing graph for each token of a conversation
//! and proposes the seven tokens after the next one. A proposal only saves
//! time: the writing graph computes its row, and it counts only if the
//! conversation then writes that very token.
use super::*;
use crate::arch::entries::inkling2_loop::TAPS;
use load::public::Matrix;
use mlx_native::{
    metal::{ComputePipelineState, MTLSize},
    ops::encode_helpers::{as_bytes, KernelArg},
    CommandEncoder, GgufFile,
};

pub(super) mod cache;
mod weights;
use cache::History;
pub(super) use cache::Memory;
pub(crate) use weights::{compatible, matches};

const SHADER: &str = include_str!("draft/block.metal");
/// The anchor and the masks after it.
const BLOCK: usize = 8;
pub(crate) const PROPOSALS: usize = BLOCK - 1;
/// Guesses made first. Each costs time, also when it is not checked, so the
/// others follow only if these are together more likely right than not.
const FIRST: usize = 3;
const LAYERS: usize = 3;
const RANK: usize = 256;
const DIM: usize = 128;
const QUERY: usize = 24 * DIM;
const KV: usize = 8 * DIM;
const INNER: usize = 4 * WIDTH;
/// Keys that the first and the last layer see; the middle one sees all.
const NEAR: usize = 1024;
/// Parts of a long attention, as in the shader.
const PARTS: usize = 128;
/// Query heads that share one read of a kept key or value, as in the shader.
const SHARE: usize = 6;

const KERNELS: [(&str, u64); 11] = [
    ("inkling_draft_mix", 256),
    ("inkling_draft_rope", 32),
    ("inkling_draft_store", 256),
    ("inkling_draft_attention", 256),
    ("inkling_draft_fold", 128),
    ("inkling_draft_add", 256),
    ("inkling_draft_gate", 256),
    ("inkling_draft_join", 256),
    ("inkling_draft_recur", 256),
    ("inkling_draft_best", 32),
    ("inkling_draft_pick", 32),
];

#[derive(Clone, Copy)]
enum Kernel {
    Mix,
    Rope,
    Store,
    Attention,
    Fold,
    Add,
    Gate,
    Join,
    Recur,
    Best,
    Pick,
}

struct Layer {
    blend: MlxBuffer,
    context_norm: MlxBuffer,
    input_norm: MlxBuffer,
    inner_norm: MlxBuffer,
    q_norm: MlxBuffer,
    k_norm: MlxBuffer,
    context_k_norm: MlxBuffer,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    context_k: Matrix,
    context_v: Matrix,
    output: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

/// Weights and buffers, once for all conversations.
pub(super) struct Drafter {
    kernels: Vec<ComputePipelineState>,
    layers: Vec<Layer>,
    output_norm: MlxBuffer,
    feature_blend: MlxBuffer,
    feature_norm: MlxBuffer,
    joint: Matrix,
    joint_bias: MlxBuffer,
    lookup: MlxBuffer,
    delta: Matrix,
    delta_bias: MlxBuffer,
    frequency: MlxBuffer,
    /// The input block of each conversation: its anchor, then the masks.
    blocks: MlxBuffer,
    context: MlxBuffer,
    planes: [MlxBuffer; 3],
    q: MlxBuffer,
    k: MlxBuffer,
    v: MlxBuffer,
    query: MlxBuffer,
    key: MlxBuffer,
    value: MlxBuffer,
    mixed: MlxBuffer,
    gate: MlxBuffer,
    up: MlxBuffer,
    base: MlxBuffer,
    joined: MlxBuffer,
    raw: MlxBuffer,
    state: MlxBuffer,
    latent: MlxBuffer,
    correction: MlxBuffer,
    best: MlxBuffer,
    tokens: Vec<MlxBuffer>,
    chances: Vec<MlxBuffer>,
    /// Parts of long attentions; the first conversation has the graph's.
    scratch: Option<MlxBuffer>,
}

/// A conversation that guesses, or only remembers, in a pass of several.
struct Member<'m> {
    memory: &'m mut History,
    kept: Kept,
    /// The position after its rows.
    end: usize,
    anchor: u32,
    embedding: Vec<f32>,
    count: usize,
    /// Its place in the buffers that outlive the first guesses.
    lane: usize,
}

/// Rows of the last window that a conversation kept.
#[derive(Clone, Copy)]
pub(super) struct Kept {
    pub(super) first: usize,
    pub(super) rows: usize,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Keys {
    first: u32,
    count: u32,
    ring: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Step {
    step: u32,
    from: u32,
    anchor: u32,
    stride: u32,
    valid: u32,
}

pub(super) struct Gpu<'e, 'd> {
    pub(super) e: &'e mut CommandEncoder,
    pub(super) r: &'e mut KernelRegistry,
    pub(super) d: &'d MlxDevice,
}

impl Drafter {
    fn run<P: bytemuck::Pod>(
        &self,
        e: &mut CommandEncoder,
        kernel: Kernel,
        params: &P,
        buffers: &[&MlxBuffer],
        groups: [usize; 3],
    ) {
        let mut args: [_; 8] = std::array::from_fn(|_| (0, KernelArg::Bytes(as_bytes(params))));
        for (i, buffer) in buffers.iter().enumerate() {
            args[i + 1] = (i as u64 + 1, KernelArg::Buffer(buffer));
        }
        let [x, y, z] = groups.map(|n| n as u64);
        e.encode_threadgroups_with_args(
            &self.kernels[kernel as usize],
            &args[..=buffers.len()],
            MTLSize::new(x, y, z),
            MTLSize::new(KERNELS[kernel as usize].1, 1, 1),
        );
    }

    fn norm(
        &self,
        e: &mut CommandEncoder,
        x: &MlxBuffer,
        first: usize,
        rows: usize,
        gain: &MlxBuffer,
        y: &MlxBuffer,
    ) {
        let params = [rows as u32, first as u32, 1];
        self.run(
            e,
            Kernel::Mix,
            &params,
            &[x, x, x, x, gain, gain, y],
            [rows, 1, 1],
        );
    }

    /// Adds the rows of a prompt tile to a conversation's memory.
    /// `end` is the position after them.
    fn absorb(
        &self,
        gpu: &mut Gpu<'_, '_>,
        memory: &mut History,
        taps: [&MlxBuffer; 4],
        kept: Kept,
        end: usize,
    ) -> Result<()> {
        let Gpu { e, r, d } = gpu;
        let start = end - kept.rows;
        if memory.end != start {
            (memory.first, memory.near) = (start, start);
        }
        let [a, b, c, t] = taps;
        for (layer, planes) in self.layers.iter().zip(&memory.planes) {
            // Of a tile longer than the ring only the last rows stay, and no
            // two rows may write one place.
            let ring = planes[0].shape()[0];
            let stored = kept.rows.min(ring);
            let skip = kept.rows - stored;
            let x = rows(&self.context, stored)?;
            let params = [stored as u32, (kept.first + skip) as u32, 4];
            let buffers = [a, b, c, t, &layer.blend, &layer.context_norm, &x];
            self.run(e, Kernel::Mix, &params, &buffers, [stored, 1, 1]);
            e.memory_barrier();
            let k = rows(&self.k, stored)?;
            let v = rows(&self.v, stored)?;
            layer.context_k.encode(e, r, d, &x, &k, &x)?;
            layer.context_v.encode(e, r, d, &x, &v, &x)?;
            e.memory_barrier();
            let store = [stored, 8, start + skip, ring].map(|n| n as u32);
            let gain = &layer.context_k_norm;
            let buffers = [&k, gain, &self.frequency, &planes[0]];
            self.run(e, Kernel::Rope, &store, &buffers, [8, stored, 1]);
            let groups = [KV / 256, stored, 1];
            self.run(e, Kernel::Store, &store, &[&v, &planes[1]], groups);
            e.memory_barrier();
        }
        let last = [1, (kept.first + kept.rows - 1) as u32, 4];
        let buffers = [
            a,
            b,
            c,
            t,
            &self.feature_blend,
            &self.feature_norm,
            &memory.feature,
        ];
        self.run(e, Kernel::Mix, &last, &buffers, [1, 1, 1]);
        e.memory_barrier();
        memory.end = end;
        memory.near = memory.near.max(end.saturating_sub(NEAR));
        Ok(())
    }

    /// The same for the last window of the writing graph, for all of its
    /// conversations and the three layers at once.
    fn remember(
        &self,
        gpu: &mut Gpu<'_, '_>,
        members: &mut [Member<'_>],
        taps: [&MlxBuffer; 4],
    ) -> Result<()> {
        let Gpu { e, r, d } = gpu;
        let [a, b, c, t] = taps;
        let total: usize = members.iter().map(|m| m.kept.rows).sum();
        ensure!(total > 0 && total <= graph::ROWS, "invalid drafter window");
        let context = |i: usize, first, n| part(&self.context, i * total + first, n);
        let mut at = 0;
        for m in members.iter_mut() {
            let start = m.end - m.kept.rows;
            if m.memory.end != start {
                (m.memory.first, m.memory.near) = (start, start);
            }
            let params = [m.kept.rows as u32, m.kept.first as u32, 4];
            for (i, layer) in self.layers.iter().enumerate() {
                let x = context(i, at, m.kept.rows)?;
                let buffers = [a, b, c, t, &layer.blend, &layer.context_norm, &x];
                self.run(e, Kernel::Mix, &params, &buffers, [m.kept.rows, 1, 1]);
            }
            let last = [1, (m.kept.first + m.kept.rows - 1) as u32, 4];
            let (blend, norm) = (&self.feature_blend, &self.feature_norm);
            let buffers = [a, b, c, t, blend, norm, &m.memory.feature];
            self.run(e, Kernel::Mix, &last, &buffers, [1, 1, 1]);
            at += m.kept.rows;
        }
        e.memory_barrier();
        for (i, layer) in self.layers.iter().enumerate() {
            let x = context(i, 0, total)?;
            let k = part(&self.k, i * total, total)?;
            let v = part(&self.v, i * total, total)?;
            layer.context_k.encode(e, r, d, &x, &k, &x)?;
            layer.context_v.encode(e, r, d, &x, &v, &x)?;
        }
        e.memory_barrier();
        let mut at = 0;
        for m in members.iter_mut() {
            let n = m.kept.rows;
            for (i, (layer, planes)) in self.layers.iter().zip(&m.memory.planes).enumerate() {
                let k = part(&self.k, i * total + at, n)?;
                let v = part(&self.v, i * total + at, n)?;
                let store = [n, 8, m.end - n, planes[0].shape()[0]].map(|n| n as u32);
                let buffers = [&k, &layer.context_k_norm, &self.frequency, &planes[0]];
                self.run(e, Kernel::Rope, &store, &buffers, [8, n, 1]);
                self.run(e, Kernel::Store, &store, &[&v, &planes[1]], [KV / 256, n, 1]);
            }
            m.memory.end = m.end;
            m.memory.near = m.memory.near.max(m.end.saturating_sub(NEAR));
            at += n;
        }
        e.memory_barrier();
        Ok(())
    }

    /// Encodes the layers for the block of each member: its anchor, the token
    /// that follows its remembered rows, and the places after it.
    fn block(
        &mut self,
        gpu: &mut Gpu<'_, '_>,
        scratch: &MlxBuffer,
        members: &[&Member<'_>],
    ) -> Result<()> {
        let lanes = members.len();
        ensure!(lanes <= self.tokens.len(), "too many proposals");
        let blocks = self.blocks.as_mut_slice::<f32>()?;
        for (block, m) in blocks.chunks_mut(BLOCK * WIDTH).zip(members) {
            block[..WIDTH].copy_from_slice(&m.embedding);
        }
        let this = &*self;
        let Gpu { e, r, d } = gpu;
        let all = lanes * BLOCK;
        let whole = |buffer: &MlxBuffer| part(buffer, 0, all);
        let own = |buffer: &MlxBuffer, lane: usize| part(buffer, lane * BLOCK, BLOCK);
        let (q, k, v) = (whole(&this.q)?, whole(&this.k)?, whole(&this.v)?);
        let (mixed, gate, up) = (whole(&this.mixed)?, whole(&this.gate)?, whole(&this.up)?);
        let [first, h, second] = &this.planes;
        let (first, h, second) = (&whole(first)?, &whole(h)?, &whole(second)?);
        let blocks = whole(&this.blocks)?;
        let mut x = &blocks;
        for (i, layer) in this.layers.iter().enumerate() {
            this.norm(e, x, 0, all, &layer.input_norm, h);
            e.memory_barrier();
            layer.q.encode(e, r, d, h, &q, h)?;
            layer.k.encode(e, r, d, h, &k, h)?;
            layer.v.encode(e, r, d, h, &v, h)?;
            e.memory_barrier();
            for (lane, m) in members.iter().enumerate() {
                let store = |heads: usize| [BLOCK, heads, m.end, 0].map(|n| n as u32);
                let (from, to) = (own(&q, lane)?, own(&this.query, lane)?);
                let buffers = [&from, &layer.q_norm, &this.frequency, &to];
                this.run(e, Kernel::Rope, &store(24), &buffers, [24, BLOCK, 1]);
                let (from, to) = (own(&k, lane)?, own(&this.key, lane)?);
                let buffers = [&from, &layer.k_norm, &this.frequency, &to];
                this.run(e, Kernel::Rope, &store(8), &buffers, [8, BLOCK, 1]);
                let (from, to) = (own(&v, lane)?, own(&this.value, lane)?);
                let groups = [KV / 256, BLOCK, 1];
                this.run(e, Kernel::Store, &store(8), &[&from, &to], groups);
            }
            e.memory_barrier();
            let mut folds = Vec::with_capacity(lanes);
            for (lane, m) in members.iter().enumerate() {
                let keys = m.memory.keys(i);
                let parts = (keys.count as usize + BLOCK).div_ceil(1024).min(PARTS);
                let [k, v] = &m.memory.planes[i];
                let parted = match lane.checked_sub(1) {
                    None => scratch.clone(),
                    Some(at) => own(this.scratch.as_ref().context("missing draft scratch")?, at)?,
                };
                let out = own(&mixed, lane)?;
                let query = own(&this.query, lane)?;
                let (key, value) = (own(&this.key, lane)?, own(&this.value, lane)?);
                let buffers = [&query, k, v, &key, &value, &parted, &out];
                let groups = [8, 3 * BLOCK / SHARE, parts];
                this.run(e, Kernel::Attention, &keys, &buffers, groups);
                if parts > 1 {
                    folds.push((keys, parted, out));
                }
            }
            e.memory_barrier();
            for (keys, parted, out) in &folds {
                this.run(e, Kernel::Fold, keys, &[parted, out], [24, BLOCK, 1]);
            }
            if !folds.is_empty() {
                e.memory_barrier();
            }
            layer.output.encode(e, r, d, &mixed, h, &mixed)?;
            e.memory_barrier();
            let n = (all * WIDTH) as u32;
            let groups = [all * WIDTH / 256, 1, 1];
            this.run(e, Kernel::Add, &n, &[h, x, first], groups);
            e.memory_barrier();
            this.norm(e, first, 0, all, &layer.inner_norm, h);
            e.memory_barrier();
            layer.gate.encode(e, r, d, h, &gate, h)?;
            layer.up.encode(e, r, d, h, &up, h)?;
            e.memory_barrier();
            let inner = (all * INNER) as u32;
            let groups_inner = [all * INNER / 256, 1, 1];
            this.run(e, Kernel::Gate, &inner, &[&gate, &up, &gate], groups_inner);
            e.memory_barrier();
            layer.down.encode(e, r, d, &gate, h, &gate)?;
            e.memory_barrier();
            this.run(e, Kernel::Add, &n, &[h, first, second], groups);
            e.memory_barrier();
            x = second;
        }
        Ok(())
    }

    /// Encodes the proposals `steps` of each member, after `block` and the
    /// steps before. The weights are read once for all.
    /// `take` reads the proposals after the commands have ended.
    fn propose(
        &self,
        gpu: &mut Gpu<'_, '_>,
        shared: &Weights,
        members: &[&Member<'_>],
        steps: std::ops::Range<usize>,
    ) -> Result<()> {
        let (this, lanes, count) = (self, members.len(), steps.len());
        ensure!(count > 0 && steps.end <= PROPOSALS, "invalid draft length");
        ensure!(lanes * count <= this.base.shape()[0], "too many proposals");
        let Gpu { e, r, d } = gpu;
        let [_, h, x] = &this.planes;
        for (at, m) in members.iter().enumerate() {
            let row = part(h, at * count, count)?;
            let first = m.lane * BLOCK + 1 + steps.start;
            this.norm(e, x, first, count, &this.output_norm, &row);
        }
        e.memory_barrier();
        let stride = this.base.shape()[1];
        let base = part(&this.base, 0, lanes * count)?;
        shared.project_head(e, r, d, &part(h, 0, lanes * count)?, &base)?;
        e.memory_barrier();
        let joined = part(&this.joined, 0, lanes)?;
        let raw = part(&this.raw, 0, lanes)?;
        let latents = part(&this.latent, 0, lanes)?;
        let corrections = part(&this.correction, 0, lanes)?;
        for step in steps.clone() {
            let params = |m: &Member<'_>| Step {
                step: step as u32,
                from: steps.start as u32,
                anchor: m.anchor,
                stride: stride as u32,
                valid: VOCAB as u32,
            };
            for (at, m) in members.iter().enumerate() {
                let state = part(&this.state, m.lane, 1)?;
                let h = part(h, at * count, count)?;
                let (feature, to) = (&m.memory.feature, part(&joined, at, 1)?);
                let buffers = [&this.tokens[m.lane], &state, &this.lookup, &h, feature, &to];
                let groups = [2 * (RANK + WIDTH) / 256, 1, 1];
                this.run(e, Kernel::Join, &params(m), &buffers, groups);
            }
            e.memory_barrier();
            this.joint.encode(e, r, d, &joined, &raw, &joined)?;
            e.memory_barrier();
            for (at, m) in members.iter().enumerate() {
                let (raw, state) = (part(&raw, at, 1)?, part(&this.state, m.lane, 1)?);
                let latent = part(&latents, at, 1)?;
                let buffers = [&raw, &this.joint_bias, &state, &latent];
                this.run(e, Kernel::Recur, &params(m), &buffers, [1, 1, 1]);
            }
            e.memory_barrier();
            this.delta.encode(e, r, d, &latents, &corrections, &latents)?;
            e.memory_barrier();
            for (at, m) in members.iter().enumerate() {
                let base = part(&base, at * count, count)?;
                let correction = part(&corrections, at, 1)?;
                let best = part(&this.best, m.lane, 1)?;
                let buffers = [&base, &correction, &this.delta_bias, &best];
                let groups = [VOCAB.div_ceil(1024), 1, 1];
                this.run(e, Kernel::Best, &params(m), &buffers, groups);
            }
            e.memory_barrier();
            for m in members {
                let best = part(&this.best, m.lane, 1)?;
                let buffers = [&best, &this.tokens[m.lane], &this.chances[m.lane]];
                this.run(e, Kernel::Pick, &params(m), &buffers, [1, 1, 1]);
            }
            e.memory_barrier();
        }
        Ok(())
    }

    fn take(&self, lane: usize, request: &mut Request<'_, '_>) -> Result<()> {
        let count = request.count;
        request.tokens.extend_from_slice(&self.tokens[lane].as_slice::<u32>()?[..count]);
        request.chances.extend_from_slice(&self.chances[lane].as_slice::<f32>()?[..count]);
        Ok(())
    }
}

fn rows(buffer: &MlxBuffer, n: usize) -> Result<MlxBuffer> {
    part(buffer, 0, n)
}

/// `n` rows from row `first` on.
fn part(buffer: &MlxBuffer, first: usize, n: usize) -> Result<MlxBuffer> {
    let width: usize = buffer.shape()[1..].iter().product();
    let from = (first * width * buffer.dtype().size_of()) as u64;
    Ok(buffer.slice_view(from, n * width).with_shape(vec![n, width])?)
}

/// A conversation that is about to write `anchor`, and how many tokens after
/// it are worth a guess now. With none it only remembers its last rows.
pub(crate) struct Request<'t, 'a> {
    pub(crate) target: &'t mut Target<'a>,
    pub(crate) anchor: u32,
    pub(crate) count: usize,
    pub(crate) tokens: &'t mut Vec<u32>,
    /// The drafter's chance for each token, if those before it are right.
    pub(crate) chances: Vec<f32>,
}

/// Fill each conversation's reusable proposal buffer after the commands settle.
pub(crate) fn propose(requests: &mut [Request<'_, '_>]) -> Result<()> {
    for request in requests.iter_mut() {
        request.tokens.clear();
        request.chances.clear();
        if !request.target.memory.as_ref().is_some_and(|memory| memory.active) {
            request.count = 0;
        }
    }
    let Some(request) = requests.iter().find(|request| {
        request.target.memory.as_ref().is_some_and(|memory| memory.active)
    }) else {
        return Ok(());
    };
    let bank = Rc::clone(&request.target.bank);
    let (d, registry) = (request.target.ops.device, request.target.ops.registry);
    let mut drafter = bank.draft.borrow_mut();
    let Some(drafter) = drafter.as_mut() else {
        return Ok(());
    };
    let graph = bank.graph.borrow();
    let made = mlx_native::metal::objc::rc::autoreleasepool(|| -> Result<Vec<usize>> {
        let registry = &mut *registry.borrow_mut();
        let mut encoder = d.command_encoder()?;
        let mut gpu = Gpu {
            e: &mut encoder,
            r: &mut *registry,
            d,
        };
        let mut members = Vec::with_capacity(requests.len());
        for request in requests.iter_mut() {
            let t = &mut *request.target;
            let kept = t
                .kept
                .take()
                .filter(|(window, _)| *window == graph.window());
            let active = t.memory.as_ref().is_some_and(|memory| memory.active);
            let (Some((_, kept)), true) = (kept, active) else {
                request.count = 0;
                continue;
            };
            // The block has rows after the anchor even when few are wanted.
            if t.capacity - t.cursor < BLOCK {
                request.count = 0;
            }
            let embedding = match request.count {
                0 => Ok(Vec::new()),
                _ => t.embedding(request.anchor as usize),
            };
            // A damaged embedding ends drafting for its conversation only.
            let embedding = match embedding {
                Ok(embedding) => embedding,
                Err(error) => {
                    request.count = 0;
                    t.disable_drafts(&error);
                    continue;
                }
            };
            members.push(Member {
                memory: &mut t.memory.as_mut().context("missing draft memory")?.history,
                kept,
                end: t.cursor,
                anchor: request.anchor,
                embedding,
                count: request.count,
                lane: 0,
            });
        }
        if members.is_empty() {
            return Ok(Vec::new());
        }
        drafter.remember(&mut gpu, &mut members, graph.taps())?;
        members.retain(|m| m.count > 0);
        for (lane, m) in members.iter_mut().enumerate() {
            m.lane = lane;
        }
        let mut wanted: Vec<_> = members.iter().collect();
        let most = |wanted: &[&Member<'_>]| wanted.iter().map(|m| m.count).max();
        if let Some(count) = most(&wanted) {
            drafter.block(&mut gpu, &graph.scratch, &wanted)?;
            drafter.propose(&mut gpu, &bank.shared, &wanted, 0..count.min(FIRST))?;
        }
        encoder.commit_and_wait()?;
        wanted.retain(|m| m.count > FIRST);
        let mut made = vec![FIRST; members.len()];
        let mut on = Vec::with_capacity(wanted.len());
        for m in wanted {
            let chances = &drafter.chances[m.lane].as_slice::<f32>()?[..FIRST];
            if chances.iter().product::<f32>() > 0.5 {
                made[m.lane] = m.count;
                on.push(m);
            }
        }
        if let Some(count) = most(&on) {
            let mut encoder = d.command_encoder()?;
            let mut gpu = Gpu {
                e: &mut encoder,
                r: registry,
                d,
            };
            drafter.propose(&mut gpu, &bank.shared, &on, FIRST..count)?;
            encoder.commit_and_wait()?;
        }
        Ok(made)
    })?;
    let wanted = requests.iter_mut().filter(|request| request.count > 0);
    for (lane, (request, made)) in wanted.zip(made).enumerate() {
        request.count = request.count.min(made);
        drafter.take(lane, request)?;
    }
    Ok(())
}

/// Adds a prompt row that the writing graph computed. A row that is missing
/// would cost the drafter all rows before it.
pub(super) fn remember(target: &mut Target<'_>) {
    let bank = Rc::clone(&target.bank);
    let window = bank.graph.borrow().window();
    let active = target.memory.as_ref().is_some_and(|memory| memory.active);
    if !active || !target.kept.as_ref().is_some_and(|(of, _)| *of == window) {
        return;
    }
    let blended = bank.graph.borrow_mut().blend_unread(target.ops.device, &bank.shared);
    let tokens = &mut Vec::new();
    let request = Request { target, anchor: 0, count: 0, tokens, chances: Vec::new() };
    let requests = &mut [request];
    if let Err(error) = blended.and_then(|()| propose(requests)) {
        requests[0].target.disable_drafts(&error);
    }
}

impl Target<'_> {
    /// Gives all conversations of one model its drafter.
    pub(crate) fn attach_drafter(targets: &mut [Self], file: &GgufFile) -> Result<()> {
        let lanes = targets.len();
        let first = targets.first().context("no Inkling conversation")?;
        let (d, bank) = (first.ops.device, Rc::clone(&first.bank));
        let columns = bank.shared.head_columns()?;
        let prompt_rows = first.widest_rows;
        let registry = &mut first.ops.registry.borrow_mut();
        let drafter = Drafter::load(d, registry, file, lanes, columns, prompt_rows)?;
        let memories = targets.iter()
            .map(|target| Memory::new(d, target.capacity, prompt_rows))
            .collect::<Result<Vec<_>>>()?;
        for (target, memory) in targets.iter_mut().zip(memories) {
            target.memory = Some(memory);
        }
        *bank.draft.borrow_mut() = Some(drafter);
        Ok(())
    }

    /// A new request drafts again, whatever ended drafting before.
    pub(super) fn enable_drafts(&mut self) -> Result<()> {
        self.memory.as_mut().map_or(Ok(()), Memory::enable)
    }

    /// Keep the buffers for the next request, but never reuse their history
    /// after an encoding, fence or readback failure.
    pub(crate) fn disable_drafts(&mut self, error: &anyhow::Error) {
        self.kept = None;
        if let Some(memory) = &mut self.memory {
            memory.disable(error);
        }
    }

    pub(super) fn rewind_drafts(&mut self) {
        self.kept = None;
        if let Some(memory) = &mut self.memory {
            memory.rewind(self.cursor);
        }
    }

    pub(super) fn forget_drafts(&mut self) {
        self.kept = None;
        if let Some(memory) = &mut self.memory {
            memory.forget();
        }
    }
}
