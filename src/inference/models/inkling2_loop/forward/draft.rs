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
    blocks: Vec<MlxBuffer>,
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

    /// Adds the kept rows of the last window to a conversation's memory.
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
        let x = self
            .context
            .slice_view(0, kept.rows * WIDTH)
            .with_shape(vec![kept.rows, WIDTH])?;
        let [a, b, c, t] = taps;
        for (layer, planes) in self.layers.iter().zip(&memory.planes) {
            let params = [kept.rows as u32, kept.first as u32, 4];
            let buffers = [a, b, c, t, &layer.blend, &layer.context_norm, &x];
            self.run(e, Kernel::Mix, &params, &buffers, [kept.rows, 1, 1]);
            e.memory_barrier();
            let k = rows(&self.k, kept.rows)?;
            let v = rows(&self.v, kept.rows)?;
            layer.context_k.encode(e, r, d, &x, &k, &x)?;
            layer.context_v.encode(e, r, d, &x, &v, &x)?;
            e.memory_barrier();
            // Of a tile longer than the ring only the last rows stay, and no
            // two rows may write one place.
            let ring = planes[0].shape()[0];
            let skip = kept.rows.saturating_sub(ring);
            let stored = kept.rows - skip;
            let from = (skip * KV * k.dtype().size_of()) as u64;
            let k = k.slice_view(from, stored * KV);
            let v = v.slice_view(from, stored * KV);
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

    /// Encodes `count` proposals after `anchor`, the token that follows the
    /// remembered rows. `take` reads them after the commands have ended.
    #[allow(clippy::too_many_arguments)]
    fn propose(
        &mut self,
        gpu: &mut Gpu<'_, '_>,
        shared: &Weights,
        scratch: &MlxBuffer,
        memory: &History,
        lane: usize,
        anchor: u32,
        embedding: &[f32],
        count: usize,
    ) -> Result<()> {
        ensure!((1..=PROPOSALS).contains(&count), "invalid draft length");
        self.blocks[lane].as_mut_slice::<f32>()?[..WIDTH].copy_from_slice(embedding);
        let this = &*self;
        let Gpu { e, r, d } = gpu;
        let [first, h, second] = &this.planes;
        let k = rows(&this.k, BLOCK)?;
        let v = rows(&this.v, BLOCK)?;
        let position = memory.end;
        let mut x = &this.blocks[lane];
        for (i, layer) in this.layers.iter().enumerate() {
            this.norm(e, x, 0, BLOCK, &layer.input_norm, h);
            e.memory_barrier();
            layer.q.encode(e, r, d, h, &this.q, h)?;
            layer.k.encode(e, r, d, h, &k, h)?;
            layer.v.encode(e, r, d, h, &v, h)?;
            e.memory_barrier();
            let store = |heads: usize| [BLOCK, heads, position, 0].map(|n| n as u32);
            let buffers = [&this.q, &layer.q_norm, &this.frequency, &this.query];
            this.run(e, Kernel::Rope, &store(24), &buffers, [24, BLOCK, 1]);
            let buffers = [&k, &layer.k_norm, &this.frequency, &this.key];
            this.run(e, Kernel::Rope, &store(8), &buffers, [8, BLOCK, 1]);
            let groups = [KV / 256, BLOCK, 1];
            this.run(e, Kernel::Store, &store(8), &[&v, &this.value], groups);
            e.memory_barrier();
            let keys = memory.keys(i);
            let parts = (keys.count as usize + BLOCK).div_ceil(1024).min(PARTS);
            let [k, v] = &memory.planes[i];
            let buffers = [
                &this.query,
                k,
                v,
                &this.key,
                &this.value,
                scratch,
                &this.mixed,
            ];
            let groups = [8, 3 * BLOCK / SHARE, parts];
            this.run(e, Kernel::Attention, &keys, &buffers, groups);
            e.memory_barrier();
            if parts > 1 {
                this.run(
                    e,
                    Kernel::Fold,
                    &keys,
                    &[scratch, &this.mixed],
                    [24, BLOCK, 1],
                );
                e.memory_barrier();
            }
            layer.output.encode(e, r, d, &this.mixed, h, &this.mixed)?;
            e.memory_barrier();
            let n = (BLOCK * WIDTH) as u32;
            let groups = [BLOCK * WIDTH / 256, 1, 1];
            this.run(e, Kernel::Add, &n, &[h, x, first], groups);
            e.memory_barrier();
            this.norm(e, first, 0, BLOCK, &layer.inner_norm, h);
            e.memory_barrier();
            layer.gate.encode(e, r, d, h, &this.gate, h)?;
            layer.up.encode(e, r, d, h, &this.up, h)?;
            e.memory_barrier();
            let inner = (BLOCK * INNER) as u32;
            let buffers = [&this.gate, &this.up, &this.gate];
            this.run(
                e,
                Kernel::Gate,
                &inner,
                &buffers,
                [BLOCK * INNER / 256, 1, 1],
            );
            e.memory_barrier();
            layer.down.encode(e, r, d, &this.gate, h, &this.gate)?;
            e.memory_barrier();
            this.run(e, Kernel::Add, &n, &[h, first, second], groups);
            e.memory_barrier();
            x = second;
        }
        this.norm(e, x, 1, count, &this.output_norm, h);
        e.memory_barrier();
        let stride = this.base.shape()[1];
        shared.project_head(e, r, d, &rows(h, count)?, &rows(&this.base, count)?)?;
        e.memory_barrier();
        for step in 0..count {
            let params = Step {
                step: step as u32,
                anchor,
                stride: stride as u32,
                valid: VOCAB as u32,
            };
            let tokens = &this.tokens[lane];
            let (state, latent) = (&this.state, &this.latent);
            let buffers = [
                tokens,
                state,
                &this.lookup,
                h,
                &memory.feature,
                &this.joined,
            ];
            this.run(
                e,
                Kernel::Join,
                &params,
                &buffers,
                [2 * (RANK + WIDTH) / 256, 1, 1],
            );
            e.memory_barrier();
            this.joint
                .encode(e, r, d, &this.joined, &this.raw, &this.joined)?;
            e.memory_barrier();
            let buffers = [&this.raw, &this.joint_bias, state, latent];
            this.run(e, Kernel::Recur, &params, &buffers, [1, 1, 1]);
            e.memory_barrier();
            this.delta
                .encode(e, r, d, latent, &this.correction, latent)?;
            e.memory_barrier();
            let buffers = [&this.base, &this.correction, &this.delta_bias, &this.best];
            this.run(
                e,
                Kernel::Best,
                &params,
                &buffers,
                [VOCAB.div_ceil(1024), 1, 1],
            );
            e.memory_barrier();
            let buffers = [&this.best, tokens, &this.chances[lane]];
            this.run(e, Kernel::Pick, &params, &buffers, [1, 1, 1]);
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
    let width = buffer.shape()[1];
    Ok(buffer.slice_view(0, n * width).with_shape(vec![n, width])?)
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
    mlx_native::metal::objc::rc::autoreleasepool(|| -> Result<()> {
        let mut encoder = d.command_encoder()?;
        let mut gpu = Gpu {
            e: &mut encoder,
            r: &mut registry.borrow_mut(),
            d,
        };
        for (lane, request) in requests.iter_mut().enumerate() {
            let t = &mut *request.target;
            let kept = t
                .kept
                .take()
                .filter(|(window, _)| *window == graph.window());
            let memory = t.memory.as_mut().filter(|memory| memory.active);
            let (Some((_, kept)), Some(memory)) = (kept, memory) else {
                request.count = 0;
                continue;
            };
            drafter.absorb(&mut gpu, &mut memory.history, graph.taps(), kept, t.cursor)?;
            // The block has rows after the anchor even when few are wanted.
            if t.capacity - t.cursor < BLOCK {
                request.count = 0;
            }
            if request.count > 0 {
                let embedding = t.embedding(request.anchor as usize)?;
                drafter.propose(
                    &mut gpu,
                    &bank.shared,
                    &graph.scratch,
                    &t.memory.as_ref().context("missing draft memory")?.history,
                    lane,
                    request.anchor,
                    &embedding,
                    request.count,
                )?;
            }
        }
        encoder.commit_and_wait()?;
        Ok(())
    })?;
    for (lane, request) in requests.iter_mut().enumerate() {
        if request.count > 0 {
            drafter.take(lane, request)?;
        }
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

    /// Retain optional buffers until normal retirement, but never reuse their
    /// history after an encoding, fence or readback failure.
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
