//! The model's own draft block, DSpark, from its separate file.
//!
//! It reads four rows of the writing graph for each token of a conversation
//! and proposes the seven tokens after the next one. A proposal only saves
//! time: the writing graph computes its row, and it counts only if the
//! conversation then writes that very token.
use super::*;
use load::public::Matrix;
use mlx_native::{
    metal::{ComputePipelineState, MTLSize},
    ops::encode_helpers::{as_bytes, KernelArg},
    CommandEncoder, GgufFile,
};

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

/// Whether a file holds this draft block, by its tensors, not by its name.
pub(crate) fn matches(file: &GgufFile) -> bool {
    [
        ("joint_proj.weight", vec![3 * RANK, 2 * (RANK + WIDTH)]),
        ("markov_w2.weight", vec![VOCAB, RANK]),
        ("blk.2.attn_k_ctx.weight", vec![KV, WIDTH]),
        ("mask_embd.weight", vec![PROPOSALS, WIDTH]),
    ]
    .iter()
    .all(|(name, shape)| file.tensor_info(name).is_some_and(|t| &t.shape == shape))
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
}

/// What the draft block remembers of one conversation: keys and values of the
/// positions `first..end`. Rows it did not see are simply not there.
pub(super) struct Memory {
    planes: [[MlxBuffer; 2]; LAYERS],
    feature: MlxBuffer,
    first: usize,
    end: usize,
    /// One past the furthest position written. A ring has lost older rows.
    written: usize,
}

impl Memory {
    pub(super) fn new(d: &MlxDevice, capacity: usize) -> Result<Self> {
        let pair = |rows: usize| -> Result<[MlxBuffer; 2]> {
            Ok([
                alloc(d, DType::BF16, &[rows, KV])?,
                alloc(d, DType::BF16, &[rows, KV])?,
            ])
        };
        Ok(Self {
            planes: [pair(NEAR)?, pair(capacity)?, pair(NEAR)?],
            feature: alloc(d, DType::F32, &[WIDTH])?,
            first: 0,
            end: 0,
            written: 0,
        })
    }

    /// The conversation goes on from `position`, with the same text before it.
    pub(super) fn rewind(&mut self, position: usize) {
        if position < self.end {
            self.end = position;
            self.first = self.first.min(position);
        }
    }

    /// Another conversation, or one whose rows this block has not seen.
    pub(super) fn forget(&mut self) {
        (self.first, self.end, self.written) = (0, 0, 0);
    }

    fn keys(&self, layer: usize) -> Keys {
        let ring = self.planes[layer][0].shape()[0];
        let first = self
            .first
            .max(self.written.saturating_sub(ring))
            .max(self.end.saturating_sub(ring))
            .min(self.end);
        Keys {
            first: first as u32,
            count: (self.end - first) as u32,
            ring: ring as u32,
        }
    }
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
    pub(super) fn load(
        d: &MlxDevice,
        r: &mut KernelRegistry,
        file: &GgufFile,
        lanes: usize,
        columns: usize,
    ) -> Result<Self> {
        let mapped = file.map_tensor_data(d)?;
        let vector = |name: &str, n: usize| -> Result<MlxBuffer> {
            let x = file.read_tensor_f32_host(name)?;
            ensure!(
                x.len() == n && x.iter().all(|v| v.is_finite()),
                "{name}: wrong size or damaged values"
            );
            upload(d, DType::F32, &[n], &x)
        };
        let matrix = |name: &str, rows: usize, columns: usize| -> Result<Matrix> {
            let matrix = Matrix::load(file, &mapped, name)?;
            ensure!(matrix.shape() == (rows, columns), "{name}: wrong shape");
            Ok(matrix)
        };
        let blend = |name: &str| -> Result<MlxBuffer> { vector(name, 4) };
        let layers = (0..LAYERS)
            .map(|i| {
                let name = |x: &str| format!("blk.{i}.{x}.weight");
                Ok(Layer {
                    blend: blend(&name("ctx_mix"))?,
                    context_norm: vector(&name("ctx_norm"), WIDTH)?,
                    input_norm: vector(&name("attn_norm"), WIDTH)?,
                    inner_norm: vector(&name("ffn_norm"), WIDTH)?,
                    q_norm: vector(&name("attn_q_norm"), DIM)?,
                    k_norm: vector(&name("attn_k_norm"), DIM)?,
                    context_k_norm: vector(&name("attn_k_ctx_norm"), DIM)?,
                    q: matrix(&name("attn_q"), QUERY, WIDTH)?,
                    k: matrix(&name("attn_k"), KV, WIDTH)?,
                    v: matrix(&name("attn_v"), KV, WIDTH)?,
                    context_k: matrix(&name("attn_k_ctx"), KV, WIDTH)?,
                    context_v: matrix(&name("attn_v_ctx"), KV, WIDTH)?,
                    output: matrix(&name("attn_output"), WIDTH, QUERY)?,
                    gate: matrix(&name("ffn_gate"), INNER, WIDTH)?,
                    up: matrix(&name("ffn_up"), INNER, WIDTH)?,
                    down: matrix(&name("ffn_down"), WIDTH, INNER)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let masks = file.read_tensor_f32_host("mask_embd.weight")?;
        ensure!(
            masks.len() == PROPOSALS * WIDTH,
            "mask_embd.weight: wrong shape"
        );
        let blocks = (0..lanes)
            .map(|_| {
                let mut block = alloc(d, DType::F32, &[BLOCK, WIDTH])?;
                block.as_mut_slice::<f32>()?[WIDTH..].copy_from_slice(&masks);
                Ok(block)
            })
            .collect::<Result<_>>()?;
        let lookup = file.read_tensor_f32_host("markov_w1.weight")?;
        ensure!(
            lookup.len() == VOCAB * RANK,
            "markov_w1.weight: wrong shape"
        );
        let frequency: Vec<_> = (0..DIM / 2)
            .map(|i| (1e6f64.powf(-(i as f64) / 64.)) as f32)
            .collect();
        let kernels = KERNELS
            .iter()
            .map(|&(name, threads)| {
                r.try_register_source(name, SHADER)?;
                let kernel = r.get_pipeline(name, d.metal_device())?;
                ensure!(
                    kernel.thread_execution_width() == 32
                        && kernel.max_total_threads_per_threadgroup() >= threads,
                    "{name} does not fit this GPU"
                );
                Ok(kernel.clone())
            })
            .collect::<Result<_>>()?;
        let f = |shape: &[usize]| alloc(d, DType::F32, shape);
        let b = |shape: &[usize]| alloc(d, DType::BF16, shape);
        Ok(Self {
            kernels,
            layers,
            output_norm: vector("output_norm.weight", WIDTH)?,
            feature_blend: blend("markov_ctx_mix.weight")?,
            feature_norm: vector("markov_ctx_norm.weight", WIDTH)?,
            joint: matrix("joint_proj.weight", 3 * RANK, 2 * (RANK + WIDTH))?,
            joint_bias: vector("joint_proj.bias", 3 * RANK)?,
            lookup: upload(d, DType::BF16, &[VOCAB, RANK], &lookup)?,
            delta: matrix("markov_w2.weight", VOCAB, RANK)?,
            delta_bias: vector("markov_w2.bias", VOCAB)?,
            frequency: upload(d, DType::F32, &[DIM / 2], &frequency)?,
            blocks,
            context: f(&[graph::ROWS, WIDTH])?,
            planes: [
                f(&[BLOCK, WIDTH])?,
                f(&[BLOCK, WIDTH])?,
                f(&[BLOCK, WIDTH])?,
            ],
            q: f(&[BLOCK, QUERY])?,
            k: f(&[BLOCK, KV])?,
            v: f(&[BLOCK, KV])?,
            query: b(&[BLOCK, QUERY])?,
            key: b(&[BLOCK, KV])?,
            value: b(&[BLOCK, KV])?,
            mixed: f(&[BLOCK, QUERY])?,
            gate: f(&[BLOCK, INNER])?,
            up: f(&[BLOCK, INNER])?,
            base: f(&[PROPOSALS, columns])?,
            joined: f(&[1, 2 * (RANK + WIDTH)])?,
            raw: f(&[1, 3 * RANK])?,
            state: f(&[RANK])?,
            latent: f(&[1, RANK])?,
            correction: f(&[1, VOCAB])?,
            best: f(&[VOCAB.div_ceil(1024), 2])?,
            tokens: (0..lanes)
                .map(|_| alloc(d, DType::U32, &[PROPOSALS]))
                .collect::<Result<_>>()?,
        })
    }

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
    pub(super) fn absorb(
        &self,
        gpu: &mut Gpu<'_, '_>,
        memory: &mut Memory,
        taps: [&MlxBuffer; 4],
        kept: Kept,
        end: usize,
    ) -> Result<()> {
        let Gpu { e, r, d } = gpu;
        let start = end - kept.rows;
        if memory.end != start {
            (memory.first, memory.written) = (start, start);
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
            let ring = planes[0].shape()[0];
            let store = [kept.rows, 8, start, ring].map(|n| n as u32);
            let gain = &layer.context_k_norm;
            let buffers = [&k, gain, &self.frequency, &planes[0]];
            self.run(e, Kernel::Rope, &store, &buffers, [8, kept.rows, 1]);
            let groups = [KV / 256, kept.rows, 1];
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
        memory.written = memory.written.max(end);
        Ok(())
    }

    /// Encodes `count` proposals after `anchor`, the token that follows the
    /// remembered rows. `take` reads them after the commands have ended.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn propose(
        &mut self,
        gpu: &mut Gpu<'_, '_>,
        shared: &Weights,
        scratch: &MlxBuffer,
        memory: &Memory,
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
        let position = memory.end;
        let mut x = &this.blocks[lane];
        for (i, layer) in this.layers.iter().enumerate() {
            this.norm(e, x, 0, BLOCK, &layer.input_norm, h);
            e.memory_barrier();
            layer.q.encode(e, r, d, h, &this.q, h)?;
            layer.k.encode(e, r, d, h, &this.k, h)?;
            layer.v.encode(e, r, d, h, &this.v, h)?;
            e.memory_barrier();
            let store = |heads: usize| [BLOCK, heads, position, 0].map(|n| n as u32);
            let buffers = [&this.q, &layer.q_norm, &this.frequency, &this.query];
            this.run(e, Kernel::Rope, &store(24), &buffers, [24, BLOCK, 1]);
            let buffers = [&this.k, &layer.k_norm, &this.frequency, &this.key];
            this.run(e, Kernel::Rope, &store(8), &buffers, [8, BLOCK, 1]);
            let groups = [KV / 256, BLOCK, 1];
            this.run(e, Kernel::Store, &store(8), &[&this.v, &this.value], groups);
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
            this.run(e, Kernel::Attention, &keys, &buffers, [24, BLOCK, parts]);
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
            this.run(e, Kernel::Pick, &params, &[&this.best, tokens], [1, 1, 1]);
            e.memory_barrier();
        }
        Ok(())
    }

    pub(super) fn take(&self, lane: usize, count: usize) -> Result<Vec<u32>> {
        Ok(self.tokens[lane].as_slice::<u32>()?[..count].to_vec())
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
}

/// Proposals for some conversations of the last window, in their order.
pub(crate) fn propose(requests: &mut [Request<'_, '_>]) -> Result<Vec<Vec<u32>>> {
    let mut drafts = vec![Vec::new(); requests.len()];
    let Some(request) = requests.first() else {
        return Ok(drafts);
    };
    let bank = Rc::clone(&request.target.bank);
    let (d, registry) = (request.target.ops.device, request.target.ops.registry);
    let mut drafter = bank.draft.borrow_mut();
    let Some(drafter) = drafter.as_mut() else {
        return Ok(drafts);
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
            let (Some((_, kept)), Some(memory)) = (kept, &mut t.memory) else {
                request.count = 0;
                continue;
            };
            drafter.absorb(&mut gpu, memory, graph.taps(), kept, t.cursor)?;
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
                    t.memory.as_ref().context("missing draft memory")?,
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
    for (lane, (draft, request)) in drafts.iter_mut().zip(requests.iter()).enumerate() {
        if request.count > 0 {
            *draft = drafter.take(lane, request.count)?;
        }
    }
    Ok(drafts)
}

impl Target<'_> {
    /// Gives all conversations of one model its drafter.
    pub(crate) fn attach_drafter(targets: &mut [Self], file: &GgufFile) -> Result<()> {
        let lanes = targets.len();
        let first = targets.first().context("no Inkling conversation")?;
        let (d, bank) = (first.ops.device, Rc::clone(&first.bank));
        let columns = bank.shared.head_columns()?;
        let registry = &mut first.ops.registry.borrow_mut();
        let drafter = Drafter::load(d, registry, file, lanes, columns)?;
        for target in targets.iter_mut() {
            target.memory = Some(Memory::new(d, target.capacity)?);
        }
        *bank.draft.borrow_mut() = Some(drafter);
        Ok(())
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
