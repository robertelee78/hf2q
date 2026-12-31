//! The writing graph: rows of up to four conversations, through all visits and
//! the head without a read by the CPU in between.
//!
//! With one row for each, a row writes into the cache of its conversation while the graph runs.
//! `State::begin` has saved the cells it replaces, and a row counts only
//! after the whole window has ended and passed its checks. Until then a
//! cancel or a failure waits for the GPU and puts the saved cells back.
//!
//! A conversation may add rows for proposed tokens. All rows of such a window
//! stay in the graph's own buffer, and `Target::follow` copies those that
//! turn out right into the caches.
use super::*;
use crate::arch::entries::inkling2_loop::TAPS;
use depth::{DOWN, FORGET_GAIN, QKV_NORMS};
use mlx_native::{
    metal::{ComputePipelineState, MTLSize},
    ops::encode_helpers::{as_bytes, KernelArg},
    CommandEncoder,
};

mod step;
pub(super) use step::Ahead;
use step::Pass;
pub(crate) use step::{step, Outcome};

pub(super) const SHADER: &str = include_str!("graph.metal");
/// Conversations of one window.
pub(crate) const LANES: usize = 4;
/// Rows of one window, as in the shader: the next token of each conversation
/// and its guesses.
pub(crate) const ROWS: usize = 16;
/// Rows of a window in one dense multiplication. With more, the kernels for
/// prompts would take over, and a row would not get the bits it gets alone.
const DENSE: usize = 8;
/// BF16 values of a new row in one visit: K, V, both inputs, both writers.
const FRESH: usize = 4 * KV + 2 * WIDTH;
/// Four blocks, the two message planes, a half visit's input and output, and
/// three rows that the drafter reads after the window.
const PLANES: usize = 8 + 3;
/// Parts of a long attention, as in the shader.
const PARTS: usize = 128;
/// Keys of a block in that attention, without and with the tensor units.
const CHUNK: usize = 1024;
const HISTORY: usize = 256;
/// Rows of a tensor block. They are read whole, filled or not.
const BLOCK: usize = 8;
/// Groups that score the keys of one head in a local window, as in the shader.
const SHARES: usize = 16;
const KV: usize = 1024;
/// Visits per command buffer, so that the GPU starts while the rest is encoded.
const SEND: usize = 6;

const KERNELS: [(&str, u64); 13] = [
    ("inkling_graph_depth", 256),
    ("inkling_graph_query", 32),
    ("inkling_graph_kv", 32),
    ("inkling_graph_score", 256),
    ("inkling_graph_local", 256),
    ("inkling_graph_attention", 256),
    ("inkling_graph_fold", 128),
    ("inkling_graph_writer", 256),
    ("inkling_graph_steer", 256),
    ("inkling_graph_cap", 256),
    ("inkling_graph_message", 256),
    ("inkling_graph_control", 256),
    ("inkling_graph_forget", 256),
];

#[derive(Clone, Copy)]
enum Kernel {
    Depth,
    Query,
    Kv,
    Score,
    Local,
    Attention,
    Fold,
    Writer,
    Steer,
    Cap,
    Message,
    Control,
    Forget,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Rows {
    rows: u32,
    capacity: u32,
    global: u32,
    mode: u32,
    fresh: u32,
    start: [u32; ROWS],
    lane: [u32; ROWS],
    back: [u32; ROWS],
}

impl Rows {
    /// The rows of a window, those of a conversation one after the other.
    fn new(lanes: &[&mut Target<'_>]) -> Result<Self> {
        let mut rows: Self = bytemuck::Zeroable::zeroed();
        for (i, lane) in lanes.iter().enumerate() {
            let pending = lane.pending.as_ref().context("no pending Inkling row")?;
            ensure!(pending.proposals.len() < BLOCK, "too many proposals");
            for back in 0..=pending.proposals.len() {
                let at = rows.rows as usize;
                ensure!(at < ROWS, "too many rows in an Inkling window");
                rows.start[at] = (lane.cursor + back).try_into()?;
                rows.lane[at] = i as u32;
                rows.back[at] = back as u32;
                rows.rows += 1;
            }
        }
        if rows.len() > lanes.len() {
            rows.fresh = rows.rows;
        }
        Ok(rows)
    }

    fn len(&self) -> usize {
        self.rows as usize
    }
}

fn dispatch<P: bytemuck::Pod>(
    e: &mut CommandEncoder,
    kernel: &ComputePipelineState,
    threads: u64,
    params: &P,
    buffers: &[&MlxBuffer],
    groups: [usize; 3],
) {
    let mut args: [_; 25] = std::array::from_fn(|_| (0, KernelArg::Bytes(as_bytes(params))));
    for (i, buffer) in buffers.iter().enumerate() {
        args[i + 1] = (i as u64 + 1, KernelArg::Buffer(buffer));
    }
    let [x, y, z] = groups.map(|n| n as u64);
    e.encode_threadgroups_with_args(
        kernel,
        &args[..=buffers.len()],
        MTLSize::new(x, y, z),
        MTLSize::new(threads, 1, 1),
    );
}

/// The global attention on the GPU's tensor units, for a host that has them.
fn history(d: &MlxDevice, r: &mut KernelRegistry) -> Option<ComputePipelineState> {
    const NAME: &str = "inkling_graph_history";
    const HISTORY_SHADER: &str = concat!(
        "#include <metal_stdlib>\n#include <metal_tensor>\n",
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n",
        include_str!("graph.metal"),
        include_str!("history.metal"),
    );
    let build = |r: &mut KernelRegistry| -> Result<Option<ComputePipelineState>> {
        if !wide::tensor_units(r, d) {
            return Ok(None);
        }
        r.try_register_source(NAME, HISTORY_SHADER)?;
        let kernel = r.get_pipeline(NAME, d.metal_device())?;
        ensure!(
            kernel.thread_execution_width() == 32
                && kernel.max_total_threads_per_threadgroup() >= 96
                && kernel.static_threadgroup_memory_length()
                    <= d.metal_device().max_threadgroup_memory_length(),
            "{NAME} does not fit this GPU"
        );
        Ok(Some(kernel.clone()))
    };
    build(r).unwrap_or_else(|error| {
        tracing::warn!(
            "Inkling: long conversations are written slowly here, the fast kernel does not build: {}",
            wide::reason(&error)
        );
        None
    })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Depth {
    rows: u32,
    sources: u32,
    gated: u32,
    queries: u32,
    message: u32,
    narrow: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Steer {
    rows: Rows,
    dose: steering::Dose,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Head {
    rows: u32,
    stride: u32,
    valid: u32,
}

/// What a half visit adds to its residual.
#[derive(Clone, Copy)]
enum Finish {
    Attention = 0,
    Boundary = 1,
    Experts = 2,
}

/// Buffers of a window, allocated once for the most rows and used again by
/// every visit and every step.
pub(super) struct Graph {
    rows: usize,
    kernels: Vec<ComputePipelineState>,
    history: Option<ComputePipelineState>,
    planes: Vec<MlxBuffer>,
    /// Inputs of the three attention paths, or of the experts.
    inputs: MlxBuffer,
    widening: MlxBuffer,
    q: MlxBuffer,
    rel: MlxBuffer,
    sink: MlxBuffer,
    gate: MlxBuffer,
    dynamic: [MlxBuffer; 2],
    key: MlxBuffer,
    value: MlxBuffer,
    query: MlxBuffer,
    relative: MlxBuffer,
    pub(super) scratch: MlxBuffer,
    gated: MlxBuffer,
    output: MlxBuffer,
    scores: MlxBuffer,
    status: MlxBuffer,
    /// Between the dispatches of the message gate, as in the shader.
    stage: MlxBuffer,
    /// Workspaces by the number of rows, each made at its first use.
    experts: [Option<moe::Scratch>; ROWS],
    /// New rows of a window with proposals, by visit.
    fresh: Vec<MlxBuffer>,
    /// Planes of the rows before the visits in `TAPS`.
    taps: [usize; 3],
    /// What the head would have read of a window without scores.
    unread: Vec<usize>,
    /// Counts the windows, so that no row of an older one is used.
    window: u64,
    /// Rows of the last window that are in `fresh`.
    fresh_rows: usize,
    /// The control vector of each logical visit that has one.
    steering: Vec<Option<Rc<steering::Site>>>,
}

/// The window ends early, after the last writer of a visit, for calibration.
#[derive(Clone, Copy)]
struct Stop {
    visits: usize,
    /// Leave the residual out of that writer's result.
    writer: bool,
}

/// Multiplies the first `n` rows, at most `DENSE` at a time.
fn dense(
    n: usize,
    from: &MlxBuffer,
    to: &MlxBuffer,
    multiply: &mut dyn FnMut(&MlxBuffer, &MlxBuffer) -> Result<()>,
) -> Result<()> {
    for at in (0..n).step_by(DENSE) {
        let rows = |buffer: &MlxBuffer| -> Result<MlxBuffer> {
            let (width, n) = (buffer.shape()[1], DENSE.min(n - at));
            let start = (at * width * buffer.dtype().size_of()) as u64;
            Ok(buffer
                .slice_view(start, n * width)
                .with_shape(vec![n, width])?)
        };
        multiply(&rows(from)?, &rows(to)?)?;
    }
    Ok(())
}

impl Graph {
    /// Bytes of each buffer that `new` allocates, for the memory plan, with
    /// the shape of the scores of a head of `columns`.
    pub(super) fn sizes(rows: usize, columns: usize) -> Vec<usize> {
        let mut sizes = vec![4 * rows * WIDTH; PLANES];
        sizes.extend(
            [
                3 * WIDTH * 4,
                3072 * 4,
                3072 * 4,
                24 * 16 * 4,
                24 * 4,
                3072 * 4,
            ]
            .map(|n| n * rows),
        );
        sizes.extend([32 * 4, 32 * 4, KV * 4, KV * 4, 24 * 16 * 2].map(|n| n * rows));
        sizes.push((rows + BLOCK) * 3072 * 2);
        // The drafter borrows this one buffer for its eight-row attention.
        sizes.push(rows.max(BLOCK) * 24 * PARTS * 130 * 4);
        sizes.extend([3072 * 4, WIDTH * 4, columns * 4].map(|n| n * rows));
        sizes.push(4);
        sizes.push(3 * rows * (2 * WIDTH + 72) * 4);
        sizes.extend([2 * rows * FRESH; 48]);
        sizes
    }

    pub(super) fn new(
        d: &MlxDevice,
        r: &mut KernelRegistry,
        rows: usize,
        shared: &Weights,
        glp: Option<&steering::Plan>,
    ) -> Result<Self> {
        let f = |shape: &[usize]| alloc(d, DType::F32, shape);
        let b = |shape: &[usize]| alloc(d, DType::BF16, shape);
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
        Ok(Self {
            rows,
            kernels,
            history: history(d, r),
            planes: (0..PLANES)
                .map(|_| f(&[rows, WIDTH]))
                .collect::<Result<_>>()?,
            inputs: f(&[3 * rows, WIDTH])?,
            widening: f(&[rows, 3072])?,
            q: f(&[rows, 3072])?,
            rel: f(&[rows, 24 * 16])?,
            sink: f(&[rows, 24])?,
            gate: f(&[rows, 3072])?,
            dynamic: [f(&[rows, 32])?, f(&[rows, 32])?],
            key: f(&[rows, KV])?,
            value: f(&[rows, KV])?,
            query: b(&[rows + BLOCK, 3072])?,
            relative: b(&[rows, 24 * 16])?,
            // Shared with the drafter's eight-row attention block.
            scratch: f(&[rows.max(BLOCK), 24, PARTS, 130])?,
            gated: f(&[rows, 3072])?,
            output: f(&[rows, WIDTH])?,
            scores: f(&[rows, shared.head_columns()?])?,
            status: alloc(d, DType::U32, &[1])?,
            stage: f(&[3 * rows, 2 * WIDTH + 72])?,
            experts: std::array::from_fn(|_| None),
            fresh: (0..48).map(|_| b(&[rows, FRESH])).collect::<Result<_>>()?,
            taps: [0; 3],
            window: 0,
            unread: Vec::new(),
            fresh_rows: 0,
            steering: match glp {
                Some(plan) => plan.sites(d, r)?,
                None => Vec::new(),
            },
        })
    }

    /// Give the caches of a conversation the control vectors for its tiles.
    pub(super) fn attach(&self, slots: &mut [Slot]) {
        for (site, visit) in self.steering.iter().zip(VisitPlan::reference().0) {
            slots[visit.cache_slot as usize].steering = site.clone();
        }
    }

    fn run<P: bytemuck::Pod>(
        &self,
        e: &mut CommandEncoder,
        kernel: Kernel,
        params: &P,
        buffers: &[&MlxBuffer],
        groups: [usize; 3],
    ) {
        let (_, threads) = KERNELS[kernel as usize];
        dispatch(
            e,
            &self.kernels[kernel as usize],
            threads,
            params,
            buffers,
            groups,
        );
    }

    /// Input of the attention, the experts or the head: the blend of the
    /// earlier blocks, the message and the learned norm.
    #[allow(clippy::too_many_arguments)]
    fn depth(
        &self,
        e: &mut CommandEncoder,
        w: &Weights,
        params: Depth,
        planes: &[usize],
        bank: Option<[usize; 2]>,
        query: Option<&str>,
        norms: &[&str],
    ) -> Result<()> {
        let [paths, rows] = [norms.len(), params.rows as usize];
        let mut buffers = [&self.planes[0]; 11];
        for (to, &from) in buffers.iter_mut().zip(planes) {
            *to = &self.planes[from];
        }
        if let Some(query) = query {
            buffers[5] = w.get(query)?;
        }
        if let Some(bank) = bank {
            let query = query.context("an Inkling message without a blend")?;
            let mut message = buffers[..5].to_vec();
            message.extend(bank.map(|i| &self.planes[i]));
            message.extend([w.get(query)?, w.get("message_query")?, &self.stage]);
            self.run(e, Kernel::Message, &params, &message, [paths, rows, 1]);
            e.memory_barrier();
            // With one path, the shader reads only the first of three.
            let at = |i: usize| params.message as usize + i.min(paths - 1);
            let mut control = (0..3)
                .map(|i| w.get(DOWN[at(i)]))
                .collect::<Result<Vec<_>>>()?;
            control.push(&self.stage);
            self.run(e, Kernel::Control, &params, &control, [16, paths, rows]);
            e.memory_barrier();
            let mut forget = (0..6)
                .map(|i| w.get(FORGET_GAIN[2 * at(i % 3) + i / 3]))
                .collect::<Result<Vec<_>>>()?;
            forget.extend([&self.stage, &self.status]);
            self.run(e, Kernel::Forget, &params, &forget, [9, paths, rows]);
            e.memory_barrier();
            buffers[0] = &self.stage;
        }
        for (path, norm) in norms.iter().enumerate() {
            buffers[6 + path] = w.get(norm)?;
        }
        buffers[9] = &self.inputs;
        buffers[10] = &self.status;
        self.run(e, Kernel::Depth, &params, &buffers, [paths, rows, 1]);
        e.memory_barrier();
        Ok(())
    }

    /// Path `i` of the last `depth`.
    fn input(&self, w: &Weights, rows: usize, i: usize) -> Result<MlxBuffer> {
        let n = rows * WIDTH;
        if w.narrow() {
            let bits = self.inputs.view_dtype(DType::BF16)?;
            return Ok(bits
                .slice_view((2 * i * n) as u64, n)
                .with_shape(vec![rows, WIDTH])?);
        }
        Ok(self
            .inputs
            .slice_view((4 * i * n) as u64, n)
            .with_shape(vec![rows, WIDTH])?)
    }

    fn attention(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        w: &Weights,
        slots: &[&Slot],
        rows: Rows,
        fresh: &MlxBuffer,
    ) -> Result<()> {
        let n = rows.len();
        let global = rows.global != 0;
        let inputs = [
            self.input(w, n, 0)?,
            self.input(w, n, 1)?,
            self.input(w, n, 2)?,
        ];
        // Local visits without a message have one input for all three paths.
        let path = |i: usize| &inputs[if rows.mode == 1 { 0 } else { i }];
        let mut project = |e: &mut CommandEncoder, name: &str, i: usize, to: &MlxBuffer| {
            dense(n, path(i), to, &mut |x, y| {
                w.project_row(e, r, d, name, x, y, &self.widening)
            })
        };
        project(e, "attn_q.weight", 0, &self.q)?;
        project(e, "attn_gate.weight", 0, &self.gate)?;
        project(e, "attn_rel.weight", 0, &self.rel)?;
        project(e, "attn_sink.weight", 0, &self.sink)?;
        project(e, "attn_k.weight", 1, &self.key)?;
        project(e, "attn_v.weight", 2, &self.value)?;
        if global {
            project(e, "attn_k_sconv.weight_proj", 1, &self.dynamic[0])?;
            project(e, "attn_v_sconv.weight_proj", 2, &self.dynamic[1])?;
        }
        e.memory_barrier();
        let buffers = [
            &self.q,
            &self.rel,
            w.get("attn_q_clip.scale")?,
            w.get("attn_rel_clip.scale")?,
            &self.query,
            &self.relative,
        ];
        self.run(e, Kernel::Query, &rows, &buffers, [24, n, 1]);
        let lane = |i: usize| slots[if i < slots.len() { i } else { 0 }];
        let [kt, vt] = lane(0).kv_taps(w)?;
        let mut buffers = [fresh; 23];
        buffers[0] = &self.key;
        buffers[1..6].copy_from_slice(&[&self.value, kt, vt, &self.dynamic[0], &self.dynamic[1]]);
        for i in 0..LANES {
            buffers[6 + i] = &lane(i).keys;
            buffers[10 + i] = &lane(i).values;
            buffers[14 + i] = &lane(i).history[0];
            buffers[18 + i] = &lane(i).history[1];
        }
        self.run(e, Kernel::Kv, &rows, &buffers, [16, n, 1]);
        e.memory_barrier();
        let mut buffers = [fresh; 16];
        buffers[0] = &self.query;
        let table = w.get("attn_rel_logits.weight")?;
        buffers[1..5].copy_from_slice(&[&self.relative, table, &self.sink, &self.gate]);
        for i in 0..LANES {
            buffers[5 + i] = &lane(i).keys;
            buffers[9 + i] = &lane(i).values;
        }
        buffers[13] = &self.scratch;
        buffers[14] = &self.gated;
        let history = self.history.as_ref().filter(|_| global);
        let chunk = history.map_or(CHUNK, |_| HISTORY);
        let parts = |start: u32| (start as usize / chunk + 1).min(PARTS);
        let parts = match global {
            true => rows.start[..n].iter().map(|&start| parts(start)).max(),
            false => None,
        }
        .unwrap_or(1);
        match history {
            // A group serves the three heads that share keys.
            Some(kernel) => dispatch(e, kernel, 96, &rows, &buffers, [8, n, parts]),
            None if global => self.run(e, Kernel::Attention, &rows, &buffers, [24, n, parts]),
            None => {
                self.run(e, Kernel::Score, &rows, &buffers, [24, n, SHARES]);
                e.memory_barrier();
                self.run(e, Kernel::Local, &rows, &buffers, [24, n, 1]);
            }
        }
        e.memory_barrier();
        if parts > 1 {
            let buffers = [&self.scratch, &self.gate, &self.gated];
            let rows = Rows {
                mode: chunk as u32,
                ..rows
            };
            self.run(e, Kernel::Fold, &rows, &buffers, [24, n, 1]);
            e.memory_barrier();
        }
        dense(n, &self.gated, &self.output, &mut |x, y| {
            w.project_output(e, r, d, x, y)
        })?;
        e.memory_barrier();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn writer(
        &self,
        e: &mut CommandEncoder,
        w: &Weights,
        slots: &[&Slot],
        rows: Rows,
        raw: &MlxBuffer,
        fresh: &MlxBuffer,
        finish: Finish,
        live: usize,
        result: usize,
        steer: Option<&steering::Site>,
    ) -> Result<()> {
        let (taps, history) = match finish {
            Finish::Experts => ("ffn_sconv.weight", 3),
            _ => ("attn_sconv.weight", 2),
        };
        let rows = Rows {
            mode: finish as u32,
            ..rows
        };
        let ring = |i: usize| &slots[if i < slots.len() { i } else { 0 }].history[history];
        let mut buffers = [
            raw,
            w.taps(taps)?,
            &self.planes[live],
            &self.planes[result],
            ring(0),
            ring(1),
            ring(2),
            ring(3),
            &self.status,
            fresh,
            fresh,
        ];
        let n = rows.len();
        if let Some(site) = steer {
            buffers[8] = &site.direction;
            buffers[9] = &self.status;
            let params = Steer {
                rows,
                dose: site.dose,
            };
            self.run(e, Kernel::Steer, &params, &buffers, [n, 1, 1]);
        } else {
            self.run(
                e,
                Kernel::Writer,
                &rows,
                &buffers[..10],
                [WIDTH / 256, n, 1],
            );
        }
        e.memory_barrier();
        Ok(())
    }

    /// One row of every lane, up to the scores or to `stop`. Returns the
    /// plane the last visit left behind.
    fn forward(
        &mut self,
        worker: (&MlxDevice, &RefCell<KernelRegistry>),
        bank: &Bank<'_>,
        lanes: &[&mut Target<'_>],
        stop: Option<Stop>,
    ) -> Result<usize> {
        let (d, registry) = worker;
        let r = &mut *registry.borrow_mut();
        ensure!((1..=LANES).contains(&lanes.len()), "invalid Inkling window");
        let rows = Rows::new(lanes)?;
        let n = rows.len();
        ensure!(n <= self.rows, "invalid Inkling window");
        self.fits(n)?;
        self.window += 1;
        self.fresh_rows = rows.fresh as usize;
        // More rows of a conversation are its proposals, never a second lane.
        for (i, lane) in lanes.iter().enumerate() {
            let keys = lane.slots[0].keys.contents_ptr();
            ensure!(
                lanes[..i]
                    .iter()
                    .all(|x| x.slots[0].keys.contents_ptr() != keys),
                "an Inkling conversation twice in a window"
            );
        }
        self.status.as_mut_slice::<u32>()?[0] = 0;
        let inputs = lanes
            .iter()
            .filter_map(|lane| lane.pending.as_ref())
            .flat_map(|pending| {
                [&pending.live]
                    .into_iter()
                    .chain(pending.proposals.iter().map(|(_, live)| live))
            });
        for (to, from) in self.planes[0]
            .as_mut_slice::<f32>()?
            .chunks_mut(WIDTH)
            .zip(inputs)
        {
            to.copy_from_slice(from);
        }
        if self.experts[n - 1].is_none() {
            self.experts[n - 1] = Some(moe::Scratch::allocate(d, n, false)?);
        }
        let mut experts = self.experts[n - 1].take().unwrap();
        let result = self.encode(r, d, bank, lanes, rows, &mut experts, stop);
        self.experts[n - 1] = Some(experts);
        let (pass, live, taps, unread) = result?;
        self.taps = taps;
        self.unread = unread;
        pass.finish()?;
        self.check()?;
        Ok(live)
    }

    /// A row without a place in one of the buffers would write behind its end.
    fn fits(&self, n: usize) -> Result<()> {
        let one = [
            &self.widening,
            &self.q,
            &self.rel,
            &self.sink,
            &self.gate,
            &self.dynamic[0],
            &self.dynamic[1],
            &self.key,
            &self.value,
            &self.relative,
            &self.scratch,
            &self.gated,
            &self.output,
            &self.scores,
        ];
        let one = one
            .into_iter()
            .chain(&self.planes)
            .chain(&self.fresh)
            .map(|b| (b, n));
        let more = [
            (&self.query, n + BLOCK),
            (&self.inputs, 3 * n),
            (&self.stage, 3 * n),
        ];
        for (buffer, rows) in one.chain(more) {
            let room = buffer.shape()[0];
            ensure!(
                rows <= room,
                "an Inkling step needs {rows} rows and a buffer has {room}"
            );
        }
        Ok(())
    }

    fn check(&self) -> Result<()> {
        let status = self.status.as_slice::<u32>()?[0];
        ensure!(status == 0, "nonfinite Inkling values, status {status:#x}");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode<'d>(
        &self,
        r: &mut KernelRegistry,
        d: &'d MlxDevice,
        bank: &Bank<'_>,
        lanes: &[&mut Target<'_>],
        rows: Rows,
        experts: &mut moe::Scratch,
        stop: Option<Stop>,
    ) -> Result<(Pass<'d>, usize, [usize; 3], Vec<usize>)> {
        let n = rows.len();
        let plan = VisitPlan::reference().0;
        let visits = stop.map_or(plan.len(), |stop| stop.visits);
        let mut pass = Pass::new(d)?;
        let mut live = 0;
        let mut blocks: Vec<usize> = Vec::with_capacity(5);
        let mut message = None;
        let mut taps = [0; 3];
        let mut free: Vec<usize> = (1..PLANES).collect();
        for (logical, &v) in plan[..visits].iter().enumerate() {
            let w = &bank.layers[v.physical as usize];
            let slots: Vec<_> = lanes
                .iter()
                .map(|t| &t.slots[v.cache_slot as usize])
                .collect();
            for (slot, lane) in slots.iter().zip(lanes) {
                ensure!(slot.matches(v, lane.cursor), "wrong Inkling cache slot");
            }
            if v.physical == 6 && v.pass > 1 {
                free.extend(message.into_iter().flatten());
                let pair = restart(&mut blocks, &mut live)?;
                message = Some([pair[0], pair[1]]);
            }
            let bank = message.filter(|_| v.pass > 1);
            let e = &mut pass.encoder;
            let mut sources = blocks.clone();
            sources.push(live);
            let depth = Depth {
                rows: n as u32,
                sources: if v.physical == 0 {
                    0
                } else {
                    sources.len() as u32
                },
                gated: bank.is_some().into(),
                queries: if v.global { 3 } else { 1 },
                message: 0,
                narrow: w.narrow().into(),
            };
            let norms = if v.global {
                QKV_NORMS
            } else {
                ["attn_norm.weight"; 3]
            };
            let paths = if v.global || bank.is_some() { 3 } else { 1 };
            let query = (v.physical != 0).then_some("attn_depth_query");
            self.depth(e, w, depth, &sources, bank, query, &norms[..paths])?;
            let rows = Rows {
                capacity: slots[0].capacity().try_into()?,
                global: v.global.into(),
                mode: paths as u32,
                ..rows
            };
            let fresh = &self.fresh[v.cache_slot as usize];
            self.attention(e, r, d, w, &slots, rows, fresh)?;
            let residual = free.pop().context("no free Inkling plane")?;
            let finish = if v.physical % 6 == 0 {
                Finish::Boundary
            } else {
                Finish::Attention
            };
            self.writer(
                e,
                w,
                &slots,
                rows,
                &self.output,
                fresh,
                finish,
                live,
                residual,
                None,
            )?;
            match finish {
                Finish::Boundary => blocks.push(live),
                _ => match TAPS.iter().position(|&tap| tap as usize == logical) {
                    Some(i) => taps[i] = live,
                    None => free.push(live),
                },
            }
            let mut sources = blocks.clone();
            sources.push(residual);
            let depth = Depth {
                sources: sources.len() as u32,
                queries: 1,
                message: 3,
                ..depth
            };
            let query = Some("ffn_depth_query");
            self.depth(e, w, depth, &sources, bank, query, &["ffn_norm.weight"])?;
            let input = self.input(w, n, 0)?;
            let raw = experts.rows(e, r, d, w, &input, &self.status)?;
            e.memory_barrier();
            live = free.pop().context("no free Inkling plane")?;
            let steer = self.steering.get(logical).and_then(Option::as_deref);
            let ends = stop.is_some_and(|stop| stop.writer && logical + 1 == visits);
            if ends {
                // The convolution alone, which the control vector acts on.
                self.captured(e, w, &slots, rows, raw, residual, live)?;
            } else {
                self.writer(
                    e,
                    w,
                    &slots,
                    rows,
                    raw,
                    fresh,
                    Finish::Experts,
                    residual,
                    live,
                    steer,
                )?;
            }
            free.push(residual);
            if logical % SEND == SEND - 1 {
                pass.send()?;
            }
        }
        let emit = lanes
            .iter()
            .any(|t| t.pending.as_ref().is_some_and(|p| p.emit));
        blocks.push(live);
        if stop.is_none() && emit {
            self.head(&mut pass.encoder, r, d, bank, n, &blocks, lanes[0].valid)?;
            blocks.clear();
        }
        Ok((pass, live, taps, blocks))
    }

    #[allow(clippy::too_many_arguments)]
    fn captured(
        &self,
        e: &mut CommandEncoder,
        w: &Weights,
        slots: &[&Slot],
        rows: Rows,
        raw: &MlxBuffer,
        residual: usize,
        result: usize,
    ) -> Result<()> {
        let rows = Rows {
            mode: Finish::Boundary as u32,
            ..rows
        };
        let ring = &slots[0].history[3];
        let taps = w.taps("ffn_sconv.weight")?;
        let (live, result) = (&self.planes[residual], &self.planes[result]);
        let buffers = [
            raw,
            taps,
            live,
            result,
            ring,
            ring,
            ring,
            ring,
            &self.status,
            &self.fresh[0],
        ];
        self.run(e, Kernel::Writer, &rows, &buffers, [WIDTH / 256, 1, 1]);
        e.memory_barrier();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn head(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        bank: &Bank<'_>,
        n: usize,
        sources: &[usize],
        valid: usize,
    ) -> Result<()> {
        let w = &bank.shared;
        self.blend(e, w, n, sources)?;
        let stride = self.scores.shape()[1];
        dense(n, &self.inputs, &self.scores, &mut |x, y| {
            w.project_head(e, r, d, x, y)
        })?;
        e.memory_barrier();
        let params = Head {
            rows: n as u32,
            stride: stride as u32,
            valid: valid as u32,
        };
        let buffers = [&self.scores, &self.status];
        self.run(
            e,
            Kernel::Cap,
            &params,
            &buffers,
            [valid.div_ceil(256), n, 1],
        );
        Ok(())
    }

    /// The input of the head: the last row of every source, blended.
    fn blend(
        &self,
        e: &mut CommandEncoder,
        w: &Weights,
        n: usize,
        sources: &[usize],
    ) -> Result<()> {
        let depth = Depth {
            rows: n as u32,
            sources: sources.len() as u32,
            gated: 0,
            queries: 1,
            message: 0,
            narrow: 0,
        };
        let query = Some("output_depth_query");
        self.depth(e, w, depth, sources, None, query, &["output_norm.weight"])
    }

    pub(super) fn window(&self) -> u64 {
        self.window
    }

    /// What the drafter reads of the last window: the rows before three visits
    /// and the input of the head.
    pub(super) fn taps(&self) -> [&MlxBuffer; 4] {
        let [a, b, c] = self.taps.map(|i| &self.planes[i]);
        [a, b, c, &self.inputs]
    }

    fn row(&self, i: usize, valid: usize) -> Result<Row> {
        let stride = self.scores.shape()[1];
        let scores = self.scores.as_slice::<f32>()?;
        Ok(Row {
            logits: scores[i * stride..i * stride + valid].to_vec(),
        })
    }
}
