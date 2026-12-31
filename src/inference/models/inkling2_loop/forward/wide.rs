//! Kernels for prompt tiles wider than the one-row operations can feed the
//! GPU. They need the Metal tensor API; a host without it keeps the narrow
//! tiles and their kernels.
use super::*;
use mlx_native::ops::{
    encode_helpers::{as_bytes, KernelArg},
    flash_attn_prefill_tensor::flash_attn_prefill_tensor_available,
};
use mlx_native::{metal::MTLSize, CommandEncoder};

use experts::BLOCK;

/// Attention reads this many keys at a time.
const KEYS: usize = 32;

const SHADER: &str = include_str!("wide.metal");

/// Whether the SIMD groups of attention should wait for each other, so that they
/// read the same keys at the same time. The bits are the same either way. Tiles
/// narrower than this lose. After a history an M5 Max (40 GPU cores) gains and
/// an M5 Ultra (80) loses; nothing between the two was measured.
fn waits(rows: usize, history: bool) -> bool {
    if history {
        rows >= 4096 && crate::core::gpu_cores::count().is_some_and(|cores| cores < 60)
    } else {
        rows >= 2048
    }
}

/// Local, global from token 0 on, and global after a history, each without and
/// with waits. First those for F32 projections, then those for BF16.
const ATTENTION: [[[&str; 2]; 3]; 2] = [
    [
        ["inkling_tile_local", "inkling_tile_local_wait"],
        [
            "inkling_tile_global_first",
            "inkling_tile_global_first_wait",
        ],
        ["inkling_tile_global", "inkling_tile_global_wait"],
    ],
    [
        ["inkling_tile_local_b", "inkling_tile_local_wait_b"],
        [
            "inkling_tile_global_first_b",
            "inkling_tile_global_first_wait_b",
        ],
        ["inkling_tile_global_b", "inkling_tile_global_wait_b"],
    ],
];
const APPEND: &str = "inkling_tile_append";
const MIX: &str = "inkling_tile_mix_5";
const GATE: [&str; 3] = ["inkling_tile_down", "inkling_tile_up", "inkling_tile_norm"];
/// Everything before the gates of an attention visit with messages, by the
/// number of sources and of queries that such a visit can have.
const FORE: [(usize, usize, &str); 5] = [
    (2, 1, "inkling_tile_fore_2_1"),
    (3, 1, "inkling_tile_fore_3_1"),
    (3, 3, "inkling_tile_fore_3_3"),
    (4, 1, "inkling_tile_fore_4_1"),
    (4, 3, "inkling_tile_fore_4_3"),
];
/// The same before its experts.
const AFTER: [(usize, usize, &str); 2] = [
    (3, 1, "inkling_tile_after_3"),
    (4, 1, "inkling_tile_after_4"),
];
/// Blends and norms of a visit without messages.
const PLAIN: [(usize, usize, &str); 8] = [
    (2, 1, "inkling_tile_plain_2_1"),
    (3, 1, "inkling_tile_plain_3_1"),
    (4, 1, "inkling_tile_plain_4_1"),
    (5, 1, "inkling_tile_plain_5_1"),
    (2, 3, "inkling_tile_plain_2_3"),
    (3, 3, "inkling_tile_plain_3_3"),
    (4, 3, "inkling_tile_plain_4_3"),
    (5, 3, "inkling_tile_plain_5_3"),
];
const LAYOUT: &str = "inkling_tile_layout";
const TRAILS: [&str; 2] = ["inkling_tile_trail_float", "inkling_tile_trail_bfloat"];
const RING: &str = "inkling_tile_ring";

/// How this host reads prompts. The wide kernels and those for tiles round
/// differently from the ones they replace, so the route is part of the key of
/// a saved conversation and holds as long as the model is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Reading {
    Narrow,
    /// Attention and blends of this file.
    Wide,
    /// Also the experts and projections for tiles.
    Tiles,
}

/// The first line of an error; the Metal compiler writes many.
pub(super) fn reason(error: &anyhow::Error) -> String {
    let text = format!("{error:#}");
    text.lines().next().unwrap_or_default().to_owned()
}

/// Whether this GPU has tensor units. A check that fails counts as no and is
/// reported once, whoever asks first.
pub(super) fn tensor_units(r: &mut KernelRegistry, d: &MlxDevice) -> bool {
    static REPORT: std::sync::Once = std::sync::Once::new();
    flash_attn_prefill_tensor_available(r, d, 256).unwrap_or_else(|error| {
        REPORT.call_once(|| {
            tracing::warn!(
                "Inkling: long prompts are read and long conversations written slowly here, the check for tensor units failed: {}",
                reason(&error.into())
            );
        });
        false
    })
}

/// Which kernels this host can run. The probe covers both a compiler
/// without the tensor headers and a GPU outside the Metal 4 family. The
/// kernels are then built here, so that a system which cannot build one of
/// them reads prompts with the narrow tiles instead of failing the first.
pub(super) fn available(r: &mut KernelRegistry, d: &MlxDevice) -> Result<Reading> {
    const SLOW: &str = "Inkling: long prompts are read slowly here, the fast kernels do not build";
    if !tensor_units(r, d) {
        return Ok(Reading::Narrow);
    }
    let mut kernels = ATTENTION
        .as_flattened()
        .as_flattened()
        .iter()
        .chain(&GATE)
        .chain(&TRAILS)
        .chain([&LAYOUT, &RING, &APPEND, &MIX])
        .chain(FORE.iter().chain(&AFTER).chain(&PLAIN).map(|x| &x.2));
    let built = kernels.try_for_each(|&name| build(r, d, name, SHADER));
    let built = built.and_then(|()| planes::build(r, d));
    if let Err(error) = built.and_then(|()| layout(r, d)) {
        tracing::warn!("{SLOW}: {}", reason(&error));
        return Ok(Reading::Narrow);
    }
    let tiles = experts::tile::Kernels::check(r, d).and_then(|()| load::public::tiles(r, d));
    if let Err(error) = tiles {
        tracing::warn!(
            "Inkling: prompts are read more slowly here, the kernels for experts and projections do not work: {}",
            reason(&error)
        );
        return Ok(Reading::Wide);
    }
    Ok(Reading::Tiles)
}

pub(super) fn build(
    r: &mut KernelRegistry,
    d: &MlxDevice,
    name: &'static str,
    shader: &'static str,
) -> Result<()> {
    r.try_register_source(name, shader)?;
    let pipeline = r.get_pipeline(name, d.metal_device())?;
    ensure!(
        pipeline.thread_execution_width() == 32
            && pipeline.max_total_threads_per_threadgroup() >= 256
            && pipeline.static_threadgroup_memory_length()
                <= d.metal_device().max_threadgroup_memory_length(),
        "{name} does not fit this GPU"
    );
    Ok(())
}

/// The attention keeps its tiles in registers and has to know which elements
/// a SIMD lane holds. Metal does not promise that, so the GPU is asked.
fn layout(r: &mut KernelRegistry, d: &MlxDevice) -> Result<()> {
    let wrong = alloc(d, DType::U32, &[1])?;
    let mut e = d.command_encoder()?;
    e.encode_threadgroups_with_args(
        r.get_pipeline(LAYOUT, d.metal_device())?,
        &[(0, KernelArg::Buffer(&wrong))],
        MTLSize::new(1, 1, 1),
        MTLSize::new(32, 1, 1),
    );
    e.commit_and_wait()?;
    ensure!(
        wrong.as_slice::<u32>()?[0] == 0,
        "this GPU orders the registers of its tensor units in another way"
    );
    Ok(())
}

/// A zeroed plane whose storage, but not its shape, is padded to a block.
pub(super) fn padded(d: &MlxDevice, ty: DType, shape: &[usize]) -> Result<MlxBuffer> {
    let mut whole = shape.to_vec();
    whole[0] = whole[0].next_multiple_of(BLOCK);
    Ok(alloc(d, ty, &whole)?
        .slice_view(0, shape.iter().product())
        .with_shape(shape.to_vec())?)
}

// The caller orders the dispatch against others with barriers.
#[allow(clippy::too_many_arguments)]
fn encode<P: bytemuck::Pod>(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    name: &'static str,
    params: &P,
    buffers: &[&MlxBuffer],
    groups: [usize; 2],
    threads: u64,
) -> Result<()> {
    launch(e, r, d, (name, SHADER), params, buffers, groups, threads)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch<P: bytemuck::Pod>(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    (name, shader): (&'static str, &'static str),
    params: &P,
    buffers: &[&MlxBuffer],
    groups: [usize; 2],
    threads: u64,
) -> Result<()> {
    r.try_register_source(name, shader)?;
    let pipeline = r.get_pipeline(name, d.metal_device())?;
    let mut args = vec![(0, KernelArg::Bytes(as_bytes(params)))];
    args.extend((1..).zip(buffers.iter().map(|b| KernelArg::Buffer(b))));
    e.encode_threadgroups_with_args(
        pipeline,
        &args,
        MTLSize::new(groups[0] as u64, groups[1] as u64, 1),
        MTLSize::new(threads, 1, 1),
    );
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct History {
    pub(super) start: u32,
    pub(super) rows: u32,
    pub(super) capacity: u32,
    /// Leave out this many first rows, whole blocks of 64.
    pub(super) skip: u32,
}

/// Buffers in kernel order: query, relative, profile table, sink, gate, prior
/// keys and values, incoming keys and values, gated output. A global visit
/// leaves its incoming keys and values behind the prior ones; the tile that
/// commits or drops them is the caller's.
pub(super) fn attention(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    history: History,
    global: bool,
    buffers: &[&MlxBuffer; 10],
) -> Result<()> {
    ensure!(
        history.capacity as usize >= BLOCK,
        "history shorter than one block"
    );
    let groups = [24, ((history.rows - history.skip) as usize).div_ceil(BLOCK)];
    let names = ATTENTION[usize::from(buffers[4].dtype() == DType::BF16)];
    let rows = history.rows as usize;
    let (mut buffers, mut kernel) = (*buffers, 0);
    e.memory_barrier();
    if global {
        let start = history.start as usize;
        let end = start + rows;
        ensure!(end <= history.capacity as usize, "tile past the context");
        if start == 0 {
            // The tile's own planes are the whole history. The capacity stays
            // that of the slot: a last block that does not fit moves back, and
            // must do so here as in a tile that starts later.
            buffers.copy_within(7..9, 5);
            kernel = 1;
        } else {
            let planes = [buffers[7], buffers[8], buffers[5], buffers[6]];
            let groups = [end.next_multiple_of(KEYS) - start, 1];
            encode(e, r, d, APPEND, &history, &planes, groups, 256)?;
            e.memory_barrier();
            kernel = 2;
        }
    }
    let name = names[kernel][usize::from(waits(rows, kernel == 2))];
    encode(e, r, d, name, &history, &buffers, groups, 128)?;
    e.memory_barrier();
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Rows {
    rows: u32,
    sources: u32,
    query: u32,
    width: u32,
    columns: u32,
}

impl Rows {
    fn new(rows: usize, sources: usize) -> Self {
        Self {
            rows: rows as u32,
            sources: sources as u32,
            query: 0,
            width: 0,
            columns: 0,
        }
    }
}

/// The blend of five sources for one query.
#[allow(clippy::too_many_arguments)]
pub(super) fn mix(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    sources: &[&MlxBuffer],
    query: &MlxBuffer,
    stats: &MlxBuffer,
    dest: &MlxBuffer,
    status: &MlxBuffer,
) -> Result<()> {
    let &[a, b, c, g, h] = sources else {
        anyhow::bail!("invalid depth stack")
    };
    let rows = a.shape()[0];
    let buffers = [a, b, c, g, h, query, stats, dest, status];
    let params = Rows::new(rows, sources.len());
    encode(e, r, d, MIX, &params, &buffers, [rows, 1], 256)?;
    e.memory_barrier();
    Ok(())
}

/// The depth stack of a half visit and the learned queries over it.
#[derive(Clone, Copy)]
pub(super) struct Stack<'a> {
    pub(super) sources: &'a [&'a MlxBuffer],
    pub(super) query: &'a MlxBuffer,
    pub(super) status: &'a MlxBuffer,
}

impl Stack<'_> {
    /// Run the kernel of `kernels` for this stack, with `rest` behind the
    /// sources and the query.
    fn encode(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        kernels: &[(usize, usize, &'static str)],
        rest: &[&MlxBuffer],
    ) -> Result<()> {
        let n = self.sources.len();
        let queries = self.query.element_count() / WIDTH;
        let kernel = kernels.iter().find(|x| (x.0, x.1) == (n, queries));
        let &(.., name) = kernel.context("invalid depth stack")?;
        let mut buffers = vec![self.sources[0]; 5];
        buffers[..n].copy_from_slice(self.sources);
        buffers.push(self.query);
        buffers.extend(rest);
        buffers.push(self.status);
        let rows = self.sources[0].shape()[0];
        let params = Rows::new(rows, n);
        encode(e, r, d, name, &params, &buffers, [rows, 1], 256)?;
        e.memory_barrier();
        Ok(())
    }
}

/// The four messages, the blends of the stack, and the inputs of the three
/// gates. Blends and messages are query-major.
#[allow(clippy::too_many_arguments)]
pub(super) fn fore(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    stack: Stack<'_>,
    bank: [&MlxBuffer; 2],
    query: &MlxBuffer,
    [blends, messages]: [&MlxBuffer; 2],
    pairs: [&MlxBuffer; 3],
) -> Result<()> {
    let [a, b] = bank;
    let [x, y, z] = pairs;
    let rest = [a, b, query, blends, messages, x, y, z];
    stack.encode(e, r, d, &FORE, &rest)
}

/// The blend of the stack and the input of the gate before the experts.
pub(super) fn after(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    stack: Stack<'_>,
    message: &MlxBuffer,
    blend: &MlxBuffer,
    pair: &MlxBuffer,
) -> Result<()> {
    stack.encode(e, r, d, &AFTER, &[message, blend, pair])
}

/// The blends of the stack, each under its learned norm.
pub(super) fn plain(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    stack: Stack<'_>,
    gammas: &[&MlxBuffer],
    dests: &[&MlxBuffer],
) -> Result<()> {
    ensure!(
        gammas.len() == dests.len() && gammas.len() * WIDTH == stack.query.element_count(),
        "invalid depth norms"
    );
    let three = |x: &[&'_ MlxBuffer]| [0, 1, 2].map(|i| x.get(i).copied().unwrap_or(x[0]).clone());
    let (gammas, dests) = (three(gammas), three(dests));
    let rest: Vec<_> = gammas.iter().chain(&dests).collect();
    stack.encode(e, r, d, &PLAIN, &rest)
}

/// Keep what `row` left in the convolution histories: raw key, value and the
/// two writers, rounded, one after the other in `dest`.
pub(super) fn trail(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    row: usize,
    raw: [&MlxBuffer; 4],
    dest: &MlxBuffer,
) -> Result<()> {
    let width = raw[0].shape()[1];
    ensure!(
        dest.element_count() == 2 * (width + WIDTH) && row < raw[0].shape()[0],
        "invalid Inkling history row"
    );
    let params = Rows {
        query: row as u32,
        width: width as u32,
        ..Rows::new(1, 1)
    };
    let [k, v, attention, experts] = raw;
    let buffers = [k, v, attention, experts, dest];
    let groups = dest.element_count().div_ceil(256);
    e.memory_barrier();
    let name = TRAILS[usize::from(k.dtype() == DType::BF16)];
    encode(e, r, d, name, &params, &buffers, [groups, 1], 256)
}

/// Keep the key and value of `row`, one after the other at the start of `dest`.
pub(super) fn ring(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    row: usize,
    [key, value]: [&MlxBuffer; 2],
    dest: &MlxBuffer,
) -> Result<()> {
    let width = key.shape()[1..].iter().product::<usize>();
    ensure!(
        dest.element_count() >= 2 * width && row < key.shape()[0],
        "invalid Inkling ring row"
    );
    let params = Rows {
        query: row as u32,
        width: width as u32,
        ..Rows::new(1, 1)
    };
    let groups = (2 * width).div_ceil(256);
    encode(
        e,
        r,
        d,
        RING,
        &params,
        &[key, value, dest],
        [groups, 1],
        256,
    )
}

/// The learned RMS norm alone.
pub(super) fn norm(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    x: &MlxBuffer,
    gamma: &MlxBuffer,
    dest: &MlxBuffer,
    status: &MlxBuffer,
) -> Result<()> {
    let rows = x.shape()[0];
    let buffers = [x, gamma, dest, status, x, x, x];
    encode(
        e,
        r,
        d,
        "inkling_tile_norm",
        &Rows::new(rows, 1),
        &buffers,
        [rows, 1],
        256,
    )?;
    e.memory_barrier();
    Ok(())
}

/// One message gate, whose normalized inputs are in `pair`.
pub(super) struct Gate<'a> {
    pub(super) state: MlxBuffer,
    pub(super) message: MlxBuffer,
    pub(super) pair: &'a MlxBuffer,
    pub(super) mid: &'a MlxBuffer,
    pub(super) forget: &'a MlxBuffer,
    pub(super) gain: &'a MlxBuffer,
    /// Down, forget and gain weights.
    pub(super) weights: [&'a MlxBuffer; 3],
    pub(super) gamma: &'a MlxBuffer,
    pub(super) dest: &'a MlxBuffer,
    pub(super) status: &'a MlxBuffer,
}

/// The gates of a half visit, step by step together.
pub(super) fn gates(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    gates: &[Gate<'_>],
) -> Result<()> {
    let mut project = |e: &mut CommandEncoder, x: &MlxBuffer, w: &MlxBuffer, y: &MlxBuffer| {
        let &[columns, width] = w.shape() else {
            anyhow::bail!("expected a gate matrix")
        };
        let rows = y.shape()[0];
        let params = Rows {
            width: width as u32,
            columns: columns as u32,
            ..Rows::new(rows, 2)
        };
        let tiles = rows.div_ceil(16) * (columns / 32);
        let (name, groups, threads) = if width > columns {
            ("inkling_tile_down", tiles, 256)
        } else {
            ("inkling_tile_up", tiles.div_ceil(4), 128)
        };
        let buffers = [x, w, y];
        encode(e, r, d, name, &params, &buffers, [groups, 1], threads)
    };
    for g in gates {
        project(e, g.pair, g.weights[0], g.mid)?;
    }
    e.memory_barrier();
    for g in gates {
        project(e, g.mid, g.weights[1], g.forget)?;
        project(e, g.mid, g.weights[2], g.gain)?;
    }
    e.memory_barrier();
    for g in gates {
        let rows = g.state.shape()[0];
        let (state, message) = (&g.state, &g.message);
        let buffers = [state, g.gamma, g.dest, g.status, message, g.forget, g.gain];
        let params = Rows::new(rows, 2);
        let norm = "inkling_tile_norm";
        encode(e, r, d, norm, &params, &buffers, [rows, 1], 256)?;
    }
    e.memory_barrier();
    Ok(())
}
