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

/// Local, global from token 0 on, and global after a history. First those for
/// F32 projections, then those for BF16.
const ATTENTION: [[&str; 3]; 2] = [
    [
        "inkling_tile_local",
        "inkling_tile_global_first",
        "inkling_tile_global",
    ],
    [
        "inkling_tile_local_b",
        "inkling_tile_global_first_b",
        "inkling_tile_global_b",
    ],
];
const APPEND: &str = "inkling_tile_append";
/// By the number of sources, from one on.
const MIX: [&str; 5] = [
    "inkling_tile_mix_1",
    "inkling_tile_mix_2",
    "inkling_tile_mix_3",
    "inkling_tile_mix_4",
    "inkling_tile_mix_5",
];
const GATE: [&str; 4] = [
    "inkling_tile_pair",
    "inkling_tile_down",
    "inkling_tile_up",
    "inkling_tile_norm",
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
            eprintln!(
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
        .iter()
        .chain(&MIX)
        .chain(&GATE)
        .chain(&TRAILS)
        .chain([&LAYOUT, &RING, &APPEND]);
    let built = kernels.try_for_each(|&name| build(r, d, name, SHADER));
    let built = built.and_then(|()| planes::build(r, d));
    if let Err(error) = built.and_then(|()| layout(r, d)) {
        eprintln!("{SLOW}: {}", reason(&error));
        return Ok(Reading::Narrow);
    }
    let tiles = experts::tile::Kernels::check(r, d).and_then(|()| load::public::tiles(r, d));
    if let Err(error) = tiles {
        eprintln!(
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
    let (mut buffers, mut name) = (*buffers, names[0]);
    e.memory_barrier();
    if global {
        let (start, rows) = (history.start as usize, history.rows as usize);
        let end = start + rows;
        ensure!(end <= history.capacity as usize, "tile past the context");
        if start == 0 {
            // The tile's own planes are the whole history. The capacity stays
            // that of the slot: a last block that does not fit moves back, and
            // must do so here as in a tile that starts later.
            buffers.copy_within(7..9, 5);
            name = names[1];
        } else {
            let planes = [buffers[7], buffers[8], buffers[5], buffers[6]];
            let groups = [end.next_multiple_of(KEYS) - start, 1];
            encode(e, r, d, APPEND, &history, &planes, groups, 256)?;
            e.memory_barrier();
            name = names[2];
        }
    }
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

/// Outputs and statistics are query-major.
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
    ensure!((1..=5).contains(&sources.len()), "invalid depth stack");
    let rows = sources[0].shape()[0];
    let mut buffers = [sources[0]; 9];
    buffers[..sources.len()].copy_from_slice(sources);
    buffers[5..].copy_from_slice(&[query, stats, dest, status]);
    let name = MIX[sources.len() - 1];
    for query in 0..(query.element_count() / WIDTH) as u32 {
        let params = Rows {
            query,
            ..Rows::new(rows, sources.len())
        };
        encode(e, r, d, name, &params, &buffers, [rows, 1], 256)?;
    }
    e.memory_barrier();
    Ok(())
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
    encode(e, r, d, RING, &params, &[key, value, dest], [groups, 1], 256)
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

/// Working planes of one message gate.
pub(super) struct Gate<'a> {
    pub(super) pair: &'a MlxBuffer,
    pub(super) mid: &'a MlxBuffer,
    pub(super) forget: &'a MlxBuffer,
    pub(super) gain: &'a MlxBuffer,
    /// Down, forget and gain weights.
    pub(super) weights: [&'a MlxBuffer; 3],
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gate(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    x: &MlxBuffer,
    message: &MlxBuffer,
    g: &Gate<'_>,
    gamma: &MlxBuffer,
    dest: &MlxBuffer,
    status: &MlxBuffer,
) -> Result<()> {
    let rows = x.shape()[0];
    let params = Rows::new(rows, 2);
    let buffers = [x, message, g.pair];
    let pair = "inkling_tile_pair";
    encode(e, r, d, pair, &params, &buffers, [rows, 1], 256)?;
    e.memory_barrier();
    let mut project = |e: &mut CommandEncoder, x: &MlxBuffer, w: &MlxBuffer, y: &MlxBuffer| {
        let &[columns, width] = w.shape() else {
            anyhow::bail!("expected a gate matrix")
        };
        let params = Rows {
            width: width as u32,
            columns: columns as u32,
            ..params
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
    project(e, g.pair, g.weights[0], g.mid)?;
    e.memory_barrier();
    project(e, g.mid, g.weights[1], g.forget)?;
    project(e, g.mid, g.weights[2], g.gain)?;
    e.memory_barrier();
    let buffers = [x, gamma, dest, status, message, g.forget, g.gain];
    let norm = "inkling_tile_norm";
    encode(e, r, d, norm, &params, &buffers, [rows, 1], 256)?;
    e.memory_barrier();
    Ok(())
}
