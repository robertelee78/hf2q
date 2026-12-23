//! Kernels for prompt tiles wider than the one-row operations can feed the
//! GPU. They need the Metal tensor API; a host without it keeps the narrow
//! tiles and their kernels.
use super::*;
use mlx_native::ops::{
    encode_helpers::{as_bytes, KernelArg},
    flash_attn_prefill_tensor::flash_attn_prefill_tensor_available,
};
use mlx_native::{metal::MTLSize, CommandEncoder};

const SHADER: &str = include_str!("wide.metal");
/// Tensor operands are read in whole blocks of rows.
pub(super) const BLOCK: usize = 64;

const KERNELS: [&str; 5] = [
    "inkling_tile_attention",
    "inkling_tile_mix",
    "inkling_tile_pair",
    "inkling_tile_project",
    "inkling_tile_norm",
];

/// Whether this host can run the kernels. The probe covers both a compiler
/// without the tensor headers and a GPU outside the Metal 4 family. The
/// kernels are then built here, so that a system which cannot build one of
/// them reads prompts with the narrow tiles instead of failing the first.
pub(super) fn available(r: &mut KernelRegistry, d: &MlxDevice) -> Result<bool> {
    if !flash_attn_prefill_tensor_available(r, d, 256)? {
        return Ok(false);
    }
    let built = KERNELS.iter().try_for_each(|&name| -> Result<()> {
        r.try_register_source(name, SHADER)?;
        let pipeline = r.get_pipeline(name, d.metal_device())?;
        ensure!(
            pipeline.thread_execution_width() == 32
                && pipeline.max_total_threads_per_threadgroup() >= 256
                && pipeline.static_threadgroup_memory_length()
                    <= d.metal_device().max_threadgroup_memory_length(),
            "{name} does not fit this GPU"
        );
        Ok(())
    });
    if let Err(error) = &built {
        eprintln!(
            "Inkling: long prompts are read slowly here, the fast kernels do not build: {error:#}"
        );
    }
    Ok(built.is_ok())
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
fn encode<P: bytemuck::Pod>(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    name: &'static str,
    params: &P,
    buffers: &[&MlxBuffer],
    groups: [usize; 2],
) -> Result<()> {
    r.try_register_source(name, SHADER)?;
    let pipeline = r.get_pipeline(name, d.metal_device())?;
    let mut args = vec![(0, KernelArg::Bytes(as_bytes(params)))];
    args.extend((1..).zip(buffers.iter().map(|b| KernelArg::Buffer(b))));
    e.encode_threadgroups_with_args(
        pipeline,
        &args,
        MTLSize::new(groups[0] as u64, groups[1] as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct History {
    pub(super) start: u32,
    pub(super) rows: u32,
    pub(super) capacity: u32,
    pub(super) global: u32,
}

/// Buffers in kernel order: query, relative, profile table, sink, gate, prior
/// keys and values, incoming keys and values, gated output.
pub(super) fn attention(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    history: History,
    buffers: &[&MlxBuffer; 10],
) -> Result<()> {
    ensure!(
        history.capacity as usize >= BLOCK,
        "history shorter than one block"
    );
    let groups = [24, (history.rows as usize).div_ceil(32)];
    e.memory_barrier();
    encode(e, r, d, "inkling_tile_attention", &history, buffers, groups)?;
    e.memory_barrier();
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Rows {
    rows: u32,
    sources: u32,
    queries: u32,
    width: u32,
    columns: u32,
}

impl Rows {
    fn new(rows: usize, sources: usize) -> Self {
        Self {
            rows: rows as u32,
            sources: sources as u32,
            queries: 1,
            width: 0,
            columns: 0,
        }
    }
}

/// Outputs and statistics are query-major.
pub(super) fn mix(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    sources: &[&MlxBuffer],
    query: &MlxBuffer,
    stats: &MlxBuffer,
    dest: &MlxBuffer,
) -> Result<()> {
    ensure!((1..=5).contains(&sources.len()), "invalid depth stack");
    let rows = sources[0].shape()[0];
    let mut buffers = [sources[0]; 8];
    buffers[..sources.len()].copy_from_slice(sources);
    buffers[5..].copy_from_slice(&[query, stats, dest]);
    let params = Rows {
        queries: (query.element_count() / WIDTH) as u32,
        ..Rows::new(rows, sources.len())
    };
    encode(e, r, d, "inkling_tile_mix", &params, &buffers, [rows, 1])?;
    e.memory_barrier();
    Ok(())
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
    encode(
        e,
        r,
        d,
        "inkling_tile_pair",
        &params,
        &buffers,
        [2 * rows, 1],
    )?;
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
        let groups = [rows.div_ceil(32) * (columns / 64), 1];
        encode(e, r, d, "inkling_tile_project", &params, &[x, w, y], groups)
    };
    project(e, g.pair, g.weights[0], g.mid)?;
    e.memory_barrier();
    project(e, g.mid, g.weights[1], g.forget)?;
    project(e, g.mid, g.weights[2], g.gain)?;
    e.memory_barrier();
    let buffers = [x, gamma, dest, status, message, g.forget, g.gain];
    encode(e, r, d, "inkling_tile_norm", &params, &buffers, [rows, 1])?;
    e.memory_barrier();
    Ok(())
}
