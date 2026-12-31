//! GPU-side GLP apply: a per-layer projection/additive dispatch on the
//! activation buffer, in the same encoder discipline as the family forward.
//!
//! - add:     `row += alpha * d`                (add_bias_row_2d shape)
//! - project: `row -= alpha * (row·d̂)d̂`        (custom glp_project_f32),
//!   and for `ProjectKeepNorm` the row then gets its old length back
//!
//! The projection kernel's source lives in-tree (`shaders/glp_project.metal`)
//! and is registered with the family's KernelRegistry on first use, so we
//! never patch upstream crates. Alpha is a host-side scalar; the direction
//! arrives pre-uploaded and pre-normalized (the host divides by ‖d‖ once at
//! bind time, so the kernel's per-row dot is against the unit direction and
//! the scale is simply `alpha * dot`).

use anyhow::{Context, Result};
use mlx_native::metal;
use mlx_native::ops::encode_helpers::{as_bytes, encode_with_args, KernelArg};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

use super::reader::GlpMode;

const PROJECT_SHADER: &str = include_str!("shaders/glp_project.metal");
const PROJECT_MHC_SHADER: &str = include_str!("shaders/glp_project_mhc.metal");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GlpProjectMhcParams {
    rows: u32,
    hc: u32,
    hidden: u32,
    per_stream_directions: u32,
    alpha: f32,
    keep_norm: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GlpProjectParams {
    m: u32,
    n: u32,
    alpha: f32,
    d_norm_sq: f32,
    keep_norm: u32,
}

/// Apply one layer's GLP direction to the activation buffer `hidden`
/// (`seq_len × h` F32), in place.
pub fn apply_layer_gpu(
    hidden: &MlxBuffer,
    direction: &MlxBuffer,
    mode: GlpMode,
    alpha: f32,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    seq_len: u32,
    h: u32,
) -> Result<()> {
    let mut enc = device.command_encoder().context("GLP encoder")?;
    encode_layer_gpu(&mut enc, device, registry, hidden, direction, mode, alpha, seq_len, h)?;
    enc.commit_and_wait().context("GLP commit")
}

/// DeepSeek mHC variant: `state` is `[rows, hc, hidden]` F32; the direction
/// is applied per (row, stream) slice of width `hidden`. If the bound
/// direction width is `hidden`, one shared direction steers every stream;
/// if it is `hc*hidden`, each stream gets its own slice (weightless mHC
/// discipline — never the flattened sum).
pub fn apply_layer_gpu_mhc(
    state: &mut MlxBuffer,
    direction: &MlxBuffer,
    mode: GlpMode,
    alpha: f32,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    rows: u32,
    hc: u32,
    hidden: u32,
) -> Result<()> {
    if !mode.projects() {
        anyhow::bail!("GLP mHC apply supports project mode only (add is untested on HC state)");
    }
    let dir_width = direction.shape().first().copied().unwrap_or(0) as u32;
    let per_stream = (dir_width == hc * hidden) as u32;
    anyhow::ensure!(
        dir_width == hidden || dir_width == hc * hidden,
        "GLP mHC direction width {dir_width} must equal hidden {hidden} or hc*hidden {}",
        hc * hidden
    );
    // S13: per-stream norms — the shared-direction form uses one norm; the
    // per-stream form (width == hc*hidden) computes EACH stream's own norm.
    // The previous code took stream 0's norm for every stream, mis-scaling
    // any stack with unequal per-stream norms. f64 accumulation (see bind).
    let dir_values: Vec<f32> = direction
        .as_slice::<f32>()
        .context("GLP direction must be CPU-readable for norm computation")?
        .to_vec();
    let mut norms = Vec::with_capacity(hc as usize);
    for stream in 0..hc as usize {
        let slice = if per_stream == 1 {
            &dir_values[stream * hidden as usize..(stream + 1) * hidden as usize]
        } else {
            &dir_values[..hidden as usize]
        };
        let norm_sq: f64 = slice.iter().map(|x| (*x as f64) * (*x as f64)).sum();
        if !norm_sq.is_finite() || norm_sq <= 0.0 {
            anyhow::bail!(
                "GLP mHC direction stream {stream} has an invalid norm ({norm_sq})"
            );
        }
        norms.push(norm_sq as f32);
    }
    let norms_buf = {
        let byte_len = std::mem::size_of_val(norms.as_slice());
        let raw = device.metal_device().new_buffer_with_data(
            norms.as_ptr().cast(),
            byte_len as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        MlxBuffer::from_raw(raw, DType::F32, vec![norms.len()])
    };
    registry.register_source("glp_project_mhc_f32", PROJECT_MHC_SHADER);
    let params = GlpProjectMhcParams {
        rows,
        hc,
        hidden,
        per_stream_directions: per_stream,
        alpha,
        keep_norm: (mode == GlpMode::ProjectKeepNorm).into(),
    };
    let pipeline = registry
        .get_pipeline("glp_project_mhc_f32", device.metal_device())
        .context("GLP mHC projection pipeline")?;
    // S13: canonical launch geometry — one FULL 256-lane threadgroup per
    // (row, stream) pair: grid = rows*hc*256 threads, tg = 256. The
    // previous grid (rows*hc TOTAL threads) launched rows*hc/256 groups —
    // for one row and four streams that is four threads in one partial
    // group, leaving the 256-lane reduction's partial[4..255] unwritten
    // and covering only stream 0.
    let grid = metal::MTLSize::new((rows as u64) * (hc as u64) * 256, 1, 1);
    let tg = metal::MTLSize::new(256, 1, 1);
    let mut enc = device
        .command_encoder()
        .context("GLP mHC projection encoder")?;
    encode_with_args(
        &mut enc,
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(direction)),
            (2, KernelArg::Buffer(state)),
            (3, KernelArg::Buffer(&norms_buf)),
        ],
        grid,
        tg,
    );
    enc.commit_and_wait().context("GLP mHC projection commit")?;
    Ok(())
}

/// Validate the active prefix, not the backing allocation. A CED tail may
/// itself be a view into a larger scratch buffer. KernelArg::Buffer already
/// applies the handle's byte_offset; the shader indexes from that origin.
fn session_direction<'a>(
    state: &MlxBuffer,
    direction: &'a MlxBuffer,
    rows: u32,
    hc: u32,
    hidden: u32,
) -> Result<&'a [f32]> {
    // Both kernels use uint row/column arithmetic and stride columns by 256.
    let groups = rows.checked_mul(hc).context("GLP group count overflow")?;
    let elements = groups.checked_mul(hidden).context("GLP state size overflow")?;
    anyhow::ensure!(
        elements != 0 && groups <= u32::MAX / 256 && hidden <= u32::MAX - 255,
        "invalid GLP dispatch dimensions [{rows}, {hc}, {hidden}]"
    );
    let capacity = state.shape().iter().try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .context("GLP state shape overflow")?;
    anyhow::ensure!(
        state.dtype() == DType::F32 && state.is_cpu_writable() && state.byte_offset() % 4 == 0
            && capacity >= elements as usize && capacity <= state.data_byte_len() / 4,
        "GLP requires a writable aligned F32 state view covering [{rows}, {hc}, {hidden}]"
    );
    let width = hidden as usize;
    anyhow::ensure!(
        direction.dtype() == DType::F32
            && (direction.shape() == [width] || direction.shape() == [hc as usize * width]),
        "invalid GLP direction: expected flat F32 of width {width} per site or per stream ({hc} streams)"
    );
    direction.as_logical_slice::<f32>().context("GLP direction is not a readable F32 view")
}

/// In-session variant: encode the projection into an existing GraphSession
/// (used when the GLP hook runs inside a shared FFN session that the caller
/// commits later). No commit here — the session owner does that.
pub fn apply_layer_gpu_mhc_in_session(
    session: &mut mlx_native::graph::GraphSession<'_>,
    registry: &mut KernelRegistry,
    state: &MlxBuffer,
    direction: &MlxBuffer,
    mode: GlpMode,
    alpha: f32,
    rows: u32,
    hc: u32,
    hidden: u32,
) -> Result<()> {
    anyhow::ensure!(mode.projects(), "GLP on four streams is a projection");
    let values = session_direction(state, direction, rows, hc, hidden)?;
    let per_stream = (values.len() != hidden as usize) as u32;
    // A shared direction needs just one norm (the shader reads index zero).
    let mut norms = Vec::with_capacity(values.len() / hidden as usize);
    for (stream, slice) in values.chunks_exact(hidden as usize).enumerate() {
        let norm_sq = slice.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() as f32;
        anyhow::ensure!(
            norm_sq.is_finite() && norm_sq > 0.0,
            "GLP mHC direction stream {stream} has an invalid norm ({norm_sq})"
        );
        norms.push(norm_sq);
    }
    let device = session.device().clone();
    let norms_buf = {
        let byte_len = std::mem::size_of_val(norms.as_slice());
        let raw = device.metal_device().new_buffer_with_data(
            norms.as_ptr().cast(),
            byte_len as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        MlxBuffer::from_raw(raw, DType::F32, vec![norms.len()])
    };
    registry.register_source("glp_project_mhc_f32", PROJECT_MHC_SHADER);
    let params = GlpProjectMhcParams {
        rows,
        hc,
        hidden,
        per_stream_directions: per_stream,
        alpha,
        keep_norm: (mode == GlpMode::ProjectKeepNorm).into(),
    };
    let pipeline = registry
        .get_pipeline("glp_project_mhc_f32", device.metal_device())
        .context("GLP mHC projection pipeline")?;
    let grid = metal::MTLSize::new((rows as u64) * (hc as u64) * 256, 1, 1);
    let tg = metal::MTLSize::new(256, 1, 1);
    encode_with_args(
        session.encoder_mut(),
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(direction)),
            (2, KernelArg::Buffer(state)),
            (3, KernelArg::Buffer(&norms_buf)),
        ],
        grid,
        tg,
    );
    Ok(())
}

/// In-session dense variant: project on a `[rows, hidden]` F32 buffer
/// (the FFN-writer site on DeepSeek; the post-layer residual on dense
/// families). No commit here — the session owner does that.
pub fn apply_layer_gpu_in_session(
    session: &mut mlx_native::graph::GraphSession<'_>,
    registry: &mut KernelRegistry,
    state: &MlxBuffer,
    direction: &MlxBuffer,
    mode: GlpMode,
    alpha: f32,
    rows: u32,
    hidden: u32,
) -> Result<()> {
    let device = session.device().clone();
    encode_layer_gpu(
        session.encoder_mut(), &device, registry, state, direction, mode, alpha, rows, hidden,
    )
}

/// Encode one layer's direction for the first `rows` rows of `state` into an
/// open encoder. Its dispatches run concurrently, so the caller puts a memory
/// barrier between the writer of `state` and this call, and before the next
/// reader.
#[allow(clippy::too_many_arguments)]
pub fn encode_layer_gpu(
    enc: &mut mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    state: &MlxBuffer,
    direction: &MlxBuffer,
    mode: GlpMode,
    alpha: f32,
    rows: u32,
    hidden: u32,
) -> Result<()> {
    let values = session_direction(state, direction, rows, 1, hidden)?;
    match mode {
        GlpMode::Project | GlpMode::ProjectKeepNorm => {
            let d_norm_sq: f32 = values.iter().map(|x| x * x).sum();
            anyhow::ensure!(
                d_norm_sq.is_finite() && d_norm_sq > f32::EPSILON,
                "GLP project direction has invalid squared norm {d_norm_sq}"
            );
            registry.register_source("glp_project_f32", PROJECT_SHADER);
            let params = GlpProjectParams {
                m: rows,
                n: hidden,
                alpha,
                d_norm_sq,
                keep_norm: (mode == GlpMode::ProjectKeepNorm).into(),
            };
            let pipeline = registry
                .get_pipeline("glp_project_f32", device.metal_device())
                .context("GLP projection pipeline")?;
            // Canonical launch contract (see the shader header): 256-lane
            // threadgroups, one per row, columns covered strided. The
            // earlier oversized grid (rows*hidden threads) worked only
            // because surplus groups no-op on `row >= m`; dispatch exactly
            // one group per row instead.
            let grid = metal::MTLSize::new((rows as u64) * 256, 1, 1);
            let tg = metal::MTLSize::new(256, 1, 1);
            encode_with_args(
                enc,
                pipeline,
                &[
                    (0, KernelArg::Bytes(as_bytes(&params))),
                    (1, KernelArg::Buffer(direction)),
                    (2, KernelArg::Buffer(state)),
                ],
                grid,
                tg,
            );
            Ok(())
        }
        GlpMode::Add => {
            // In-session additive apply: `state += alpha * direction`
            // (row-broadcast). The additive path folds strength into the
            // data (spec) — bind uploaded the RAW direction, so scale it
            // here. Encoded into the caller's encoder (no commit) via the same row-bias kernel the
            // out-of-session path uses. The caller's barrier discipline
            // (read-modify-write of `state` declared to the conflict
            // tracker) covers this dispatch exactly as it covers the
            // projection.
            let scaled: Vec<f32> = values.iter().map(|x| x * alpha).collect();
            let scaled_buf = {
                let byte_len = std::mem::size_of_val(scaled.as_slice());
                let raw = device.metal_device().new_buffer_with_data(
                    scaled.as_ptr().cast(),
                    byte_len as u64,
                    metal::MTLResourceOptions::StorageModeShared,
                );
                MlxBuffer::from_raw(raw, DType::F32, vec![scaled.len()])
            };
            mlx_native::ops::add_bias_row_2d::register(registry);
            mlx_native::ops::add_bias_row_2d::dispatch_add_bias_row_2d_f32(
                enc,
                registry,
                device.metal_device(),
                state,
                &scaled_buf,
                state,
                rows,
                hidden,
            )
            .context("GLP in-session additive dispatch")?;
            Ok(())
        }
    }
}
