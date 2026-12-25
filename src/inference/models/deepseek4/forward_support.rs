//! Shared allocation and resident block-matmul helpers for DeepSeek-V4 graphs.

use std::cell::{Cell, RefCell};
use std::sync::LazyLock;

use anyhow::{bail, Context, Result};
use mlx_native::graph::GraphSession;
use mlx_native::ops::dense_gemm::{
    dispatch_dense_matvec_f16w_f32io, dispatch_dense_matvec_f32, DenseGemmF16Params,
};
use mlx_native::ops::dense_mm_f16::{dense_matmul_f16_f32_tensor, DenseMmF16F32Params};
use mlx_native::ops::dense_mm_f32_f32::{dense_matmul_f32_f32_tensor, DenseMmF32F32Params};
use mlx_native::ops::quantized_matmul_ggml::{
    quantized_matmul_ggml_batched_mv, GgmlBatchedQuantizedMatmulInputStrides,
    GgmlBatchedQuantizedMatmulParams, GgmlQuantizedMatmulParams, GgmlType, MM_ROUTING_THRESHOLD,
};
use mlx_native::ops::quantized_matmul_id_ggml::{GgmlQuantizedMatmulIdParams, IdMmScratch};
use mlx_native::ops::row_exact_matvec::{
    RowExactMatvecShape, RowExactWeight, ROW_EXACT_MATVEC_MAX_ROWS,
};
use mlx_native::ops::row_exact_matvec_stock::dispatch_row_exact_matvec_stock;
use mlx_native::ops::transpose::permute_021_f32;
use mlx_native::{
    ggml_routing_policy_from_environment, DType, GgmlRoutingPolicy, KernelRegistry, MlxBuffer,
    MlxBufferPool, MlxDevice,
};

use super::residency::{MatvecKernels, RawMatrixRef};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TransientPoolPhase {
    Inactive,
    Prefill,
    Decode,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct TransientScratchStats {
    pub free_buffers: usize,
    pub free_bytes: usize,
}

thread_local! {
    #[cfg(test)]
    pub(super) static POISON_SCRATCH: Cell<bool> = const { Cell::new(false) };
    // Prefill scratch grows with prompt position (notably the ratio-four
    // indexer score/top-k workspaces). Keeping it in the decode arena retains
    // the cold prompt's multi-gigabyte high-water for the rest of an agentic
    // session. Separate arenas let serving release prefill scratch after TTFT
    // while preserving the small steady-state decode working set.
    static PREFILL_POOL: RefCell<MlxBufferPool> = RefCell::new(MlxBufferPool::new());
    static WIDE_LEAD: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    // Multi-layer recorded prefill may recycle GPU-only scratch between
    // layers, but CPU-written parameters must remain unique until the grouped
    // command buffer completes.
    static PREFILL_SUBMISSION_INPUT_POOL: RefCell<MlxBufferPool> = RefCell::new(MlxBufferPool::new());
    static PREFILL_SUBMISSION_INPUTS_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static DECODE_POOL: RefCell<MlxBufferPool> = RefCell::new(MlxBufferPool::new());
    static TRANSIENT_POOL_PHASE: Cell<TransientPoolPhase> = const { Cell::new(TransientPoolPhase::Inactive) };
    /// Set only when serving clears a non-empty decode arena. The first
    /// successful decode allocation after that release is one reallocation
    /// event for E1, independent of the number of buffers in the new arena.
    static DECODE_POOL_WAS_RELEASED: Cell<bool> = const { Cell::new(false) };
}

/// Issue the lead's GPU temporaries, `rows` wide, from roots that also fit
/// `next` rows, its successor. Keep the wider buckets out of decode, host
/// uploads and subsequent submissions.
pub(super) struct WideLead;

impl WideLead {
    pub(super) fn enter(rows: usize, next: usize) -> Self {
        assert!(rows <= next && WIDE_LEAD.replace(Some((rows, next))).is_none());
        Self
    }
}

impl Drop for WideLead {
    fn drop(&mut self) {
        WIDE_LEAD.set(None);
    }
}

pub(super) fn begin_prefill_pool_layer() {
    begin_transient_pool_cycle(TransientPoolPhase::Prefill);
}

pub(super) fn end_prefill_pool_layer() {
    end_transient_pool_cycle(TransientPoolPhase::Prefill);
}

/// Lend a submission-local arena to `alloc` for GPU-only layer temporaries.
/// The caller must order the last reader before recycling and keep escaping
/// outputs and host-written inputs outside the arena.
pub(super) struct LayerScratch<'a>(&'a mut MlxBufferPool);

impl<'a> LayerScratch<'a> {
    pub(super) fn enter(pool: &'a mut MlxBufferPool) -> Self {
        begin_prefill_pool_layer();
        PREFILL_POOL.with_borrow_mut(|active| std::mem::swap(active, pool));
        Self(pool)
    }
}

impl Drop for LayerScratch<'_> {
    fn drop(&mut self) {
        end_prefill_pool_layer();
        PREFILL_POOL.with_borrow_mut(|active| std::mem::swap(active, self.0));
    }
}

pub(super) fn begin_prefill_submission_inputs() {
    debug_assert_eq!(
        TRANSIENT_POOL_PHASE.with(Cell::get),
        TransientPoolPhase::Inactive,
        "DeepSeek-V4 prefill submission inputs must begin between layer cycles"
    );
    PREFILL_SUBMISSION_INPUTS_ACTIVE.with(|active| {
        debug_assert!(!active.get(), "nested DeepSeek-V4 prefill input submission");
        active.set(true);
    });
}

pub(super) fn end_prefill_submission_inputs() {
    debug_assert_eq!(
        TRANSIENT_POOL_PHASE.with(Cell::get),
        TransientPoolPhase::Inactive,
        "DeepSeek-V4 prefill submission inputs must end between layer cycles"
    );
    PREFILL_SUBMISSION_INPUTS_ACTIVE.with(|active| {
        debug_assert!(
            active.get(),
            "inactive DeepSeek-V4 prefill input submission"
        );
        active.set(false);
    });
    PREFILL_SUBMISSION_INPUT_POOL.with(|pool| pool.borrow_mut().reset());
}

pub(super) fn begin_decode_pool_token() {
    begin_transient_pool_cycle(TransientPoolPhase::Decode);
}

pub(super) fn end_decode_pool_token() {
    end_transient_pool_cycle(TransientPoolPhase::Decode);
}

fn begin_transient_pool_cycle(phase: TransientPoolPhase) {
    TRANSIENT_POOL_PHASE.with(|active| {
        debug_assert_eq!(
            active.get(),
            TransientPoolPhase::Inactive,
            "nested DeepSeek-V4 transient pool cycle"
        );
        active.set(phase);
    });
}

fn end_transient_pool_cycle(phase: TransientPoolPhase) {
    TRANSIENT_POOL_PHASE.with(|active| {
        debug_assert_eq!(
            active.get(),
            phase,
            "DeepSeek-V4 transient pool phase drift"
        );
        active.set(TransientPoolPhase::Inactive);
    });
    match phase {
        TransientPoolPhase::Prefill => PREFILL_POOL.with(|pool| pool.borrow_mut().reset()),
        TransientPoolPhase::Decode => DECODE_POOL.with(|pool| pool.borrow_mut().reset()),
        TransientPoolPhase::Inactive => unreachable!("cannot end an inactive transient pool"),
    }
}

fn pool_stats(pool: &RefCell<MlxBufferPool>) -> TransientScratchStats {
    let pool = pool.borrow();
    TransientScratchStats {
        free_buffers: pool.free_count(),
        free_bytes: pool.free_bytes(),
    }
}

fn add_stats(left: TransientScratchStats, right: TransientScratchStats) -> TransientScratchStats {
    TransientScratchStats {
        free_buffers: left.free_buffers.saturating_add(right.free_buffers),
        free_bytes: left.free_bytes.saturating_add(right.free_bytes),
    }
}

fn release_pool(pool: &RefCell<MlxBufferPool>) -> TransientScratchStats {
    let mut pool = pool.borrow_mut();
    debug_assert_eq!(
        pool.in_use_count(),
        0,
        "cannot release active DeepSeek-V4 transient scratch"
    );
    let stats = TransientScratchStats {
        free_buffers: pool.free_count(),
        free_bytes: pool.free_bytes(),
    };
    pool.clear();
    stats
}

pub(crate) fn prefill_scratch_stats() -> TransientScratchStats {
    add_stats(
        PREFILL_POOL.with(pool_stats),
        PREFILL_SUBMISSION_INPUT_POOL.with(pool_stats),
    )
}

pub(crate) fn decode_scratch_stats() -> TransientScratchStats {
    DECODE_POOL.with(pool_stats)
}

pub(crate) fn release_prefill_scratch() -> TransientScratchStats {
    debug_assert_eq!(
        TRANSIENT_POOL_PHASE.with(Cell::get),
        TransientPoolPhase::Inactive,
        "cannot release DeepSeek-V4 prefill scratch during a graph"
    );
    debug_assert!(
        !PREFILL_SUBMISSION_INPUTS_ACTIVE.with(Cell::get),
        "cannot release active DeepSeek-V4 prefill submission inputs"
    );
    add_stats(
        PREFILL_POOL.with(release_pool),
        PREFILL_SUBMISSION_INPUT_POOL.with(release_pool),
    )
}

pub(crate) fn release_decode_scratch() -> TransientScratchStats {
    debug_assert_eq!(
        TRANSIENT_POOL_PHASE.with(Cell::get),
        TransientPoolPhase::Inactive,
        "cannot release DeepSeek-V4 decode scratch during a graph"
    );
    let stats = DECODE_POOL.with(release_pool);
    if stats.free_buffers > 0 {
        DECODE_POOL_WAS_RELEASED.with(|released| released.set(true));
        crate::inference::stage_profile::scratch_release();
    }
    stats
}

pub(super) fn alloc(
    device: &MlxDevice,
    dtype: DType,
    shape: Vec<usize>,
    label: &str,
) -> Result<MlxBuffer> {
    let elements = shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
        .with_context(|| format!("DeepSeek-V4 {label} shape overflow"))?;
    let bytes = elements
        .checked_mul(dtype.size_of())
        .with_context(|| format!("DeepSeek-V4 {label} byte size overflow"))?;
    // DeepSeek-V4 transient graph outputs fully cover these buffers before
    // any consumer reads them. ADR-042 records the hostile-fill proof: all
    // 11,954 prefill/decode state dumps were byte-identical for artifact
    // 936a97e68fe1a04185df149fcb833c3e1462ca5923fbf4ef3e7296bd78c7ad0d.
    // This historical proof does not qualify the regenerated 90c9954d artifact;
    // its exact-source model and serving gates remain independent requirements.
    // Keep this opt-in at the family boundary; other model families retain
    // mlx-native's zero-on-fresh default until they have equivalent proof.
    match TRANSIENT_POOL_PHASE.with(Cell::get) {
        TransientPoolPhase::Prefill => PREFILL_POOL
            .with(|pool| {
                let buffer = if let Some((rows, next)) = WIDE_LEAD.get() {
                    // Expose only the logical lead extent to graph kernels.
                    let room = elements.checked_mul(next).context("wide lead size overflow")?;
                    let room = room.div_ceil(rows);
                    let capacity = room.checked_mul(dtype.size_of());
                    let capacity = capacity.context("wide lead size overflow")?;
                    pool.borrow_mut()
                        .alloc_uninitialized(device, capacity, dtype, vec![room])?
                        .slice_view(0, elements)
                        .with_shape(shape)?
                } else {
                    pool.borrow_mut()
                        .alloc_uninitialized(device, bytes, dtype, shape)?
                };
                #[cfg(test)]
                let buffer = if POISON_SCRATCH.get() {
                    let mut buffer = buffer;
                    buffer.as_mut_slice::<u8>()?.fill(0xff);
                    buffer
                } else {
                    buffer
                };
                Ok::<_, anyhow::Error>(buffer)
            })
            .with_context(|| format!("allocate pooled DeepSeek-V4 prefill {label}")),
        TransientPoolPhase::Decode => {
            let allocation = DECODE_POOL.with(|pool| {
                pool.borrow_mut()
                    .alloc_uninitialized(device, bytes, dtype, shape)
            });
            if allocation.is_ok() && DECODE_POOL_WAS_RELEASED.with(|released| released.replace(false))
            {
                crate::inference::stage_profile::scratch_reallocation();
            }
            allocation.with_context(|| format!("allocate pooled DeepSeek-V4 decode {label}"))
        }
        TransientPoolPhase::Inactive => device
            .alloc_buffer(bytes, dtype, shape)
            .with_context(|| format!("allocate DeepSeek-V4 {label}")),
    }
}

pub(super) fn alloc_host_input(
    device: &MlxDevice,
    dtype: DType,
    shape: Vec<usize>,
    label: &str,
) -> Result<MlxBuffer> {
    if !PREFILL_SUBMISSION_INPUTS_ACTIVE.with(Cell::get) {
        return alloc(device, dtype, shape, label);
    }
    debug_assert_eq!(
        TRANSIENT_POOL_PHASE.with(Cell::get),
        TransientPoolPhase::Prefill,
        "DeepSeek-V4 grouped prefill input allocated outside a layer cycle"
    );
    let elements = shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
        .with_context(|| format!("DeepSeek-V4 {label} shape overflow"))?;
    let bytes = elements
        .checked_mul(dtype.size_of())
        .with_context(|| format!("DeepSeek-V4 {label} byte size overflow"))?;
    PREFILL_SUBMISSION_INPUT_POOL
        .with(|pool| {
            pool.borrow_mut()
                .alloc_uninitialized(device, bytes, dtype, shape)
        })
        .with_context(|| format!("allocate pooled DeepSeek-V4 prefill input {label}"))
}

pub(super) fn alloc_persistent(
    device: &MlxDevice,
    dtype: DType,
    shape: Vec<usize>,
    label: &str,
) -> Result<MlxBuffer> {
    let elements = shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
        .with_context(|| format!("DeepSeek-V4 {label} shape overflow"))?;
    let bytes = elements
        .checked_mul(dtype.size_of())
        .with_context(|| format!("DeepSeek-V4 {label} byte size overflow"))?;
    device
        .alloc_buffer(bytes, dtype, shape)
        .with_context(|| format!("allocate persistent DeepSeek-V4 {label}"))
}

/// A buffer whose producer writes every element before anything reads it, so
/// neither an old content nor a fresh one needs clearing. `previous` must be
/// settled: no GPU work may still use it. It may be larger; the result ends
/// where the new shape does, so no reader can reach rows left behind it.
pub(super) fn alloc_overwritten(
    device: &MlxDevice,
    previous: Option<MlxBuffer>,
    dtype: DType,
    shape: Vec<usize>,
    label: &str,
) -> Result<MlxBuffer> {
    let elements = shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
        .with_context(|| format!("DeepSeek-V4 {label} shape overflow"))?;
    if let Some(old) = previous.filter(|b| b.dtype() == dtype && b.element_count() >= elements) {
        return Ok(old.slice_view(0, elements).with_shape(shape)?);
    }
    let bytes = elements
        .checked_mul(dtype.size_of())
        .with_context(|| format!("DeepSeek-V4 {label} byte size overflow"))?;
    // SAFETY: the caller's producer covers the whole shape.
    unsafe { device.alloc_buffer_for_overwrite(bytes, dtype, shape) }
        .with_context(|| format!("allocate DeepSeek-V4 {label}"))
}

pub(super) fn rms_params(
    device: &MlxDevice,
    epsilon: f32,
    dim: usize,
    label: &str,
) -> Result<MlxBuffer> {
    let mut params = alloc_host_input(device, DType::F32, vec![2], label)?;
    params
        .as_logical_mut_slice::<f32>()?
        .copy_from_slice(&[epsilon, dim as f32]);
    Ok(params)
}

/// Largest row count one row-exact dispatch takes.
pub(super) const ROW_EXACT_MAX_ROWS: usize = ROW_EXACT_MATVEC_MAX_ROWS as usize;

/// The row-exact storage of `weight` for a `rows`-row (`<= 8`) dispatch when
/// its model selected [`MatvecKernels::RowExact`], the storage has a
/// row-exact kernel and the stock route at `rows` is the kernel that
/// `row_exact_matvec_stock` replays. Otherwise the caller takes the stock
/// route, so both families stay bitwise equal under every routing policy.
pub(super) fn row_exact_storage(
    registry: &KernelRegistry,
    weight: &RawMatrixRef<'_>,
    rows: usize,
) -> Option<RowExactWeight> {
    if weight.matvec != MatvecKernels::RowExact {
        return None;
    }
    match weight.ggml_type {
        GgmlType::F16 => Some(RowExactWeight::F16),
        GgmlType::Q8_0 if stock_q8_0_rows_take_nr2(&stock_routing_policy(registry), rows) => {
            Some(RowExactWeight::Q8_0)
        }
        _ => None,
    }
}

/// Whether stock Q8_0 at `rows` runs the NR2 matvec (`m <= 8`; the serial
/// grouped output-A takes its batched twin under the same flag), whose rows
/// `row_exact_matvec_stock` replays. `HF2Q_Q8_0_MV_NR2=0` moves every width
/// to the plain matvec, and `HF2Q_DECODE_MV_EXT=1` (set in-process by a
/// Qwen3.8 load) moves 2..=8 rows to the non-exact `mul_mv_ext`.
pub(super) fn stock_q8_0_rows_take_nr2(policy: &GgmlRoutingPolicy, rows: usize) -> bool {
    (1..=ROW_EXACT_MAX_ROWS).contains(&rows)
        && policy.dense_q8_0_mv_nr2
        && (rows == 1 || !policy.dense_decode_mv_ext)
}

/// Process routing policy as mlx-native resolves it. mlx-native caches the
/// two Q8_0 flags process-wide on their first read, and this read goes
/// through the same cache, so one resolution matches every later dispatch.
static PROCESS_ROUTING_POLICY: LazyLock<GgmlRoutingPolicy> =
    LazyLock::new(ggml_routing_policy_from_environment);

/// The routing policy the stock Q8_0 dispatch of `registry` resolves: the
/// registry's frozen policy, else the process policy.
fn stock_routing_policy(registry: &KernelRegistry) -> GgmlRoutingPolicy {
    registry
        .ggml_routing_policy()
        .copied()
        .unwrap_or(*PROCESS_ROUTING_POLICY)
}

/// Encode `m <= 8` rows through mlx-native `row_exact_matvec_stock`: every
/// row is bitwise the stock one-row kernel's (`dense_matvec_f16w_f32io` for
/// F16, the Q8_0 NR2 matvec for Q8_0). The caller has checked the shape.
#[allow(clippy::too_many_arguments)]
pub(super) fn row_exact_matmul(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    storage: RowExactWeight,
    input: &MlxBuffer,
    weight: &RawMatrixRef<'_>,
    output: &MlxBuffer,
    m: usize,
    n: usize,
    k: usize,
    label: &str,
) -> Result<()> {
    let shape = RowExactMatvecShape::contiguous(
        u32::try_from(m).context("DeepSeek-V4 matvec rows exceed u32")?,
        u32::try_from(n).context("DeepSeek-V4 matvec outputs exceed u32")?,
        u32::try_from(k).context("DeepSeek-V4 matvec input exceeds u32")?,
    );
    session.barrier_between(&[input, weight.buffer], &[output]);
    dispatch_row_exact_matvec_stock(
        session.encoder_mut(),
        registry,
        device.metal_device(),
        storage,
        weight.buffer,
        input,
        output,
        &shape,
    )
    .with_context(|| format!("encode DeepSeek-V4 row-exact {label}"))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn raw_matmul(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &RawMatrixRef<'_>,
    output: &MlxBuffer,
    m: usize,
    n: usize,
    k: usize,
    label: &str,
) -> Result<()> {
    if weight.shape != [n, k] {
        bail!(
            "DeepSeek-V4 {label} shape drift: got {:?}, expected [{n}, {k}]",
            weight.shape
        );
    }
    // Row-exact family, where it reproduces the stock route bitwise: Q8_0 at
    // m <= 8 while the stock route is the NR2 matvec (whose rows equal
    // m = 1) and F16 at m = 1 (stock is the F32-input matvec). F16 at m > 1
    // keeps the stock tiled kernel here (prefill rows); independent decode
    // rows take the row-exact kernel through `row_matmul`.
    if let Some(storage) = row_exact_storage(registry, weight, m)
        .filter(|&storage| storage == RowExactWeight::Q8_0 || m == 1)
    {
        return row_exact_matmul(
            session, registry, device, storage, input, weight, output, m, n, k, label,
        );
    }
    session.barrier_between(&[input, weight.buffer], &[output]);
    match weight.ggml_type {
        GgmlType::F32 if m == 1 => dispatch_dense_matvec_f32(
            session.encoder_mut(),
            registry,
            device.metal_device(),
            input,
            weight.buffer,
            output,
            &DenseGemmF16Params {
                m: 1,
                n: u32::try_from(n).context("DeepSeek-V4 matvec outputs exceed u32")?,
                k: u32::try_from(k).context("DeepSeek-V4 matvec input exceeds u32")?,
            },
        ),
        GgmlType::F32 => dense_matmul_f32_f32_tensor(
            session.encoder_mut(),
            registry,
            device,
            weight.buffer,
            input,
            output,
            &DenseMmF32F32Params {
                m: u32::try_from(m).context("DeepSeek-V4 matmul rows exceed u32")?,
                n: u32::try_from(n).context("DeepSeek-V4 matmul outputs exceed u32")?,
                k: u32::try_from(k).context("DeepSeek-V4 matmul input exceeds u32")?,
                src0_batch: 1,
                src1_batch: 1,
            },
        ),
        // One-row F16 products (ds4's router, HC and compressor projections)
        // keep the F32 input and accumulate in F32; the tiled tensor kernel
        // would round the input to half (ADR-063 Q4-DS4-RACE L9).
        GgmlType::F16 if m == 1 => dispatch_dense_matvec_f16w_f32io(
            session.encoder_mut(),
            registry,
            device.metal_device(),
            input,
            weight.buffer,
            output,
            &DenseGemmF16Params {
                m: 1,
                n: u32::try_from(n).context("DeepSeek-V4 matvec outputs exceed u32")?,
                k: u32::try_from(k).context("DeepSeek-V4 matvec input exceeds u32")?,
            },
        ),
        GgmlType::F16 => dense_matmul_f16_f32_tensor(
            session.encoder_mut(),
            registry,
            device,
            weight.buffer,
            input,
            output,
            &DenseMmF16F32Params {
                m: u32::try_from(m).context("DeepSeek-V4 matmul rows exceed u32")?,
                n: u32::try_from(n).context("DeepSeek-V4 matmul outputs exceed u32")?,
                k: u32::try_from(k).context("DeepSeek-V4 matmul input exceeds u32")?,
                src0_batch: 1,
                src1_batch: 1,
            },
        ),
        GgmlType::I16 | GgmlType::I32 => Err(mlx_native::MlxError::InvalidArgument(format!(
            "DeepSeek-V4 {label} cannot use integer-only matrix storage {:?}",
            weight.ggml_type
        ))),
        _ => session.quantized_matmul_ggml(
            registry,
            device,
            input,
            weight.buffer,
            output,
            &GgmlQuantizedMatmulParams {
                m: u32::try_from(m).context("DeepSeek-V4 matmul rows exceed u32")?,
                n: u32::try_from(n).context("DeepSeek-V4 matmul outputs exceed u32")?,
                k: u32::try_from(k).context("DeepSeek-V4 matmul input exceeds u32")?,
                ggml_type: weight.ggml_type,
            },
        ),
    }
    .with_context(|| format!("encode DeepSeek-V4 {label}"))
}

/// Grouped output-A through one row-exact dispatch on token-major input
/// `[rows, groups * group_width]` and output `[rows, groups * rank]`.
///
/// Every row is bitwise the stock grouped matvec's one-row result (the Q8_0
/// NR2 matvec per group), at any `rows <= 8`.
#[allow(clippy::too_many_arguments)]
fn grouped_output_a_row_exact(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &RawMatrixRef<'_>,
    output: &MlxBuffer,
    storage: RowExactWeight,
    rows: usize,
    groups: usize,
    rank: usize,
    group_width: usize,
) -> Result<()> {
    let shape = RowExactMatvecShape::grouped_token_major(
        u32::try_from(rows).context("DeepSeek-V4 output-A rows exceed u32")?,
        u32::try_from(groups).context("DeepSeek-V4 output-A groups exceed u32")?,
        u32::try_from(rank).context("DeepSeek-V4 output-A rank exceeds u32")?,
        u32::try_from(group_width).context("DeepSeek-V4 output-A group width exceeds u32")?,
    );
    session.barrier_between(&[input, weight.buffer], &[output]);
    dispatch_row_exact_matvec_stock(
        session.encoder_mut(),
        registry,
        device.metal_device(),
        storage,
        weight.buffer,
        input,
        output,
        &shape,
    )
    .context("encode row-exact DeepSeek-V4 grouped output-A")
}

/// Row-exact storage for grouped output-A (Q8_0 only) at `rows`.
fn grouped_output_a_row_exact_storage(
    registry: &KernelRegistry,
    weight: &RawMatrixRef<'_>,
    rows: usize,
) -> Option<RowExactWeight> {
    row_exact_storage(registry, weight, rows).filter(|&storage| storage == RowExactWeight::Q8_0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn grouped_output_a(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &RawMatrixRef<'_>,
    output: &MlxBuffer,
    groups: usize,
    rank: usize,
    heads: usize,
    head_dim: usize,
) -> Result<()> {
    let group_width = heads
        .checked_mul(head_dim)
        .and_then(|width| width.checked_div(groups))
        .context("DeepSeek-V4 output-A group width overflow")?;
    let output_width = groups
        .checked_mul(rank)
        .context("DeepSeek-V4 output-A width overflow")?;
    if weight.shape != [output_width, group_width] {
        bail!(
            "DeepSeek-V4 output-A weight shape drift: got {:?}, expected [{output_width}, {group_width}]",
            weight.shape
        );
    }
    if weight.buffer.dtype() != DType::U8 {
        bail!("DeepSeek-V4 output-A grouped projection requires block-quantized storage");
    }
    let block = weight.ggml_type.block_values() as usize;
    if group_width % block != 0 {
        bail!("DeepSeek-V4 output-A group width is not block aligned");
    }
    let row_bytes = group_width
        .checked_div(block)
        .and_then(|blocks| blocks.checked_mul(weight.ggml_type.block_bytes() as usize))
        .context("DeepSeek-V4 output-A row-byte overflow")?;
    if let Some(storage) = grouped_output_a_row_exact_storage(registry, weight, 1) {
        return grouped_output_a_row_exact(
            session,
            registry,
            device,
            input,
            weight,
            output,
            storage,
            1,
            groups,
            rank,
            group_width,
        );
    }
    if matches!(weight.ggml_type, GgmlType::Q2_K | GgmlType::Q8_0) {
        session.barrier_between(&[input, weight.buffer], &[output]);
        return quantized_matmul_ggml_batched_mv(
            session.encoder_mut(),
            registry,
            device,
            input,
            weight.buffer,
            output,
            &GgmlBatchedQuantizedMatmulParams {
                batch: u32::try_from(groups).context("DeepSeek-V4 output-A groups exceed u32")?,
                m: 1,
                n: u32::try_from(rank).context("DeepSeek-V4 output-A rank exceeds u32")?,
                k: u32::try_from(group_width)
                    .context("DeepSeek-V4 output-A group width exceeds u32")?,
                ggml_type: weight.ggml_type,
            },
        )
        .context("encode batched DeepSeek-V4 output-A matvec");
    }
    for group in 0..groups {
        let input_view = input
            .slice_view(
                u64::try_from(group * group_width * DType::F32.size_of())
                    .context("DeepSeek-V4 output-A input offset exceeds u64")?,
                group_width,
            )
            .with_shape(vec![1, group_width])?;
        let weight_view = weight.buffer.slice_view(
            u64::try_from(group * rank * row_bytes)
                .context("DeepSeek-V4 output-A weight offset exceeds u64")?,
            rank * row_bytes,
        );
        let output_view = output
            .slice_view(
                u64::try_from(group * rank * DType::F32.size_of())
                    .context("DeepSeek-V4 output-A output offset exceeds u64")?,
                rank,
            )
            .with_shape(vec![1, rank])?;
        session.barrier_between(&[&input_view, &weight_view], &[&output_view]);
        session.quantized_matmul_ggml(
            registry,
            device,
            &input_view,
            &weight_view,
            &output_view,
            &GgmlQuantizedMatmulParams {
                m: 1,
                n: u32::try_from(rank).context("DeepSeek-V4 output-A rank exceeds u32")?,
                k: u32::try_from(group_width)
                    .context("DeepSeek-V4 output-A group width exceeds u32")?,
                ggml_type: weight.ggml_type,
            },
        )?;
    }
    Ok(())
}

pub(super) struct BatchedGroupedOutputArena {
    input_group_major: MlxBuffer,
    output_group_major: MlxBuffer,
}

impl BatchedGroupedOutputArena {
    pub(super) fn new(
        device: &MlxDevice,
        rows: usize,
        groups: usize,
        group_width: usize,
        rank: usize,
    ) -> Result<Self> {
        Ok(Self {
            input_group_major: alloc(
                device,
                DType::F32,
                vec![groups, rows, group_width],
                "batched output-A group-major input",
            )?,
            output_group_major: alloc(
                device,
                DType::F32,
                vec![groups, rows, rank],
                "batched output-A group-major output",
            )?,
        })
    }
}

/// Apply independently-quantized output-A groups with a true `m=rows`
/// matrix dispatch. Q8_0 consumes token-major attention through explicit
/// input strides; other formats retain the group-major input permutation.
#[allow(clippy::too_many_arguments)]
pub(super) fn grouped_output_a_batched(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &RawMatrixRef<'_>,
    output: &MlxBuffer,
    arena: &BatchedGroupedOutputArena,
    rows: usize,
    groups: usize,
    rank: usize,
    heads: usize,
    head_dim: usize,
) -> Result<()> {
    let group_width = heads
        .checked_mul(head_dim)
        .and_then(|width| width.checked_div(groups))
        .context("DeepSeek-V4 batched output-A group width overflow")?;
    let output_width = groups
        .checked_mul(rank)
        .context("DeepSeek-V4 batched output-A width overflow")?;
    if weight.shape != [output_width, group_width] {
        bail!(
            "DeepSeek-V4 output-A weight shape drift: got {:?}, expected [{output_width}, {group_width}]",
            weight.shape
        );
    }
    if weight.buffer.dtype() != DType::U8 {
        bail!("DeepSeek-V4 output-A grouped projection requires block-quantized storage");
    }
    let block = weight.ggml_type.block_values() as usize;
    if group_width % block != 0 {
        bail!("DeepSeek-V4 output-A group width is not block aligned");
    }
    let row_bytes = group_width
        .checked_div(block)
        .and_then(|blocks| blocks.checked_mul(weight.ggml_type.block_bytes() as usize))
        .context("DeepSeek-V4 output-A row-byte overflow")?;
    if let Some(storage) = grouped_output_a_row_exact_storage(registry, weight, rows) {
        return grouped_output_a_row_exact(
            session,
            registry,
            device,
            input,
            weight,
            output,
            storage,
            rows,
            groups,
            rank,
            group_width,
        );
    }

    if weight.ggml_type == GgmlType::Q8_0 && rows > MM_ROUTING_THRESHOLD as usize {
        let input_row_bytes = groups
            .checked_mul(group_width)
            .and_then(|elements| elements.checked_mul(DType::F32.size_of()))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .context("DeepSeek-V4 output-A token-major row stride overflow")?;
        let input_group_bytes = group_width
            .checked_mul(DType::F32.size_of())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .context("DeepSeek-V4 output-A token-major group stride overflow")?;
        session.barrier_between(&[input, weight.buffer], &[&arena.output_group_major]);
        session
            .quantized_matmul_ggml_batched_mm_strided_input(
                registry,
                device,
                input,
                weight.buffer,
                &arena.output_group_major,
                &GgmlBatchedQuantizedMatmulParams {
                    batch: u32::try_from(groups)
                        .context("DeepSeek-V4 output-A groups exceed u32")?,
                    m: u32::try_from(rows).context("DeepSeek-V4 output-A rows exceed u32")?,
                    n: u32::try_from(rank).context("DeepSeek-V4 output-A rank exceeds u32")?,
                    k: u32::try_from(group_width)
                        .context("DeepSeek-V4 output-A group width exceeds u32")?,
                    ggml_type: weight.ggml_type,
                },
                &GgmlBatchedQuantizedMatmulInputStrides {
                    row_bytes: input_row_bytes,
                    batch_bytes: input_group_bytes,
                },
            )
            .context("encode strided native-batched DeepSeek-V4 Q8_0 output-A projection")?;
    } else {
        session.barrier_between(&[input], &[&arena.input_group_major]);
        permute_021_f32(
            session.encoder_mut(),
            registry,
            device.metal_device(),
            input,
            &arena.input_group_major,
            rows,
            groups,
            group_width,
        )?;
        for group in 0..groups {
            let input_view = arena
                .input_group_major
                .slice_view(
                    u64::try_from(group * rows * group_width * DType::F32.size_of())
                        .context("DeepSeek-V4 batched output-A input offset exceeds u64")?,
                    rows * group_width,
                )
                .with_shape(vec![rows, group_width])?;
            let weight_view = weight.buffer.slice_view(
                u64::try_from(group * rank * row_bytes)
                    .context("DeepSeek-V4 batched output-A weight offset exceeds u64")?,
                rank * row_bytes,
            );
            let output_view = arena
                .output_group_major
                .slice_view(
                    u64::try_from(group * rows * rank * DType::F32.size_of())
                        .context("DeepSeek-V4 batched output-A output offset exceeds u64")?,
                    rows * rank,
                )
                .with_shape(vec![rows, rank])?;
            session.barrier_between(&[&input_view, &weight_view], &[&output_view]);
            session.quantized_matmul_ggml(
                registry,
                device,
                &input_view,
                &weight_view,
                &output_view,
                &GgmlQuantizedMatmulParams {
                    m: u32::try_from(rows).context("DeepSeek-V4 output-A rows exceed u32")?,
                    n: u32::try_from(rank).context("DeepSeek-V4 output-A rank exceeds u32")?,
                    k: u32::try_from(group_width)
                        .context("DeepSeek-V4 output-A group width exceeds u32")?,
                    ggml_type: weight.ggml_type,
                },
            )?;
        }
    }
    session.barrier_between(&[&arena.output_group_major], &[output]);
    permute_021_f32(
        session.encoder_mut(),
        registry,
        device.metal_device(),
        &arena.output_group_major,
        output,
        groups,
        rows,
        rank,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ExpertMatmulRoute {
    Auto,
    ForceMv,
    SlottedMm,
    /// `SlottedMm` on the routing schedule the paired gate/up call left in
    /// the scratch (same ids, tokens, top-k, experts and encoder): no second
    /// `map0c`, byte-identical output. mlx-native refuses a mismatched key.
    SlottedMmReusingSchedule,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn expert_matmul_pair(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    first_weight: &RawMatrixRef<'_>,
    second_weight: &RawMatrixRef<'_>,
    safe_ids: &MlxBuffer,
    first_output: &MlxBuffer,
    second_output: &MlxBuffer,
    n_tokens: usize,
    top_k: usize,
    experts: usize,
    n: usize,
    k: usize,
    scratch: &mut IdMmScratch,
    label: &str,
) -> Result<()> {
    let expected_shape = [experts, n, k];
    if first_weight.shape != expected_shape || second_weight.shape != expected_shape {
        bail!(
            "DeepSeek-V4 {label} shape drift: first {:?}, second {:?}, expected [{experts}, {n}, {k}]",
            first_weight.shape,
            second_weight.shape,
        );
    }
    if first_weight.ggml_type != second_weight.ggml_type {
        bail!(
            "DeepSeek-V4 {label} quantization drift: first {:?}, second {:?}",
            first_weight.ggml_type,
            second_weight.ggml_type,
        );
    }
    if safe_ids.dtype() != DType::U32 {
        bail!("DeepSeek-V4 {label} expert IDs must be sanitized U32");
    }
    let block = first_weight.ggml_type.block_values() as usize;
    if k % block != 0 {
        bail!("DeepSeek-V4 {label} input dimension is not quant-block aligned");
    }
    let expert_stride = n
        .checked_mul(k / block)
        .and_then(|blocks| blocks.checked_mul(first_weight.ggml_type.block_bytes() as usize))
        .context("DeepSeek-V4 paired expert stride overflow")?;
    let params = GgmlQuantizedMatmulIdParams {
        n_tokens: u32::try_from(n_tokens)
            .context("DeepSeek-V4 paired expert token count exceeds u32")?,
        top_k: u32::try_from(top_k).context("DeepSeek-V4 paired expert top-k exceeds u32")?,
        n: u32::try_from(n).context("DeepSeek-V4 paired expert output width exceeds u32")?,
        k: u32::try_from(k).context("DeepSeek-V4 paired expert input width exceeds u32")?,
        n_experts: u32::try_from(experts).context("DeepSeek-V4 paired expert count exceeds u32")?,
        expert_stride: u64::try_from(expert_stride)
            .context("DeepSeek-V4 paired expert stride exceeds u64")?,
        ggml_type: first_weight.ggml_type,
    };
    session.barrier_between(
        &[input, first_weight.buffer, second_weight.buffer, safe_ids],
        &[first_output, second_output],
    );
    session
        .quantized_matmul_id_ggml_pooled_pair(
            registry,
            device,
            input,
            first_weight.buffer,
            second_weight.buffer,
            safe_ids,
            first_output,
            second_output,
            scratch,
            &params,
        )
        .with_context(|| format!("encode DeepSeek-V4 {label}"))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn expert_matmul(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &RawMatrixRef<'_>,
    safe_ids: &MlxBuffer,
    output: &MlxBuffer,
    n_tokens: usize,
    top_k: usize,
    experts: usize,
    n: usize,
    k: usize,
    route: ExpertMatmulRoute,
    scratch: Option<&mut IdMmScratch>,
    label: &str,
) -> Result<()> {
    if weight.shape != [experts, n, k] {
        bail!(
            "DeepSeek-V4 {label} shape drift: got {:?}, expected [{experts}, {n}, {k}]",
            weight.shape
        );
    }
    if safe_ids.dtype() != DType::U32 {
        bail!("DeepSeek-V4 {label} expert IDs must be sanitized U32");
    }
    let block = weight.ggml_type.block_values() as usize;
    if k % block != 0 {
        bail!("DeepSeek-V4 {label} input dimension is not quant-block aligned");
    }
    let expert_stride = n
        .checked_mul(k / block)
        .and_then(|blocks| blocks.checked_mul(weight.ggml_type.block_bytes() as usize))
        .context("DeepSeek-V4 expert stride overflow")?;
    let n_tokens = u32::try_from(n_tokens).context("DeepSeek-V4 expert token count exceeds u32")?;
    let top_k = u32::try_from(top_k).context("DeepSeek-V4 expert top-k exceeds u32")?;
    let n = u32::try_from(n).context("DeepSeek-V4 expert output width exceeds u32")?;
    let k = u32::try_from(k).context("DeepSeek-V4 expert input width exceeds u32")?;
    let n_experts = u32::try_from(experts).context("DeepSeek-V4 expert count exceeds u32")?;
    let expert_stride =
        u64::try_from(expert_stride).context("DeepSeek-V4 expert stride exceeds u64")?;
    session.barrier_between(&[input, weight.buffer, safe_ids], &[output]);
    let params = GgmlQuantizedMatmulIdParams {
        n_tokens,
        top_k,
        n,
        k,
        n_experts,
        expert_stride,
        ggml_type: weight.ggml_type,
    };
    match (route, scratch) {
        (ExpertMatmulRoute::Auto, Some(scratch)) => session.quantized_matmul_id_ggml_pooled(
            registry,
            device,
            input,
            weight.buffer,
            safe_ids,
            output,
            scratch,
            &params,
        ),
        (ExpertMatmulRoute::Auto, None) => session.quantized_matmul_id_ggml(
            registry,
            device,
            input,
            weight.buffer,
            safe_ids,
            output,
            &params,
        ),
        (ExpertMatmulRoute::ForceMv, _) => session.quantized_matmul_id_ggml_mv(
            registry,
            device,
            input,
            weight.buffer,
            safe_ids,
            output,
            &params,
        ),
        (ExpertMatmulRoute::SlottedMm, Some(scratch)) => session
            .quantized_matmul_id_ggml_pooled_slotted(
                registry,
                device,
                input,
                weight.buffer,
                safe_ids,
                output,
                scratch,
                &params,
            ),
        (ExpertMatmulRoute::SlottedMmReusingSchedule, Some(scratch)) => session
            .quantized_matmul_id_ggml_pooled_slotted_reusing_schedule(
                registry,
                device,
                input,
                weight.buffer,
                safe_ids,
                output,
                scratch,
                &params,
            ),
        (ExpertMatmulRoute::SlottedMm | ExpertMatmulRoute::SlottedMmReusingSchedule, None) => {
            bail!("DeepSeek-V4 {label} slotted mm_id requires caller-owned scratch")
        }
    }
    .with_context(|| format!("encode DeepSeek-V4 {label}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::gpu::GpuContext;

    #[test]
    fn raw_matmul_accepts_quality_sensitive_f32_weights() {
        let _gpu = crate::inference::hf2q_gpu_test_lock();
        let mut ctx = GpuContext::new().unwrap();
        let device = ctx.device().clone();
        let mut input = alloc(&device, DType::F32, vec![1, 32], "test input").unwrap();
        let mut weight = alloc(&device, DType::F32, vec![32, 32], "test weight").unwrap();
        let output = alloc(&device, DType::F32, vec![1, 32], "test output").unwrap();
        for (index, value) in input.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *value = index as f32 * 0.25 - 2.0;
        }
        for row in 0..32 {
            weight.as_mut_slice::<f32>().unwrap()[row * 32 + row] = 1.0;
        }
        let shape = [32, 32];
        let weight = RawMatrixRef {
            buffer: &weight,
            ggml_type: GgmlType::F32,
            shape: &shape,
            matvec: MatvecKernels::Stock,
        };
        let (executor, registry) = ctx.split();
        let mut session = executor.begin().unwrap();
        raw_matmul(
            &mut session,
            registry,
            &device,
            &input,
            &weight,
            &output,
            1,
            32,
            32,
            "F32 identity",
        )
        .unwrap();
        session.finish().unwrap();
        assert_eq!(
            output.as_slice::<f32>().unwrap(),
            input.as_slice::<f32>().unwrap()
        );
    }

    #[test]
    fn decode_pool_reuses_transient_metal_allocations_between_tokens() {
        let _gpu = crate::inference::hf2q_gpu_test_lock();
        let ctx = GpuContext::new().unwrap();
        let device = ctx.device().clone();

        begin_decode_pool_token();
        let first = alloc(&device, DType::F32, vec![257], "first decode scratch").unwrap();
        let first_ptr = first.contents_ptr();
        drop(first);
        end_decode_pool_token();

        begin_decode_pool_token();
        let second = alloc(&device, DType::F32, vec![257], "second decode scratch").unwrap();
        let second_ptr = second.contents_ptr();
        drop(second);
        end_decode_pool_token();

        assert_eq!(second_ptr, first_ptr);
    }

    #[test]
    fn grouped_prefill_keeps_host_inputs_unique_while_recycling_gpu_scratch() {
        let _gpu = crate::inference::hf2q_gpu_test_lock();
        let ctx = GpuContext::new().unwrap();
        let device = ctx.device().clone();
        release_prefill_scratch();

        begin_prefill_submission_inputs();
        begin_prefill_pool_layer();
        let first_input =
            alloc_host_input(&device, DType::U32, vec![257], "first grouped input").unwrap();
        let first_input_ptr = first_input.contents_ptr();
        let first_scratch = alloc(&device, DType::F32, vec![257], "first grouped scratch").unwrap();
        let first_scratch_ptr = first_scratch.contents_ptr();
        drop((first_input, first_scratch));
        end_prefill_pool_layer();

        begin_prefill_pool_layer();
        let second_input =
            alloc_host_input(&device, DType::U32, vec![257], "second grouped input").unwrap();
        let second_input_ptr = second_input.contents_ptr();
        let second_scratch =
            alloc(&device, DType::F32, vec![257], "second grouped scratch").unwrap();
        let second_scratch_ptr = second_scratch.contents_ptr();
        drop((second_input, second_scratch));
        end_prefill_pool_layer();

        assert_ne!(second_input_ptr, first_input_ptr);
        assert_eq!(second_scratch_ptr, first_scratch_ptr);
        end_prefill_submission_inputs();

        begin_prefill_submission_inputs();
        begin_prefill_pool_layer();
        let reused_input =
            alloc_host_input(&device, DType::U32, vec![257], "reused grouped input").unwrap();
        assert_eq!(reused_input.contents_ptr(), second_input_ptr);
        drop(reused_input);
        end_prefill_pool_layer();
        end_prefill_submission_inputs();
        release_prefill_scratch();
    }

    #[test]
    fn prefill_and_decode_scratch_have_independent_release_lifecycles() {
        let _gpu = crate::inference::hf2q_gpu_test_lock();
        let ctx = GpuContext::new().unwrap();
        let device = ctx.device().clone();
        release_prefill_scratch();
        release_decode_scratch();

        begin_prefill_pool_layer();
        {
            let _buffer = alloc(&device, DType::F32, vec![16], "prefill lifecycle test")
                .expect("allocate prefill test buffer");
        }
        end_prefill_pool_layer();
        assert!(prefill_scratch_stats().free_bytes >= 64);
        assert_eq!(decode_scratch_stats().free_bytes, 0);

        let released_prefill = release_prefill_scratch();
        assert!(released_prefill.free_bytes >= 64);
        assert_eq!(prefill_scratch_stats().free_bytes, 0);

        begin_decode_pool_token();
        {
            let _buffer = alloc(&device, DType::F32, vec![32], "decode lifecycle test")
                .expect("allocate decode test buffer");
        }
        end_decode_pool_token();
        assert!(decode_scratch_stats().free_bytes >= 128);
        assert_eq!(prefill_scratch_stats().free_bytes, 0);

        let released_decode = release_decode_scratch();
        assert!(released_decode.free_bytes >= 128);
        assert_eq!(decode_scratch_stats().free_bytes, 0);
    }
}
