//! BERT encoder forward primitives — Metal GPU dispatch.
//!
//! ADR-005 Phase 2b. This module ships the GPU primitives the encoder
//! forward pass composes — same staging discipline as the iter 44–51d
//! ViT GPU build-out. Each primitive lands as a unit with a CPU
//! reference for parity, then the iter that ships the next op is gated
//! on the prior op's parity.
//!
//! # Why a custom Metal kernel for LayerNorm
//!
//! `mlx-native` ships `dispatch_rms_norm` but no LayerNorm. RMSNorm is
//! `x / sqrt(mean(x²) + eps) * weight` — no mean centering, no bias.
//! LayerNorm is `(x - mean) / sqrt(var + eps) * weight + bias`. The
//! mean-centering and bias addition are required by every BERT variant
//! and substituting RMSNorm produces silently-wrong embeddings.
//!
//! We register an inline Metal source via `KernelRegistry::register_source`
//! exactly like the iter-51c `vit_avg_pool_2x2_f32` pattern — no fork of
//! mlx-native, no addition to the cross-lane crate, no lock contention
//! with the chat-model team's Metal-source surface.
//!
//! # Numerical strategy
//!
//! Two-pass mean/variance — accurate enough for F32 inputs at typical
//! BERT magnitudes (|x| < 10), and avoids the catastrophic-cancellation
//! risk of a one-pass `E[x²] - E[x]²` formulation. Each row (one
//! sequence position) is handled by one threadgroup. Threadgroup memory
//! holds the partial-sum reduction. Hidden sizes encountered in the
//! day-one model set: 384 (bge-small), 768 (nomic-embed-text), 1024
//! (mxbai-embed-large) — all within a single threadgroup at threads ≤
//! `min(hidden, 256)`.

#![allow(dead_code)] // forward pass + handler wiring lands in subsequent iters

use anyhow::{anyhow, Context, Result};
use mlx_native::metal::MTLSize;
use mlx_native::ops::dense_mm_bf16::{dense_matmul_bf16_f32_tensor, DenseMmBf16F32Params};
use mlx_native::ops::elementwise::{cast, elementwise_add, CastDirection};
use mlx_native::ops::encode_helpers::KernelArg;
use mlx_native::ops::gather::dispatch_gather_f32;
use mlx_native::ops::l2_norm::dispatch_l2_norm;
use mlx_native::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice};

// ---------------------------------------------------------------------------
// Inline Metal sources
// ---------------------------------------------------------------------------

/// Metal source for the BERT-specific GPU primitives. Registered into
/// the `KernelRegistry` via `register_bert_custom_shaders`. Lives as
/// `&'static str` because the registry stores sources by reference.
const BERT_CUSTOM_SHADERS_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct LayerNormParams {
    uint hidden;
    uint batch;
    float eps;
};

// Per-row LayerNorm: out[r, h] = (x[r, h] - mean(x[r, :])) /
//                                sqrt(var(x[r, :]) + eps) * gamma[h] + beta[h]
//
// Dispatch: one threadgroup per row, `threads_per_threadgroup.x` set to
// the chosen reduction width (≤ hidden). Threadgroup memory at index 0
// is `4 * threads_per_threadgroup.x` bytes.
//
// Two-pass: pass 1 computes the row mean via parallel reduction, pass 2
// computes the variance via the same reduction pattern using the mean
// from pass 1, then a final write applies the affine transform. F32
// throughout — BERT weights are F16 in GGUF but every dequant target
// is F32 in this loader for parity with the CPU reference.
kernel void bert_layer_norm_f32(
    device const float* input  [[buffer(0)]],
    device const float* gamma  [[buffer(1)]],
    device const float* beta   [[buffer(2)]],
    device       float* output [[buffer(3)]],
    constant LayerNormParams& params [[buffer(4)]],
    threadgroup float* shmem [[threadgroup(0)]],
    uint  tid  [[thread_position_in_threadgroup]],
    uint  bid  [[threadgroup_position_in_grid]],
    uint  ntg  [[threads_per_threadgroup]]
) {
    if (bid >= params.batch) return;
    uint row_off = bid * params.hidden;

    // ----- Pass 1: row sum -> mean -----
    float sum = 0.0;
    for (uint i = tid; i < params.hidden; i += ntg) {
        sum += input[row_off + i];
    }
    shmem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Parallel reduction; ntg is a power of two by caller construction.
    for (uint stride = ntg / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            shmem[tid] += shmem[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = shmem[0] / float(params.hidden);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ----- Pass 2: row variance -> inv_std -----
    float var_sum = 0.0;
    for (uint i = tid; i < params.hidden; i += ntg) {
        float d = input[row_off + i] - mean;
        var_sum += d * d;
    }
    shmem[tid] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = ntg / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            shmem[tid] += shmem[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(shmem[0] / float(params.hidden) + params.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ----- Apply: (x - mean) * inv_std * gamma + beta -----
    for (uint i = tid; i < params.hidden; i += ntg) {
        float x = input[row_off + i];
        output[row_off + i] = ((x - mean) * inv_std) * gamma[i] + beta[i];
    }
}

// Fused per-row residual_add + LayerNorm:
//   tmp[r, h] = input[r, h] + residual[r, h]
//   out[r, h] = (tmp[r, h] - mean(tmp[r, :])) /
//               sqrt(var(tmp[r, :]) + eps) * gamma[h] + beta[h]
//
// Replaces the bert_residual_add_gpu → bert_layer_norm_gpu pair with a
// single kernel that reads the residual ONCE and avoids the
// intermediate writethrough of `tmp` to global memory. Each layer of
// nomic-bert / BERT calls this twice (post-attention residual+norm and
// post-FFN residual+norm) — at 12 layers that's 48 dispatches saved
// per forward pass (iter-86 perf optimization).
//
// Same dispatch envelope as bert_layer_norm_f32: one threadgroup per
// row, threads_per_threadgroup = power-of-two ≤ hidden, threadgroup
// memory at index 0 = 4 * threads_per_threadgroup bytes.
//
// Numerical equivalence: identical output to running residual_add then
// layer_norm sequentially. The fused kernel computes the SAME mean,
// inv_std, and affine transform — just without round-tripping `tmp`
// through device memory between the two passes.
kernel void bert_residual_layer_norm_f32(
    device const float* input    [[buffer(0)]],
    device const float* residual [[buffer(1)]],
    device const float* gamma    [[buffer(2)]],
    device const float* beta     [[buffer(3)]],
    device       float* output   [[buffer(4)]],
    constant LayerNormParams& params [[buffer(5)]],
    threadgroup float* shmem [[threadgroup(0)]],
    uint  tid  [[thread_position_in_threadgroup]],
    uint  bid  [[threadgroup_position_in_grid]],
    uint  ntg  [[threads_per_threadgroup]]
) {
    if (bid >= params.batch) return;
    uint row_off = bid * params.hidden;

    // Pass 1: row sum of (input + residual) -> mean.
    // Reads BOTH input and residual once per element across the row.
    float sum = 0.0;
    for (uint i = tid; i < params.hidden; i += ntg) {
        sum += input[row_off + i] + residual[row_off + i];
    }
    shmem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = ntg / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            shmem[tid] += shmem[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = shmem[0] / float(params.hidden);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: variance over (input + residual).
    // Re-reads input + residual; cheaper than writing intermediate sum
    // to global memory between passes.
    float var_sum = 0.0;
    for (uint i = tid; i < params.hidden; i += ntg) {
        float d = (input[row_off + i] + residual[row_off + i]) - mean;
        var_sum += d * d;
    }
    shmem[tid] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = ntg / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            shmem[tid] += shmem[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(shmem[0] / float(params.hidden) + params.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Apply: ((tmp - mean) * inv_std) * gamma + beta.
    // Final pass re-reads input + residual one more time. The total
    // global reads per element across the kernel are 3 reads of input
    // and 3 of residual — same as the unfused pair (residual_add reads
    // 2 + writes 1 = 3 ops; layer_norm reads 3 + writes 1 = 4 ops; the
    // fused kernel saves the residual_add's write + the layer_norm's
    // first read of tmp — net 2 fewer global memory ops per element).
    for (uint i = tid; i < params.hidden; i += ntg) {
        float t = input[row_off + i] + residual[row_off + i];
        output[row_off + i] = ((t - mean) * inv_std) * gamma[i] + beta[i];
    }
}

struct BiasAddParams {
    uint rows;
    uint cols;
};

// out[r, c] = input[r, c] + bias[c]. The matmul produces `[rows, cols]`
// row-major; this kernel broadcasts the per-column bias along rows.
//
// In-place is supported (input == output): each thread reads `input` and
// writes `output` at the same offset, so no aliasing hazard.
kernel void bert_bias_add_f32(
    device const float* input  [[buffer(0)]],
    device const float* bias   [[buffer(1)]],
    device       float* output [[buffer(2)]],
    constant BiasAddParams& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= params.cols || r >= params.rows) return;
    uint idx = r * params.cols + c;
    output[idx] = input[idx] + bias[c];
}

struct PoolMeanParams {
    uint seq_len;
    uint hidden;
};

struct AttnMaskAddParams {
    uint num_heads;
    uint seq_q;
    uint seq_k;
};

// Broadcast-add a `[seq_q, seq_k]` mask to a `[num_heads, seq_q, seq_k]`
// scores tensor. Mask[r, c] is 0.0 at valid positions and -INF
// (encoded as a very large negative float) at padded positions; after
// softmax the padded contributions vanish.
//
// In-place safe (input == output): each thread reads from `scores`
// at one offset and writes to `output` at the same offset. The kernel
// is bandwidth-bound; no reduction.
kernel void bert_attention_mask_add_f32(
    device const float* scores [[buffer(0)]],
    device const float* mask   [[buffer(1)]],
    device       float* output [[buffer(2)]],
    constant AttnMaskAddParams& params [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    uint h = gid.z;
    if (c >= params.seq_k || r >= params.seq_q || h >= params.num_heads) return;
    uint scores_idx = (h * params.seq_q + r) * params.seq_k + c;
    uint mask_idx = r * params.seq_k + c;
    output[scores_idx] = scores[scores_idx] + mask[mask_idx];
}

// Mean-pool across the sequence dim:
//   out[h] = (1/seq_len) * sum_{s=0}^{seq_len-1} input[s * hidden + h]
//
// Input shape `[seq_len, hidden]` row-major; output shape `[hidden]`.
// One thread per column of `hidden`; the loop iterates over seq_len.
// For seq_len up to a few thousand, this is fully bandwidth-bound and a
// fancier reduction (parallel sum) would not help on M5 Max. Keeping
// the kernel scalar-per-thread also makes correctness obvious.
kernel void bert_pool_mean_f32(
    device const float* input  [[buffer(0)]],
    device       float* output [[buffer(1)]],
    constant PoolMeanParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.hidden) return;
    float acc = 0.0;
    for (uint s = 0; s < params.seq_len; ++s) {
        acc += input[s * params.hidden + gid];
    }
    output[gid] = acc / float(params.seq_len);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormGpuParams {
    hidden: u32,
    batch: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BiasAddGpuParams {
    rows: u32,
    cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PoolMeanGpuParams {
    seq_len: u32,
    hidden: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnMaskAddGpuParams {
    num_heads: u32,
    seq_q: u32,
    seq_k: u32,
}

/// View any `Copy + repr(C)` POD as a byte slice. SAFE for `repr(C)`
/// structs containing only primitive fields with natural alignment.
fn pod_as_bytes<T: Copy>(p: &T) -> &[u8] {
    // SAFETY: `T: Copy + repr(C)` with primitive fields. The
    // `LayerNormGpuParams` layout (u32, u32, f32) is contiguous 12 bytes
    // with no padding on every supported target.
    unsafe { std::slice::from_raw_parts(p as *const T as *const u8, std::mem::size_of::<T>()) }
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

/// Register every kernel exported by `BERT_CUSTOM_SHADERS_SOURCE` with
/// the registry. Idempotent — `register_source` overwrites any prior
/// registration for the same name. Caller invokes once per
/// `KernelRegistry`.
pub fn register_bert_custom_shaders(registry: &mut KernelRegistry) {
    registry.register_source("bert_layer_norm_f32", BERT_CUSTOM_SHADERS_SOURCE);
    registry.register_source("bert_residual_layer_norm_f32", BERT_CUSTOM_SHADERS_SOURCE);
    registry.register_source("bert_bias_add_f32", BERT_CUSTOM_SHADERS_SOURCE);
    registry.register_source("bert_pool_mean_f32", BERT_CUSTOM_SHADERS_SOURCE);
    registry.register_source("bert_attention_mask_add_f32", BERT_CUSTOM_SHADERS_SOURCE);
    // mlx-native's per-op kernel sources are needed for the attention
    // chain (delegated to `vit_attention_gpu`), GeLU, embedding gather,
    // and L2 normalization. Modules listed here expose a `register` fn;
    // `transpose`, `elementwise`, `dense_mm_bf16`, and `cast` self-
    // register their sources on first dispatch via internal lookups.
    mlx_native::ops::gelu::register(registry);
    mlx_native::ops::softmax::register(registry);
    mlx_native::ops::sigmoid_mul::register(registry);
    mlx_native::ops::gather::register(registry);
    mlx_native::ops::l2_norm::register(registry);
}

// ---------------------------------------------------------------------------
// LayerNorm — GPU dispatch
// ---------------------------------------------------------------------------

/// GPU LayerNorm: `out[r, h] = (in[r, h] - mean_r) / sqrt(var_r + eps) *
///                            gamma[h] + beta[h]`
/// where `mean_r`/`var_r` are computed over the `hidden` dimension.
///
/// Inputs:
/// - `input`: F32 buffer shape `[batch, hidden]` (row-major).
/// - `gamma`, `beta`: F32 buffers shape `[hidden]` each.
///
/// Returns a fresh F32 `[batch, hidden]` output buffer.
///
/// `eps` is the LayerNorm epsilon (BERT uses `1e-12` in
/// HuggingFace configs; the peer emits the same value via
/// `bert.attention.layer_norm_epsilon`).
///
/// # Threadgroup configuration
///
/// One threadgroup per row. Reduction width is `min(hidden, 256)`
/// rounded down to the nearest power of two — the kernel's reduction
/// loop assumes `ntg` is a power of two. For hidden ∈ {384, 768, 1024}
/// the chosen widths are 256/256/256, all well within Metal's 1024
/// `maxTotalThreadsPerThreadgroup` bound on M5 Max.
///
/// Caller registers `register_bert_custom_shaders(&mut registry)` before
/// the first call (the registry caches the compiled pipeline so
/// subsequent calls reuse it).
///
/// # Errors
///
/// - `batch == 0` or `hidden == 0`
/// - propagated from kernel pipeline compile failures
pub fn bert_layer_norm_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    gamma: &MlxBuffer,
    beta: &MlxBuffer,
    eps: f32,
    batch: u32,
    hidden: u32,
) -> Result<MlxBuffer> {
    if batch == 0 || hidden == 0 {
        return Err(anyhow!("bert_layer_norm_gpu: empty input"));
    }
    let total = (batch as usize) * (hidden as usize);
    let output = device
        .alloc_buffer(total * 4, DType::F32, vec![batch as usize, hidden as usize])
        .map_err(|e| anyhow!("alloc bert_layer_norm output: {e}"))?;
    bert_layer_norm_into(
        encoder,
        registry,
        device,
        input,
        gamma,
        beta,
        eps,
        batch,
        hidden,
        &output,
    )?;
    Ok(output)
}

/// The same into a buffer of the caller.
#[allow(clippy::too_many_arguments)]
pub fn bert_layer_norm_into(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    gamma: &MlxBuffer,
    beta: &MlxBuffer,
    eps: f32,
    batch: u32,
    hidden: u32,
    output: &MlxBuffer,
) -> Result<()> {
    if batch == 0 || hidden == 0 {
        return Err(anyhow!(
            "bert_layer_norm_gpu: batch ({}) and hidden ({}) must be > 0",
            batch,
            hidden
        ));
    }


    let pipeline = registry
        .get_pipeline("bert_layer_norm_f32", device.metal_device())
        .map_err(|e| anyhow!("bert_layer_norm_gpu: get_pipeline: {e}"))?;

    let params = LayerNormGpuParams { hidden, batch, eps };
    let bytes = pod_as_bytes(&params);

    // Choose a power-of-two reduction width ≤ min(hidden, 256). Any
    // larger and the threadgroup memory cost grows with no benefit;
    // smaller would underutilize the threadgroup. The per-thread loop
    // chunks across `hidden` so the kernel is correct for any hidden ≥
    // ntg as long as ntg is a power of two.
    let cap = hidden.min(256);
    let ntg = prev_pow2(cap.max(1));

    let threadgroups = MTLSize::new(batch as u64, 1, 1);
    let threadgroup_size = MTLSize::new(ntg as u64, 1, 1);
    let shmem_bytes = (ntg as u64) * 4;

    encoder.encode_threadgroups_with_args_and_shared(
        pipeline,
        &[
            (0, KernelArg::Buffer(input)),
            (1, KernelArg::Buffer(gamma)),
            (2, KernelArg::Buffer(beta)),
            (3, KernelArg::Buffer(output)),
            (4, KernelArg::Bytes(bytes)),
        ],
        &[(0, shmem_bytes)],
        threadgroups,
        threadgroup_size,
    );
    Ok(())
}

/// Largest power of two ≤ `n`. `n` must be `>= 1`.
fn prev_pow2(n: u32) -> u32 {
    debug_assert!(n >= 1);
    1u32 << (31 - n.leading_zeros())
}

/// Fused residual_add + LayerNorm: `out = LayerNorm(input + residual)`.
///
/// Replaces the `bert_residual_add_gpu` → `bert_layer_norm_gpu` pair
/// with a single kernel dispatch — saves the round-trip of `tmp = a+b`
/// through device memory, the residual_add kernel's output buffer
/// alloc, and one Metal dispatch + barrier per call. Per the iter-86
/// perf analysis, this is the highest-ratio fusion candidate
/// (~960 µs / ~14% saved across a full 12-layer nomic-bert forward).
///
/// Output is bit-identical to running residual_add then layer_norm
/// sequentially — same mean, same inv_std, same affine, just without
/// the intermediate writethrough.
///
/// Both `input` and `residual` are F32 `[batch, hidden]` row-major;
/// `gamma`/`beta` are F32 `[hidden]`. Returns a fresh F32 `[batch, hidden]`.
///
/// # Errors
/// - `batch == 0` or `hidden == 0`
/// - propagated from kernel pipeline compile failures
#[allow(clippy::too_many_arguments)]
pub fn bert_residual_layer_norm_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    residual: &MlxBuffer,
    gamma: &MlxBuffer,
    beta: &MlxBuffer,
    eps: f32,
    batch: u32,
    hidden: u32,
) -> Result<MlxBuffer> {
    if batch == 0 || hidden == 0 {
        return Err(anyhow!(
            "bert_residual_layer_norm_gpu: batch ({}) and hidden ({}) must be > 0",
            batch,
            hidden
        ));
    }
    let total = (batch as usize) * (hidden as usize);
    let output = device
        .alloc_buffer(total * 4, DType::F32, vec![batch as usize, hidden as usize])
        .map_err(|e| anyhow!("alloc bert_residual_layer_norm output: {e}"))?;

    let pipeline = registry
        .get_pipeline("bert_residual_layer_norm_f32", device.metal_device())
        .map_err(|e| anyhow!("bert_residual_layer_norm_gpu: get_pipeline: {e}"))?;

    let params = LayerNormGpuParams { hidden, batch, eps };
    let bytes = pod_as_bytes(&params);

    // Same threadgroup envelope as bert_layer_norm_f32 — the kernel
    // does the same per-row reduction with one extra read of the
    // residual buffer per loop iteration.
    let cap = hidden.min(256);
    let ntg = prev_pow2(cap.max(1));
    let threadgroups = MTLSize::new(batch as u64, 1, 1);
    let threadgroup_size = MTLSize::new(ntg as u64, 1, 1);
    let shmem_bytes = (ntg as u64) * 4;

    encoder.encode_threadgroups_with_args_and_shared(
        pipeline,
        &[
            (0, KernelArg::Buffer(input)),
            (1, KernelArg::Buffer(residual)),
            (2, KernelArg::Buffer(gamma)),
            (3, KernelArg::Buffer(beta)),
            (4, KernelArg::Buffer(&output)),
            (5, KernelArg::Bytes(bytes)),
        ],
        &[(0, shmem_bytes)],
        threadgroups,
        threadgroup_size,
    );
    Ok(output)
}

// ---------------------------------------------------------------------------
// Bias add — GPU dispatch
// ---------------------------------------------------------------------------

/// Broadcast-add a per-column bias to a `[rows, cols]` row-major matrix.
/// `out[r, c] = in[r, c] + bias[c]`. Allocates and returns a fresh F32
/// `[rows, cols]` output buffer.
///
/// `bias` shape `[cols]` F32. Supports any input matrix shape that
/// matmul produces (typically `[seq_len, out_features]`).
///
/// # Errors
/// - `rows == 0` or `cols == 0`
/// - propagated from kernel pipeline compile failures
pub fn bert_bias_add_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    bias: &MlxBuffer,
    rows: u32,
    cols: u32,
) -> Result<MlxBuffer> {
    if rows == 0 || cols == 0 {
        return Err(anyhow!("bert_bias_add_gpu: empty input"));
    }
    let total = (rows as usize) * (cols as usize);
    let output = device
        .alloc_buffer(total * 4, DType::F32, vec![rows as usize, cols as usize])
        .map_err(|e| anyhow!("alloc bert_bias_add output: {e}"))?;
    bert_bias_add_into(
        encoder,
        registry,
        device,
        input,
        bias,
        rows,
        cols,
        &output,
    )?;
    Ok(output)
}

/// The same into a buffer of the caller.
#[allow(clippy::too_many_arguments)]
pub fn bert_bias_add_into(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    bias: &MlxBuffer,
    rows: u32,
    cols: u32,
    output: &MlxBuffer,
) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Err(anyhow!(
            "bert_bias_add_gpu: rows ({}) and cols ({}) must be > 0",
            rows,
            cols
        ));
    }

    let pipeline = registry
        .get_pipeline("bert_bias_add_f32", device.metal_device())
        .map_err(|e| anyhow!("bert_bias_add_gpu: get_pipeline: {e}"))?;

    let params = BiasAddGpuParams { rows, cols };
    let bytes = pod_as_bytes(&params);
    let grid = MTLSize::new(cols as u64, rows as u64, 1);
    let tg_x = std::cmp::min(64, cols as u64);
    let tg = MTLSize::new(tg_x, 1, 1);
    encoder.encode_with_args(
        pipeline,
        &[
            (0, KernelArg::Buffer(input)),
            (1, KernelArg::Buffer(bias)),
            (2, KernelArg::Buffer(output)),
            (3, KernelArg::Bytes(bytes)),
        ],
        grid,
        tg,
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Linear (Wx + b) — GPU dispatch
// ---------------------------------------------------------------------------

/// GPU linear projection: `out = input @ weight.T + bias` (when bias
/// supplied), or `input @ weight.T` (when `bias_opt = None`).
///
/// Inputs:
/// - `input`   F32 `[seq_len, in_features]`
/// - `weight`  F32 `[out_features, in_features]` (cast to BF16 for the
///             matmul tensor-core path; same precision profile as
///             `vit_linear_gpu`)
/// - `bias_opt` Optional F32 `[out_features]`
///
/// Returns F32 `[seq_len, out_features]`.
///
/// # Why BF16 weight cast (and what it costs)
///
/// The hot matmul path on M5 Max is `dense_matmul_bf16_f32_tensor`,
/// which casts the weight to BF16 to use Apple's BF16 tensor-core
/// pipeline. Per-element error from the F32→BF16 round-trip is ≈ 2⁻⁷.
/// For BERT linear projections this is acceptable — input magnitudes
/// after LayerNorm are O(1), so post-bias output noise is bounded by
/// `|x| × 2⁻⁷ × √hidden ≈ 2⁻⁷ × √384 ≈ 0.15`. Within the F16 round-off
/// the peer's BERT path itself accumulates.
///
/// **What this means for attention.** ViT iter 50 documented that the
/// same BF16 K cast plus saturated softmax flips winners. BERT's
/// activations after LayerNorm are unit-normalized so attention scores
/// stay near zero pre-softmax — saturated-softmax flips are unlikely.
/// The full attention path lands separately (iter 58); this iter's
/// `bert_linear_gpu` is correct for QKV/output/up/down projections.
///
/// `in_features < 32` is rejected because the BF16 tensor matmul kernel
/// requires K ≥ 32 (matches `vit_linear_gpu`'s constraint).
///
/// Caller registers `register_bert_custom_shaders(&mut registry)` first.
///
/// # Errors
/// - `seq_len == 0`, `in_features < 32`, `out_features == 0`
/// - bias supplied but element_count != out_features
/// - propagated from cast/matmul/bias-add dispatches
/// Variant of `bert_linear_gpu` that takes a PRE-CAST BF16 weight,
/// skipping the F32→BF16 cast dispatch + per-call BF16 alloc on the
/// hot path. The composer is expected to obtain `weight_bf16` from
/// `LoadedBertWeights::weight_bf16(...)` /
/// `LoadedNomicBertWeights::weight_bf16(...)`, which pre-casts every
/// linear-style tensor at GGUF load time (one-time cost) and returns a
/// stable on-device handle.
///
/// Output identical to `bert_linear_gpu` — same matmul kernel, same
/// optional bias-add, same shape. The only difference is whether the
/// weight cast is amortized (this variant) or per-call (the F32 entry
/// point). Per the iter-83 perf analysis, eliminating the per-request
/// cast drops nomic-bert e2e from ~190 ms to <30 ms.
#[allow(clippy::too_many_arguments)]
pub fn bert_linear_bf16_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight_bf16: &MlxBuffer,
    bias_opt: Option<&MlxBuffer>,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<MlxBuffer> {
    if in_features < 32 {
        return Err(anyhow!(
            "bert_linear_bf16_gpu: in_features ({}) must be >= 32",
            in_features
        ));
    }
    if seq_len == 0 || out_features == 0 {
        return Err(anyhow!(
            "bert_linear_bf16_gpu: seq_len ({}) and out_features ({}) must be > 0",
            seq_len,
            out_features
        ));
    }
    if let Some(b) = bias_opt {
        if b.element_count() != out_features as usize {
            return Err(anyhow!(
                "bert_linear_bf16_gpu: bias element_count ({}) != out_features ({})",
                b.element_count(),
                out_features
            ));
        }
    }

    // --- Allocate F32 matmul output ---
    let out_bytes = (seq_len as usize) * (out_features as usize) * 4;
    let mut matmul_out = device
        .alloc_buffer(
            out_bytes,
            DType::F32,
            vec![seq_len as usize, out_features as usize],
        )
        .map_err(|e| anyhow!("alloc matmul output: {e}"))?;

    // --- Dispatch matmul (no cast, no per-call BF16 alloc) ---
    let params = DenseMmBf16F32Params {
        m: seq_len,
        n: out_features,
        k: in_features,
        src0_batch: 1,
        src1_batch: 1,
    };
    dense_matmul_bf16_f32_tensor(
        encoder,
        registry,
        device,
        weight_bf16,
        input,
        &mut matmul_out,
        &params,
    )
    .context("bert_linear_bf16_gpu: dense_matmul_bf16_f32_tensor")?;

    // --- Optional bias add ---
    if let Some(bias) = bias_opt {
        encoder.memory_barrier();
        bert_bias_add_gpu(
            encoder,
            registry,
            device,
            &matmul_out,
            bias,
            seq_len,
            out_features,
        )
        .context("bert_linear_bf16_gpu: bias_add")
    } else {
        Ok(matmul_out)
    }
}

pub fn bert_linear_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight_f32: &MlxBuffer,
    bias_opt: Option<&MlxBuffer>,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<MlxBuffer> {
    if in_features < 32 {
        return Err(anyhow!(
            "bert_linear_gpu: in_features ({}) must be >= 32",
            in_features
        ));
    }
    if seq_len == 0 || out_features == 0 {
        return Err(anyhow!(
            "bert_linear_gpu: seq_len ({}) and out_features ({}) must be > 0",
            seq_len,
            out_features
        ));
    }
    if let Some(b) = bias_opt {
        if b.element_count() != out_features as usize {
            return Err(anyhow!(
                "bert_linear_gpu: bias element_count ({}) != out_features ({})",
                b.element_count(),
                out_features
            ));
        }
    }

    let metal_dev = device.metal_device();

    // --- Cast weight F32 → BF16 once ---
    let n_w = (out_features as usize) * (in_features as usize);
    let weight_bf16 = device
        .alloc_buffer(
            n_w * 2,
            DType::BF16,
            vec![out_features as usize, in_features as usize],
        )
        .map_err(|e| anyhow!("alloc weight_bf16: {e}"))?;
    cast(
        encoder,
        registry,
        metal_dev,
        weight_f32,
        &weight_bf16,
        n_w,
        CastDirection::F32ToBF16,
    )
    .context("bert_linear_gpu: F32→BF16 cast")?;
    // RAW: matmul reads `weight_bf16` written by the cast above.
    // mlx-native uses MTLDispatchType::Concurrent, so without this
    // barrier the matmul could read pre-cast garbage.
    encoder.memory_barrier();

    // --- Allocate F32 matmul output ---
    let out_bytes = (seq_len as usize) * (out_features as usize) * 4;
    let mut matmul_out = device
        .alloc_buffer(
            out_bytes,
            DType::F32,
            vec![seq_len as usize, out_features as usize],
        )
        .map_err(|e| anyhow!("alloc matmul output: {e}"))?;

    // --- Dispatch matmul ---
    let params = DenseMmBf16F32Params {
        m: seq_len,
        n: out_features,
        k: in_features,
        src0_batch: 1,
        src1_batch: 1,
    };
    dense_matmul_bf16_f32_tensor(
        encoder,
        registry,
        device,
        &weight_bf16,
        input,
        &mut matmul_out,
        &params,
    )
    .context("bert_linear_gpu: dense_matmul_bf16_f32_tensor")?;

    // --- Optional bias add ---
    if let Some(bias) = bias_opt {
        // RAW: bias_add reads `matmul_out` written by the matmul. Same
        // concurrent-dispatch rule applies. Without this, bias_add reads
        // freshly-allocated uninitialized F32 bytes — observed empirically
        // as max_diff ≈ 1200 in the iter-57 dev cycle.
        encoder.memory_barrier();
        bert_bias_add_gpu(
            encoder,
            registry,
            device,
            &matmul_out,
            bias,
            seq_len,
            out_features,
        )
        .context("bert_linear_gpu: bias_add")
    } else {
        Ok(matmul_out)
    }
}

// ---------------------------------------------------------------------------
// GeLU activation — GPU dispatch (pytorch_tanh variant)
// ---------------------------------------------------------------------------

/// GPU GeLU activation, **pytorch_tanh variant** (matches the peer's
/// `ggml_gelu`):
/// `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
///
/// The peer's BERT path uses this same approximation regardless of
/// whether the upstream HF model declared `gelu` or `gelu_new` — and
/// the Phase 2b accuracy gate is parity with the peer's output, so we
/// use it unconditionally. The day-one models (`nomic-embed-text-v1.5`,
/// `mxbai-embed-large-v1`, `bge-small-en-v1.5`) all clear this gate
/// because their HF-released checkpoints' GeLU choices either are this
/// approximation or are within the F16 round-off the peer is graded
/// against.
///
/// `input` is any F32 buffer; output is a fresh F32 buffer with the
/// same element count and shape. F16/BF16 dtypes are also accepted
/// transparently (mlx-native's GeLU dispatches the matching variant).
///
/// Caller registers `register_bert_custom_shaders(&mut registry)` first
/// (which calls `mlx_native::ops::gelu::register`).
pub fn bert_gelu_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
) -> Result<MlxBuffer> {
    let n = input.element_count();
    if n == 0 {
        return Err(anyhow!(
            "bert_gelu_gpu: input must have at least one element"
        ));
    }
    let bytes = match input.dtype() {
        DType::F32 => n * 4,
        DType::F16 | DType::BF16 => n * 2,
        other => {
            return Err(anyhow!(
                "bert_gelu_gpu: unsupported dtype {:?} (expected F32/F16/BF16)",
                other
            ));
        }
    };
    let output = device
        .alloc_buffer(bytes, input.dtype(), input.shape().to_vec())
        .map_err(|e| anyhow!("alloc bert_gelu output: {e}"))?;
    mlx_native::ops::gelu::dispatch_gelu(encoder, registry, device.metal_device(), input, &output)
        .map_err(|e| anyhow!("bert_gelu_gpu: dispatch_gelu: {e}"))?;
    Ok(output)
}

// ---------------------------------------------------------------------------
// Bidirectional self-attention — GPU dispatch
// ---------------------------------------------------------------------------

/// GPU bidirectional scaled dot-product attention:
/// `out[s, h, d] = sum_k softmax(Q[s, h, :] · K[k, h, :] * scale)[k] * V[k, h, d]`
///
/// Inputs (all F32, seq-major shape `[seq_len, num_heads, head_dim]`):
/// - `q_seq_major`, `k_seq_major`, `v_seq_major`
///
/// `scale` = `1 / sqrt(head_dim)` (the standard Vaswani scale; BERT does
/// not modify it). No causal mask, no RoPE — every sequence position
/// attends to every other position symmetrically.
///
/// Returns F32 `[seq_len, num_heads, head_dim]` in seq-major layout (the
/// caller can reshape to `[seq_len, hidden]` via a no-op reinterpretation
/// since `hidden = num_heads * head_dim`).
///
/// # Implementation: shared with ViT
///
/// The dispatch chain (Q@K^T → scale → softmax → permute V → V cast →
/// transpose → matmul → permute back) is **identical** to `vit_attention_gpu`
/// because both are bidirectional self-attention with no per-head
/// normalization, no causal mask, no positional bias. The vision module
/// owns the canonical implementation (validated under iter 47–50);
/// this wrapper keeps the BERT module's call-sites BERT-named and
/// avoids touching the vision lane while sharing every kernel pipeline.
///
/// # Precision profile
///
/// Inherits the iter-50 BF16-saturated-softmax characterization: the
/// `dense_matmul_bf16_f32_tensor` path casts K to BF16, which can flip
/// softmax winners when scores saturate (Q-norm magnitudes ≳ 5). For
/// BERT's post-LayerNorm activations (magnitude O(1)) the saturation
/// regime is structurally absent — pre-softmax score magnitudes stay
/// near zero — so the path is correct for all three day-one models
/// (`bge-small-en-v1.5`, `nomic-embed-text-v1.5`, `mxbai-embed-large-v1`).
///
/// # Errors
///
/// - `head_dim < 32` (matmul kernel constraint)
/// - `seq_len == 0` or `num_heads == 0`
/// - propagated from any sub-stage
pub fn bert_attention_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q_seq_major: &MlxBuffer,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
) -> Result<MlxBuffer> {
    crate::inference::vision::vit_gpu::vit_attention_gpu(
        encoder,
        registry,
        device,
        q_seq_major,
        k_seq_major,
        v_seq_major,
        seq_len,
        num_heads,
        head_dim,
        scale,
    )
    .context("bert_attention_gpu: delegate to vit_attention_gpu")
}

// ---------------------------------------------------------------------------
// Masked bidirectional attention — GPU dispatch
// ---------------------------------------------------------------------------

/// Apply a `[seq_q, seq_k]` mask broadcast across `num_heads` to a
/// `[num_heads, seq_q, seq_k]` scores tensor. Mask values: 0.0 at
/// real positions, large-negative (e.g. `f32::MIN_POSITIVE.recip().neg()`
/// or just `-1e30`) at padded positions. Output buffer same shape as
/// input; in-place safe.
pub fn bert_attention_mask_add_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    scores: &MlxBuffer,
    mask: &MlxBuffer,
    num_heads: u32,
    seq_q: u32,
    seq_k: u32,
) -> Result<MlxBuffer> {
    if num_heads == 0 || seq_q == 0 || seq_k == 0 {
        return Err(anyhow!(
            "bert_attention_mask_add_gpu: num_heads/seq_q/seq_k must be > 0"
        ));
    }
    let total = (num_heads as usize) * (seq_q as usize) * (seq_k as usize);
    let output = device
        .alloc_buffer(
            total * 4,
            DType::F32,
            vec![num_heads as usize, seq_q as usize, seq_k as usize],
        )
        .map_err(|e| anyhow!("alloc mask_add output: {e}"))?;
    let pipeline = registry
        .get_pipeline("bert_attention_mask_add_f32", device.metal_device())
        .map_err(|e| anyhow!("bert_attention_mask_add_gpu: get_pipeline: {e}"))?;
    let params = AttnMaskAddGpuParams {
        num_heads,
        seq_q,
        seq_k,
    };
    let bytes = pod_as_bytes(&params);
    let grid = MTLSize::new(seq_k as u64, seq_q as u64, num_heads as u64);
    let tg = MTLSize::new(std::cmp::min(64, seq_k as u64), 1, 1);
    encoder.encode_with_args(
        pipeline,
        &[
            (0, KernelArg::Buffer(scores)),
            (1, KernelArg::Buffer(mask)),
            (2, KernelArg::Buffer(&output)),
            (3, KernelArg::Bytes(bytes)),
        ],
        grid,
        tg,
    );
    Ok(output)
}

/// Build a `[seq_len, seq_len]` F32 attention mask for BERT bidirectional
/// self-attention. Columns `[0, valid_len)` get value 0.0; columns
/// `[valid_len, seq_len)` get a large negative value (`-1e30`) so the
/// post-softmax weight is effectively zero. The mask is row-invariant
/// (same value across all query positions for a given key position) —
/// matches HuggingFace's `attention_mask` broadcast convention before
/// the `(1 - mask) * -10000` flip; here we precompute the flipped form
/// directly.
///
/// Allocated on the device's unified memory and populated via direct
/// CPU pointer write (Apple Silicon: same bytes the GPU sees).
pub fn alloc_bert_attention_mask(
    device: &MlxDevice,
    seq_len: u32,
    valid_len: u32,
) -> Result<MlxBuffer> {
    if seq_len == 0 {
        return Err(anyhow!("alloc_bert_attention_mask: seq_len must be > 0"));
    }
    let n = (seq_len as usize) * (seq_len as usize);
    let buf = device
        .alloc_buffer(n * 4, DType::F32, vec![seq_len as usize, seq_len as usize])
        .map_err(|e| anyhow!("alloc attention mask: {e}"))?;
    // SAFETY: just-allocated f32 buffer; exclusive access.
    let s: &mut [f32] =
        unsafe { std::slice::from_raw_parts_mut(buf.contents_ptr() as *mut f32, n) };
    let valid = valid_len.min(seq_len) as usize;
    let seq = seq_len as usize;
    for r in 0..seq {
        for c in 0..seq {
            s[r * seq + c] = if c < valid { 0.0 } else { -1e30 };
        }
    }
    Ok(buf)
}

/// Bidirectional self-attention with an explicit padding mask.
///
/// Same dispatch chain as `vit_attention_gpu` — Q@K^T → scale → softmax
/// → permute V → cast → transpose → scores @ V → permute back — but
/// inserts a `mask_add` step **between scaling and softmax**. Required
/// for BERT inputs that are right-padded with `[PAD]` to satisfy the
/// matmul K floor: without the mask, softmax distributes weight across
/// padded positions and contaminates the output (cosine 0.58 on bge-
/// small at iter 65 short-prompt; 0.82 on long-prompt where no padding
/// is needed).
///
/// Caller supplies a `[seq_len, seq_len]` F32 mask (build via
/// `alloc_bert_attention_mask`). The mask is broadcast across `num_heads`.
///
/// # Errors
/// - `head_dim < 32` (matmul kernel constraint)
/// - any dim is 0
/// - propagated from any sub-stage
#[allow(clippy::too_many_arguments)]
pub fn bert_attention_with_mask_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q_seq_major: &MlxBuffer,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    mask: &MlxBuffer,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
) -> Result<MlxBuffer> {
    use crate::inference::vision::vit_gpu::{vit_attention_scores_gpu, vit_softmax_last_dim_gpu};
    use mlx_native::ops::transpose::{permute_021_f32, transpose_last2_bf16};

    if head_dim < 32 {
        return Err(anyhow!(
            "bert_attention_with_mask_gpu: head_dim ({}) must be >= 32",
            head_dim
        ));
    }
    if seq_len == 0 || num_heads == 0 {
        return Err(anyhow!(
            "bert_attention_with_mask_gpu: seq_len/num_heads must be > 0"
        ));
    }
    let metal_dev = device.metal_device();

    // --- Stage 1: scores = (Q @ K^T) * scale, [num_heads, seq, seq] ---
    let scores = vit_attention_scores_gpu(
        encoder,
        registry,
        device,
        q_seq_major,
        k_seq_major,
        seq_len,
        num_heads,
        head_dim,
        scale,
    )?;
    encoder.memory_barrier();

    // --- Stage 2 (NEW): apply padding mask before softmax ---
    let masked_scores = bert_attention_mask_add_gpu(
        encoder, registry, device, &scores, mask, num_heads, seq_len, seq_len,
    )?;
    encoder.memory_barrier();

    // --- Stage 3: softmax along last dim. [num_heads * seq, seq] ---
    let n_rows = (num_heads as u64) * (seq_len as u64);
    let softmaxed = vit_softmax_last_dim_gpu(
        encoder,
        registry,
        device,
        &masked_scores,
        n_rows as u32,
        seq_len,
    )?;
    encoder.memory_barrier();

    // --- Stage 4: V layout transforms (mirrors vit_attention_gpu) ---
    let n_v = (seq_len as usize) * (num_heads as usize) * (head_dim as usize);
    let v_perm = device
        .alloc_buffer(
            n_v * 4,
            DType::F32,
            vec![num_heads as usize, seq_len as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("alloc v_perm: {e}"))?;
    permute_021_f32(
        encoder,
        registry,
        metal_dev,
        v_seq_major,
        &v_perm,
        seq_len as usize,
        num_heads as usize,
        head_dim as usize,
    )
    .context("permute V seq→head major")?;
    encoder.memory_barrier();

    let v_bf16 = device
        .alloc_buffer(
            n_v * 2,
            DType::BF16,
            vec![num_heads as usize, seq_len as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("alloc v_bf16: {e}"))?;
    cast(
        encoder,
        registry,
        metal_dev,
        &v_perm,
        &v_bf16,
        n_v,
        CastDirection::F32ToBF16,
    )
    .context("cast V f32→bf16")?;
    encoder.memory_barrier();

    let v_t_bf16 = device
        .alloc_buffer(
            n_v * 2,
            DType::BF16,
            vec![num_heads as usize, head_dim as usize, seq_len as usize],
        )
        .map_err(|e| anyhow!("alloc v_t_bf16: {e}"))?;
    transpose_last2_bf16(
        encoder,
        registry,
        metal_dev,
        &v_bf16,
        &v_t_bf16,
        num_heads as usize,
        seq_len as usize,
        head_dim as usize,
    )
    .context("transpose V last 2")?;
    encoder.memory_barrier();

    // --- Stage 5: scores @ V matmul ---
    let n_attn = (num_heads as usize) * (seq_len as usize) * (head_dim as usize);
    let mut attn_head_major = device
        .alloc_buffer(
            n_attn * 4,
            DType::F32,
            vec![num_heads as usize, seq_len as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("alloc attn_head_major: {e}"))?;
    let params = DenseMmBf16F32Params {
        m: seq_len,
        n: head_dim,
        k: seq_len,
        src0_batch: num_heads,
        src1_batch: num_heads,
    };
    dense_matmul_bf16_f32_tensor(
        encoder,
        registry,
        device,
        &v_t_bf16,
        &softmaxed,
        &mut attn_head_major,
        &params,
    )
    .context("attention scores @ V matmul")?;
    encoder.memory_barrier();

    // --- Stage 6: permute back to seq-major ---
    let attn_seq_major = device
        .alloc_buffer(
            n_attn * 4,
            DType::F32,
            vec![seq_len as usize, num_heads as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("alloc attn_seq_major: {e}"))?;
    permute_021_f32(
        encoder,
        registry,
        metal_dev,
        &attn_head_major,
        &attn_seq_major,
        num_heads as usize,
        seq_len as usize,
        head_dim as usize,
    )
    .context("permute attn head→seq major")?;
    Ok(attn_seq_major)
}

// ---------------------------------------------------------------------------
// Residual add — GPU dispatch (used internally by the block forward)
// ---------------------------------------------------------------------------

/// GPU residual add: `out[i] = a[i] + b[i]` over `n_elements` F32 values.
/// Allocates a fresh F32 output. Used internally by the encoder-block
/// composer; exposed as `pub` so callers can also chain residuals
/// outside the block path (e.g., the embedding sum in iter 60).
///
/// # Errors
/// - `n_elements == 0`
pub fn bert_residual_add_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    a: &MlxBuffer,
    b: &MlxBuffer,
    n_elements: u32,
) -> Result<MlxBuffer> {
    if n_elements == 0 {
        return Err(anyhow!("bert_residual_add_gpu: n_elements must be > 0"));
    }
    let out = device
        .alloc_buffer(
            (n_elements as usize) * 4,
            DType::F32,
            vec![n_elements as usize],
        )
        .map_err(|e| anyhow!("alloc residual add output: {e}"))?;
    elementwise_add(
        encoder,
        registry,
        device.metal_device(),
        a,
        b,
        &out,
        n_elements as usize,
        DType::F32,
    )
    .context("bert_residual_add_gpu: elementwise_add")?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Encoder block — full forward pass composer
// ---------------------------------------------------------------------------

/// Per-layer tensor refs that drive `apply_bert_encoder_block_gpu`. Keeps
/// the call site declarative (caller pulls each tensor from
/// `LoadedBertWeights::block_required` / `block_optional`) and keeps the
/// composer function signature stable as more variants surface.
///
/// All weights are F32 on-device. Biases are optional — variants that
/// drop biases pass `None` and the corresponding `bert_linear_gpu` call
/// skips the bias-add dispatch.
pub struct BertEncoderBlockTensors<'a> {
    /// Q/K/V projection: `[hidden, hidden]` weight, `[hidden]` optional bias.
    pub q_w: &'a MlxBuffer,
    pub q_b: Option<&'a MlxBuffer>,
    pub k_w: &'a MlxBuffer,
    pub k_b: Option<&'a MlxBuffer>,
    pub v_w: &'a MlxBuffer,
    pub v_b: Option<&'a MlxBuffer>,
    /// Attention output projection: `[hidden, hidden]` + optional `[hidden]` bias.
    pub o_w: &'a MlxBuffer,
    pub o_b: Option<&'a MlxBuffer>,
    /// Post-attention LayerNorm γ, β. Both `[hidden]`.
    pub attn_norm_gamma: &'a MlxBuffer,
    pub attn_norm_beta: &'a MlxBuffer,
    /// FFN up: `[intermediate, hidden]` + optional `[intermediate]` bias.
    pub up_w: &'a MlxBuffer,
    pub up_b: Option<&'a MlxBuffer>,
    /// FFN down: `[hidden, intermediate]` + optional `[hidden]` bias.
    pub down_w: &'a MlxBuffer,
    pub down_b: Option<&'a MlxBuffer>,
    /// Post-FFN LayerNorm γ, β. Both `[hidden]`.
    pub ffn_norm_gamma: &'a MlxBuffer,
    pub ffn_norm_beta: &'a MlxBuffer,
}

/// One BERT encoder block forward pass on GPU.
///
/// **Post-norm topology** (the BERT-original layout, **not** the modern
/// pre-norm layout that ViT/Llama use):
///
/// ```text
///   attn_in  = x
///   q, k, v  = LinearWb(attn_in)           // 3 separate projections
///   y        = bidirectional_attn(q, k, v) // softmax(QK^T / √d) @ V
///   y        = LinearWb(y)                  // output projection
///   x'       = LayerNorm(x + y)             // residual + post-attn LN
///   h        = LinearWb(x')                 // FFN up
///   h        = GeLU(h)
///   h        = LinearWb(h)                  // FFN down
///   x''      = LayerNorm(x' + h)            // residual + post-FFN LN
///   return x''
/// ```
///
/// Inputs (F32 on device):
/// - `input`   `[seq_len, hidden]` row-major.
/// - `tensors` per-layer weight bundle.
///
/// Returns F32 `[seq_len, hidden]` row-major.
///
/// `seq_len ≥ 32` floor inherited from `bert_attention_gpu` (post-softmax
/// matmul has K = seq_len).
///
/// `head_dim = hidden / num_heads` — the caller passes both so the
/// composer doesn't recompute and the function is reusable with
/// uneven splits if a future variant requires them.
///
/// Caller registers `register_bert_custom_shaders(&mut registry)` first.
///
/// # Errors
/// Propagated from any sub-primitive; primarily shape mismatches.
#[allow(clippy::too_many_arguments)]
pub fn apply_bert_encoder_block_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    tensors: &BertEncoderBlockTensors<'_>,
    attention_mask: Option<&MlxBuffer>,
    seq_len: u32,
    hidden: u32,
    num_heads: u32,
    intermediate: u32,
    eps: f32,
) -> Result<MlxBuffer> {
    if hidden == 0 || num_heads == 0 || hidden % num_heads != 0 {
        return Err(anyhow!(
            "apply_bert_encoder_block_gpu: hidden ({}) must be > 0 and divisible by num_heads ({})",
            hidden,
            num_heads
        ));
    }
    let head_dim = hidden / num_heads;
    let n_hidden = (seq_len as usize) * (hidden as usize);
    let n_inter = (seq_len as usize) * (intermediate as usize);
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    // --- Q/K/V projections ---
    let q = bert_linear_gpu(
        encoder,
        registry,
        device,
        input,
        tensors.q_w,
        tensors.q_b,
        seq_len,
        hidden,
        hidden,
    )
    .context("encoder block: Q projection")?;
    encoder.memory_barrier();
    let k = bert_linear_gpu(
        encoder,
        registry,
        device,
        input,
        tensors.k_w,
        tensors.k_b,
        seq_len,
        hidden,
        hidden,
    )
    .context("encoder block: K projection")?;
    encoder.memory_barrier();
    let v = bert_linear_gpu(
        encoder,
        registry,
        device,
        input,
        tensors.v_w,
        tensors.v_b,
        seq_len,
        hidden,
        hidden,
    )
    .context("encoder block: V projection")?;
    encoder.memory_barrier();

    // --- Bidirectional attention (with optional padding mask) ---
    // Q/K/V buffers are `[seq_len, hidden]` F32; the attention dispatch
    // reads them as `[seq_len, num_heads, head_dim]` row-major (same
    // bytes; hidden = num_heads × head_dim by construction above). No
    // copy needed.
    let attn_out = match attention_mask {
        Some(mask) => bert_attention_with_mask_gpu(
            encoder, registry, device, &q, &k, &v, mask, seq_len, num_heads, head_dim, scale,
        )
        .context("encoder block: masked bidirectional attention")?,
        None => bert_attention_gpu(
            encoder, registry, device, &q, &k, &v, seq_len, num_heads, head_dim, scale,
        )
        .context("encoder block: bidirectional attention")?,
    };
    encoder.memory_barrier();

    // --- Output projection (W_o + b_o) ---
    let o_proj = bert_linear_gpu(
        encoder,
        registry,
        device,
        &attn_out,
        tensors.o_w,
        tensors.o_b,
        seq_len,
        hidden,
        hidden,
    )
    .context("encoder block: attention output projection")?;
    encoder.memory_barrier();

    // --- Fused residual + post-attention LayerNorm ---
    // Iter-86 perf optimization: replaces the bert_residual_add_gpu →
    // bert_layer_norm_gpu pair with one fused dispatch. Saves the
    // intermediate `attn_residual` buffer alloc + writethrough + one
    // Metal dispatch + one barrier.
    let _ = n_hidden; // shape arithmetic preserved for potential future callers
    let post_attn = bert_residual_layer_norm_gpu(
        encoder,
        registry,
        device,
        input,
        &o_proj,
        tensors.attn_norm_gamma,
        tensors.attn_norm_beta,
        eps,
        seq_len,
        hidden,
    )
    .context("encoder block: post-attn residual+LayerNorm (fused)")?;
    encoder.memory_barrier();

    // --- FFN up: [seq, hidden] → [seq, intermediate] ---
    let ffn_up = bert_linear_gpu(
        encoder,
        registry,
        device,
        &post_attn,
        tensors.up_w,
        tensors.up_b,
        seq_len,
        hidden,
        intermediate,
    )
    .context("encoder block: FFN up projection")?;
    encoder.memory_barrier();

    // --- GeLU activation ---
    let ffn_act =
        bert_gelu_gpu(encoder, registry, device, &ffn_up).context("encoder block: GeLU")?;
    encoder.memory_barrier();

    // --- FFN down: [seq, intermediate] → [seq, hidden] ---
    let ffn_down = bert_linear_gpu(
        encoder,
        registry,
        device,
        &ffn_act,
        tensors.down_w,
        tensors.down_b,
        seq_len,
        intermediate,
        hidden,
    )
    .context("encoder block: FFN down projection")?;
    let _ = n_inter; // documents the intermediate-hidden product; not used after this point.
    encoder.memory_barrier();

    // --- Fused residual + post-FFN LayerNorm (block output) ---
    // Same fusion as the post-attention pair.
    bert_residual_layer_norm_gpu(
        encoder,
        registry,
        device,
        &post_attn,
        &ffn_down,
        tensors.ffn_norm_gamma,
        tensors.ffn_norm_beta,
        eps,
        seq_len,
        hidden,
    )
    .context("encoder block: post-FFN residual+LayerNorm (fused)")
}

// ---------------------------------------------------------------------------
// Embedding gather — F32 row lookup
// ---------------------------------------------------------------------------

/// GPU embedding gather: for each `i in 0..n_ids`, copy `table[ids[i]]`
/// (a row of `hidden` F32 values) into `output[i]`. Wraps mlx-native's
/// `dispatch_gather_f32`.
///
/// Inputs:
/// - `table`  F32 `[vocab, hidden]`
/// - `ids`    U32 `[n_ids]`
///
/// Returns F32 `[n_ids, hidden]`.
///
/// # Errors
/// - `vocab`, `hidden`, or `n_ids` is zero
/// - propagated from gather kernel dispatch
pub fn bert_embed_gather_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    table: &MlxBuffer,
    ids: &MlxBuffer,
    vocab: u32,
    hidden: u32,
    n_ids: u32,
) -> Result<MlxBuffer> {
    if vocab == 0 || hidden == 0 || n_ids == 0 {
        return Err(anyhow!(
            "bert_embed_gather_gpu: vocab/hidden/n_ids must all be > 0 (got {} / {} / {})",
            vocab,
            hidden,
            n_ids
        ));
    }
    let total = (n_ids as usize) * (hidden as usize);
    let output = device
        .alloc_buffer(total * 4, DType::F32, vec![n_ids as usize, hidden as usize])
        .map_err(|e| anyhow!("alloc embed_gather output: {e}"))?;
    dispatch_gather_f32(
        encoder,
        registry,
        device.metal_device(),
        table,
        ids,
        &output,
        vocab,
        hidden,
        n_ids,
    )
    .map_err(|e| anyhow!("bert_embed_gather_gpu: dispatch_gather_f32: {e}"))?;
    Ok(output)
}

// ---------------------------------------------------------------------------
// Embeddings layer (token + position + token_types → sum → LayerNorm)
// ---------------------------------------------------------------------------

/// Build a U32 buffer holding `[0, 1, 2, ..., seq_len - 1]` for the
/// position-embed gather. Allocated on `device`'s unified memory and
/// populated via the CPU pointer view (Apple Silicon: same bytes the
/// GPU sees).
fn alloc_position_ids(device: &MlxDevice, seq_len: u32) -> Result<MlxBuffer> {
    let n = seq_len as usize;
    let buf = device
        .alloc_buffer(n * 4, DType::U32, vec![n])
        .map_err(|e| anyhow!("alloc position_ids: {e}"))?;
    // SAFETY: just-allocated u32 buffer; exclusive access.
    let slice: &mut [u32] =
        unsafe { std::slice::from_raw_parts_mut(buf.contents_ptr() as *mut u32, n) };
    for (i, slot) in slice.iter_mut().enumerate() {
        *slot = i as u32;
    }
    Ok(buf)
}

/// Build a U32 buffer holding `[0, 0, ..., 0]` of length `seq_len` —
/// the default BERT segment ids for single-segment input. Used by
/// `apply_bert_full_forward_gpu` when the caller passes `type_ids = None`
/// but the model has a token_types embedding table to keep parity with
/// llama-embedding's default behavior.
fn alloc_zero_type_ids(device: &MlxDevice, seq_len: u32) -> Result<MlxBuffer> {
    let n = seq_len as usize;
    let buf = device
        .alloc_buffer(n * 4, DType::U32, vec![n])
        .map_err(|e| anyhow!("alloc zero type_ids: {e}"))?;
    // SAFETY: just-allocated u32 buffer; exclusive access. Zero-init
    // explicit (alloc_buffer doesn't guarantee zeroed contents).
    let slice: &mut [u32] =
        unsafe { std::slice::from_raw_parts_mut(buf.contents_ptr() as *mut u32, n) };
    for slot in slice.iter_mut() {
        *slot = 0;
    }
    Ok(buf)
}

/// Full BERT embeddings layer:
/// `out = LayerNorm(token_embd[input_ids] + position_embd[0..seq] + maybe token_types[type_ids])`
///
/// Inputs:
/// - `input_ids`           U32 `[seq_len]`
/// - `type_ids_opt`        U32 `[seq_len]` — optional (None for single-segment)
/// - `token_embd`          F32 `[vocab, hidden]`
/// - `position_embd`       F32 `[max_pos, hidden]`
/// - `token_types_opt`     F32 `[type_vocab, hidden]` — must accompany
///                          `type_ids_opt` (one None implies the other None)
/// - `embed_norm_gamma`,
///   `embed_norm_beta`     F32 `[hidden]`
///
/// Returns F32 `[seq_len, hidden]`.
///
/// `seq_len` must be ≤ `max_pos` (caller's responsibility — silent
/// out-of-bounds reads in the gather kernel otherwise).
///
/// `vocab`, `max_pos`, `type_vocab` are passed explicitly so the gather
/// kernel can validate index range. Real BERT GGUFs encode these in
/// `BertConfig.{vocab_size, max_position_embeddings, type_vocab_size}`.
///
/// # Errors
/// - any zero dimension
/// - `type_ids_opt.is_some() != token_types_opt.is_some()` (must match)
/// - propagated from sub-dispatches
#[allow(clippy::too_many_arguments)]
pub fn bert_embeddings_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input_ids: &MlxBuffer,
    type_ids_opt: Option<&MlxBuffer>,
    token_embd: &MlxBuffer,
    position_embd: &MlxBuffer,
    token_types_opt: Option<&MlxBuffer>,
    embed_norm_gamma: &MlxBuffer,
    embed_norm_beta: &MlxBuffer,
    eps: f32,
    seq_len: u32,
    hidden: u32,
    vocab: u32,
    max_pos: u32,
    type_vocab: u32,
) -> Result<MlxBuffer> {
    if seq_len == 0 || hidden == 0 {
        return Err(anyhow!(
            "bert_embeddings_gpu: seq_len ({}) and hidden ({}) must be > 0",
            seq_len,
            hidden
        ));
    }
    if seq_len > max_pos {
        return Err(anyhow!(
            "bert_embeddings_gpu: seq_len ({}) exceeds max_pos ({})",
            seq_len,
            max_pos
        ));
    }
    match (type_ids_opt.is_some(), token_types_opt.is_some()) {
        (true, true) | (false, false) => {}
        (a, b) => {
            return Err(anyhow!(
                "bert_embeddings_gpu: type_ids and token_types must both be Some or both None (got {} / {})",
                a, b
            ));
        }
    }

    let n_hidden = (seq_len as usize) * (hidden as usize);

    // Token gather.
    let tok = bert_embed_gather_gpu(
        encoder, registry, device, token_embd, input_ids, vocab, hidden, seq_len,
    )
    .context("embeddings: token gather")?;
    encoder.memory_barrier();

    // Position gather. Position ids are constructed as 0..seq.
    let pos_ids = alloc_position_ids(device, seq_len)?;
    let pos = bert_embed_gather_gpu(
        encoder,
        registry,
        device,
        position_embd,
        &pos_ids,
        max_pos,
        hidden,
        seq_len,
    )
    .context("embeddings: position gather")?;
    encoder.memory_barrier();

    // First sum: token + position.
    let tok_pos = bert_residual_add_gpu(encoder, registry, device, &tok, &pos, n_hidden as u32)
        .context("embeddings: token + position add")?;
    encoder.memory_barrier();

    // Second sum (optional): + token_types.
    let summed = if let (Some(type_ids), Some(token_types)) = (type_ids_opt, token_types_opt) {
        let typ = bert_embed_gather_gpu(
            encoder,
            registry,
            device,
            token_types,
            type_ids,
            type_vocab,
            hidden,
            seq_len,
        )
        .context("embeddings: type gather")?;
        encoder.memory_barrier();
        let s = bert_residual_add_gpu(encoder, registry, device, &tok_pos, &typ, n_hidden as u32)
            .context("embeddings: + token_types add")?;
        encoder.memory_barrier();
        s
    } else {
        tok_pos
    };

    // LayerNorm finalize.
    bert_layer_norm_gpu(
        encoder,
        registry,
        device,
        &summed,
        embed_norm_gamma,
        embed_norm_beta,
        eps,
        seq_len,
        hidden,
    )
    .context("embeddings: post-sum LayerNorm")
}

// ---------------------------------------------------------------------------
// Pooling — Mean / CLS / Last
// ---------------------------------------------------------------------------

/// Pooling reduction kind used by `bert_pool_gpu`. Mirrors the runtime
/// choice from `BertConfig.pooling_type` minus the variants
/// `/v1/embeddings` cannot return (`None`/`Rank`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BertPoolKind {
    /// Average across the sequence dimension.
    Mean,
    /// Take row 0 (CLS token).
    Cls,
    /// Take row `seq_len - 1` (last token).
    Last,
}

/// GPU pool: reduce a `[seq_len, hidden]` row-major matrix to a single
/// `[hidden]` row per `kind`. Returns a fresh F32 `[hidden]` buffer.
///
/// # Errors
/// - `seq_len == 0` or `hidden == 0`
/// - propagated from kernel dispatch
pub fn bert_pool_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    kind: BertPoolKind,
    seq_len: u32,
    hidden: u32,
) -> Result<MlxBuffer> {
    if seq_len == 0 || hidden == 0 {
        return Err(anyhow!(
            "bert_pool_gpu: seq_len ({}) and hidden ({}) must be > 0",
            seq_len,
            hidden
        ));
    }
    match kind {
        BertPoolKind::Mean => {
            let output = device
                .alloc_buffer((hidden as usize) * 4, DType::F32, vec![hidden as usize])
                .map_err(|e| anyhow!("alloc pool_mean output: {e}"))?;
            let pipeline = registry
                .get_pipeline("bert_pool_mean_f32", device.metal_device())
                .map_err(|e| anyhow!("bert_pool_gpu: get_pipeline: {e}"))?;
            let params = PoolMeanGpuParams { seq_len, hidden };
            let bytes = pod_as_bytes(&params);
            let grid = MTLSize::new(hidden as u64, 1, 1);
            let tg_x = std::cmp::min(64, hidden as u64);
            let tg = MTLSize::new(tg_x, 1, 1);
            encoder.encode_with_args(
                pipeline,
                &[
                    (0, KernelArg::Buffer(input)),
                    (1, KernelArg::Buffer(&output)),
                    (2, KernelArg::Bytes(bytes)),
                ],
                grid,
                tg,
            );
            Ok(output)
        }
        BertPoolKind::Cls | BertPoolKind::Last => {
            // Implement as a 1-element gather: row index = 0 (CLS) or
            // seq_len - 1 (Last). The gather kernel handles the F32
            // row copy directly without needing a custom shader.
            let idx_val: u32 = match kind {
                BertPoolKind::Cls => 0,
                BertPoolKind::Last => seq_len - 1,
                BertPoolKind::Mean => unreachable!(),
            };
            let idx_buf = device
                .alloc_buffer(4, DType::U32, vec![1])
                .map_err(|e| anyhow!("alloc pool index buffer: {e}"))?;
            // SAFETY: just-allocated u32 buffer of length 1.
            let s: &mut [u32] =
                unsafe { std::slice::from_raw_parts_mut(idx_buf.contents_ptr() as *mut u32, 1) };
            s[0] = idx_val;
            bert_embed_gather_gpu(
                encoder, registry, device, input, &idx_buf, seq_len, hidden, 1,
            )
        }
    }
}

// ---------------------------------------------------------------------------
// L2 normalize
// ---------------------------------------------------------------------------

/// GPU L2 normalize per row: `out[r, i] = in[r, i] / sqrt(sum_i in[r,i]² + eps)`.
/// Wraps `mlx_native::ops::l2_norm::dispatch_l2_norm`. Allocates a fresh
/// F32 output buffer.
///
/// For pooled embeddings (a single row), pass `rows = 1`. For
/// per-token output (no pooling), pass `rows = seq_len`.
///
/// # Errors
/// - `rows == 0` or `dim == 0`
/// - propagated from dispatch
pub fn bert_l2_normalize_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    eps: f32,
    rows: u32,
    dim: u32,
) -> Result<MlxBuffer> {
    if rows == 0 || dim == 0 {
        return Err(anyhow!(
            "bert_l2_normalize_gpu: rows ({}) and dim ({}) must be > 0",
            rows,
            dim
        ));
    }
    let total = (rows as usize) * (dim as usize);
    let output = device
        .alloc_buffer(total * 4, DType::F32, vec![rows as usize, dim as usize])
        .map_err(|e| anyhow!("alloc l2_norm output: {e}"))?;
    // dispatch_l2_norm wants a 2-element F32 params buf [eps, dim].
    let params_buf = device
        .alloc_buffer(8, DType::F32, vec![2])
        .map_err(|e| anyhow!("alloc l2_norm params: {e}"))?;
    {
        // SAFETY: just-allocated f32 buffer.
        let s: &mut [f32] =
            unsafe { std::slice::from_raw_parts_mut(params_buf.contents_ptr() as *mut f32, 2) };
        s[0] = eps;
        s[1] = dim as f32;
    }
    dispatch_l2_norm(
        encoder,
        registry,
        device.metal_device(),
        input,
        &output,
        &params_buf,
        rows,
        dim,
    )
    .map_err(|e| anyhow!("bert_l2_normalize_gpu: dispatch_l2_norm: {e}"))?;
    Ok(output)
}

// ---------------------------------------------------------------------------
// Full forward pass — embed → N×block → pool → L2 normalize
// ---------------------------------------------------------------------------

/// One BERT-family forward pass on GPU, end-to-end:
/// `out = L2norm(Pool(EncoderBlocks×N(Embed(input_ids, type_ids))))`
///
/// Inputs:
/// - `input_ids`        U32 `[seq_len]`
/// - `type_ids_opt`     U32 `[seq_len]` (None → no segment embedding)
/// - `weights`          parsed BERT GGUF tensors (F32 on device)
/// - `cfg`              architecture config (drives layer count, hidden
///                      sizes, pooling kind, eps)
///
/// Returns F32 `[hidden]` — a single L2-normalized embedding vector.
/// `cfg.pooling_type` decides which pooling reduction to apply.
///
/// `seq_len` must be ≥ 32 (post-softmax matmul K floor) and ≤
/// `cfg.max_position_embeddings` (silent OOB read otherwise).
///
/// Caller registers `register_bert_custom_shaders(&mut registry)` first.
///
/// # Errors
/// - `cfg.pooling_type` is `None` or `Rank` (no embedding output for those)
/// - `seq_len < 32` or `seq_len > cfg.max_position_embeddings`
/// - missing tensor (propagated from `LoadedBertWeights` accessors)
/// - propagated from any sub-dispatch
pub fn apply_bert_full_forward_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input_ids: &MlxBuffer,
    type_ids_opt: Option<&MlxBuffer>,
    weights: &super::weights::LoadedBertWeights,
    cfg: &super::config::BertConfig,
    seq_len: u32,
    valid_token_count: u32,
) -> Result<MlxBuffer> {
    use super::config::PoolingType;

    let pool_kind = match cfg.pooling_type {
        PoolingType::Mean => BertPoolKind::Mean,
        PoolingType::Cls => BertPoolKind::Cls,
        PoolingType::Last => BertPoolKind::Last,
        PoolingType::None => {
            return Err(anyhow!(
                "apply_bert_full_forward_gpu: pooling_type=None is not a single-vector embedding output"
            ));
        }
        PoolingType::Rank => {
            return Err(anyhow!(
                "apply_bert_full_forward_gpu: pooling_type=Rank is reranker-only (out of scope for /v1/embeddings)"
            ));
        }
    };

    let hidden = cfg.hidden_size as u32;
    let num_heads = cfg.num_attention_heads as u32;
    let intermediate = cfg.intermediate_size as u32;
    let vocab = cfg.vocab_size as u32;
    let max_pos = cfg.max_position_embeddings as u32;
    let type_vocab = cfg.type_vocab_size as u32;
    let eps = cfg.layer_norm_eps;

    if seq_len < 32 {
        return Err(anyhow!(
            "apply_bert_full_forward_gpu: seq_len ({}) must be >= 32 (post-softmax matmul K floor)",
            seq_len
        ));
    }
    if seq_len > max_pos {
        return Err(anyhow!(
            "apply_bert_full_forward_gpu: seq_len ({}) > max_position_embeddings ({})",
            seq_len,
            max_pos
        ));
    }

    // --- Embeddings ---
    // BERT GGUFs serialize `token_types.weight` whether or not the
    // caller has explicit type_ids, and llama-embedding adds
    // `token_types[0]` for every position on single-segment input.
    // To keep parity with that behavior, when the caller passes
    // `type_ids_opt = None` and the model HAS a token_types table,
    // synthesize an all-zeros `[seq_len]` u32 buffer and pass it
    // through. That matches HuggingFace's BertEmbeddings default
    // behavior for single-segment inputs.
    let synthesized_type_ids: Option<MlxBuffer> = match (type_ids_opt, weights.token_types_weight())
    {
        (None, Some(_)) => Some(alloc_zero_type_ids(device, seq_len)?),
        _ => None,
    };
    let effective_type_ids: Option<&MlxBuffer> = match (type_ids_opt, synthesized_type_ids.as_ref())
    {
        (Some(b), _) => Some(b),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let token_types_for_call = if effective_type_ids.is_some() {
        weights.token_types_weight()
    } else {
        None
    };

    let mut hidden_states = bert_embeddings_gpu(
        encoder,
        registry,
        device,
        input_ids,
        effective_type_ids,
        weights.token_embd_weight()?,
        weights.position_embd_weight()?,
        token_types_for_call,
        weights.embed_norm_weight()?,
        weights.embed_norm_bias()?,
        eps,
        seq_len,
        hidden,
        vocab,
        max_pos,
        type_vocab,
    )
    .context("full forward: embeddings")?;
    encoder.memory_barrier();

    // --- Build attention mask if any padding present ---
    // Mask is `[seq_len, seq_len]` F32: 0.0 at columns < valid_token_count,
    // -1e30 at columns ≥ valid_token_count. Broadcast across num_heads
    // by `bert_attention_mask_add_gpu`. We ALWAYS build the mask (even
    // when valid_token_count == seq_len, where all columns are zero),
    // because iter 67 measurement showed the no-mask path
    // (`bert_attention_gpu` → `vit_attention_gpu` delegate) drops
    // cosine to 0.75-0.92 vs llama-embedding while the masked path
    // stays at 0.99999+. Always-mask is correct (zero mask is a no-op
    // mathematically) and uniform code-path-wise.
    let mask_opt: Option<MlxBuffer> = Some(alloc_bert_attention_mask(
        device,
        seq_len,
        valid_token_count,
    )?);
    let mask_ref = mask_opt.as_ref();

    // --- N encoder blocks ---
    for layer_idx in 0..cfg.num_hidden_layers {
        let tensors = BertEncoderBlockTensors {
            q_w: weights.block_required(layer_idx, "attn_q.weight")?,
            q_b: weights.block_optional(layer_idx, "attn_q.bias"),
            k_w: weights.block_required(layer_idx, "attn_k.weight")?,
            k_b: weights.block_optional(layer_idx, "attn_k.bias"),
            v_w: weights.block_required(layer_idx, "attn_v.weight")?,
            v_b: weights.block_optional(layer_idx, "attn_v.bias"),
            o_w: weights.block_required(layer_idx, "attn_output.weight")?,
            o_b: weights.block_optional(layer_idx, "attn_output.bias"),
            attn_norm_gamma: weights.block_required(layer_idx, "attn_output_norm.weight")?,
            attn_norm_beta: weights.block_required(layer_idx, "attn_output_norm.bias")?,
            up_w: weights.block_required(layer_idx, "ffn_up.weight")?,
            up_b: weights.block_optional(layer_idx, "ffn_up.bias"),
            down_w: weights.block_required(layer_idx, "ffn_down.weight")?,
            down_b: weights.block_optional(layer_idx, "ffn_down.bias"),
            ffn_norm_gamma: weights.block_required(layer_idx, "layer_output_norm.weight")?,
            ffn_norm_beta: weights.block_required(layer_idx, "layer_output_norm.bias")?,
        };
        hidden_states = apply_bert_encoder_block_gpu(
            encoder,
            registry,
            device,
            &hidden_states,
            &tensors,
            mask_ref,
            seq_len,
            hidden,
            num_heads,
            intermediate,
            eps,
        )
        .with_context(|| format!("full forward: encoder block {}", layer_idx))?;
        encoder.memory_barrier();
    }

    // --- Pool ---
    //
    // Pass `valid_token_count` (not `seq_len`) so:
    //   - Last pooling reads row `valid_token_count - 1` (the actual last
    //     real token), not row `seq_len - 1` which may be a padding row.
    //   - Mean pooling divides by `valid_token_count` (the correct
    //     denominator); padding rows are already zero so the sum is
    //     unaffected, but the divisor was too large when seq_len was used.
    //   - Cls (row 0) is unaffected by this argument; the fix is a no-op
    //     for CLS-pool models.
    //
    // Parity fix: mirrors nomic_bert lane iter-90 fix (forward.rs:997-1019).
    let pooled = bert_pool_gpu(
        encoder,
        registry,
        device,
        &hidden_states,
        pool_kind,
        valid_token_count,
        hidden,
    )
    .context("full forward: pool")?;
    encoder.memory_barrier();

    // --- L2 normalize ---
    bert_l2_normalize_gpu(encoder, registry, device, &pooled, eps, 1, hidden)
        .context("full forward: l2 normalize")
}
