//! GPU-dispatched ViT forward primitives (ADR-005 Phase 2c, iter 43+).
//!
//! This module is the PRODUCTION forward path. The CPU functions in
//! `vit.rs` stay only as (a) byte-identical parity references on tiny
//! input shapes for validating each GPU op, and (b) architecture
//! documentation — they are never invoked on production `[196, 1152]`
//! shapes in the shipping binary.
//!
//! Each GPU primitive here wraps a mlx-native dispatch. Callers supply a
//! `GraphSession` (per forward pass) and MlxBuffer handles; the session
//! accumulates dispatches into a single CommandBuffer and commits +
//! waits once at `finish()`.
//!
//! # Starting-point mapping
//!
//!   CPU reference (vit.rs)          → GPU primitive (vit_gpu.rs)
//!   ───────────────────────────────── ────────────────────────────────
//!   linear_forward                  → vit_linear_gpu                       [iter 43]
//!   rms_norm_forward                → vit_rms_norm_gpu                     [iter 44]
//!   per_head_rms_norm_forward       → vit_per_head_rms_norm_gpu            [iter 44]
//!   scaled_dot_product_attention    → vit_attention_gpu (flash_attn_*)     [iter 45]
//!   silu_in_place + elementwise_mul → vit_sigmoid_mul_gpu (fused)          [iter 46]
//!   residual_add                    → vit_residual_add_gpu                 [iter 46]
//!   etc.

#![allow(dead_code)]

use anyhow::{anyhow, Context, Result};
use mlx_native::metal::MTLSize;
use mlx_native::ops::dense_mm_bf16::{dense_matmul_bf16_f32_tensor, DenseMmBf16F32Params};
use mlx_native::ops::dense_mm_f16::{dense_matmul_f16_f32_tensor, DenseMmF16F32Params};
use mlx_native::ops::dense_mm_f32_f32::{dense_matmul_f32_f32_tensor, DenseMmF32F32Params};
use mlx_native::ops::elementwise::{cast, CastDirection};
use mlx_native::ops::elementwise::{elementwise_add, elementwise_mul, scalar_mul_f32};
use mlx_native::ops::encode_helpers::KernelArg;
use mlx_native::ops::flash_attn_prefill::{AttnParamsGpu, FLASH_ATTN_PREFILL_SHADER_SOURCE};
use mlx_native::ops::gather::dispatch_gather_f32;
use mlx_native::ops::rms_norm::dispatch_rms_norm;
use mlx_native::ops::sigmoid_mul::dispatch_sigmoid_mul;
use mlx_native::ops::softmax::dispatch_softmax;
use mlx_native::ops::transpose::{permute_021_f32, transpose_last2_f16};
use mlx_native::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice};
use std::sync::LazyLock;

const VIT_FLASH_ATTN_F16_D72: &str = "hf2q_vit_flash_attn_f16_d72";

/// The published compute backend contains the generic tiled prefill-attention
/// implementation but does not export a 72-wide entry point. Vision towers in
/// the supported Qwen and SigLIP profiles use exactly that head width. Compile
/// one additional specialization from the backend-owned source and retain it
/// for the process lifetime, matching `KernelRegistry`'s static-source contract.
static VIT_FLASH_ATTN_D72_SOURCE: LazyLock<&'static str> = LazyLock::new(|| {
    let source = format!(
        "{FLASH_ATTN_PREFILL_SHADER_SOURCE}\n\n\
         instantiate_flash_attn_prefill(\"{VIT_FLASH_ATTN_F16_D72}\", \
         half, 32, 16, 72, 4, 1, half)\n"
    );
    Box::leak(source.into_boxed_str())
});

/// ADR-005 Phase 2c iter-120 (W49), repurposed at iter-129 — F32-attention
/// development override.
///
/// At iter-120 this gate isolated K precision from other variables by
/// switching from the (then-default) BF16 K cast to an F32 dispatch.
/// At iter-129 the production default became F16 K (peer parity with
/// `flash_attn_ext` at clip.cpp:663); the env var now serves as a
/// development-only A/B override against that F16 default — useful for
/// investigators isolating K precision but never engaged in the
/// shipping path.
///
/// When `HF2Q_VIT_F32_ATTENTION=1`, the gemma4v ViT score matmul
/// (`Q @ K^T`) dispatches the F32×F32→F32 tensor-core GEMM
/// (`dense_matmul_f32_f32_tensor`, mlx-native 0.4.7).  All other ViT
/// primitives retain their iter-129 F16 paths (V cast / transpose /
/// scores@V matmul).
///
/// The env var is read exactly once per process; subsequent toggles
/// do not take effect (matches the gate-h `INVESTIGATION_ENV` /
/// `LazyLock` pattern in `forward_mlx.rs:556-565` so an A/B
/// invocation must launch hf2q with the env explicitly set in the
/// outer process).  Default (env unset / not "1") engages the
/// production F16 path.
pub(crate) static VIT_F32_ATTENTION_ACTIVE: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("HF2Q_VIT_F32_ATTENTION")
        .map(|v| v == "1")
        .unwrap_or(false)
});

/// GPU dense linear projection `y = x @ W.T`.
///
/// Dtype contract:
///   - `input`  is F32 `[seq_len, in_features]` row-major on device.
///   - `weight` is F16, BF16, or F32 `[out_features, in_features]`
///     row-major on device. The dispatch branches on the buffer's
///     dtype (W59 ADR-005 Phase 2c iter-128):
///       * `DType::F16` → `dense_matmul_f16_f32_tensor` (mlx-native
///         0.4.8). Native peer-precision path: stages BOTH A (weight)
///         and B (activation) as `half` in shmem and runs
///         `simdgroup_half8x8` MMA with float4x4 accumulator. 10-bit
///         mantissa per element, matches the peer's
///         f16×f32 matmul kernel. Used for every Gemma 4 ViT weight
///         (all are F16 in GGUF storage).
///       * `DType::BF16` → `dense_matmul_bf16_f32_tensor`. 7-bit
///         mantissa per element; legacy path retained for tensor types
///         that the loader pre-casts to BF16.
///       * `DType::F32` → cast F32→BF16 at dispatch, then BF16 matmul.
///         Legacy path for F32-stored weights or for production fallback
///         where the loader has not (yet) preserved the GGUF native
///         dtype. Same arithmetic as the pre-iter-128 path.
///   - Returned buffer is F32 `[seq_len, out_features]` row-major.
///
/// The dispatch is determined by the weight's MlxBuffer dtype — natural,
/// deterministic, no env-gated fallback. F16-stored mmproj weights flow
/// through the F16 kernel automatically once `LoadedMmprojWeights::load`
/// preserves their native dtype (also iter-128).
///
/// Constraint: `in_features >= 32` (tensor-core tile requires one
/// NK=32 slice).
///
/// # Errors
///
/// Any mlx-native dispatch error, the `in_features < 32` check, or
/// an unsupported weight dtype (only F16/BF16/F32 accepted).
pub fn vit_linear_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<MlxBuffer> {
    if in_features < 32 {
        return Err(anyhow!(
            "vit_linear_gpu: in_features ({}) must be >= 32",
            in_features
        ));
    }
    if seq_len == 0 || out_features == 0 {
        return Err(anyhow!(
            "vit_linear_gpu: seq_len ({}) and out_features ({}) must be > 0",
            seq_len,
            out_features
        ));
    }

    let metal_dev = device.metal_device();

    // --- Allocate F32 output ---
    let out_bytes = (seq_len as usize) * (out_features as usize) * 4;
    let mut dst = device
        .alloc_buffer(
            out_bytes,
            DType::F32,
            vec![seq_len as usize, out_features as usize],
        )
        .map_err(|e| anyhow!("alloc output: {e}"))?;

    // --- Dispatch dense matmul, branching on the weight's storage dtype.
    // Layout for all branches:
    //   src0 = weight [1, N=out, K=in] in the storage dtype
    //   src1 = input  [1, M=seq, K=in] F32
    //   dst  = output [1, M=seq, N=out] F32
    match weight.dtype() {
        DType::F16 => {
            // Peer-precision path (W59 iter-128). The kernel reads the
            // F16 weight directly — no F32 round-trip and no F16→BF16
            // narrowing. Per-element rounding budget matches the peer's
            // f16×f32 matmul kernel exactly.
            let params = DenseMmF16F32Params {
                m: seq_len,
                n: out_features,
                k: in_features,
                src0_batch: 1,
                src1_batch: 1,
            };
            dense_matmul_f16_f32_tensor(
                encoder, registry, device, weight, input, &mut dst, &params,
            )
            .context("vit_linear_gpu: dense_matmul_f16_f32_tensor")?;
        }
        DType::BF16 => {
            // Legacy BF16 path: weight is already BF16 in the buffer,
            // dispatch directly. No cast needed.
            let params = DenseMmBf16F32Params {
                m: seq_len,
                n: out_features,
                k: in_features,
                src0_batch: 1,
                src1_batch: 1,
            };
            dense_matmul_bf16_f32_tensor(
                encoder, registry, device, weight, input, &mut dst, &params,
            )
            .context("vit_linear_gpu: dense_matmul_bf16_f32_tensor (BF16-native)")?;
        }
        DType::F32 => {
            // Legacy F32 path (pre-iter-128 behaviour, retained for
            // F32-stored weights). Cast F32 → BF16 once, then dispatch
            // the BF16 matmul. NOTE: this path costs the 8x rounding
            // budget vs the F16 sibling above; it's acceptable here
            // because F32-stored weights have already discarded
            // higher-precision storage by the time they reach this
            // dispatch (norms, embeddings, etc., are not consumed by
            // vit_linear_gpu).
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
                weight,
                &weight_bf16,
                n_w,
                CastDirection::F32ToBF16,
            )
            .context("vit_linear_gpu: F32→BF16 cast (legacy F32 path)")?;
            // mlx-native dispatches with Concurrent execution; the matmul
            // below reads `weight_bf16` written by the cast above (RAW).
            // An explicit barrier is required to guarantee the matmul
            // observes the cast's writes.
            encoder.memory_barrier();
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
                &mut dst,
                &params,
            )
            .context("vit_linear_gpu: dense_matmul_bf16_f32_tensor (F32→BF16 legacy path)")?;
        }
        other => {
            return Err(anyhow!(
                "vit_linear_gpu: unsupported weight dtype {other:?} (expected F16/BF16/F32)"
            ));
        }
    }

    Ok(dst)
}

/// GPU RMSNorm with affine gain (single-parameter; no bias).
///
/// Wraps `mlx_native::ops::rms_norm::dispatch_rms_norm`. Computes
/// `y[r, i] = x[r, i] * rsqrt(mean(x[r,:]²) + eps) * gain[i]` per row.
///
/// Dtype contract:
///   - `input` is F32 `[rows, dim]` row-major on device.
///   - `gain` is F32 `[dim]`.
///   - Output is F32 `[rows, dim]` row-major (freshly allocated).
///
/// `eps` matches PyTorch's `nn.RMSNorm(eps)` semantic — added inside the
/// `sqrt(mean(x²) + eps)`. Typical Gemma 4 vision tower value: `1e-6`
/// (from `MmprojConfig.layer_norm_eps`).
///
/// # Errors
///
/// - `rows == 0` or `dim == 0`
/// - input/gain shape mismatches (propagated from mlx-native)
pub fn vit_rms_norm_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    gain_f32: &MlxBuffer,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<MlxBuffer> {
    if rows == 0 || dim == 0 {
        return Err(anyhow!(
            "vit_rms_norm_gpu: rows ({}) and dim ({}) must be > 0",
            rows,
            dim
        ));
    }

    // Allocate output [rows, dim] f32.
    let out_bytes = (rows as usize) * (dim as usize) * 4;
    let output = device
        .alloc_buffer(out_bytes, DType::F32, vec![rows as usize, dim as usize])
        .map_err(|e| anyhow!("vit_rms_norm_gpu: alloc output: {e}"))?;

    // Allocate the params buffer expected by the kernel: 2 × f32 holding
    // [eps, dim_as_f32]. Filled via direct CPU pointer write (Apple
    // unified memory means the same address is GPU-visible).
    let params_buf = device
        .alloc_buffer(8, DType::F32, vec![2])
        .map_err(|e| anyhow!("vit_rms_norm_gpu: alloc params: {e}"))?;
    {
        // SAFETY: just-allocated f32 buffer; no aliasing.
        let s: &mut [f32] =
            unsafe { std::slice::from_raw_parts_mut(params_buf.contents_ptr() as *mut f32, 2) };
        s[0] = eps;
        s[1] = dim as f32;
    }

    dispatch_rms_norm(
        encoder,
        registry,
        device.metal_device(),
        input,
        gain_f32,
        &output,
        &params_buf,
        rows,
        dim,
    )
    .context("vit_rms_norm_gpu: dispatch_rms_norm")?;

    Ok(output)
}

/// GPU per-head RMSNorm. Identical math to `vit_rms_norm_gpu` but
/// "per-head" semantically: input shape `[batch, num_heads, head_dim]`
/// is byte-equivalent to `[batch * num_heads, head_dim]` row-major, so
/// dispatch with `rows = batch * num_heads, dim = head_dim`. Gain is
/// `[head_dim]` shared across heads (Gemma 4 SigLIP convention).
///
/// # Errors
///
/// - any dim is 0
/// - propagated from `vit_rms_norm_gpu`
pub fn vit_per_head_rms_norm_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    gain_f32: &MlxBuffer,
    batch: u32,
    num_heads: u32,
    head_dim: u32,
    eps: f32,
) -> Result<MlxBuffer> {
    if batch == 0 || num_heads == 0 || head_dim == 0 {
        return Err(anyhow!(
            "vit_per_head_rms_norm_gpu: batch ({}), num_heads ({}), head_dim ({}) must all be > 0",
            batch,
            num_heads,
            head_dim
        ));
    }
    let rows = batch
        .checked_mul(num_heads)
        .ok_or_else(|| anyhow!("vit_per_head_rms_norm_gpu: batch*num_heads overflow"))?;
    vit_rms_norm_gpu(
        encoder, registry, device, input, gain_f32, rows, head_dim, eps,
    )
}

/// GPU softmax along the last dimension of a `[rows, cols]` F32 tensor.
///
/// Wraps `mlx_native::ops::softmax::dispatch_softmax`. Numerically
/// stable (subtracts per-row max before exp). One threadgroup per row.
///
/// Allocates a fresh `[rows, cols]` F32 output buffer.
///
/// # Errors
///
/// - any dim is 0
/// - propagated from mlx-native dispatch
pub fn vit_softmax_last_dim_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    rows: u32,
    cols: u32,
) -> Result<MlxBuffer> {
    if rows == 0 || cols == 0 {
        return Err(anyhow!(
            "vit_softmax_last_dim_gpu: rows ({}) and cols ({}) must be > 0",
            rows,
            cols
        ));
    }

    let out_bytes = (rows as usize) * (cols as usize) * 4;
    let output = device
        .alloc_buffer(out_bytes, DType::F32, vec![rows as usize, cols as usize])
        .map_err(|e| anyhow!("vit_softmax_last_dim_gpu: alloc output: {e}"))?;

    // Params buffer: 2 × f32 holding [cols_as_f32, 0].
    let params_buf = device
        .alloc_buffer(8, DType::F32, vec![2])
        .map_err(|e| anyhow!("vit_softmax_last_dim_gpu: alloc params: {e}"))?;
    {
        // SAFETY: just-allocated f32 buffer; no aliasing.
        let s: &mut [f32] =
            unsafe { std::slice::from_raw_parts_mut(params_buf.contents_ptr() as *mut f32, 2) };
        s[0] = cols as f32;
        s[1] = 0.0;
    }

    dispatch_softmax(
        encoder,
        registry,
        device.metal_device(),
        input,
        &output,
        &params_buf,
        rows,
        cols,
    )
    .context("vit_softmax_last_dim_gpu: dispatch_softmax")?;

    Ok(output)
}

/// GPU attention scores: `scores = (Q @ K^T) * scale` per head.
///
/// Input shape: `Q`, `K` each `[batch, num_heads, head_dim]` F32 row-major.
/// Output shape: `[num_heads, batch_q, batch_k]` F32 (head-major scores).
///
/// Pipeline (iter-129, peer parity):
///   1. Permute Q, K from seq-major `[batch, num_heads, head_dim]` to
///      head-major `[num_heads, batch, head_dim]` via `permute_021_f32`.
///   2. Cast K_perm F32 → F16 (matches the peer's flash-attention K
///      staging; 10-bit mantissa per element).
///   3. Dispatch `dense_matmul_f16_f32_tensor` with src0=K_f16,
///      src1=Q_perm. Output: `[num_heads, batch_q, batch_k]` F32 with
///      F32 accumulator (mirrors the peer's f16×f32 matmul kernel's
///      `simdgroup_half8x8` MMA with float4x4 accumulator).
///   4. Apply `scale` via `scalar_mul_f32` in-place.
///
/// `scale` for standard ViT = `1 / sqrt(head_dim)`. **For Gemma 4V the
/// correct scale is 1.0** per the peer — caller passes the
/// arch-appropriate value. This function does no implicit scaling.
///
/// `HF2Q_VIT_F32_ATTENTION=1` is a development-only override that
/// dispatches the F32×F32→F32 GEMM instead. Not a production fallback;
/// retained for A/B isolation of K-cast precision from other variables.
///
/// # Errors
///
/// - `head_dim < 32` (tensor-core tile constraint)
/// - any dim is 0
/// - propagated from underlying mlx-native dispatches
pub fn vit_attention_scores_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q_seq_major: &MlxBuffer,
    k_seq_major: &MlxBuffer,
    batch: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
) -> Result<MlxBuffer> {
    if head_dim < 32 {
        return Err(anyhow!(
            "vit_attention_scores_gpu: head_dim ({}) must be >= 32",
            head_dim
        ));
    }
    if batch == 0 || num_heads == 0 {
        return Err(anyhow!(
            "vit_attention_scores_gpu: batch ({}) and num_heads ({}) must be > 0",
            batch,
            num_heads
        ));
    }

    let metal_dev = device.metal_device();
    let n_qk_elems = (batch as usize) * (num_heads as usize) * (head_dim as usize);

    // --- Step 1: permute Q, K to head-major layout ---
    let q_perm = device
        .alloc_buffer(
            n_qk_elems * 4,
            DType::F32,
            vec![num_heads as usize, batch as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("alloc q_perm: {e}"))?;
    let k_perm = device
        .alloc_buffer(
            n_qk_elems * 4,
            DType::F32,
            vec![num_heads as usize, batch as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("alloc k_perm: {e}"))?;
    permute_021_f32(
        encoder,
        registry,
        metal_dev,
        q_seq_major,
        &q_perm,
        batch as usize,
        num_heads as usize,
        head_dim as usize,
    )
    .context("permute Q seq→head major")?;
    permute_021_f32(
        encoder,
        registry,
        metal_dev,
        k_seq_major,
        &k_perm,
        batch as usize,
        num_heads as usize,
        head_dim as usize,
    )
    .context("permute K seq→head major")?;
    // mlx-native uses MTLDispatchType::Concurrent — explicit barriers
    // are required between dispatches with RAW/WAR/WAW dependencies.
    encoder.memory_barrier();

    // --- Step 2 + 3: scores = Q @ K^T per head batch ---
    //
    // ADR-005 Phase 2c iter-129 (W60) — F16 K is the default, peer-aligned.
    // Peer's gemma4v ViT runs `flash_attn_ext` on Metal (default AUTO
    // upgrades to ENABLED at clip.cpp:2494-2528) and casts K to F16
    // before the FA call (clip.cpp:663). We match that 10-bit-mantissa
    // staging here using `dense_matmul_f16_f32_tensor` (mlx-native
    // 0.4.8+), which mirrors `kernel_mul_mm_f16_f32`'s
    // `simdgroup_half8x8` MMA with float4x4 accumulator. 8x tighter
    // per-element rounding budget than the pre-iter-129 BF16 K cast,
    // closing the residual cascade left by iter-128's weight-matmul
    // F16 fix.
    //
    // Debug override: `HF2Q_VIT_F32_ATTENTION=1` keeps the iter-120
    // F32×F32→F32 dispatch for development-only A/B comparisons. NOT a
    // production fallback — F16 is now the production-correct path. The
    // override exists only so investigators can isolate K precision
    // from other variables; it is read once at process startup
    // (LazyLock) and stays off by default.
    let n_scores = (num_heads as usize) * (batch as usize) * (batch as usize);
    let mut scores = device
        .alloc_buffer(
            n_scores * 4,
            DType::F32,
            vec![num_heads as usize, batch as usize, batch as usize],
        )
        .map_err(|e| anyhow!("alloc scores: {e}"))?;
    if *VIT_F32_ATTENTION_ACTIVE {
        // Debug-only F32 path: K_perm is already F32
        // [num_heads, batch_k, head_dim].  Pass it directly as src0 —
        // the F32 GEMM interprets it as
        // [src0_batch=num_heads, n=batch_k, k=head_dim].
        let params = DenseMmF32F32Params {
            m: batch,
            n: batch,
            k: head_dim,
            src0_batch: num_heads,
            src1_batch: num_heads,
        };
        dense_matmul_f32_f32_tensor(
            encoder,
            registry,
            device,
            &k_perm,
            &q_perm,
            &mut scores,
            &params,
        )
        .context("attention scores matmul (F32 debug override, HF2Q_VIT_F32_ATTENTION=1)")?;
    } else {
        // Default F16 path (peer parity, iter-129).
        let k_f16 = device
            .alloc_buffer(
                n_qk_elems * 2,
                DType::F16,
                vec![num_heads as usize, batch as usize, head_dim as usize],
            )
            .map_err(|e| anyhow!("alloc k_f16: {e}"))?;
        cast(
            encoder,
            registry,
            metal_dev,
            &k_perm,
            &k_f16,
            n_qk_elems,
            CastDirection::F32ToF16,
        )
        .context("cast K F32→F16")?;
        encoder.memory_barrier();

        // Layout: src0=K_f16 [num_heads, batch_k, head_dim] F16,
        //         src1=Q_perm [num_heads, batch_q, head_dim] F32.
        // output[h, m, n] = sum_k K[h, n, k] * Q[h, m, k] = (Q[h] @ K[h]^T)[m, n].
        let params = DenseMmF16F32Params {
            m: batch,
            n: batch,
            k: head_dim,
            src0_batch: num_heads,
            src1_batch: num_heads,
        };
        dense_matmul_f16_f32_tensor(
            encoder,
            registry,
            device,
            &k_f16,
            &q_perm,
            &mut scores,
            &params,
        )
        .context("attention scores matmul (F16, peer parity)")?;
    }

    // --- Step 4: apply scale (in-place via scalar_mul_f32) ---
    if scale != 1.0 {
        encoder.memory_barrier();
        scalar_mul_f32(
            encoder, registry, metal_dev, &scores, &scores, n_scores, scale,
        )
        .context("scale scores")?;
    }

    Ok(scores)
}

/// Full GPU scaled-dot-product attention for ViT.
///
/// Inputs (`Q`, `K`, `V`) are seq-major `[batch, num_heads, head_dim]`
/// F32 buffers; output has the same shape. No mask (ViT is bidirectional).
///
/// Pipeline:
///   1. `vit_attention_scores_gpu` → scores `[num_heads, batch, batch]` F32.
///   2. `vit_softmax_last_dim_gpu` → softmax along last dim.
///   3. Permute V seq→head major; cast to F16; `transpose_last2_f16`
///      to `[num_heads, head_dim, batch]`.
///   4. `dense_matmul_f16_f32_tensor` per head: `attn = scores @ V`,
///      output `[num_heads, batch, head_dim]` F32.
///   5. `permute_021_f32` back to seq-major
///      `[batch, num_heads, head_dim]`.
///
/// `scale` matches `vit_attention_scores_gpu`. For Gemma 4V pass `1.0`
/// (per the peer); for standard ViT pass `1 / sqrt(head_dim)`.
///
/// ADR-005 Phase 2c iter-129 (W60): V is staged at F16 (peer-precision
/// parity).  The peer's gemma4v ViT uses flash attention on Metal
/// (default AUTO upgrades to ENABLED) and casts both K and
/// V to F16 before the FA call.  We replicate that
/// 10-bit-mantissa staging through our decomposed scores@V matmul; the
/// arithmetic contract stays F32-accumulated across the K reduction
/// (`dense_matmul_f16_f32_tensor` matches the peer's
/// f16×f32 matmul kernel, which uses `simdgroup_half8x8` MMA with
/// float4x4 accumulator).  Pre-iter-129 hf2q cast V F32→BF16 (7-bit
/// mantissa), capturing the dominant residual per-block cascade after
/// iter-128's weight-matmul F16 fix.
///
/// # Errors
///
/// Propagated from any sub-stage; primarily shape / dtype mismatches.
const VIT_DECOMPOSED_ATTENTION_WORKSPACE_BYTES: u64 = 256 * 1024 * 1024;

fn vit_decomposed_attention_workspace_bytes(batch: u32, num_heads: u32) -> Option<u64> {
    u64::from(batch)
        .checked_mul(u64::from(batch))?
        .checked_mul(u64::from(num_heads))?
        .checked_mul(4)?
        .checked_mul(2)
}

fn fresh(device: &MlxDevice, dtype: DType, shape: Vec<usize>) -> Result<MlxBuffer> {
    let bytes = shape.iter().product::<usize>() * dtype.size_of();
    Ok(device.alloc_buffer(bytes, dtype, shape)?)
}

/// Tiled bidirectional attention for the 72-wide heads used by the supported
/// vision towers. Q/K/V enter and leave in sequence-major F32 layout; only the
/// attention tile traffic is narrowed to F16, while score, softmax, and output
/// accumulation remain F32 inside the kernel.
#[allow(clippy::too_many_arguments)]
pub(super) fn vit_attention_flash_d72_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q_seq_major: &MlxBuffer,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    batch: u32,
    num_heads: u32,
    scale: f32,
    alloc: &mut dyn FnMut(DType, Vec<usize>) -> Result<MlxBuffer>,
) -> Result<MlxBuffer> {
    const HEAD_DIM: u32 = 72;

    let elements = (batch as usize)
        .checked_mul(num_heads as usize)
        .and_then(|value| value.checked_mul(HEAD_DIM as usize))
        .ok_or_else(|| anyhow!("vit_attention_flash_d72_gpu: element count overflow"))?;
    let head_shape = vec![num_heads as usize, batch as usize, HEAD_DIM as usize];

    let q_head = alloc(DType::F32, head_shape.clone())?;
    let k_head = alloc(DType::F32, head_shape.clone())?;
    let v_head = alloc(DType::F32, head_shape.clone())?;
    for (source, destination, name) in [
        (q_seq_major, &q_head, "Q"),
        (k_seq_major, &k_head, "K"),
        (v_seq_major, &v_head, "V"),
    ] {
        permute_021_f32(
            encoder,
            registry,
            device.metal_device(),
            source,
            destination,
            batch as usize,
            num_heads as usize,
            HEAD_DIM as usize,
        )
        .with_context(|| format!("vit_attention_flash_d72_gpu: permute {name}"))?;
    }
    encoder.memory_barrier();

    let q_f16 = alloc(DType::F16, head_shape.clone())?;
    let k_f16 = alloc(DType::F16, head_shape.clone())?;
    let v_f16 = alloc(DType::F16, head_shape.clone())?;
    for (source, destination, name) in [
        (&q_head, &q_f16, "Q"),
        (&k_head, &k_f16, "K"),
        (&v_head, &v_f16, "V"),
    ] {
        cast(
            encoder,
            registry,
            device.metal_device(),
            source,
            destination,
            elements,
            CastDirection::F32ToF16,
        )
        .with_context(|| format!("vit_attention_flash_d72_gpu: cast {name}"))?;
    }
    encoder.memory_barrier();

    let out_f16 = alloc(DType::F16, head_shape.clone())?;
    vit_flash_attention_f16(
        encoder,
        registry,
        device,
        [&q_f16, &k_f16, &v_f16],
        &out_f16,
        batch,
        num_heads,
        HEAD_DIM,
        scale,
    )?;
    encoder.memory_barrier();

    let out_head_f32 = alloc(DType::F32, head_shape.clone())?;
    cast(
        encoder,
        registry,
        device.metal_device(),
        &out_f16,
        &out_head_f32,
        elements,
        CastDirection::F16ToF32,
    )
    .context("vit_attention_flash_d72_gpu: cast output")?;
    encoder.memory_barrier();

    let output = alloc(
        DType::F32,
        vec![batch as usize, num_heads as usize, HEAD_DIM as usize],
    )?;
    permute_021_f32(
        encoder,
        registry,
        device.metal_device(),
        &out_head_f32,
        &output,
        num_heads as usize,
        batch as usize,
        HEAD_DIM as usize,
    )
    .context("vit_attention_flash_d72_gpu: permute output")?;
    Ok(output)
}

/// The tiled kernel itself: every row attends to all rows of `batch`. Queries,
/// keys, values and the result are F16 and lie head by head.
#[allow(clippy::too_many_arguments)]
pub(crate) fn vit_flash_attention_f16(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    [q, k, v]: [&MlxBuffer; 3],
    out: &MlxBuffer,
    batch: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
) -> Result<()> {
    const BQ: u32 = 32;
    const BK: u32 = 16;
    const WM: u32 = 4;
    let name = match head_dim {
        64 => "flash_attn_prefill_f16_d64",
        72 => VIT_FLASH_ATTN_F16_D72,
        _ => anyhow::bail!("vit_flash_attention_f16: no kernel for heads of {head_dim}"),
    };
    let nq = batch.div_ceil(BQ);
    let nk = batch.div_ceil(BK);
    let ql_rem = batch % BQ;
    let kl_rem = batch % BK;
    let pipeline = registry
        .get_pipeline_with_bool_constants(
            name,
            device.metal_device(),
            &[
                (200, ql_rem == 0),
                (201, kl_rem == 0),
                (300, false),
                (301, false),
                (303, false),
            ],
        )
        .map_err(|error| anyhow!("vit_flash_attention_f16: compile pipeline: {error}"))?;

    let seq_stride = i64::from(head_dim);
    let head_stride = i64::from(batch) * seq_stride;
    let batch_stride = i64::from(num_heads) * head_stride;
    let params = AttnParamsGpu {
        b: 1,
        h: num_heads as i32,
        d: head_dim as i32,
        ql: batch as i32,
        kl: batch as i32,
        gqa_factor: 1,
        scale,
        softcapping: 1.0,
        nq: nq as i32,
        nk: nk as i32,
        nq_aligned: (batch / BQ) as i32,
        nk_aligned: (batch / BK) as i32,
        ql_rem: ql_rem as i32,
        kl_rem: kl_rem as i32,
        ql_off: 0,
        _pad: 0,
        q_strides: [batch_stride, head_stride, seq_stride],
        k_strides: [batch_stride, head_stride, seq_stride],
        v_strides: [batch_stride, head_stride, seq_stride],
        o_strides: [batch_stride, head_stride, seq_stride],
    };
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Buffer(q)),
            (1, KernelArg::Buffer(k)),
            (2, KernelArg::Buffer(v)),
            (3, KernelArg::Buffer(out)),
            (
                4,
                KernelArg::Bytes(mlx_native::ops::encode_helpers::as_bytes(&params)),
            ),
        ],
        MTLSize::new(nq as u64, num_heads as u64, 1),
        MTLSize::new(32, WM as u64, 1),
    );
    Ok(())
}

/// Large-sequence bidirectional attention without a quadratic score tensor.
/// The arithmetic stages Q/K/V through F16 and accumulates softmax/output in
/// F32, matching the established vision attention precision contract.
fn vit_attention_bounded_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q_seq_major: &MlxBuffer,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    batch: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
) -> Result<MlxBuffer> {
    anyhow::ensure!(
        head_dim <= 256,
        "vit_attention_bounded_gpu: head_dim {head_dim} exceeds the bounded kernel limit 256"
    );
    let elements = (batch as usize)
        .checked_mul(num_heads as usize)
        .and_then(|value| value.checked_mul(head_dim as usize))
        .ok_or_else(|| anyhow!("vit_attention_bounded_gpu: element count overflow"))?;
    let head_shape = vec![num_heads as usize, batch as usize, head_dim as usize];
    let alloc_f32 = || {
        device
            .alloc_buffer(elements * 4, DType::F32, head_shape.clone())
            .map_err(|error| anyhow!("vit_attention_bounded_gpu: alloc f32: {error}"))
    };
    let q_head = alloc_f32()?;
    let k_head = alloc_f32()?;
    let v_head = alloc_f32()?;
    permute_021_f32(
        encoder,
        registry,
        device.metal_device(),
        q_seq_major,
        &q_head,
        batch as usize,
        num_heads as usize,
        head_dim as usize,
    )?;
    permute_021_f32(
        encoder,
        registry,
        device.metal_device(),
        k_seq_major,
        &k_head,
        batch as usize,
        num_heads as usize,
        head_dim as usize,
    )?;
    permute_021_f32(
        encoder,
        registry,
        device.metal_device(),
        v_seq_major,
        &v_head,
        batch as usize,
        num_heads as usize,
        head_dim as usize,
    )?;
    encoder.memory_barrier();

    let alloc_f16 = || {
        device
            .alloc_buffer(elements * 2, DType::F16, head_shape.clone())
            .map_err(|error| anyhow!("vit_attention_bounded_gpu: alloc f16: {error}"))
    };
    let q_f16 = alloc_f16()?;
    let k_f16 = alloc_f16()?;
    let v_f16 = alloc_f16()?;
    cast(
        encoder,
        registry,
        device.metal_device(),
        &q_head,
        &q_f16,
        elements,
        CastDirection::F32ToF16,
    )?;
    cast(
        encoder,
        registry,
        device.metal_device(),
        &k_head,
        &k_f16,
        elements,
        CastDirection::F32ToF16,
    )?;
    cast(
        encoder,
        registry,
        device.metal_device(),
        &v_head,
        &v_f16,
        elements,
        CastDirection::F32ToF16,
    )?;
    encoder.memory_barrier();

    let output_head = alloc_f32()?;
    let pipeline = registry
        .get_pipeline("vit_bounded_attention_f16_f32", device.metal_device())
        .map_err(|error| anyhow!("vit_attention_bounded_gpu: compile pipeline: {error}"))?;
    let params = VitBoundedAttentionGpuParams {
        seq_len: batch,
        num_heads,
        head_dim,
        scale,
    };
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Buffer(&q_f16)),
            (1, KernelArg::Buffer(&k_f16)),
            (2, KernelArg::Buffer(&v_f16)),
            (3, KernelArg::Buffer(&output_head)),
            (4, KernelArg::Bytes(pod_as_bytes(&params))),
        ],
        MTLSize::new(num_heads as u64, batch.div_ceil(32) as u64, 1),
        MTLSize::new(32, 1, 1),
    );
    encoder.memory_barrier();

    let output = device
        .alloc_buffer(
            elements * 4,
            DType::F32,
            vec![batch as usize, num_heads as usize, head_dim as usize],
        )
        .map_err(|error| anyhow!("vit_attention_bounded_gpu: alloc output: {error}"))?;
    permute_021_f32(
        encoder,
        registry,
        device.metal_device(),
        &output_head,
        &output,
        num_heads as usize,
        batch as usize,
        head_dim as usize,
    )?;
    Ok(output)
}

pub fn vit_attention_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q_seq_major: &MlxBuffer,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    batch: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
) -> Result<MlxBuffer> {
    if head_dim < 32 {
        return Err(anyhow!(
            "vit_attention_gpu: head_dim ({}) must be >= 32",
            head_dim
        ));
    }
    if batch == 0 || num_heads == 0 {
        return Err(anyhow!(
            "vit_attention_gpu: batch ({}) and num_heads ({}) must be > 0",
            batch,
            num_heads
        ));
    }
    let decomposed_workspace = vit_decomposed_attention_workspace_bytes(batch, num_heads)
        .ok_or_else(|| anyhow!("vit_attention_gpu: quadratic workspace size overflow"))?;
    if decomposed_workspace > VIT_DECOMPOSED_ATTENTION_WORKSPACE_BYTES {
        if head_dim == 72 {
            return vit_attention_flash_d72_gpu(
                encoder,
                registry,
                device,
                q_seq_major,
                k_seq_major,
                v_seq_major,
                batch,
                num_heads,
                scale,
                &mut |dtype, shape| fresh(device, dtype, shape),
            );
        }
        return vit_attention_bounded_gpu(
            encoder,
            registry,
            device,
            q_seq_major,
            k_seq_major,
            v_seq_major,
            batch,
            num_heads,
            head_dim,
            scale,
        );
    }

    let metal_dev = device.metal_device();

    // --- Stage 1: scores = (Q @ K^T) * scale, shape [num_heads, batch, batch] ---
    let scores = vit_attention_scores_gpu(
        encoder,
        registry,
        device,
        q_seq_major,
        k_seq_major,
        batch,
        num_heads,
        head_dim,
        scale,
    )?;
    encoder.memory_barrier();

    // --- Stage 2: softmax along last dim. Treat scores as
    // [num_heads * batch, batch] = [rows, cols] ---
    let n_rows = (num_heads as u64) * (batch as u64);
    let softmaxed =
        vit_softmax_last_dim_gpu(encoder, registry, device, &scores, n_rows as u32, batch)?;
    encoder.memory_barrier();

    // --- Stage 3: V layout transforms ---
    // 3a. Permute V seq→head major: [batch, num_heads, head_dim] →
    //     [num_heads, batch, head_dim] f32.
    let n_v = (batch as usize) * (num_heads as usize) * (head_dim as usize);
    let v_perm = device
        .alloc_buffer(
            n_v * 4,
            DType::F32,
            vec![num_heads as usize, batch as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("alloc v_perm: {e}"))?;
    permute_021_f32(
        encoder,
        registry,
        metal_dev,
        v_seq_major,
        &v_perm,
        batch as usize,
        num_heads as usize,
        head_dim as usize,
    )
    .context("permute V seq→head major")?;
    encoder.memory_barrier();

    // 3b. Cast V_perm f32 → f16 (peer-precision parity, iter-129).
    // Peer's flash_attn_ext stages V at F16 (clip.cpp:664). We use the
    // F16 transpose + F16-staged matmul (mlx-native 0.4.9
    // `transpose_last2_f16` + `dense_matmul_f16_f32_tensor`, which
    // mirrors `kernel_mul_mm_f16_f32` simdgroup_half8x8 MMA with F32
    // accumulator). 10-bit mantissa per element, 8x tighter than the
    // pre-iter-129 BF16 staging.
    let v_f16 = device
        .alloc_buffer(
            n_v * 2,
            DType::F16,
            vec![num_heads as usize, batch as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("alloc v_f16: {e}"))?;
    cast(
        encoder,
        registry,
        metal_dev,
        &v_perm,
        &v_f16,
        n_v,
        CastDirection::F32ToF16,
    )
    .context("cast V f32→f16")?;
    encoder.memory_barrier();

    // 3c. transpose_last2_f16: [num_heads, batch, head_dim] →
    //     [num_heads, head_dim, batch].
    let v_t_f16 = device
        .alloc_buffer(
            n_v * 2,
            DType::F16,
            vec![num_heads as usize, head_dim as usize, batch as usize],
        )
        .map_err(|e| anyhow!("alloc v_t_f16: {e}"))?;
    transpose_last2_f16(
        encoder,
        registry,
        metal_dev,
        &v_f16,
        &v_t_f16,
        num_heads as usize,
        batch as usize,
        head_dim as usize,
    )
    .context("transpose V last 2 (f16)")?;
    encoder.memory_barrier();

    // --- Stage 4: attn = scores @ V per head batch ---
    // Layout: src0 = V_T [num_heads, head_dim, batch_k] F16,
    //         src1 = softmaxed scores [num_heads, batch_q, batch_k] F32.
    // output[h, m, n] = sum_k V_T[h, n, k] * scores[h, m, k]
    //                 = sum_k V[h, k, n] * scores[h, m, k] = attn[h, m, n] ✓
    // Output shape: [num_heads, batch_q=m, head_dim=n] F32.
    let n_attn = (num_heads as usize) * (batch as usize) * (head_dim as usize);
    let mut attn_head_major = device
        .alloc_buffer(
            n_attn * 4,
            DType::F32,
            vec![num_heads as usize, batch as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("alloc attn_head_major: {e}"))?;
    if batch < 32 {
        let pipeline = registry
            .get_pipeline("vit_scores_v_small_f32_f16", device.metal_device())
            .map_err(|e| anyhow!("attention scores @ V short-sequence pipeline: {e}"))?;
        let params = VitScoresVSmallGpuParams {
            batch,
            num_heads,
            head_dim,
            _pad: 0,
        };
        let bytes = pod_as_bytes(&params);
        let total = n_attn as u64;
        encoder.encode_with_args(
            pipeline,
            &[
                (0, KernelArg::Buffer(&v_t_f16)),
                (1, KernelArg::Buffer(&softmaxed)),
                (2, KernelArg::Buffer(&attn_head_major)),
                (3, KernelArg::Bytes(bytes)),
            ],
            MTLSize::new(total, 1, 1),
            MTLSize::new(total.min(256), 1, 1),
        );
    } else {
        let params = DenseMmF16F32Params {
            m: batch,    // batch_q
            n: head_dim, // output last dim
            k: batch,    // batch_k (contract)
            src0_batch: num_heads,
            src1_batch: num_heads,
        };
        dense_matmul_f16_f32_tensor(
            encoder,
            registry,
            device,
            &v_t_f16,
            &softmaxed,
            &mut attn_head_major,
            &params,
        )
        .context("attention scores @ V matmul (f16)")?;
    }
    encoder.memory_barrier();

    // --- Stage 5: permute back to seq-major ---
    // [num_heads, batch, head_dim] → [batch, num_heads, head_dim].
    let attn_seq_major = device
        .alloc_buffer(
            n_attn * 4,
            DType::F32,
            vec![batch as usize, num_heads as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("alloc attn_seq_major: {e}"))?;
    permute_021_f32(
        encoder,
        registry,
        metal_dev,
        &attn_head_major,
        &attn_seq_major,
        num_heads as usize,
        batch as usize,
        head_dim as usize,
    )
    .context("permute attn head→seq major")?;

    Ok(attn_seq_major)
}

/// GPU residual add: `out[i] = a[i] + b[i]`. F32 elementwise.
///
/// Wraps `mlx_native::ops::elementwise::elementwise_add`. Allocates a
/// fresh F32 output. (mlx-native's elementwise_add takes a separate
/// output buffer; if a true in-place residual is needed for memory,
/// a future iter can substitute the in-place variant when one exists.)
///
/// # Errors
///
/// - `n_elements == 0`
/// - propagated from mlx-native dispatch
pub fn vit_residual_add_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    a: &MlxBuffer,
    b: &MlxBuffer,
    n_elements: u32,
) -> Result<MlxBuffer> {
    if n_elements == 0 {
        return Err(anyhow!("vit_residual_add_gpu: n_elements must be > 0"));
    }
    // ADR-005 iter 127 (W58): residual add preserves shape. Propagate the
    // first input's shape (`a`) onto the output so downstream consumers
    // (parity-probe dumps, inspectors) see the layout-honest 2-D shape
    // that matches peer's `[n_patches, hidden]` ne ordering instead of a
    // flat `[n_elements]` collapse. Math is unchanged — `elementwise_add`
    // operates on a flat byte stream regardless of stored shape.
    //
    // When `a.element_count() != n_elements` (caller violates contract by
    // passing a mismatched count), we fall back to `[n_elements]` so the
    // output's element_count() stays correct. Production code never
    // tickles this path — every call site computes `n_elements` from the
    // shape product — but the guard keeps the helper robust.
    let out_shape: Vec<usize> = if a.element_count() == n_elements as usize {
        a.shape().to_vec()
    } else {
        vec![n_elements as usize]
    };
    let out = device
        .alloc_buffer((n_elements as usize) * 4, DType::F32, out_shape)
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
    .context("vit_residual_add_gpu: elementwise_add")?;
    Ok(out)
}

/// GPU SwiGLU gating: `out = silu(gate) * up = gate * sigmoid(gate) * up`.
///
/// Composed as two dispatches:
///   1. `dispatch_sigmoid_mul(x=gate, gate=gate)` → `silu(gate)`
///      (i.e. `gate * sigmoid(gate)`).
///   2. `elementwise_mul(silu_out, up)` → final output.
///
/// All buffers are F32 with `n_elements` elements. Caller must register
/// sigmoid_mul shader sources before dispatch:
/// `mlx_native::ops::sigmoid_mul::register(&mut registry)`.
///
/// `encoder.memory_barrier()` is inserted between the two dispatches
/// per the iter-46 concurrent-dispatch lesson.
///
/// # Errors
///
/// - `n_elements == 0`
/// - propagated from mlx-native dispatches
pub fn vit_silu_mul_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    gate: &MlxBuffer,
    up: &MlxBuffer,
    n_elements: u32,
) -> Result<MlxBuffer> {
    if n_elements == 0 {
        return Err(anyhow!("vit_silu_mul_gpu: n_elements must be > 0"));
    }
    let metal_dev = device.metal_device();

    // Step 1: silu(gate) via sigmoid_mul(gate, gate).
    let silu_out = device
        .alloc_buffer(
            (n_elements as usize) * 4,
            DType::F32,
            vec![n_elements as usize],
        )
        .map_err(|e| anyhow!("alloc silu_out: {e}"))?;
    // sigmoid_mul takes a params_buf with the count (u32 cast as f32 element).
    let params_buf = device
        .alloc_buffer(4, DType::F32, vec![1])
        .map_err(|e| anyhow!("alloc sigmoid_mul params: {e}"))?;
    {
        // SAFETY: just-allocated f32 buffer.
        let s: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(params_buf.contents_ptr() as *mut u32, 1) };
        s[0] = n_elements;
    }
    dispatch_sigmoid_mul(
        encoder,
        registry,
        metal_dev,
        gate,
        gate,
        &silu_out,
        &params_buf,
        n_elements,
    )
    .context("vit_silu_mul_gpu: sigmoid_mul (silu step)")?;
    encoder.memory_barrier();

    // Step 2: out = silu_out * up.
    let out = device
        .alloc_buffer(
            (n_elements as usize) * 4,
            DType::F32,
            vec![n_elements as usize],
        )
        .map_err(|e| anyhow!("alloc final out: {e}"))?;
    elementwise_mul(
        encoder,
        registry,
        metal_dev,
        &silu_out,
        up,
        &out,
        n_elements as usize,
        DType::F32,
    )
    .context("vit_silu_mul_gpu: elementwise_mul")?;

    Ok(out)
}

/// Execute one ViT transformer block on GPU. Mirrors CPU
/// `apply_vit_block_forward` semantics (same iter-40 parity TODOs:
/// Gemma4V `scale=1.0`, V-RMSNorm, 2D RoPE — all currently skipped
/// pending mlx-lm reference).
///
/// Input/output: F32 `[batch, hidden]` buffers on device. Tensors
/// looked up via `weights.block_tensor(block_idx, suffix)` and
/// uploaded to a fresh device (caller's `LoadedMmprojWeights` already
/// has them on the device matching `executor`).
///
/// Pipeline (each step separated by `encoder.memory_barrier()`):
///   1. cur = rms_norm_gpu(input, ln1)
///   2. q = linear_gpu(cur, attn_q)
///   3. k = linear_gpu(cur, attn_k)
///   4. v = linear_gpu(cur, attn_v)
///   5. q = per_head_rms_norm_gpu(q, attn_q_norm)
///   6. k = per_head_rms_norm_gpu(k, attn_k_norm)
///   7. attn = attention_gpu(q, k, v, scale)   [batch, num_heads, head_dim]
///                                             ≡ [batch, hidden] in memory
///   8. attn_proj = linear_gpu(attn, attn_output)
///   9. post_attn = residual_add_gpu(input, attn_proj)
///   10. cur = rms_norm_gpu(post_attn, ln2)
///   11. gate = linear_gpu(cur, ffn_gate)
///   12. up   = linear_gpu(cur, ffn_up)
///   13. activated = silu_mul_gpu(gate, up)
///   14. down = linear_gpu(activated, ffn_down)
///   15. down = rms_norm_gpu(down, post_ffw_norm)
///   16. block_out = residual_add_gpu(post_attn, down)
///
/// `scale` matches `vit_attention_gpu` — pass `1.0` for Gemma 4V (peer
/// parity), `1/sqrt(head_dim)` for standard ViT.
///
/// Caller must register sigmoid_mul + softmax shaders before dispatch:
/// `mlx_native::ops::sigmoid_mul::register(&mut registry)` and
/// `mlx_native::ops::softmax::register(&mut registry)`.
///
/// # Errors
///
/// Propagated from any sub-primitive; primarily missing tensors or
/// shape mismatches.
pub fn apply_vit_block_forward_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weights: &super::mmproj_weights::LoadedMmprojWeights,
    cfg: &super::mmproj::MmprojConfig,
    block_idx: usize,
    input: &MlxBuffer,
    batch: u32,
    scale: f32,
) -> Result<MlxBuffer> {
    let hidden = cfg.hidden_size;
    let num_heads = cfg.num_attention_heads;
    let head_dim = hidden / num_heads;
    let intermediate = cfg.intermediate_size;
    let eps = cfg.layer_norm_eps;
    let n_hidden = (batch as usize) * (hidden as usize);

    // Helper to fetch a block-local tensor f32 buffer.
    let block = |suffix: &str| -> Result<&MlxBuffer> {
        weights
            .block_tensor(block_idx, suffix)
            .map_err(|e| anyhow!("block {} {}: {e}", block_idx, suffix))
    };

    // --- Attention half ---
    let cur = vit_rms_norm_gpu(
        encoder,
        registry,
        device,
        input,
        block("ln1.weight")?,
        batch,
        hidden,
        eps,
    )?;
    encoder.memory_barrier();

    let q = vit_linear_gpu(
        encoder,
        registry,
        device,
        &cur,
        block("attn_q.weight")?,
        batch,
        hidden,
        hidden,
    )?;
    encoder.memory_barrier();
    let k = vit_linear_gpu(
        encoder,
        registry,
        device,
        &cur,
        block("attn_k.weight")?,
        batch,
        hidden,
        hidden,
    )?;
    encoder.memory_barrier();
    let v = vit_linear_gpu(
        encoder,
        registry,
        device,
        &cur,
        block("attn_v.weight")?,
        batch,
        hidden,
        hidden,
    )?;
    encoder.memory_barrier();

    let q_norm = vit_per_head_rms_norm_gpu(
        encoder,
        registry,
        device,
        &q,
        block("attn_q_norm.weight")?,
        batch,
        num_heads,
        head_dim,
        eps,
    )?;
    encoder.memory_barrier();
    let k_norm = vit_per_head_rms_norm_gpu(
        encoder,
        registry,
        device,
        &k,
        block("attn_k_norm.weight")?,
        batch,
        num_heads,
        head_dim,
        eps,
    )?;
    encoder.memory_barrier();

    // attention takes [batch, num_heads, head_dim]; q_norm/k_norm/v are
    // [batch, hidden] in memory which IS [batch, num_heads, head_dim].
    let attn = vit_attention_gpu(
        encoder, registry, device, &q_norm, &k_norm, &v, batch, num_heads, head_dim, scale,
    )?;
    encoder.memory_barrier();

    let attn_proj = vit_linear_gpu(
        encoder,
        registry,
        device,
        &attn,
        block("attn_output.weight")?,
        batch,
        hidden,
        hidden,
    )?;
    encoder.memory_barrier();

    let post_attn = vit_residual_add_gpu(
        encoder,
        registry,
        device,
        input,
        &attn_proj,
        n_hidden as u32,
    )?;
    encoder.memory_barrier();

    // --- FFN half ---
    let pre_ffn = vit_rms_norm_gpu(
        encoder,
        registry,
        device,
        &post_attn,
        block("ln2.weight")?,
        batch,
        hidden,
        eps,
    )?;
    encoder.memory_barrier();

    let gate = vit_linear_gpu(
        encoder,
        registry,
        device,
        &pre_ffn,
        block("ffn_gate.weight")?,
        batch,
        hidden,
        intermediate,
    )?;
    encoder.memory_barrier();
    let up = vit_linear_gpu(
        encoder,
        registry,
        device,
        &pre_ffn,
        block("ffn_up.weight")?,
        batch,
        hidden,
        intermediate,
    )?;
    encoder.memory_barrier();

    let activated = vit_silu_mul_gpu(
        encoder,
        registry,
        device,
        &gate,
        &up,
        (batch as usize * intermediate as usize) as u32,
    )?;
    encoder.memory_barrier();

    let down = vit_linear_gpu(
        encoder,
        registry,
        device,
        &activated,
        block("ffn_down.weight")?,
        batch,
        intermediate,
        hidden,
    )?;
    encoder.memory_barrier();

    let down_normed = vit_rms_norm_gpu(
        encoder,
        registry,
        device,
        &down,
        block("post_ffw_norm.weight")?,
        batch,
        hidden,
        eps,
    )?;
    encoder.memory_barrier();

    let block_out = vit_residual_add_gpu(
        encoder,
        registry,
        device,
        &post_attn,
        &down_normed,
        n_hidden as u32,
    )?;

    Ok(block_out)
}

/// Metal shader source for the iter-51c + iter-115 custom kernels:
///   - `vit_avg_pool_2x2_f32`: spatial 2×2 avg-pool on `[N_side, N_side, hidden]`.
///     SigLIP-49 path; preserved byte-identical for that arch.
///   - `vit_avg_pool_kxk_f32`: parameterized k×k avg-pool on a rectangular
///     `[n_y, n_x, hidden]` grid. Generalizes the 2×2 case to gemma4v's
///     k=3 + variable n_x/n_y. (iter 115)
///   - `vit_std_bias_scale_f32`: per-channel `(x - bias) * scale` on `[batch, hidden]`.
///   - `vit_clip_inplace_f32`: elementwise scalar clamp with optional
///     min/max. (iter 115)
///
/// Registered with the `KernelRegistry` on first use via
/// `register_vit_custom_shaders`. Lives as a `&'static str` since the
/// registry stores sources as `&'static str`.
const VIT_CUSTOM_SHADERS_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct AvgPool2x2Params {
    uint n_side;
    uint hidden;
};

kernel void vit_avg_pool_2x2_f32(
    device const float* input  [[buffer(0)]],
    device       float* output [[buffer(1)]],
    constant AvgPool2x2Params& params [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h  = gid.x;
    uint ox = gid.y;
    uint oy = gid.z;
    uint out_side = params.n_side / 2;
    if (h >= params.hidden || ox >= out_side || oy >= out_side) return;
    uint iy = oy * 2u;
    uint ix = ox * 2u;
    uint h_stride = params.hidden;
    uint row_stride = params.n_side * h_stride;
    float a = input[iy * row_stride + ix * h_stride + h];
    float b = input[iy * row_stride + (ix + 1u) * h_stride + h];
    float c = input[(iy + 1u) * row_stride + ix * h_stride + h];
    float d = input[(iy + 1u) * row_stride + (ix + 1u) * h_stride + h];
    output[oy * out_side * h_stride + ox * h_stride + h] = (a + b + c + d) * 0.25;
}

// Parameterized k×k spatial avg-pool on a rectangular [n_y, n_x, hidden]
// grid. Output shape is [n_y/k, n_x/k, hidden]. Generalizes
// vit_avg_pool_2x2_f32 (which is the n_x=n_y=n_side, k=2 case).
//
// gemma4v call: n_x = n_patches_x, n_y = n_patches_y, k = n_merge = 3.
//
// Layout assumption: input is row-major with rows iterating Y first
// (so row stride = n_x * hidden), matching the
// [n_y, n_x, hidden] reshape in the gemma4v post-blocks pipeline.
struct AvgPoolKxKParams {
    uint n_x;     // input width  in patches
    uint n_y;     // input height in patches
    uint k;       // pool kernel edge (= stride; non-overlapping)
    uint hidden;  // channel dim
};

kernel void vit_avg_pool_kxk_f32(
    device const float* input  [[buffer(0)]],
    device       float* output [[buffer(1)]],
    constant AvgPoolKxKParams& params [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h  = gid.x;
    uint ox = gid.y;
    uint oy = gid.z;
    uint out_x = params.n_x / params.k;
    uint out_y = params.n_y / params.k;
    if (h >= params.hidden || ox >= out_x || oy >= out_y) return;
    uint iy0 = oy * params.k;
    uint ix0 = ox * params.k;
    uint h_stride = params.hidden;
    uint row_stride = params.n_x * h_stride;
    float acc = 0.0f;
    // Sum over the k×k input block. k is small (== 3 for gemma4v) so
    // the inner double-loop is a handful of ops; the compiler will
    // unroll once k becomes a constant via specialization. We keep it
    // dynamic so the same kernel handles k=2 (SigLIP path), k=3
    // (gemma4v), and any future arch's pool factor.
    for (uint dy = 0u; dy < params.k; ++dy) {
        for (uint dx = 0u; dx < params.k; ++dx) {
            uint ix = ix0 + dx;
            uint iy = iy0 + dy;
            acc += input[iy * row_stride + ix * h_stride + h];
        }
    }
    float k2 = float(params.k * params.k);
    output[oy * out_x * h_stride + ox * h_stride + h] = acc / k2;
}

struct StdBiasScaleParams {
    uint hidden;
    uint batch;
};

kernel void vit_std_bias_scale_f32(
    device const float* input  [[buffer(0)]],
    device const float* bias   [[buffer(1)]],
    device const float* scale  [[buffer(2)]],
    device       float* output [[buffer(3)]],
    constant StdBiasScaleParams& params [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint b = gid.y;
    if (h >= params.hidden || b >= params.batch) return;
    uint idx = b * params.hidden + h;
    output[idx] = (input[idx] - bias[h]) * scale[h];
}

// Elementwise in-place scalar clamp. Both min and max are scalar f32
// values supplied via a 2-element params buffer. The convention:
//   out[i] = clamp(in[i], min, max)
// Setting min = -FLT_MAX or max = FLT_MAX makes that side a no-op,
// matching the peer's get_scalar default for the gemma4v
// Gemma4ClippableLinear.
//
// Caller dispatches once per clamp (input or output side); we don't
// fuse the matmul-and-clamps because the Gemma4ClippableLinear
// composes from existing primitives (clip + matmul + clip) and the
// clamp itself is bandwidth-bound (one pass through the output).
struct ClipInplaceParams {
    float min_val;
    float max_val;
    uint  n_elements;
    uint  _pad; // align to 16 bytes for Metal
};

kernel void vit_clip_inplace_f32(
    device const float* input  [[buffer(0)]],
    device       float* output [[buffer(1)]],
    constant ClipInplaceParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.n_elements) return;
    float x = input[gid];
    x = max(x, params.min_val);
    x = min(x, params.max_val);
    output[gid] = x;
}

// Erf-form GELU used by multimodal projector heads. The Metal profile
// used by hf2q does not expose erf directly, so this evaluates it with
// a bounded-error f32 approximation before applying
// 0.5*x*(1+erf(x/sqrt(2))). Vision-transformer blocks can still select
// their configured tanh approximation independently.
inline float vit_erf_f32(float x) {
    float z = abs(x);
    float t = 1.0f / (1.0f + 0.5f * z);
    float tau = t * exp(
        -z * z - 1.26551223f + t * (
            1.00002368f + t * (
                0.37409196f + t * (
                    0.09678418f + t * (
                        -0.18628806f + t * (
                            0.27886807f + t * (
                                -1.13520398f + t * (
                                    1.48851587f + t * (
                                        -0.82215223f + t * 0.17087277f
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    );
    float value = 1.0f - tau;
    return x >= 0.0f ? value : -value;
}

kernel void vit_gelu_erf_f32(
    device const float* input  [[buffer(0)]],
    device       float* output [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    output[gid] = 0.5f * input[gid]
        * (1.0f + vit_erf_f32(input[gid] * 0.7071067811865475f));
}

struct VitScoresVSmallParams {
    uint batch;
    uint num_heads;
    uint head_dim;
    uint _pad;
};

// Exact scores@V fallback for short vision sequences. The tensor-core
// dense matmul used for the normal path requires a K tile of at least 32,
// while valid variable-resolution images can contain fewer than 32 patches.
kernel void vit_scores_v_small_f32_f16(
    device const half*  v_t    [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device       float* output [[buffer(2)]],
    constant VitScoresVSmallParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = params.num_heads * params.batch * params.head_dim;
    if (gid >= total) return;
    uint n = gid % params.head_dim;
    uint hm = gid / params.head_dim;
    uint m = hm % params.batch;
    uint h = hm / params.batch;
    float acc = 0.0f;
    uint scores_base = (h * params.batch + m) * params.batch;
    uint v_base = (h * params.head_dim + n) * params.batch;
    for (uint k = 0; k < params.batch; ++k) {
        acc += scores[scores_base + k] * float(v_t[v_base + k]);
    }
    output[gid] = acc;
}

struct VitBoundedAttentionParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    float scale;
};

// Bidirectional attention with online softmax and O(sequence * hidden)
// storage. Q/K/V are head-major F16; accumulation and output are F32.
// Each thread owns one query row, so no quadratic score buffer exists.
kernel void vit_bounded_attention_f16_f32(
    device const half* q [[buffer(0)]],
    device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant VitBoundedAttentionParams& params [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TILE_Q = 32;
    constexpr uint MAX_HEAD_DIM = 256;
    uint head = tgid.x;
    uint query = tgid.y * TILE_Q + tid;
    if (head >= params.num_heads || query >= params.seq_len) return;

    uint q_base = (head * params.seq_len + query) * params.head_dim;
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float acc[MAX_HEAD_DIM];
    for (uint d = 0; d < params.head_dim; ++d) acc[d] = 0.0f;

    for (uint key = 0; key < params.seq_len; ++key) {
        uint kv_base = (head * params.seq_len + key) * params.head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < params.head_dim; ++d) {
            dot += float(q[q_base + d]) * float(k[kv_base + d]);
        }
        float score = dot * params.scale;
        float next_max = max(running_max, score);
        float correction = exp(running_max - next_max);
        float weight = exp(score - next_max);
        running_sum = running_sum * correction + weight;
        for (uint d = 0; d < params.head_dim; ++d) {
            acc[d] = acc[d] * correction + weight * float(v[kv_base + d]);
        }
        running_max = next_max;
    }

    float inv_sum = 1.0f / running_sum;
    for (uint d = 0; d < params.head_dim; ++d) {
        output[q_base + d] = acc[d] * inv_sum;
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct AvgPool2x2GpuParams {
    n_side: u32,
    hidden: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AvgPoolKxKGpuParams {
    n_x: u32,
    n_y: u32,
    k: u32,
    hidden: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StdBiasScaleGpuParams {
    hidden: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClipInplaceGpuParams {
    min_val: f32,
    max_val: f32,
    n_elements: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VitScoresVSmallGpuParams {
    batch: u32,
    num_heads: u32,
    head_dim: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VitBoundedAttentionGpuParams {
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
}

/// View any `Copy + repr(C)` POD as a byte slice. SAFE for `repr(C)`
/// structs containing only primitive fields; the byte representation
/// is stable and exactly `size_of::<T>()` bytes.
fn pod_as_bytes<T: Copy>(p: &T) -> &[u8] {
    // SAFETY: `T: Copy + repr(C)` with primitive fields means the in-memory
    // representation is a contiguous block of `size_of::<T>()` bytes with
    // no uninitialized padding (we use only u32 fields packed naturally).
    unsafe { std::slice::from_raw_parts(p as *const T as *const u8, std::mem::size_of::<T>()) }
}

/// Register the iter-51c custom shaders with the kernel registry.
/// Idempotent — `register_source` overwrites any previous registration
/// for the same name. Caller invokes once per `KernelRegistry`.
pub fn register_vit_custom_shaders(registry: &mut KernelRegistry) {
    registry.register_source("vit_avg_pool_2x2_f32", VIT_CUSTOM_SHADERS_SOURCE);
    registry.register_source("vit_avg_pool_kxk_f32", VIT_CUSTOM_SHADERS_SOURCE);
    registry.register_source("vit_std_bias_scale_f32", VIT_CUSTOM_SHADERS_SOURCE);
    registry.register_source("vit_clip_inplace_f32", VIT_CUSTOM_SHADERS_SOURCE);
    registry.register_source("vit_gelu_erf_f32", VIT_CUSTOM_SHADERS_SOURCE);
    registry.register_source("vit_scores_v_small_f32_f16", VIT_CUSTOM_SHADERS_SOURCE);
    registry.register_source("vit_bounded_attention_f16_f32", VIT_CUSTOM_SHADERS_SOURCE);
    registry.register_source(VIT_FLASH_ATTN_F16_D72, *VIT_FLASH_ATTN_D72_SOURCE);
}

/// Apply erf-form GELU to an f32 GPU buffer.
pub fn vit_gelu_erf_f32_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
) -> Result<MlxBuffer> {
    if input.dtype() != DType::F32 || input.element_count() == 0 {
        return Err(anyhow!(
            "vit_gelu_erf_f32_gpu: expected non-empty f32 input, got dtype={} elements={}",
            input.dtype(),
            input.element_count()
        ));
    }
    let output = device
        .alloc_buffer(input.byte_len(), DType::F32, input.shape().to_vec())
        .map_err(|e| anyhow!("vit_gelu_erf_f32_gpu: alloc: {e}"))?;
    let pipeline = registry
        .get_pipeline("vit_gelu_erf_f32", device.metal_device())
        .map_err(|e| anyhow!("vit_gelu_erf_f32_gpu: get_pipeline: {e}"))?;
    let n = input.element_count() as u64;
    encoder.encode(
        pipeline,
        &[(0, input), (1, &output)],
        MTLSize::new(n, 1, 1),
        MTLSize::new(n.min(256), 1, 1),
    );
    Ok(output)
}

/// GPU 2×2 spatial avg-pool on a `[N_side, N_side, hidden]` row-major
/// tensor. Output shape `[(N_side/2)², hidden]`.
///
/// For Gemma 4 ViT: `[14, 14, 1152]` → `[49, 1152]` post-blocks pooler.
///
/// Caller registers `register_vit_custom_shaders(&mut registry)` first.
///
/// # Errors
///
/// - `n_side == 0` or `n_side % 2 != 0`
/// - `hidden == 0`
/// - propagated from kernel pipeline compile failures
pub fn vit_avg_pool_2x2_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    n_side: u32,
    hidden: u32,
) -> Result<MlxBuffer> {
    if n_side == 0 || n_side % 2 != 0 {
        return Err(anyhow!(
            "vit_avg_pool_2x2_gpu: n_side ({}) must be positive and even",
            n_side
        ));
    }
    if hidden == 0 {
        return Err(anyhow!("vit_avg_pool_2x2_gpu: hidden must be > 0"));
    }
    let out_side = n_side / 2;
    let out_n_patches = (out_side as usize) * (out_side as usize);
    let out_bytes = out_n_patches * (hidden as usize) * 4;
    let output = device
        .alloc_buffer(
            out_bytes,
            DType::F32,
            vec![out_side as usize, out_side as usize, hidden as usize],
        )
        .map_err(|e| anyhow!("alloc avg_pool output: {e}"))?;

    let pipeline = registry
        .get_pipeline("vit_avg_pool_2x2_f32", device.metal_device())
        .map_err(|e| anyhow!("vit_avg_pool_2x2_gpu: get_pipeline: {e}"))?;

    let params = AvgPool2x2GpuParams { n_side, hidden };
    let bytes = pod_as_bytes(&params);
    let grid = MTLSize::new(hidden as u64, out_side as u64, out_side as u64);
    // Threadgroup sized to fit the inner-most (hidden) dim into reasonable
    // chunks; clamp components to 1 in axes not needing parallelism.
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

/// GPU parameterized k×k spatial avg-pool on a rectangular
/// `[n_y, n_x, hidden]` row-major tensor. Output shape:
/// `[n_y/k, n_x/k, hidden]`.
///
/// Generalizes `vit_avg_pool_2x2_gpu` to:
///   - rectangular grids (`n_x` ≠ `n_y`),
///   - arbitrary kernel size `k` (must divide both `n_x` and `n_y`).
///
/// gemma4v call: pass `(n_x = n_patches_x, n_y = n_patches_y, k =
/// n_merge = 3)` per the peer's gemma4v hparams.
///
/// # Byte-stable wrt the 2×2 path
///
/// For `(n_x = n_y = N, k = 2)` the kxk shader's accumulate-and-divide
/// path produces values byte-identical to the dedicated 2×2 shader's
/// `(a + b + c + d) * 0.25` (4 floats summed in the same order, divided
/// by 4.0). The SigLIP-49 path keeps using `vit_avg_pool_2x2_gpu` so
/// no regression risk; the kxk path is opt-in for gemma4v + future archs.
///
/// Caller registers `register_vit_custom_shaders(&mut registry)` first.
///
/// # Errors
///
/// - `n_x == 0` or `n_y == 0` or `k == 0`
/// - `n_x % k != 0` or `n_y % k != 0` (input must be exactly tileable;
///   the peer's 2-D pool with stride==kernel and pad==0 has the
///   same tiling assumption — fractional-tile output isn't well-defined)
/// - `hidden == 0`
/// - propagated from kernel pipeline compile failures
#[allow(clippy::too_many_arguments)]
pub fn vit_avg_pool_kxk_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    n_x: u32,
    n_y: u32,
    k: u32,
    hidden: u32,
) -> Result<MlxBuffer> {
    if n_x == 0 || n_y == 0 || k == 0 {
        return Err(anyhow!(
            "vit_avg_pool_kxk_gpu: n_x ({n_x}), n_y ({n_y}), k ({k}) must all be > 0"
        ));
    }
    if hidden == 0 {
        return Err(anyhow!("vit_avg_pool_kxk_gpu: hidden must be > 0"));
    }
    if n_x % k != 0 || n_y % k != 0 {
        return Err(anyhow!(
            "vit_avg_pool_kxk_gpu: n_x ({n_x}) and n_y ({n_y}) must both be multiples of k ({k})"
        ));
    }
    let out_x = n_x / k;
    let out_y = n_y / k;
    let out_n = (out_x as usize) * (out_y as usize);
    let out_bytes = out_n * (hidden as usize) * 4;
    let output = device
        .alloc_buffer(
            out_bytes,
            DType::F32,
            vec![out_y as usize, out_x as usize, hidden as usize],
        )
        .map_err(|e| anyhow!("alloc avg_pool_kxk output: {e}"))?;

    let pipeline = registry
        .get_pipeline("vit_avg_pool_kxk_f32", device.metal_device())
        .map_err(|e| anyhow!("vit_avg_pool_kxk_gpu: get_pipeline: {e}"))?;

    let params = AvgPoolKxKGpuParams {
        n_x,
        n_y,
        k,
        hidden,
    };
    let bytes = pod_as_bytes(&params);
    let grid = MTLSize::new(hidden as u64, out_x as u64, out_y as u64);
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

/// GPU thin wrapper for the gemma4v 3×3 avg-pool. Routes through
/// `vit_avg_pool_kxk_gpu` with `k = 3` per the gemma4v `n_merge`
/// reference value.
///
/// `n_x` / `n_y` come from `Gemma4vPreprocessed.n_x` / `.n_y` — the
/// variable patch grid produced by `preprocess_gemma4v`. Both must be
/// multiples of 3 (callers reading the preprocessor output already
/// satisfy this; the inner check is for symmetry with the 2×2 wrapper).
pub fn gemma4v_avg_pool_3x3_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    n_x: u32,
    n_y: u32,
    hidden: u32,
) -> Result<MlxBuffer> {
    vit_avg_pool_kxk_gpu(encoder, registry, device, input, n_x, n_y, 3, hidden)
}

/// GPU elementwise scalar clamp: `out[i] = clamp(in[i], min_val, max_val)`.
///
/// Building block for Gemma4ClippableLinear.
/// Pass `min_val = f32::NEG_INFINITY` (or `f32::MIN`) for "no min" and
/// `max_val = f32::INFINITY` (or `f32::MAX`) for "no max" to match
/// the peer's `FLT_MAX/-FLT_MAX` defaults.
///
/// Allocates a fresh `[n_elements]` output buffer; the input is
/// untouched (despite the name "_inplace" in the Metal kernel — the
/// kernel reads from `input` and writes to `output`, which can be the
/// same buffer if the caller wants in-place behavior, but our Rust
/// dispatch always allocates a fresh output for clarity).
///
/// Caller registers `register_vit_custom_shaders(&mut registry)` first.
///
/// # Errors
///
/// - `n_elements == 0`
/// - `min_val > max_val` (would produce undefined output)
/// - propagated from kernel pipeline compile failures
pub fn vit_clip_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    n_elements: u32,
    min_val: f32,
    max_val: f32,
) -> Result<MlxBuffer> {
    if n_elements == 0 {
        return Err(anyhow!("vit_clip_gpu: n_elements must be > 0"));
    }
    if min_val.is_nan() || max_val.is_nan() {
        return Err(anyhow!(
            "vit_clip_gpu: NaN clamp bounds (min={min_val}, max={max_val}) — \
             would silently corrupt all elements"
        ));
    }
    if min_val > max_val {
        return Err(anyhow!(
            "vit_clip_gpu: min_val ({min_val}) > max_val ({max_val}) is undefined"
        ));
    }
    let out_bytes = (n_elements as usize) * 4;
    let output = device
        .alloc_buffer(out_bytes, DType::F32, vec![n_elements as usize])
        .map_err(|e| anyhow!("alloc clip output: {e}"))?;

    let pipeline = registry
        .get_pipeline("vit_clip_inplace_f32", device.metal_device())
        .map_err(|e| anyhow!("vit_clip_gpu: get_pipeline: {e}"))?;

    let params = ClipInplaceGpuParams {
        min_val,
        max_val,
        n_elements,
        _pad: 0,
    };
    let bytes = pod_as_bytes(&params);
    let grid = MTLSize::new(n_elements as u64, 1, 1);
    let tg_x = std::cmp::min(256, n_elements as u64);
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

/// GPU per-channel std-normalization: `out[b, h] = (in[b, h] - bias[h]) * scale[h]`.
///
/// `input` shape `[batch, hidden]` F32, `bias`/`scale` each `[hidden]` F32.
/// Returns a fresh F32 `[batch, hidden]` output buffer.
///
/// Used by Gemma 4 ViT's `(cur - std_bias) * std_scale` pre-projector
/// step. `std_bias` and `std_scale` are loaded from `v.std_bias`,
/// `v.std_scale` mmproj tensors.
///
/// Caller registers `register_vit_custom_shaders(&mut registry)` first.
///
/// # Errors
///
/// - `batch == 0` or `hidden == 0`
/// - propagated from kernel pipeline compile failures
pub fn vit_std_bias_scale_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    bias: &MlxBuffer,
    scale: &MlxBuffer,
    batch: u32,
    hidden: u32,
) -> Result<MlxBuffer> {
    if batch == 0 || hidden == 0 {
        return Err(anyhow!(
            "vit_std_bias_scale_gpu: batch ({}) and hidden ({}) must be > 0",
            batch,
            hidden
        ));
    }
    let total = (batch as usize) * (hidden as usize);
    let output = device
        .alloc_buffer(total * 4, DType::F32, vec![batch as usize, hidden as usize])
        .map_err(|e| anyhow!("alloc std_bias_scale output: {e}"))?;

    let pipeline = registry
        .get_pipeline("vit_std_bias_scale_f32", device.metal_device())
        .map_err(|e| anyhow!("vit_std_bias_scale_gpu: get_pipeline: {e}"))?;

    let params = StdBiasScaleGpuParams { hidden, batch };
    let bytes = pod_as_bytes(&params);
    let grid = MTLSize::new(hidden as u64, batch as u64, 1);
    let tg = MTLSize::new(std::cmp::min(64, hidden as u64), 1, 1);
    encoder.encode_with_args(
        pipeline,
        &[
            (0, KernelArg::Buffer(input)),
            (1, KernelArg::Buffer(bias)),
            (2, KernelArg::Buffer(scale)),
            (3, KernelArg::Buffer(&output)),
            (4, KernelArg::Bytes(bytes)),
        ],
        grid,
        tg,
    );
    Ok(output)
}

/// In-place GPU scalar multiply: `buf[i] *= scalar` across every element.
///
/// Wraps `mlx_native::ops::elementwise::scalar_mul_f32` with input ==
/// output, exploiting the kernel's per-thread read-then-write pattern
/// (no aliasing issue — each thread touches one element).
///
/// Used by the post-blocks pipeline's `scale_in_place(√n_embd)` step
/// (the `sqrt(n_embd)` scale in the peer's gemma4v graph).
///
/// # Errors
///
/// - `n_elements == 0`
/// - propagated from `scalar_mul_f32`
pub fn vit_scale_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    buf: &MlxBuffer,
    n_elements: u32,
    scalar: f32,
) -> Result<()> {
    if n_elements == 0 {
        return Err(anyhow!("vit_scale_gpu: n_elements must be > 0"));
    }
    scalar_mul_f32(
        encoder,
        registry,
        device.metal_device(),
        buf,
        buf,
        n_elements as usize,
        scalar,
    )
    .context("vit_scale_gpu: scalar_mul_f32")
}

/// Chain `apply_vit_block_forward_gpu` across all `cfg.num_hidden_layers`
/// blocks. Input + output shape: F32 `[batch, hidden]` on device.
///
/// This is the heavy compute portion of the ViT (~81 GFLOP across 27
/// blocks for Gemma 4). The post-blocks pipeline (avg_pool, scale,
/// std_bias_scale, projector, final rms_norm) lands in iter 51b once
/// the missing GPU primitives are added.
///
/// Caller registers `softmax::register` + `sigmoid_mul::register`
/// before dispatch.
pub fn apply_vit_blocks_loop_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weights: &super::mmproj_weights::LoadedMmprojWeights,
    cfg: &super::mmproj::MmprojConfig,
    input: &MlxBuffer,
    batch: u32,
    scale: f32,
) -> Result<MlxBuffer> {
    // Run block 0 with the input as residual stream.
    let mut hidden_states = apply_vit_block_forward_gpu(
        encoder, registry, device, weights, cfg, 0, input, batch, scale,
    )?;
    encoder.memory_barrier();
    // Chain remaining blocks; each block_idx's output becomes next's input.
    for block_idx in 1..(cfg.num_hidden_layers as usize) {
        hidden_states = apply_vit_block_forward_gpu(
            encoder,
            registry,
            device,
            weights,
            cfg,
            block_idx,
            &hidden_states,
            batch,
            scale,
        )?;
        encoder.memory_barrier();
    }
    Ok(hidden_states)
}

/// Full GPU ViT forward: pixel tensor → projected multimodal embeddings.
///
/// Pipeline (matches the peer's gemma4v graph):
///   1. CPU `patch_embed_from_mmproj_weights(pixels, weights, cfg)` →
///      `[num_patches, hidden]` F32 (one-time per image; dominated by
///      the 27-block GPU compute that follows).
///   2. Upload to GPU as input to the blocks loop.
///   3. `apply_vit_blocks_loop_gpu` × 27 blocks → `[num_patches, hidden]`.
///   4. `vit_avg_pool_2x2_gpu` → `[(num_patches/4), hidden]`. For Gemma 4:
///      `[14, 14, 1152] → [49, 1152]`.
///   5. `vit_scale_gpu(√n_embd)` — Gemma 4V's `ggml_scale(cur, sqrtf(n_embd))`.
///   6. `vit_std_bias_scale_gpu(v.std_bias, v.std_scale)` — pre-projector norm.
///   7. `vit_linear_gpu(mm.0.weight)` → `[(num_patches/4), text_hidden]`. For
///      Gemma 4: `[49, 2816]`.
///   8. `vit_rms_norm_gpu(ones, eps)` — final no-gain RMSNorm
///      (`ggml_rms_norm` with no weight param).
///
/// Returns the final `[(num_patches/4), text_hidden]` F32 buffer on
/// device. Caller reads back via `MlxBuffer::as_slice::<f32>()` for
/// downstream embedding injection into the chat prompt.
///
/// `scale` matches `vit_attention_gpu` — pass `1.0` for Gemma 4V (per
/// the peer), `1/sqrt(head_dim)` for standard ViT.
///
/// Caller registers shaders before dispatch:
/// ```
/// mlx_native::ops::softmax::register(&mut registry);
/// mlx_native::ops::sigmoid_mul::register(&mut registry);
/// register_vit_custom_shaders(&mut registry);
/// ```
///
/// # Errors
///
/// Propagated from any sub-stage. The `weights` arg's per-tensor
/// access (`weights.get`, `weights.mm_0_weight`) returns errors for
/// missing tensors.
///
/// # Cost
///
/// Gemma 4 ViT (27 blocks, [14×14, 1152] → [49, 2816]): ~57 ms for
/// the 27-block compute on M5 Max + a few ms for the post-blocks
/// pipeline. Total well under 100 ms. CPU patch_embed at the start
/// is ~5–15 ms for a 224×224 image. End-to-end < 150 ms per image.
pub fn apply_vit_full_forward_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weights: &super::mmproj_weights::LoadedMmprojWeights,
    cfg: &super::mmproj::MmprojConfig,
    pixel_values: &[f32],
    scale: f32,
) -> Result<MlxBuffer> {
    use super::vit::patch_embed_forward as patch_embed_cpu;

    let hidden = cfg.hidden_size;
    let num_patches_side = cfg.num_patches_side;
    let n_patches = (num_patches_side as u32) * (num_patches_side as u32);

    // --- Stage 1: CPU patch_embed ---
    // W59 ADR-005 Phase 2c iter-128: patch_embd is F16 in GGUF storage
    // for gemma4v mmprojs (and legacy F32 for some SigLIP-49 producers);
    // `LoadedMmprojWeights::tensor_as_f32_owned` widens F16→F32 once
    // for the CPU patch_embed reference. The cost is one ~3.5 MB
    // alloc + per-element widen per image — negligible vs the 5–15 ms
    // CPU patch_embed dominating this stage. The gemma4v-native
    // production path uses `gemma4v_patch_embed_gpu` (a `vit_linear_gpu`
    // wrapper) which dispatches the F16 tensor-core kernel directly
    // without any CPU detour.
    let patch_embd_buf = weights
        .patch_embd_weight()
        .map_err(|e| anyhow!("apply_vit_full_forward_gpu: {e}"))?;
    let patch_embd_f32_owned = weights
        .tensor_as_f32_owned(patch_embd_buf)
        .context("apply_vit_full_forward_gpu: patch_embd → f32 widen")?;
    let patch_bias_f32_owned: Option<Vec<f32>> = weights
        .get("v.patch_embd.bias")
        .and_then(|b| weights.tensor_as_f32_owned(b).ok());
    let patch_embeds_cpu = patch_embed_cpu(
        pixel_values,
        &patch_embd_f32_owned,
        patch_bias_f32_owned.as_deref(),
        cfg.image_size,
        cfg.patch_size,
        hidden,
    )
    .context("apply_vit_full_forward_gpu: cpu patch_embed")?;

    // --- Stage 2: Upload to GPU ---
    let n_hidden = (n_patches as usize) * (hidden as usize);
    let input_gpu = device
        .alloc_buffer(
            n_hidden * 4,
            DType::F32,
            vec![n_patches as usize, hidden as usize],
        )
        .map_err(|e| anyhow!("alloc input_gpu: {e}"))?;
    {
        // SAFETY: just-allocated f32 buffer; copy-in is single-threaded
        // and Apple unified memory makes this byte-equivalent to a CPU
        // memcpy that's later read by the GPU.
        let dst: &mut [f32] = unsafe {
            std::slice::from_raw_parts_mut(input_gpu.contents_ptr() as *mut f32, n_hidden)
        };
        dst.copy_from_slice(&patch_embeds_cpu);
    }

    // --- Stage 3: 27-block transformer loop ---
    let after_blocks = apply_vit_blocks_loop_gpu(
        encoder, registry, device, weights, cfg, &input_gpu, n_patches, scale,
    )?;
    encoder.memory_barrier();

    // --- Stage 4: avg-pool 2x2 ---
    let pooled = vit_avg_pool_2x2_gpu(
        encoder,
        registry,
        device,
        &after_blocks,
        num_patches_side as u32,
        hidden,
    )?;
    encoder.memory_barrier();

    // --- Stage 5: scale by sqrt(n_embd) ---
    let pooled_n_patches = ((num_patches_side / 2) * (num_patches_side / 2)) as usize;
    let pooled_total = pooled_n_patches * (hidden as usize);
    vit_scale_gpu(
        encoder,
        registry,
        device,
        &pooled,
        pooled_total as u32,
        (hidden as f32).sqrt(),
    )?;
    encoder.memory_barrier();

    // --- Stage 6: std_bias / std_scale normalization ---
    let std_bias = weights
        .get("v.std_bias")
        .ok_or_else(|| anyhow!("apply_vit_full_forward_gpu: missing v.std_bias"))?;
    let std_scale = weights
        .get("v.std_scale")
        .ok_or_else(|| anyhow!("apply_vit_full_forward_gpu: missing v.std_scale"))?;
    let normed = vit_std_bias_scale_gpu(
        encoder,
        registry,
        device,
        &pooled,
        std_bias,
        std_scale,
        pooled_n_patches as u32,
        hidden,
    )?;
    encoder.memory_barrier();

    // --- Stage 7: mm.0 projector ---
    // W59 iter-128: derive `text_hidden` from `element_count()` not
    // from `as_slice::<f32>()`, since mm.0.weight may now be F16 in
    // the buffer (gemma4v's `mm.input_projection.weight` is F16; the
    // legacy SigLIP `mm.0.weight` is F32). Both report the same
    // `element_count()`, so the dimension math is dtype-agnostic.
    // The matmul itself flows through `vit_linear_gpu` which branches
    // on the buffer dtype.
    let mm0 = weights
        .mm_0_weight()
        .map_err(|e| anyhow!("apply_vit_full_forward_gpu: mm.0.weight: {e}"))?;
    let text_hidden = (mm0.element_count() / (hidden as usize)) as u32;
    let projected = vit_linear_gpu(
        encoder,
        registry,
        device,
        &normed,
        mm0,
        pooled_n_patches as u32,
        hidden,
        text_hidden,
    )?;
    encoder.memory_barrier();

    // --- Stage 8: final no-gain RMSNorm ---
    // Allocate a [text_hidden] all-ones gain vector once.
    let ones = device
        .alloc_buffer(
            (text_hidden as usize) * 4,
            DType::F32,
            vec![text_hidden as usize],
        )
        .map_err(|e| anyhow!("alloc ones: {e}"))?;
    {
        // SAFETY: just-allocated f32 buffer.
        let s: &mut [f32] = unsafe {
            std::slice::from_raw_parts_mut(ones.contents_ptr() as *mut f32, text_hidden as usize)
        };
        for v in s.iter_mut() {
            *v = 1.0;
        }
    }
    let final_out = vit_rms_norm_gpu(
        encoder,
        registry,
        device,
        &projected,
        &ones,
        pooled_n_patches as u32,
        text_hidden,
        cfg.layer_norm_eps,
    )?;
    Ok(final_out)
}

/// One-shot ViT GPU forward for server-startup self-test. Runs a synthetic
/// image through the same architecture dispatcher used by real requests,
/// validating preprocessing shape, the complete family-specific graph, and
/// finite output against the loaded projector weights.
///
/// **Does NOT amortize kernel-compile cost across user requests.** The
/// `KernelRegistry` here is throwaway; user-request `compute_vision_
/// embeddings_gpu` invocations each build their own registry and
/// re-compile pipelines. Genuine kernel-compile amortization requires
/// hoisting a long-lived `KernelRegistry` onto `AppState` behind
/// `Arc<Mutex<>>` and threading it through every multimodal call —
/// that's a larger refactor (ADR-005 Phase 2c follow-up).
///
/// Total cost: one full forward (~1.3s on M5 Max for Gemma 4 ViT
/// including the CPU patch_embed) at boot. Catches wiring bugs that
/// would otherwise hit the first multimodal user.
///
/// Caller invokes once per `LoadedMmprojWeights`. Returns `Ok(())` only when
/// the request graph returns a non-empty, entirely finite embedding.
///
/// # Errors
///
/// Propagated from any sub-stage. Serve startup treats failure as fatal so a
/// server never advertises a projector whose production request graph failed.
pub fn warmup_vit_gpu(
    weights: &super::mmproj_weights::LoadedMmprojWeights,
    cfg: &super::mmproj::MmprojConfig,
    arch: super::mmproj::ArchProfile,
    expected_text_hidden: usize,
) -> Result<()> {
    anyhow::ensure!(
        expected_text_hidden > 0,
        "warmup_vit_gpu expected text hidden width must be positive"
    );
    let head_dim = cfg
        .hidden_size
        .checked_div(cfg.num_attention_heads)
        .filter(|value| *value > 0)
        .ok_or_else(|| anyhow!("warmup_vit_gpu attention shape is invalid"))?;
    let input = match arch {
        super::mmproj::ArchProfile::Qwen3VlSiglip => {
            let merge = cfg.spatial_merge_size.ok_or_else(|| {
                anyhow!("warmup_vit_gpu Qwen vision config is missing spatial_merge_size")
            })?;
            let edge = cfg
                .patch_size
                .checked_mul(merge)
                .filter(|v| *v > 0)
                .ok_or_else(|| {
                    anyhow!("warmup_vit_gpu Qwen vision patch/merge stride is invalid")
                })?;
            VisionInput::Siglip49(super::PreprocessedImage {
                pixel_values: vec![0.01f32; 3 * edge as usize * edge as usize],
                target_size: cfg.image_size,
                pixel_w: Some(edge),
                pixel_h: Some(edge),
                source_label: "startup-warmup".to_owned(),
            })
        }
        super::mmproj::ArchProfile::Gemma4Siglip => {
            let patch_values = 3usize
                .checked_mul(cfg.patch_size as usize)
                .and_then(|value| value.checked_mul(cfg.patch_size as usize))
                .ok_or_else(|| anyhow!("warmup_vit_gpu Gemma patch shape overflow"))?;
            let mut pos_x = Vec::with_capacity(9);
            let mut pos_y = Vec::with_capacity(9);
            for y in 0..3u32 {
                for x in 0..3u32 {
                    pos_x.push(x);
                    pos_y.push(y);
                }
            }
            VisionInput::Gemma4v(Gemma4vPreprocessedImage {
                patches: vec![0.01f32; 9 * patch_values],
                pos_x,
                pos_y,
                n_x: 3,
                n_y: 3,
                source_label: "startup-warmup".to_owned(),
            })
        }
        super::mmproj::ArchProfile::ClipClassic => {
            let edge = cfg.image_size;
            VisionInput::Siglip49(super::PreprocessedImage {
                pixel_values: vec![0.01f32; 3 * edge as usize * edge as usize],
                target_size: edge,
                pixel_w: None,
                pixel_h: None,
                source_label: "startup-warmup".to_owned(),
            })
        }
        super::mmproj::ArchProfile::Unknown => {
            return Err(anyhow!(
                "warmup_vit_gpu cannot run an unknown vision profile"
            ));
        }
    };
    let output = compute_vision_embeddings_gpu_dispatch(
        &[input],
        arch,
        weights,
        cfg,
        1.0 / (head_dim as f32).sqrt(),
    )
    .map_err(|e| anyhow!("warmup_vit_gpu production vision forward: {e:#}"))?;
    let first = output
        .first()
        .filter(|values| !values.is_empty())
        .ok_or_else(|| {
            anyhow!("warmup_vit_gpu production vision forward returned no embeddings")
        })?;
    if first.iter().any(|value| !value.is_finite()) {
        return Err(anyhow!(
            "warmup_vit_gpu production vision forward returned non-finite embeddings"
        ));
    }
    anyhow::ensure!(
        first.len() % expected_text_hidden == 0,
        "warmup_vit_gpu output length {} is not divisible by bound text hidden width {}",
        first.len(),
        expected_text_hidden
    );
    Ok(())
}

/// Run `apply_vit_full_forward_gpu` for each `PreprocessedImage`, read
/// back to CPU. Caller-friendly handler-side wrapper.
///
/// Returns one `Vec<f32>` per image, each of shape
/// `[(num_patches/4) × text_hidden]` row-major (e.g. `[49, 2816]` for
/// Gemma 4). Order matches the input slice.
///
/// Internally creates a fresh `GraphExecutor` + `KernelRegistry`,
/// registers all ViT shaders, runs each image through a separate
/// `GraphSession::finish()` (one GPU sync per image — keeps the
/// per-image readback hot path simple). For batched-image requests,
/// a future iter can amortize by running all images in a single
/// session before reading any back.
///
/// `scale` is the attention scale (`1.0` for Gemma 4V; `1/sqrt(head_dim)`
/// for standard ViT). Per the iter-50 finding, the GPU output uses BF16
/// attention internally — production-correct, but element-wise CPU
/// reference comparison is misleading.
///
/// # Errors
///
/// Propagated from any sub-stage (shape mismatch, missing tensors).
pub fn compute_vision_embeddings_gpu(
    images: &[super::PreprocessedImage],
    mmproj_weights: &super::mmproj_weights::LoadedMmprojWeights,
    mmproj_cfg: &super::mmproj::MmprojConfig,
    scale: f32,
) -> Result<Vec<Vec<f32>>> {
    use mlx_native::{GraphExecutor, MlxDevice};

    let mut out = Vec::with_capacity(images.len());
    for (idx, img) in images.iter().enumerate() {
        let executor =
            GraphExecutor::new(MlxDevice::new().map_err(|e| {
                anyhow!("compute_vision_embeddings_gpu image {}: device: {e}", idx)
            })?);
        let mut session = executor
            .begin()
            .map_err(|e| anyhow!("compute_vision_embeddings_gpu image {}: begin: {e}", idx))?;
        let mut registry = KernelRegistry::new();
        mlx_native::ops::softmax::register(&mut registry);
        mlx_native::ops::sigmoid_mul::register(&mut registry);
        register_vit_custom_shaders(&mut registry);
        // SAFETY: executor outlives session via the loop scope.
        let device_ref: *const MlxDevice = executor.device() as *const _;
        let device: &MlxDevice = unsafe { &*device_ref };

        let buf = apply_vit_full_forward_gpu(
            session.encoder_mut(),
            &mut registry,
            device,
            mmproj_weights,
            mmproj_cfg,
            &img.pixel_values,
            scale,
        )
        .map_err(|e| anyhow!("compute_vision_embeddings_gpu image {}: forward: {e}", idx))?;
        session
            .finish()
            .map_err(|e| anyhow!("compute_vision_embeddings_gpu image {}: finish: {e}", idx))?;

        // Read back to CPU. Shape is [(N_side/2)², text_hidden].
        let n_patches_out =
            ((mmproj_cfg.num_patches_side / 2) * (mmproj_cfg.num_patches_side / 2)) as usize;
        // W59 iter-128: `element_count()` is dtype-agnostic; mm.0
        // may be F32 (SigLIP-49 producers) or F16 (gemma4v's
        // mm.input_projection — though that path uses the gemma4v
        // sibling `compute_vision_embeddings_gpu_gemma4v`, not this
        // SigLIP-49 entry point).
        let mm0 = mmproj_weights
            .mm_0_weight()
            .map_err(|e| anyhow!("mm.0: {e}"))?;
        let text_hidden = mm0.element_count() / (mmproj_cfg.hidden_size as usize);
        let total = n_patches_out * text_hidden;
        let slice: &[f32] = buf
            .as_slice::<f32>()
            .map_err(|e| anyhow!("readback: {e}"))?;
        if slice.len() != total {
            return Err(anyhow!(
                "compute_vision_embeddings_gpu image {}: readback len {} != expected {}",
                idx,
                slice.len(),
                total
            ));
        }
        out.push(slice.to_vec());
    }
    Ok(out)
}

/// Variable-resolution gemma4v preprocessed image carrier.
///
/// Sibling to `PreprocessedImage` (which is square-fixed-size for the
/// SigLIP-49 path). This struct carries the patch tensor + per-patch
/// position arrays produced by `preprocess_gemma4v`, plus a debug
/// label for tracing. The `compute_vision_embeddings_gpu_gemma4v`
/// entry point consumes a slice of these.
///
/// `n_x` / `n_y` MUST satisfy `n_x % 3 == 0 && n_y % 3 == 0`
/// (`gemma4v_apply_full_forward_gpu` enforces this; the preprocessor
/// already produces multiple-of-3 grids).
#[derive(Debug, Clone)]
pub struct Gemma4vPreprocessedImage {
    pub patches: Vec<f32>,
    pub pos_x: Vec<u32>,
    pub pos_y: Vec<u32>,
    pub n_x: u32,
    pub n_y: u32,
    pub source_label: String,
}

/// Variable-resolution gemma4v end-to-end GPU forward over a slice of
/// preprocessed images. Sibling to `compute_vision_embeddings_gpu` for
/// the SigLIP-49 path.
///
/// Returns one `Vec<f32>` per image, each `[N_post_pool * text_hidden]`
/// row-major. `N_post_pool = (n_x/3) * (n_y/3)` so the output length
/// varies per image (252-280 input patches → 28-31 post-pool tokens).
///
/// Internally uses the same per-image fresh-session pattern as the
/// SigLIP-49 path (one `GraphSession::finish()` per image).
///
/// # Errors
///
/// Propagated from `gemma4v_apply_full_forward_gpu` (shape mismatch,
/// missing tensors).
pub fn compute_vision_embeddings_gpu_gemma4v(
    images: &[Gemma4vPreprocessedImage],
    mmproj_weights: &super::mmproj_weights::LoadedMmprojWeights,
    mmproj_cfg: &super::mmproj::MmprojConfig,
) -> Result<Vec<Vec<f32>>> {
    use mlx_native::{GraphExecutor, MlxDevice};

    // ADR-005 iter 124: the dump probe runs inside the per-image scope
    // below. Resolve the dump dir once here so we fail loud (e.g. EACCES)
    // BEFORE running the forward, not after spending GPU cycles. Returns
    // `None` when `HF2Q_VIT_DUMP` is unset → zero overhead default path.
    let dump_dir = super::vit_dump::resolve_dump_dir()?;

    let mut out = Vec::with_capacity(images.len());
    for (idx, img) in images.iter().enumerate() {
        let executor = GraphExecutor::new(MlxDevice::new().map_err(|e| {
            anyhow!(
                "compute_vision_embeddings_gpu_gemma4v image {}: device: {e}",
                idx
            )
        })?);
        let mut session = executor.begin().map_err(|e| {
            anyhow!(
                "compute_vision_embeddings_gpu_gemma4v image {}: begin: {e}",
                idx
            )
        })?;
        let mut registry = KernelRegistry::new();
        mlx_native::ops::softmax::register(&mut registry);
        mlx_native::ops::sigmoid_mul::register(&mut registry);
        register_vit_custom_shaders(&mut registry);
        // SAFETY: executor outlives session via the loop scope.
        let device_ref: *const MlxDevice = executor.device() as *const _;
        let device: &MlxDevice = unsafe { &*device_ref };

        // ADR-005 iter 124: when the dump probe is armed, run the forward
        // inside a `with_dump_collector` scope so intermediate buffers
        // are stashed via thread-local. We cannot read GPU buffers
        // mid-forward (encoder still recording); collection happens
        // in-flight, write-out happens after `session.finish()`.
        let (buf, collected) = if dump_dir.is_some() {
            super::vit_dump::with_dump_collector(|| {
                gemma4v_apply_full_forward_gpu(
                    session.encoder_mut(),
                    &mut registry,
                    device,
                    mmproj_weights,
                    mmproj_cfg,
                    &img.patches,
                    &img.pos_x,
                    &img.pos_y,
                    img.n_x,
                    img.n_y,
                )
                .map_err(|e| {
                    anyhow!(
                        "compute_vision_embeddings_gpu_gemma4v image {}: forward: {e}",
                        idx
                    )
                })
            })?
        } else {
            let b = gemma4v_apply_full_forward_gpu(
                session.encoder_mut(),
                &mut registry,
                device,
                mmproj_weights,
                mmproj_cfg,
                &img.patches,
                &img.pos_x,
                &img.pos_y,
                img.n_x,
                img.n_y,
            )
            .map_err(|e| {
                anyhow!(
                    "compute_vision_embeddings_gpu_gemma4v image {}: forward: {e}",
                    idx
                )
            })?;
            (b, Vec::new())
        };
        session.finish().map_err(|e| {
            anyhow!(
                "compute_vision_embeddings_gpu_gemma4v image {}: finish: {e}",
                idx
            )
        })?;

        // After GPU finish: shared-memory buffers are safe to read on
        // CPU. Write each collected stage to the dump dir. CPU mirrors
        // (00_pre_patchify, 00_post_patchify) are drained from a
        // parallel thread-local.
        if let Some(ref dir) = dump_dir {
            let img_dir = if images.len() > 1 {
                dir.join(format!("image_{}", idx))
            } else {
                dir.clone()
            };
            if !img_dir.exists() {
                std::fs::create_dir_all(&img_dir)
                    .map_err(|e| anyhow!("create dump subdir {}: {e}", img_dir.display()))?;
            }
            for mirror in super::vit_dump::drain_cpu_mirrors() {
                super::vit_dump::write_dump_cpu(&img_dir, &mirror)
                    .map_err(|e| anyhow!("write CPU dump {}: {e}", mirror.name))?;
            }
            for (name, buffer) in &collected {
                super::vit_dump::write_dump_gpu(&img_dir, name, buffer)
                    .map_err(|e| anyhow!("write GPU dump {}: {e}", name))?;
            }
            // ADR-005 iter 130 (W61) — drain the dtype-audit collector
            // and write the metadata-only sidecar JSON. No-op when
            // `HF2Q_VIT_DUMP_DTYPE_AUDIT=1` is unset (drain returns
            // empty Vec). One file per image, listing every audited
            // intermediate's `(name, dtype, shape)`.
            let audit_entries = super::vit_dump::drain_audit_entries();
            if !audit_entries.is_empty() {
                super::vit_dump::write_dtype_audit(&img_dir, &audit_entries)
                    .map_err(|e| anyhow!("write dtype audit JSON: {e}"))?;
            }
        }

        let pooled_n = ((img.n_x / 3) as usize) * ((img.n_y / 3) as usize);
        // W59 iter-128: dtype-agnostic shape inference. gemma4v's
        // `mm.input_projection.weight` is F16; pre-iter-128 the loader
        // dequantized it to F32. Iter-128 keeps it native — the matmul
        // dispatch at the gemma4v block path branches on the buffer's
        // dtype, but for a length-only derivation `element_count()`
        // works identically for F16 and F32.
        let mm0 = mmproj_weights
            .mm_0_weight()
            .map_err(|e| anyhow!("mm.0: {e}"))?;
        let text_hidden = mm0.element_count() / (mmproj_cfg.hidden_size as usize);
        let total = pooled_n * text_hidden;
        let slice: &[f32] = buf
            .as_slice::<f32>()
            .map_err(|e| anyhow!("readback: {e}"))?;
        if slice.len() != total {
            return Err(anyhow!(
                "compute_vision_embeddings_gpu_gemma4v image {}: readback len {} != expected {} \
                 (pooled_n={}, text_hidden={})",
                idx,
                slice.len(),
                total,
                pooled_n,
                text_hidden
            ));
        }
        out.push(slice.to_vec());
    }
    Ok(out)
}

/// Per-image input variant for `compute_vision_embeddings_gpu_dispatch`.
///
/// `Siglip49(PreprocessedImage)` — square fixed-size pixels for the
/// SigLIP-49 / classic-CLIP path. `Gemma4v(Gemma4vPreprocessedImage)` —
/// variable-resolution patches + 2D pos for gemma4v.
///
/// The handler chooses the variant based on the loaded mmproj's
/// `ArchProfile` at preprocess time (one branch in
/// `process_multimodal_content`); the dispatch function below routes
/// accordingly.
#[derive(Debug, Clone)]
pub enum VisionInput {
    Siglip49(super::PreprocessedImage),
    Gemma4v(Gemma4vPreprocessedImage),
}

/// Arch-profile dispatch over a heterogeneous slice of images.
///
/// Currently splits into two homogeneous batches (all-Siglip49 vs
/// all-Gemma4v) since the underlying GPU paths are distinct compute
/// kernels with different per-image setup. `arch` is the
/// `ArchProfile` detected at mmproj load time and supplied by the
/// caller — we fail loud on a mismatch (e.g. `Gemma4v` input with
/// `ArchProfile::ClipClassic` mmproj) rather than silently routing to
/// the wrong forward.
///
/// Output ordering matches input ordering. `scale` is the SigLIP-49
/// attention scale (ignored for the gemma4v branch which uses
/// scale=1.0 internally per gemma4v.cpp:93).
///
/// # Errors
///
/// - `arch == Unknown`
/// - `arch` doesn't match the variant of any input element
/// - propagated from the underlying compute call
pub fn compute_vision_embeddings_gpu_dispatch(
    inputs: &[VisionInput],
    arch: super::mmproj::ArchProfile,
    mmproj_weights: &super::mmproj_weights::LoadedMmprojWeights,
    mmproj_cfg: &super::mmproj::MmprojConfig,
    scale: f32,
) -> Result<Vec<Vec<f32>>> {
    if !arch.is_supported() {
        return Err(anyhow!(
            "compute_vision_embeddings_gpu_dispatch: arch profile is Unknown — \
             cannot dispatch a vision forward"
        ));
    }
    // Validate every input matches `arch` before running anything.
    for (idx, input) in inputs.iter().enumerate() {
        match (&arch, input) {
            (super::mmproj::ArchProfile::Gemma4Siglip, VisionInput::Gemma4v(_))
            | (super::mmproj::ArchProfile::Gemma4Siglip, VisionInput::Siglip49(_))
            | (super::mmproj::ArchProfile::ClipClassic, VisionInput::Siglip49(_)) => {}
            (super::mmproj::ArchProfile::ClipClassic, VisionInput::Gemma4v(_)) => {
                return Err(anyhow!(
                    "compute_vision_embeddings_gpu_dispatch: input {idx} is Gemma4v \
                     but arch is ClipClassic — preprocessing/arch mismatch"
                ));
            }
            // iter-224 Wedge-4c.1 scaffold: Qwen3-VL preprocessing today
            // produces a square fixed-resolution `Siglip49(_)` payload
            // (Risk R4 in Worker W's plan §F: "ship fixed-resolution;
            // dynamic resolution is Phase 2"). The dispatch step below
            // partitions Qwen3VlSiglip+Siglip49 inputs and delegates to
            // `vit_gpu_qwen3vl::compute_vision_embeddings_gpu_qwen3vl`,
            // which currently returns the 4c.1 scaffold Err. The defense
            // here mirrors the (ClipClassic, Gemma4v) preprocessing-
            // mismatch arm above.
            (super::mmproj::ArchProfile::Qwen3VlSiglip, VisionInput::Siglip49(_)) => {}
            (super::mmproj::ArchProfile::Qwen3VlSiglip, VisionInput::Gemma4v(_)) => {
                return Err(anyhow!(
                    "compute_vision_embeddings_gpu_dispatch: input {idx} is Gemma4v \
                     but arch is Qwen3VlSiglip — preprocessing/arch mismatch (Qwen3-VL \
                     uses square-fixed-resolution Siglip49 preprocessing in Phase 1)"
                ));
            }
            (super::mmproj::ArchProfile::Unknown, _) => unreachable!("guarded above"),
        }
    }

    // Partition inputs by variant while preserving original index so we
    // can re-merge at the end.
    let mut siglip_idx: Vec<usize> = Vec::new();
    let mut siglip_imgs: Vec<super::PreprocessedImage> = Vec::new();
    let mut gemma_idx: Vec<usize> = Vec::new();
    let mut gemma_imgs: Vec<Gemma4vPreprocessedImage> = Vec::new();
    for (idx, input) in inputs.iter().enumerate() {
        match input {
            VisionInput::Siglip49(p) => {
                siglip_idx.push(idx);
                siglip_imgs.push(p.clone());
            }
            VisionInput::Gemma4v(g) => {
                gemma_idx.push(idx);
                gemma_imgs.push(g.clone());
            }
        }
    }

    let mut out: Vec<Option<Vec<f32>>> = (0..inputs.len()).map(|_| None).collect();
    // iter-224 Wedge-4c.5 LANDED: Qwen3VlSiglip routes through
    // `compute_vision_embeddings_gpu_qwen3vl` for the full ViT
    // forward (CPU prelude + per-block transformer + DeepStack heads
    // + main projector + augmented embed concat). The validator
    // accepts the file at `serve --mmproj` startup; this branch is
    // the production path for any image-bearing chat that survives
    // the Wedge-4d preprocess gate at handlers.rs (text-only chat
    // doesn't enter dispatch at all).
    if matches!(arch, super::mmproj::ArchProfile::Qwen3VlSiglip) {
        // Sub-iter 4c.2 closure: `num_position_embeddings` is sourced
        // from the loaded `v.position_embd.weight` tensor's outer
        // (count) axis. ggml stores the table as
        // `(n_embd, count)` column-major (`pos_embd->ne[1] = count`,
        // per `clip.cpp:272-289` `clip_graph::resize_position_embeddings`);
        // hf2q's `mlx_native::gguf::GgufFile` parser at
        // `mod.rs:861` reverses the dim order so the row-major view is
        // `[count, n_embd]` → `shape()[0] = count`. The 4c.1 sentinel
        // `num_position_embeddings = 1` is replaced here per Codex
        // Phase-2b drift-trap closure.
        let num_position_embeddings: u32 = mmproj_weights
            .position_embd_weight()
            .map_err(|e| {
                anyhow!(
                    "compute_vision_embeddings_gpu_dispatch (Qwen3VlSiglip): \
                     v.position_embd.weight required for shape extraction: {e}"
                )
            })?
            .shape()[0] as u32;
        let cfg = super::vit_gpu_qwen3vl::Qwen3VlViTConfig::from_mmproj(
            mmproj_cfg,
            num_position_embeddings,
        )?;
        for (index, input) in inputs.iter().enumerate() {
            let mut projected = super::vit_gpu_qwen3vl::compute_vision_embeddings_gpu_qwen3vl(
                std::slice::from_ref(input),
                mmproj_weights,
                &cfg,
                mmproj_cfg,
            )?;
            let embedding = projected.pop().ok_or_else(|| {
                anyhow!(
                    "compute_vision_embeddings_gpu_dispatch: Qwen image {index} produced no embedding"
                )
            })?;
            anyhow::ensure!(
                projected.is_empty(),
                "compute_vision_embeddings_gpu_dispatch: Qwen image {index} produced more than one embedding"
            );
            out[index] = Some(embedding);
        }
        // Skip the gemma/siglip dispatch entirely — Qwen3VlSiglip arch
        // implies all inputs are Qwen3-VL Siglip49 (validated above).
        return out
            .into_iter()
            .enumerate()
            .map(|(i, slot)| {
                slot.ok_or_else(|| {
                    anyhow!("compute_vision_embeddings_gpu_dispatch: slot {i} unfilled")
                })
            })
            .collect();
    }
    if !siglip_imgs.is_empty() {
        let r = compute_vision_embeddings_gpu(&siglip_imgs, mmproj_weights, mmproj_cfg, scale)?;
        for (i, e) in siglip_idx.into_iter().zip(r.into_iter()) {
            out[i] = Some(e);
        }
    }
    if !gemma_imgs.is_empty() {
        let r = compute_vision_embeddings_gpu_gemma4v(&gemma_imgs, mmproj_weights, mmproj_cfg)?;
        for (i, e) in gemma_idx.into_iter().zip(r.into_iter()) {
            out[i] = Some(e);
        }
    }
    out.into_iter()
        .enumerate()
        .map(|(i, slot)| {
            slot.ok_or_else(|| anyhow!("compute_vision_embeddings_gpu_dispatch: slot {i} unfilled"))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Gemma4V (variable-resolution, 2D-RoPE) GPU primitives
// ---------------------------------------------------------------------------
//
// Sibling to the SigLIP-49 path. The CPU references in `vit.rs` are
// `gemma4v_patch_embed_forward` and `gemma4v_position_embed_lookup` — the
// GPU primitives below are byte-equivalent (within the BF16 cast
// tolerance of `vit_linear_gpu`). Used together they implement the
// gemma4v patch-embed stage:
//
//   GPU pipeline:
//     1. `gemma4v_patch_embed_gpu`           [N_patches, hidden]
//     2. `gemma4v_apply_position_embed_gpu`  patches += pe[0][pos_x] + pe[1][pos_y]
//
// Subsequent iters wire 2D RoPE (per-axis NEOX ordering, `gemma4v.cpp:46-91`)
// and the per-block forward.

/// GPU patch-embed for gemma4v: flat Linear with NO bias.
///
/// Wraps `vit_linear_gpu` for the gemma4v `[N_patches, p²·3] × [hidden, p²·3]`
/// projection. The candle reference uses `linear_no_bias(p²·3, hidden)`
/// (`/opt/candle/.../gemma4/vision.rs:127`); the GPU dispatch is the
/// same as any other Linear in the ViT stack — we add a typed entry
/// point so the call-site reads as the gemma4v graph step rather than
/// a generic linear.
///
/// Inputs (all device buffers):
///   - `patches`: F32 `[N_patches, inner = p²·3]` row-major.
///   - `weight`: F32 `[hidden, inner]` row-major.
/// Output: F32 `[N_patches, hidden]` row-major (freshly allocated).
///
/// # Constraints
///
/// `inner >= 32` (`vit_linear_gpu`'s tensor-core tile requirement).
/// For p=16 / 3 channels, `inner = 768` so the constraint is met.
///
/// # Errors
///
/// Propagated from `vit_linear_gpu`.
pub fn gemma4v_patch_embed_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    patches: &MlxBuffer,
    weight: &MlxBuffer,
    n_patches: u32,
    inner: u32,
    hidden: u32,
) -> Result<MlxBuffer> {
    if n_patches == 0 {
        return Err(anyhow!("gemma4v_patch_embed_gpu: n_patches must be > 0"));
    }
    vit_linear_gpu(
        encoder, registry, device, patches, weight, n_patches, inner, hidden,
    )
    .context("gemma4v_patch_embed_gpu: vit_linear_gpu")
}

/// GPU dual position-embed lookup for gemma4v.
///
/// Implements `gemma4v.cpp:18-42` on-GPU using two `dispatch_gather_f32`
/// calls (X-table + Y-table) followed by a single `elementwise_add`:
///
///   emb_x = gather(pe_table[0..pos_size,:], pos_x)
///   emb_y = gather(pe_table[pos_size..2*pos_size,:], pos_y)
///   out   = emb_x + emb_y
///
/// `pe_table` is the `[2, pos_size, hidden]` GGUF tensor (see
/// `mmproj_weights::position_embd_table_3d`); we slice it into two
/// `[pos_size, hidden]` row-aligned views via `MlxBuffer::slice_view`.
/// The X table starts at byte offset 0 and the Y table at byte offset
/// `pos_size * hidden * 4` (F32).
///
/// `pos_x` and `pos_y` are F32 buffers carrying U32 indices via
/// `as_mut_slice::<u32>()` (the gather kernel reads U32). Caller is
/// responsible for uploading them.
///
/// # Concurrent dispatch — barriers
///
/// Per `project_mlx_native_concurrent_dispatch.md`, the two gathers
/// can run concurrently (they read disjoint regions of `pe_table` and
/// write disjoint outputs). We DO insert a barrier before the
/// `elementwise_add` since the add reads BOTH gathers' outputs (RAW).
///
/// # Errors
///
/// - any zero dim
/// - propagated from gather/elementwise_add dispatches
#[allow(clippy::too_many_arguments)]
pub fn gemma4v_position_embed_lookup_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    pe_table: &MlxBuffer,
    pos_x_idx: &MlxBuffer,
    pos_y_idx: &MlxBuffer,
    n_patches: u32,
    pos_size: u32,
    hidden: u32,
) -> Result<MlxBuffer> {
    if n_patches == 0 || pos_size == 0 || hidden == 0 {
        return Err(anyhow!(
            "gemma4v_position_embed_lookup_gpu: n_patches ({n_patches}), pos_size ({pos_size}), \
             hidden ({hidden}) must all be > 0"
        ));
    }

    // Slice the [2, pos_size, hidden] table into two [pos_size, hidden]
    // views — same backing buffer, distinct byte offsets. F32, so 4 bytes
    // per element.
    let row_elems = (pos_size as usize) * (hidden as usize);
    let table_bytes = row_elems * 4;
    let table_x = pe_table.slice_view(0, row_elems);
    let table_y = pe_table.slice_view(table_bytes as u64, row_elems);

    // Allocate two gather outputs. Caller-visible result is `out_xy`,
    // returned at end after add.
    let n_us = n_patches as usize;
    let h_us = hidden as usize;
    let out_bytes = n_us * h_us * 4;
    let emb_x = device
        .alloc_buffer(out_bytes, DType::F32, vec![n_us, h_us])
        .map_err(|e| anyhow!("alloc emb_x: {e}"))?;
    let emb_y = device
        .alloc_buffer(out_bytes, DType::F32, vec![n_us, h_us])
        .map_err(|e| anyhow!("alloc emb_y: {e}"))?;

    // Two concurrent gathers: each reads a disjoint table region and
    // writes a disjoint output buffer.
    dispatch_gather_f32(
        encoder,
        registry,
        device.metal_device(),
        &table_x,
        pos_x_idx,
        &emb_x,
        pos_size,
        hidden,
        n_patches,
    )
    .context("gemma4v_position_embed_lookup_gpu: gather X")?;
    dispatch_gather_f32(
        encoder,
        registry,
        device.metal_device(),
        &table_y,
        pos_y_idx,
        &emb_y,
        pos_size,
        hidden,
        n_patches,
    )
    .context("gemma4v_position_embed_lookup_gpu: gather Y")?;

    // RAW: the add below reads both gather outputs.
    encoder.memory_barrier();

    let out = device
        .alloc_buffer(out_bytes, DType::F32, vec![n_us, h_us])
        .map_err(|e| anyhow!("alloc pos_emb sum: {e}"))?;
    elementwise_add(
        encoder,
        registry,
        device.metal_device(),
        &emb_x,
        &emb_y,
        &out,
        n_us * h_us,
        DType::F32,
    )
    .context("gemma4v_position_embed_lookup_gpu: elementwise_add")?;
    Ok(out)
}

/// GPU `patch_embeds += pe[0][pos_x] + pe[1][pos_y]`.
///
/// Composes `gemma4v_position_embed_lookup_gpu` with a residual-add into
/// the patch-embedding tensor. Returns the summed buffer (freshly
/// allocated; the caller's `patch_embeds` is unchanged so the residual
/// can be reused if needed).
///
/// Inserts a memory barrier between the gather/add stage and the final
/// residual-add (RAW: residual add reads both inputs).
#[allow(clippy::too_many_arguments)]
pub fn gemma4v_apply_position_embed_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    patch_embeds: &MlxBuffer,
    pe_table: &MlxBuffer,
    pos_x_idx: &MlxBuffer,
    pos_y_idx: &MlxBuffer,
    n_patches: u32,
    pos_size: u32,
    hidden: u32,
) -> Result<MlxBuffer> {
    let pos_emb = gemma4v_position_embed_lookup_gpu(
        encoder, registry, device, pe_table, pos_x_idx, pos_y_idx, n_patches, pos_size, hidden,
    )?;
    encoder.memory_barrier();
    let n_elem = (n_patches as u64).saturating_mul(hidden as u64);
    if n_elem > u32::MAX as u64 {
        return Err(anyhow!(
            "gemma4v_apply_position_embed_gpu: n_patches*hidden ({n_elem}) exceeds u32::MAX"
        ));
    }
    vit_residual_add_gpu(
        encoder,
        registry,
        device,
        patch_embeds,
        &pos_emb,
        n_elem as u32,
    )
    .context("gemma4v_apply_position_embed_gpu: residual add")
}

// ---------------------------------------------------------------------------
// Gemma4V per-block forward (GPU dispatch)
// ---------------------------------------------------------------------------
//
// Sibling to `apply_vit_block_forward_gpu` (the SigLIP-49 path). Wires
// up:
//   - 4 Gemma4 RMSNorms (literal `weight` gain — see HF
//     `Gemma4RMSNorm.forward`) instead of SigLIP-49's 2.
//   - GQA: K and V are projected to `num_kv_heads * head_dim`, then
//     `repeat_kv`-expanded after RoPE.
//   - V-norm: pure RMS (no learned gain) using mlx-native's
//     `dispatch_rms_norm_no_scale_f32`.
//   - 2-D NeoX RoPE on Q and K via mlx-native's `dispatch_vision_2d_rope`.
//   - GELU(pytorch_tanh) on the gate proj instead of SiLU.
//   - Attention scale = 1.0 (Q is RMS-normalized).
//
// All shapes/weights flow through the existing `LoadedMmprojWeights` /
// `block_tensor(idx, suffix)` API — the loader is name-agnostic. The
// caller provides the gemma4v-specific config (`Gemma4VisionBlockShape`)
// and per-patch position arrays.

use mlx_native::ops::elementwise::elementwise_mul as mlx_elementwise_mul;
use mlx_native::ops::gelu::dispatch_gelu;
use mlx_native::ops::rms_norm::dispatch_rms_norm_no_scale_f32;
use mlx_native::ops::vision_2d_rope::{build_vision_2d_rope_params, dispatch_vision_2d_rope};

/// Gemma4 ViT RMSNorm on GPU: `y = x * rsqrt(mean(x²) + eps) * weight`
/// (literal gain).
///
/// Spec: `transformers/models/gemma4/modeling_gemma4.py::Gemma4RMSNorm::forward`
/// — applies the literal weight (initialized to `torch.ones(dim)`). The
/// peer's runtime norm likewise applies the literal weight.
///
/// Bug-history (iter-122, 2026-04-26): originally this helper allocated a
/// transient `weight + 1` buffer to apply the candle convention from
/// `/opt/candle/.../gemma4/vision.rs:39`. That convention is wrong for
/// Gemma4 (it's a Gemma3 copy-paste); the `+1` collapsed spatial
/// differentiation across 27 ViT blocks and produced image-blind soft
/// tokens. Removing the `+1` makes the GPU path peer-identical to
/// llama-mtmd-cli on the four-dots fixture. As a side benefit, this drops
/// 2 buffer allocs + 1 elementwise_add dispatch + 1 memory_barrier per
/// call (× 6 call-sites × 27 layers per forward).
///
/// The function name and the call-sites are preserved so blame/log
/// continuity stays intact and the "this is the GEMMA4 convention"
/// annotation stays attached to each gemma4v_block_forward LN dispatch.
///
/// # Errors
///
/// - any zero dim
/// - propagated from `vit_rms_norm_gpu`
#[allow(clippy::too_many_arguments)]
pub fn vit_gemma_rms_norm_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    gain_f32: &MlxBuffer,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<MlxBuffer> {
    if rows == 0 || dim == 0 {
        return Err(anyhow!(
            "vit_gemma_rms_norm_gpu: rows ({rows}) and dim ({dim}) must be > 0"
        ));
    }
    // Delegate to the literal-gain primitive — peer-identical
    // for the gemma4v ViT path.
    vit_rms_norm_gpu(encoder, registry, device, input, gain_f32, rows, dim, eps)
        .context("vit_gemma_rms_norm_gpu: rms_norm_gpu")
}

/// Gemma-style per-head RMSNorm on GPU: row-major `[batch, num_heads,
/// head_dim]` is byte-identical to `[batch * num_heads, head_dim]`, so
/// dispatch the 2-D variant with `rows = batch * num_heads`.
#[allow(clippy::too_many_arguments)]
pub fn vit_gemma_per_head_rms_norm_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    gain_f32: &MlxBuffer,
    batch: u32,
    num_heads: u32,
    head_dim: u32,
    eps: f32,
) -> Result<MlxBuffer> {
    if batch == 0 || num_heads == 0 || head_dim == 0 {
        return Err(anyhow!(
            "vit_gemma_per_head_rms_norm_gpu: batch ({batch}), num_heads ({num_heads}), \
             head_dim ({head_dim}) must all be > 0"
        ));
    }
    let rows = batch
        .checked_mul(num_heads)
        .ok_or_else(|| anyhow!("vit_gemma_per_head_rms_norm_gpu: batch*num_heads overflow"))?;
    vit_gemma_rms_norm_gpu(
        encoder, registry, device, input, gain_f32, rows, head_dim, eps,
    )
}

/// V-norm (no learned gain) on GPU. Wraps mlx-native's
/// `dispatch_rms_norm_no_scale_f32`. Dispatches per-head normalization
/// (`rows = batch * num_kv_heads`, `dim = head_dim`).
pub fn vit_v_norm_no_scale_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    batch: u32,
    num_kv_heads: u32,
    head_dim: u32,
    eps: f32,
) -> Result<MlxBuffer> {
    if batch == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Err(anyhow!(
            "vit_v_norm_no_scale_gpu: batch/num_kv_heads/head_dim must all be > 0"
        ));
    }
    let rows = batch
        .checked_mul(num_kv_heads)
        .ok_or_else(|| anyhow!("vit_v_norm_no_scale_gpu: batch*num_kv_heads overflow"))?;
    let n_elem = (rows as usize) * (head_dim as usize);
    let output = device
        .alloc_buffer(
            n_elem * 4,
            DType::F32,
            vec![rows as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("vit_v_norm_no_scale_gpu: alloc output: {e}"))?;
    // Params: [eps, dim] (matches the rms_norm shader convention).
    let params_buf = device
        .alloc_buffer(8, DType::F32, vec![2])
        .map_err(|e| anyhow!("vit_v_norm_no_scale_gpu: alloc params: {e}"))?;
    {
        // SAFETY: just-allocated f32 buffer; no aliasing.
        let s: &mut [f32] =
            unsafe { std::slice::from_raw_parts_mut(params_buf.contents_ptr() as *mut f32, 2) };
        s[0] = eps;
        s[1] = head_dim as f32;
    }
    dispatch_rms_norm_no_scale_f32(
        encoder,
        registry,
        device.metal_device(),
        input,
        &output,
        &params_buf,
        rows,
        head_dim,
    )
    .context("vit_v_norm_no_scale_gpu: dispatch_rms_norm_no_scale_f32")?;
    Ok(output)
}

/// 2-D NeoX RoPE on GPU. Wraps mlx-native's `dispatch_vision_2d_rope`.
/// Allocates a fresh output buffer matching `input` (F32, `[batch *
/// num_heads, head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn vit_vision_2d_rope_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    pos_x: &MlxBuffer,
    pos_y: &MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    theta: f32,
) -> Result<MlxBuffer> {
    if seq_len == 0 || n_heads == 0 || head_dim == 0 {
        return Err(anyhow!(
            "vit_vision_2d_rope_gpu: seq_len/n_heads/head_dim must all be > 0"
        ));
    }
    let n_rows = (seq_len as usize) * (n_heads as usize);
    let n_elem = n_rows * (head_dim as usize);
    let output = device
        .alloc_buffer(n_elem * 4, DType::F32, vec![n_rows, head_dim as usize])
        .map_err(|e| anyhow!("vit_vision_2d_rope_gpu: alloc output: {e}"))?;
    let params = build_vision_2d_rope_params(device, theta, head_dim, n_heads)
        .map_err(|e| anyhow!("vit_vision_2d_rope_gpu: build params: {e}"))?;
    dispatch_vision_2d_rope(
        encoder,
        registry,
        device.metal_device(),
        input,
        &output,
        &params,
        pos_x,
        pos_y,
        seq_len,
        n_heads,
        head_dim,
    )
    .context("vit_vision_2d_rope_gpu: dispatch_vision_2d_rope")?;
    Ok(output)
}

/// Repeat-kv on GPU: `[batch, num_kv_heads, head_dim]` →
/// `[batch, num_kv_heads * num_kv_groups, head_dim]` by replicating each
/// kv-head `num_kv_groups` times.
///
/// Implemented as a host-side gather table + a single `dispatch_gather_f32`
/// over the output rows. For every output row `r`, the source row is
/// `(b, k)` where `r = b * num_heads + h`, `k = h / num_kv_groups`,
/// `src_row = b * num_kv_heads + k`. We build the src-index buffer on
/// the host once per call, then gather.
pub fn vit_repeat_kv_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    batch: u32,
    num_kv_heads: u32,
    num_kv_groups: u32,
    head_dim: u32,
) -> Result<MlxBuffer> {
    if batch == 0 || num_kv_heads == 0 || num_kv_groups == 0 || head_dim == 0 {
        return Err(anyhow!(
            "vit_repeat_kv_gpu: batch/num_kv_heads/num_kv_groups/head_dim must all be > 0"
        ));
    }
    let num_heads = num_kv_heads
        .checked_mul(num_kv_groups)
        .ok_or_else(|| anyhow!("vit_repeat_kv_gpu: num_kv_heads*num_kv_groups overflow"))?;
    let n_out_rows = batch
        .checked_mul(num_heads)
        .ok_or_else(|| anyhow!("vit_repeat_kv_gpu: batch*num_heads overflow"))?;
    let n_in_rows = batch
        .checked_mul(num_kv_heads)
        .ok_or_else(|| anyhow!("vit_repeat_kv_gpu: batch*num_kv_heads overflow"))?;

    // Build the gather index table on the host: out_row r = b * num_heads + h
    //   → src_row = b * num_kv_heads + (h / num_kv_groups).
    let idx_buf = device
        .alloc_buffer(
            n_out_rows as usize * 4,
            DType::U32,
            vec![n_out_rows as usize],
        )
        .map_err(|e| anyhow!("vit_repeat_kv_gpu: alloc idx: {e}"))?;
    {
        // SAFETY: just-allocated u32 buffer.
        let s: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(idx_buf.contents_ptr() as *mut u32, n_out_rows as usize)
        };
        for b in 0..batch {
            for h in 0..num_heads {
                let kv_h = h / num_kv_groups;
                s[(b * num_heads + h) as usize] = b * num_kv_heads + kv_h;
            }
        }
    }

    let n_out_elem = (n_out_rows as usize) * (head_dim as usize);
    let output = device
        .alloc_buffer(
            n_out_elem * 4,
            DType::F32,
            vec![n_out_rows as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("vit_repeat_kv_gpu: alloc output: {e}"))?;
    dispatch_gather_f32(
        encoder,
        registry,
        device.metal_device(),
        input,
        &idx_buf,
        &output,
        n_in_rows,
        head_dim,
        n_out_rows,
    )
    .context("vit_repeat_kv_gpu: dispatch_gather_f32")?;
    Ok(output)
}

/// Shape parameters for `gemma4v_block_forward_gpu` (mirrors the CPU
/// `Gemma4VisionBlockShape`).
#[derive(Debug, Clone, Copy)]
pub struct Gemma4VisionBlockShapeGpu {
    pub hidden: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub intermediate: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

/// GELU(pytorch_tanh) on GPU. Wraps mlx-native's `dispatch_gelu` and
/// allocates a fresh F32 output buffer.
pub fn vit_gelu_pytorch_tanh_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    n_elements: u32,
) -> Result<MlxBuffer> {
    if n_elements == 0 {
        return Err(anyhow!("vit_gelu_pytorch_tanh_gpu: n_elements must be > 0"));
    }
    let output = device
        .alloc_buffer(
            (n_elements as usize) * 4,
            DType::F32,
            vec![n_elements as usize],
        )
        .map_err(|e| anyhow!("vit_gelu_pytorch_tanh_gpu: alloc output: {e}"))?;
    dispatch_gelu(encoder, registry, device.metal_device(), input, &output)
        .context("vit_gelu_pytorch_tanh_gpu: dispatch_gelu")?;
    Ok(output)
}

/// Gemma 4 Vision per-block forward (GPU dispatch).
///
/// Pipeline (matches `gemma4v_block_forward` CPU reference):
///
/// ```text
///   x_in    — input residual
///   cur     = gemma_rms_norm(x_in, ln1.weight)
///   q       = linear(cur, attn_q.weight)         → [B, num_heads*head_dim]
///   k       = linear(cur, attn_k.weight)         → [B, num_kv_heads*head_dim]
///   v       = linear(cur, attn_v.weight)         → [B, num_kv_heads*head_dim]
///   q       = gemma_per_head_rms(q, attn_q_norm.weight)
///   k       = gemma_per_head_rms(k, attn_k_norm.weight)
///   v       = v_norm_no_scale(v)                 # no learned gain, no tensor
///   q       = vision_2d_rope(q, pos_x, pos_y, theta)
///   k       = vision_2d_rope(k, pos_x, pos_y, theta)
///   k_full  = repeat_kv(k, num_kv_groups)
///   v_full  = repeat_kv(v, num_kv_groups)
///   attn    = vit_attention(q, k_full, v_full, scale=1.0)
///   out     = linear(attn, attn_out.weight)
///   out     = gemma_rms_norm(out, attn_post_norm.weight)  # post_attention_layernorm
///   x_mid   = x_in + out
///
///   cur     = gemma_rms_norm(x_mid, ln2.weight)           # pre_feedforward_layernorm
///   gate    = linear(cur, ffn_gate.weight)
///   up      = linear(cur, ffn_up.weight)
///   gate    = gelu_pytorch_tanh(gate)
///   activated = gate * up
///   down    = linear(activated, ffn_down.weight)
///   down    = gemma_rms_norm(down, ffn_post_norm.weight)  # post_feedforward_layernorm
///   x_out   = x_mid + down
/// ```
///
/// # Tensor name lineage (W44 iter-116k)
///
/// Gemma4v vision-namespace short forms per the peer's mmproj naming:
///   - `attn_out.weight`        — attention output proj (W34 iter-116e)
///   - `attn_post_norm.weight`  — post-attention norm
///   - `ln2.weight`             — pre-FFN norm (W36 iter-116f
///                                renamed `pre_feedforward_layernorm` → `ln2`)
///   - `ffn_post_norm.weight`   — post-FFN norm (W36 iter-116f renamed
///                                `post_feedforward_layernorm` → `ffn_post_norm`)
/// `block_tensor` accepts the legacy `attn_output` / `post_ffw_norm`
/// aliases bidirectionally; the ln1/ln2/attn_post_norm/ffn_post_norm
/// reads here use the canonical short forms emitted by W36+ writers.
///
/// `pos_x_idx` / `pos_y_idx` are u32 buffers of length `batch` (= num_patches).
///
/// # Errors
///
/// Propagated from any sub-primitive — primarily missing tensors or
/// shape mismatches against `shape`.
#[allow(clippy::too_many_arguments)]
pub fn gemma4v_block_forward_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weights: &super::mmproj_weights::LoadedMmprojWeights,
    shape: &Gemma4VisionBlockShapeGpu,
    block_idx: usize,
    input: &MlxBuffer,
    pos_x_idx: &MlxBuffer,
    pos_y_idx: &MlxBuffer,
    batch: u32,
) -> Result<MlxBuffer> {
    let hidden = shape.hidden;
    let num_heads = shape.num_heads;
    let num_kv_heads = shape.num_kv_heads;
    let head_dim = shape.head_dim;
    let intermediate = shape.intermediate;
    let eps = shape.rms_norm_eps;
    let theta = shape.rope_theta;

    if hidden == 0
        || num_heads == 0
        || num_kv_heads == 0
        || head_dim == 0
        || intermediate == 0
        || batch == 0
    {
        return Err(anyhow!(
            "gemma4v_block_forward_gpu: zero dim in shape ({shape:?}) or batch ({batch})"
        ));
    }
    if num_heads % num_kv_heads != 0 {
        return Err(anyhow!(
            "gemma4v_block_forward_gpu: num_heads ({num_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
        ));
    }
    let num_kv_groups = num_heads / num_kv_heads;
    let q_dim = num_heads
        .checked_mul(head_dim)
        .ok_or_else(|| anyhow!("gemma4v_block_forward_gpu: num_heads*head_dim overflow"))?;
    let kv_dim = num_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| anyhow!("gemma4v_block_forward_gpu: num_kv_heads*head_dim overflow"))?;
    if q_dim != hidden {
        return Err(anyhow!(
            "gemma4v_block_forward_gpu: q_dim ({q_dim}) != hidden ({hidden})"
        ));
    }

    let block = |suffix: &str| -> Result<&MlxBuffer> {
        weights
            .block_tensor(block_idx, suffix)
            .map_err(|e| anyhow!("block {} {}: {e}", block_idx, suffix))
    };
    let n_hidden = batch
        .checked_mul(hidden)
        .ok_or_else(|| anyhow!("gemma4v_block_forward_gpu: batch*hidden overflow"))?;

    // ADR-005 iter 127 (W58): intra-block parity probe.
    //
    // When the dump collector is armed AND this is one of the probed
    // blocks (0, 1, 25, or 26) we sub-localize the per-block error
    // compound by recording each named ggml-equivalent intermediate so
    // the diff harness can pair them against peer_dumper's per-layer
    // captures.
    //
    // ADR-005 iter 127 (W58): blocks 0 and 1 — early-block probe used to
    //   identify per-op sub-stage divergence at the F16 budget floor
    //   (compound 1.13×/block in the clean regime).
    //
    // ADR-005 iter 131 (W62): blocks 25 and 26 — W61's per-block sweep
    //   discovered a 4.08× single-block max-abs amplification at the
    //   block 25 → 26 boundary (geomean 1.175× per block was hiding a
    //   non-uniform distribution: blocks 1-25 average 1.13×/block,
    //   block 25 → 26 spikes to 4.08×). Probing both endpoints of the
    //   spike lets the diff harness identify which sub-op (attention
    //   path vs FFN path vs residual) is the amplifier so the iter-131
    //   audit can target a single ggml node for the byte-for-byte
    //   peer-deviation review.
    //
    // Disk cost bound: 4 blocks × ~11 named stages × ~196 patches × 1152
    //   hidden × 4 bytes ≈ 40 MB total — bounded, dev-only.
    let dump_intra =
        super::vit_dump::is_armed() && (block_idx <= 1 || block_idx == 25 || block_idx == 26);
    let intra_name = |suffix: &str| format!("03_block_{:02}_{}", block_idx, suffix);

    // ADR-005 iter 130 (W61) — comprehensive dtype audit instrumentation.
    //
    // When `HF2Q_VIT_DUMP_DTYPE_AUDIT=1` is set alongside
    // `HF2Q_VIT_DUMP=<dir>` the audit fires on EVERY block (not just
    // blocks 0/1 like the binary dump): we want the `_dtype_audit.json`
    // to surface any per-block layout drift across all 27 blocks if it
    // exists. The audit recording is a `buffer.dtype() + buffer.shape()`
    // read + Vec push (~1 µs/call), gated to no-op when the env var is
    // unset, so no production overhead.
    //
    // INSTRUMENTATION ONLY — no production behaviour change.
    let audit_intra = super::vit_dump::is_dtype_audit_armed() && super::vit_dump::is_armed();

    // ---------- Attention half ----------
    let cur = vit_gemma_rms_norm_gpu(
        encoder,
        registry,
        device,
        input,
        block("ln1.weight")?,
        batch,
        hidden,
        eps,
    )?;
    encoder.memory_barrier();
    if dump_intra {
        super::vit_dump::record(&intra_name("01_pre_attn_norm"), &cur);
    }
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("01_pre_attn_norm"), &cur);
    }

    let q = vit_linear_gpu(
        encoder,
        registry,
        device,
        &cur,
        block("attn_q.weight")?,
        batch,
        hidden,
        q_dim,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_q_proj"), &q);
        super::vit_dump::record_audit(
            &intra_name("attn_q_weight_storage"),
            block("attn_q.weight")?,
        );
    }
    let k = vit_linear_gpu(
        encoder,
        registry,
        device,
        &cur,
        block("attn_k.weight")?,
        batch,
        hidden,
        kv_dim,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_k_proj"), &k);
        super::vit_dump::record_audit(
            &intra_name("attn_k_weight_storage"),
            block("attn_k.weight")?,
        );
    }
    let v = vit_linear_gpu(
        encoder,
        registry,
        device,
        &cur,
        block("attn_v.weight")?,
        batch,
        hidden,
        kv_dim,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_v_proj"), &v);
        super::vit_dump::record_audit(
            &intra_name("attn_v_weight_storage"),
            block("attn_v.weight")?,
        );
    }

    let q = vit_gemma_per_head_rms_norm_gpu(
        encoder,
        registry,
        device,
        &q,
        block("attn_q_norm.weight")?,
        batch,
        num_heads,
        head_dim,
        eps,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_q_normed"), &q);
        super::vit_dump::record_audit(
            &intra_name("attn_q_norm_weight_storage"),
            block("attn_q_norm.weight")?,
        );
    }
    let k = vit_gemma_per_head_rms_norm_gpu(
        encoder,
        registry,
        device,
        &k,
        block("attn_k_norm.weight")?,
        batch,
        num_kv_heads,
        head_dim,
        eps,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_k_normed"), &k);
        super::vit_dump::record_audit(
            &intra_name("attn_k_norm_weight_storage"),
            block("attn_k_norm.weight")?,
        );
    }
    let v = vit_v_norm_no_scale_gpu(
        encoder,
        registry,
        device,
        &v,
        batch,
        num_kv_heads,
        head_dim,
        eps,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_v_normed_no_scale"), &v);
    }

    // 2-D RoPE on Q and K.
    let q = vit_vision_2d_rope_gpu(
        encoder, registry, device, &q, pos_x_idx, pos_y_idx, batch, num_heads, head_dim, theta,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_q_rope"), &q);
    }
    let k = vit_vision_2d_rope_gpu(
        encoder,
        registry,
        device,
        &k,
        pos_x_idx,
        pos_y_idx,
        batch,
        num_kv_heads,
        head_dim,
        theta,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_k_rope"), &k);
    }
    if dump_intra {
        // Peer counterparts: Qcur_pos-NN, Kcur_pos-NN, Vcur_normed-NN.
        // Q is post-(per-head-RMS + 2-D NeoX RoPE); K likewise. V is
        // post-RMS (no scale) and pre-attn — peer's `Vcur_normed` is
        // captured at the same spot before `build_attn` permutes.
        super::vit_dump::record(&intra_name("02_q_pos"), &q);
        super::vit_dump::record(&intra_name("03_k_pos"), &k);
        super::vit_dump::record(&intra_name("04_v_normed"), &v);
    }

    // GQA: expand K and V to match Q's head count.
    let k_full = vit_repeat_kv_gpu(
        encoder,
        registry,
        device,
        &k,
        batch,
        num_kv_heads,
        num_kv_groups,
        head_dim,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_k_full_gqa"), &k_full);
    }
    let v_full = vit_repeat_kv_gpu(
        encoder,
        registry,
        device,
        &v,
        batch,
        num_kv_heads,
        num_kv_groups,
        head_dim,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_v_full_gqa"), &v_full);
    }

    // Attention with scale = 1.0 (gemma4v: Q is RMS-normalized).
    let attn = vit_attention_gpu(
        encoder, registry, device, &q, &k_full, &v_full, batch, num_heads, head_dim, 1.0,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_kqv_out"), &attn);
    }
    if dump_intra {
        // Peer counterpart: kqv_out-NN. hf2q's vit_attention_gpu output
        // is `[batch, num_heads*head_dim] = [batch, hidden]` row-major
        // — same row-major as the peer's equivalent tensor at the end
        // of its non-flash attention branch.
        super::vit_dump::record(&intra_name("05_kqv_out"), &attn);
    }

    let attn_proj = vit_linear_gpu(
        encoder,
        registry,
        device,
        &attn,
        // W44 iter-116k: short form `attn_out` per the peer's
        // naming (W34 iter-116e
        // writer rename). `block_tensor`'s legacy alias still
        // accepts `attn_output.weight`, but this site uses the
        // canonical name to match the writer's emit.
        block("attn_out.weight")?,
        batch,
        hidden,
        hidden,
    )?;
    encoder.memory_barrier();
    if dump_intra {
        // Peer counterpart: attn_out-NN (post-O-proj).
        super::vit_dump::record(&intra_name("06_attn_out"), &attn_proj);
    }
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_out_proj"), &attn_proj);
        super::vit_dump::record_audit(
            &intra_name("attn_out_weight_storage"),
            block("attn_out.weight")?,
        );
    }

    let attn_out = vit_gemma_rms_norm_gpu(
        encoder,
        registry,
        device,
        &attn_proj,
        // W44 iter-116k: post-attention norm is `attn_post_norm`,
        // NOT `ln2`. W36
        // iter-116f writer maps HF `post_attention_layernorm` →
        // `attn_post_norm.weight` per the peer's naming.
        block("attn_post_norm.weight")?,
        batch,
        hidden,
        eps,
    )?;
    encoder.memory_barrier();
    if dump_intra {
        // Peer counterpart: attn_post_normed-NN.
        super::vit_dump::record(&intra_name("07_attn_post_normed"), &attn_out);
    }
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("attn_post_normed"), &attn_out);
        super::vit_dump::record_audit(
            &intra_name("attn_post_norm_weight_storage"),
            block("attn_post_norm.weight")?,
        );
    }

    let x_mid = vit_residual_add_gpu(encoder, registry, device, input, &attn_out, n_hidden)?;
    encoder.memory_barrier();
    if dump_intra {
        // Peer counterpart: ffn_inp-NN (input to FFN half = post first
        // residual add). The peer names the residual `ffn_inp` AFTER
        // the add, so this matches the post-add tensor.
        super::vit_dump::record(&intra_name("08_ffn_inp"), &x_mid);
    }
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("ffn_inp_residual"), &x_mid);
    }

    // ---------- MLP half ----------
    let cur = vit_gemma_rms_norm_gpu(
        encoder,
        registry,
        device,
        &x_mid,
        // W44 iter-116k: pre-FFN norm is `ln2`,
        // NOT `ffn_norm`. W36 iter-116f writer
        // maps HF `pre_feedforward_layernorm` → `ln2.weight`
        // (`v.blk.{bid}.ln2` per the peer's naming).
        block("ln2.weight")?,
        batch,
        hidden,
        eps,
    )?;
    encoder.memory_barrier();
    if dump_intra {
        // Peer counterpart: ffn_inp_normed-NN (post-ln2).
        super::vit_dump::record(&intra_name("09_ffn_inp_normed"), &cur);
    }
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("ffn_inp_normed"), &cur);
        super::vit_dump::record_audit(&intra_name("ln2_weight_storage"), block("ln2.weight")?);
    }

    let gate = vit_linear_gpu(
        encoder,
        registry,
        device,
        &cur,
        block("ffn_gate.weight")?,
        batch,
        hidden,
        intermediate,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("ffn_gate_proj"), &gate);
        super::vit_dump::record_audit(
            &intra_name("ffn_gate_weight_storage"),
            block("ffn_gate.weight")?,
        );
    }
    let up = vit_linear_gpu(
        encoder,
        registry,
        device,
        &cur,
        block("ffn_up.weight")?,
        batch,
        hidden,
        intermediate,
    )?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("ffn_up_proj"), &up);
        super::vit_dump::record_audit(
            &intra_name("ffn_up_weight_storage"),
            block("ffn_up.weight")?,
        );
    }

    let n_inter = batch
        .checked_mul(intermediate)
        .ok_or_else(|| anyhow!("gemma4v_block_forward_gpu: batch*intermediate overflow"))?;
    let gated = vit_gelu_pytorch_tanh_gpu(encoder, registry, device, &gate, n_inter)?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("ffn_gated_gelu"), &gated);
    }

    // activated = gated * up
    let activated = device
        .alloc_buffer((n_inter as usize) * 4, DType::F32, vec![n_inter as usize])
        .map_err(|e| anyhow!("gemma4v_block_forward_gpu: alloc activated: {e}"))?;
    mlx_elementwise_mul(
        encoder,
        registry,
        device.metal_device(),
        &gated,
        &up,
        &activated,
        n_inter as usize,
        DType::F32,
    )
    .context("gemma4v_block_forward_gpu: gate * up")?;
    encoder.memory_barrier();
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("ffn_activated"), &activated);
    }

    let down = vit_linear_gpu(
        encoder,
        registry,
        device,
        &activated,
        block("ffn_down.weight")?,
        batch,
        intermediate,
        hidden,
    )?;
    encoder.memory_barrier();
    if dump_intra {
        // Peer counterpart: ffn_out-NN (post-down-proj, BEFORE
        // ffn_post_norm). build_ffn returns this via `cur` and clip.cpp:
        // 462 names it `ffn_out` before the optional ff_post_norm_w.
        super::vit_dump::record(&intra_name("10_ffn_out"), &down);
    }
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("ffn_down_proj"), &down);
        super::vit_dump::record_audit(
            &intra_name("ffn_down_weight_storage"),
            block("ffn_down.weight")?,
        );
    }

    let down = vit_gemma_rms_norm_gpu(
        encoder,
        registry,
        device,
        &down,
        // W44 iter-116k: post-FFN norm is `ffn_post_norm`.
        // W36 iter-116f writer
        // maps HF `post_feedforward_layernorm` →
        // `ffn_post_norm.weight` per the peer's
        // naming. `block_tensor`'s legacy alias
        // still accepts `post_ffw_norm.weight`, but this site
        // uses the canonical name to match the writer's emit.
        block("ffn_post_norm.weight")?,
        batch,
        hidden,
        eps,
    )?;
    encoder.memory_barrier();
    if dump_intra {
        // Peer counterpart: ffn_post_normed-NN.
        super::vit_dump::record(&intra_name("11_ffn_post_normed"), &down);
    }
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("ffn_post_normed"), &down);
        super::vit_dump::record_audit(
            &intra_name("ffn_post_norm_weight_storage"),
            block("ffn_post_norm.weight")?,
        );
    }

    let x_out = vit_residual_add_gpu(encoder, registry, device, &x_mid, &down, n_hidden)?;
    if audit_intra {
        super::vit_dump::record_audit(&intra_name("layer_out_residual"), &x_out);
    }
    Ok(x_out)
}

// ---------------------------------------------------------------------------
// Gemma4ClippableLinear (GPU dispatch)
// ---------------------------------------------------------------------------

/// GPU sibling of `vit::gemma4v_clippable_linear_forward`.
///
/// Pipeline:
///   1. (optional) `vit_clip_gpu(input, input_min, input_max)`
///   2. `vit_linear_gpu(clamped_input, weight)` (no bias)
///   3. (optional) `vit_clip_gpu(output, output_min, output_max)`
///
/// `bounds.any() == false` short-circuits to a plain `vit_linear_gpu`
/// call — no extra dispatches, no extra allocations. This is the common
/// case for any non-gemma4v projector and for the gemma4v projector
/// when the GGUF was written by an older converter that didn't emit the
/// clamp scalars.
///
/// Inserts a memory barrier between each clamp and the matmul (clamp's
/// output is matmul's input → RAW), and between matmul and the output
/// clamp.
///
/// # Errors
///
/// Propagated from `vit_clip_gpu` and `vit_linear_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn gemma4v_clippable_linear_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight_f32: &MlxBuffer,
    bounds: &super::vit::Gemma4ClippableLinearBounds,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<MlxBuffer> {
    // --- Stage 1: optional input clamp ---
    let input_for_matmul: MlxBuffer;
    let input_ref: &MlxBuffer = if bounds.input_min.is_some() || bounds.input_max.is_some() {
        let (mn, mx) = bounds.resolved_input();
        let n = (seq_len as u64).saturating_mul(in_features as u64);
        if n > u32::MAX as u64 {
            return Err(anyhow!(
                "gemma4v_clippable_linear_gpu: input element count ({n}) exceeds u32::MAX"
            ));
        }
        input_for_matmul = vit_clip_gpu(encoder, registry, device, input, n as u32, mn, mx)
            .context("gemma4v_clippable_linear_gpu: input clamp")?;
        encoder.memory_barrier();
        &input_for_matmul
    } else {
        input
    };

    // --- Stage 2: linear ---
    let projected = vit_linear_gpu(
        encoder,
        registry,
        device,
        input_ref,
        weight_f32,
        seq_len,
        in_features,
        out_features,
    )
    .context("gemma4v_clippable_linear_gpu: vit_linear_gpu")?;

    // --- Stage 3: optional output clamp ---
    if bounds.output_min.is_some() || bounds.output_max.is_some() {
        encoder.memory_barrier();
        let (mn, mx) = bounds.resolved_output();
        let n = (seq_len as u64).saturating_mul(out_features as u64);
        if n > u32::MAX as u64 {
            return Err(anyhow!(
                "gemma4v_clippable_linear_gpu: output element count ({n}) exceeds u32::MAX"
            ));
        }
        return vit_clip_gpu(encoder, registry, device, &projected, n as u32, mn, mx)
            .context("gemma4v_clippable_linear_gpu: output clamp");
    }

    Ok(projected)
}

// ---------------------------------------------------------------------------
// gemma4v full-forward composition + arch-profile dispatch
// ---------------------------------------------------------------------------

/// Full GPU gemma4v ViT forward: pre-processed image → projected
/// multimodal embeddings.
///
/// Pipeline (matches the peer's gemma4v graph):
///
///   1. Upload patches `[N, p²·3]` + position-index arrays
///      (`pos_x[N]`, `pos_y[N]`) to GPU.
///   2. `gemma4v_patch_embed_gpu`: `[N, p²·3] @ W` → `[N, hidden]`.
///   3. `gemma4v_apply_position_embed_gpu`: residual-add the dual-table
///      gather (X-table + Y-table) into the patch embeddings.
///   4. `gemma4v_block_forward_gpu` × `num_hidden_layers` (27 for the
///      Gemma 4 26B mmproj). Each block runs 4-RMSNorm + GQA attn +
///      2D NeoX RoPE on Q/K + GELU(tanh) MLP.
///   5. Reshape `[N, hidden]` → `[n_y, n_x, hidden]` (no copy; the
///      pool kernel reads the same buffer with the rectangular layout)
///      and `gemma4v_avg_pool_3x3_gpu` → `[n_y/3, n_x/3, hidden]`.
///   6. `vit_scale_gpu(sqrt(hidden))`.
///   7. `vit_std_bias_scale_gpu(std_bias, std_scale)`.
///   8. `gemma4v_clippable_linear_gpu(mm.0.weight, bounds)`.
///   9. `vit_rms_norm_gpu(ones, eps)`
///      (`embedding_post_projection_norm`, no learned gain).
///
/// Returns the final `[N_post_pool, text_hidden]` F32 buffer on device.
/// `N_post_pool = (n_x/3) * (n_y/3)`.
///
/// `n_x` / `n_y` come from `Gemma4vPreprocessed` and MUST both be
/// multiples of 3 (the gemma4v pool kernel size). The
/// `preprocess_gemma4v` pipeline already enforces this — it rounds the
/// resized image dims to multiples of `patch_size * n_merge = 16 * 3
/// = 48` so the post-pool grid is exact.
///
/// Caller registers the SigLIP-shared shaders before dispatch (the
/// gemma4v-specific shaders — `vision_2d_rope`, `gelu`, `gather` — are
/// self-registered below; see `compute_vision_embeddings_gpu` for the
/// canonical SigLIP-shared setup):
/// ```
/// mlx_native::ops::softmax::register(&mut registry);
/// mlx_native::ops::sigmoid_mul::register(&mut registry);
/// register_vit_custom_shaders(&mut registry);
/// ```
///
/// # Errors
///
/// - `n_x` or `n_y` not a multiple of 3 (caller bug; preprocess rounds)
/// - any required tensor missing (`v.patch_embd.weight`, `v.position_
///   embd.weight`, `v.std_bias`, `v.std_scale`, `mm.0.weight`)
/// - propagated from any sub-stage
#[allow(clippy::too_many_arguments)]
pub fn gemma4v_apply_full_forward_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weights: &super::mmproj_weights::LoadedMmprojWeights,
    cfg: &super::mmproj::MmprojConfig,
    patches: &[f32],
    pos_x: &[u32],
    pos_y: &[u32],
    n_x: u32,
    n_y: u32,
) -> Result<MlxBuffer> {
    // Self-register gemma4v-specific shaders. `register_source` is
    // idempotent (overwrites prior registration), so re-calling here is
    // safe even if a caller already registered them. This closes the
    // W25 iter-115 omission where the new gemma4v full-forward and
    // dispatch entry points landed without registering vision_2d_rope
    // (and the GELU + gather kernels reached transitively via
    // `gemma4v_block_forward_gpu`). The `vit_vision_2d_rope_gpu` call
    // inside the per-block forward used to panic with `Kernel not
    // found: vision_2d_rope_f32`.
    mlx_native::ops::vision_2d_rope::register(registry);
    mlx_native::ops::gelu::register(registry);
    mlx_native::ops::gather::register(registry);

    if n_x == 0 || n_y == 0 {
        return Err(anyhow!(
            "gemma4v_apply_full_forward_gpu: n_x ({n_x}) and n_y ({n_y}) must be > 0"
        ));
    }
    if n_x % 3 != 0 || n_y % 3 != 0 {
        return Err(anyhow!(
            "gemma4v_apply_full_forward_gpu: n_x ({n_x}) and n_y ({n_y}) must both \
             be multiples of 3 (gemma4v pool kernel size)"
        ));
    }
    let n_patches = (n_x as u64).saturating_mul(n_y as u64);
    if n_patches == 0 || n_patches > u32::MAX as u64 {
        return Err(anyhow!(
            "gemma4v_apply_full_forward_gpu: n_patches ({n_patches}) overflow u32"
        ));
    }
    let n_patches = n_patches as u32;

    let hidden = cfg.hidden_size;
    let patch_size = cfg.patch_size;
    let inner = patch_size
        .checked_mul(patch_size)
        .and_then(|s| s.checked_mul(3))
        .ok_or_else(|| anyhow!("gemma4v_apply_full_forward_gpu: inner overflow"))?;

    let expected_patches = (n_patches as usize).saturating_mul(inner as usize);
    if patches.len() != expected_patches {
        return Err(anyhow!(
            "gemma4v_apply_full_forward_gpu: patches len {} != n_patches*inner = {}*{} = {}",
            patches.len(),
            n_patches,
            inner,
            expected_patches
        ));
    }
    if pos_x.len() != n_patches as usize || pos_y.len() != n_patches as usize {
        return Err(anyhow!(
            "gemma4v_apply_full_forward_gpu: pos_x ({}) / pos_y ({}) length must equal n_patches ({})",
            pos_x.len(),
            pos_y.len(),
            n_patches
        ));
    }

    // --- Stage 1: upload patches + pos_x + pos_y to GPU ---
    let patches_buf = device
        .alloc_buffer(
            expected_patches * 4,
            DType::F32,
            vec![n_patches as usize, inner as usize],
        )
        .map_err(|e| anyhow!("alloc patches: {e}"))?;
    {
        // SAFETY: just-allocated f32 buffer; copy-in is exclusive.
        let dst: &mut [f32] = unsafe {
            std::slice::from_raw_parts_mut(patches_buf.contents_ptr() as *mut f32, expected_patches)
        };
        dst.copy_from_slice(patches);
    }
    let pos_x_buf = device
        .alloc_buffer(
            (n_patches as usize) * 4,
            DType::U32,
            vec![n_patches as usize],
        )
        .map_err(|e| anyhow!("alloc pos_x: {e}"))?;
    {
        // SAFETY: just-allocated U32 buffer; copy-in is exclusive.
        let dst: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(pos_x_buf.contents_ptr() as *mut u32, n_patches as usize)
        };
        dst.copy_from_slice(pos_x);
    }
    let pos_y_buf = device
        .alloc_buffer(
            (n_patches as usize) * 4,
            DType::U32,
            vec![n_patches as usize],
        )
        .map_err(|e| anyhow!("alloc pos_y: {e}"))?;
    {
        // SAFETY: just-allocated U32 buffer.
        let dst: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(pos_y_buf.contents_ptr() as *mut u32, n_patches as usize)
        };
        dst.copy_from_slice(pos_y);
    }

    // ADR-005 iter 124 (W55) + iter 126 (W57): record the preprocessed
    // CPU input as TWO probe stages so the diff harness can compare
    // hf2q ↔ peer at the SAME memory layout.
    //
    // Stage `00_post_patchify` — `[N_patches, P²·3]` flat, hf2q's native
    // layout after `preprocess_gemma4v`'s patchify (HWC `(dy, dx, c)`
    // per row). hf2q-only; the peer's `inp_raw_scaled` is
    // captured pre-patchify so there's no peer counterpart at this
    // point. Useful for self-consistency checks across iters.
    //
    // Stage `00_pre_patchify` — `[3, H, W]` planar CHW (W fastest,
    // matching ggml ne ordering), reconstructed from the patchified
    // tensor by inverting the (py, px, dy, dx, c) permutation. This
    // matches peer's `inp_raw_scaled` byte-for-byte modulo the
    // bilinear-resize/uint8-cast rounding noise that's inherent to the
    // independent preprocessing pipelines. The diff harness can now
    // pair these element-wise without layout-induced false positives.
    if super::vit_dump::is_armed() {
        super::vit_dump::record_f32(
            "00_post_patchify",
            patches,
            vec![n_patches as usize, inner as usize],
        );
        // De-patchify into planar [C, H, W] = [3, n_y*P, n_x*P].
        // After iter-126 (W57) `patches` rows are CHW
        // `(c, dy, dx)` so `patches[row_base + c*P² + dy*P + dx]` ↔
        // planar[c, py*P+dy, px*P+dx]. This is a pure index permutation
        // (no FP arithmetic) so byte-exact.
        let p = patch_size as usize;
        let p2 = p * p;
        let h = (n_y as usize) * p;
        let w = (n_x as usize) * p;
        let mut planar = vec![0f32; 3 * h * w];
        for py in 0..(n_y as usize) {
            for px in 0..(n_x as usize) {
                let patch_idx = py * (n_x as usize) + px;
                let row_base = patch_idx * (inner as usize);
                for dy in 0..p {
                    for dx in 0..p {
                        let pos_in_plane = dy * p + dx;
                        let yy = py * p + dy;
                        let xx = px * p + dx;
                        for c in 0..3 {
                            planar[c * h * w + yy * w + xx] =
                                patches[row_base + c * p2 + pos_in_plane];
                        }
                    }
                }
            }
        }
        super::vit_dump::record_f32("00_pre_patchify", &planar, vec![3, h, w]);
    }

    // --- Stage 2: patch-embed (Linear, no bias) ---
    let patch_w = weights
        .patch_embd_weight()
        .map_err(|e| anyhow!("gemma4v_apply_full_forward_gpu: {e}"))?;
    let patch_embeds = gemma4v_patch_embed_gpu(
        encoder,
        registry,
        device,
        &patches_buf,
        patch_w,
        n_patches,
        inner,
        hidden,
    )?;
    encoder.memory_barrier();
    super::vit_dump::record("01_patch_embd", &patch_embeds);

    // --- Stage 3: dual-table position-embed lookup + add ---
    let (pe_table, pos_size, pe_hidden) = weights
        .position_embd_table_3d()
        .map_err(|e| anyhow!("gemma4v_apply_full_forward_gpu: {e}"))?;
    if pe_hidden != hidden {
        return Err(anyhow!(
            "gemma4v_apply_full_forward_gpu: position_embd hidden ({pe_hidden}) != cfg.hidden_size ({hidden})"
        ));
    }
    let after_pos = gemma4v_apply_position_embed_gpu(
        encoder,
        registry,
        device,
        &patch_embeds,
        pe_table,
        &pos_x_buf,
        &pos_y_buf,
        n_patches,
        pos_size,
        hidden,
    )?;
    encoder.memory_barrier();
    super::vit_dump::record("02_pos_embd", &after_pos);

    // --- Stage 4: 27-block transformer loop ---
    // Build the gemma4v block shape from cfg. head_dim = hidden / num_heads.
    let head_dim = hidden / cfg.num_attention_heads;
    // gemma4v's GQA ratio: num_kv_heads = num_attention_heads / 4 in the
    // production 26B config (4 KV groups). Read from cfg if/when the
    // mmproj parser exposes a kv_head field; until then we infer from
    // the loaded `attn_k.weight` shape — its row count = num_kv_heads
    // * head_dim. This matches W24's per-block test approach.
    let attn_k0 = weights
        .block_tensor(0, "attn_k.weight")
        .map_err(|e| anyhow!("gemma4v_apply_full_forward_gpu: probe num_kv_heads: {e}"))?;
    let attn_k0_rows = attn_k0.shape().first().copied().unwrap_or(0) as u32;
    if attn_k0_rows == 0 || attn_k0_rows % head_dim != 0 {
        return Err(anyhow!(
            "gemma4v_apply_full_forward_gpu: cannot infer num_kv_heads from attn_k.weight \
             row count ({attn_k0_rows}); head_dim = {head_dim}"
        ));
    }
    let num_kv_heads = attn_k0_rows / head_dim;
    let shape = Gemma4VisionBlockShapeGpu {
        hidden,
        num_heads: cfg.num_attention_heads,
        num_kv_heads,
        head_dim,
        intermediate: cfg.intermediate_size,
        rms_norm_eps: cfg.layer_norm_eps,
        // gemma4v rope_theta is fixed at 100.0 per clip.cpp:1336
        // (`hparams.rope_theta = 100.0f` for PROJECTOR_TYPE_GEMMA4V).
        rope_theta: 100.0f32,
    };

    let mut hidden_states = gemma4v_block_forward_gpu(
        encoder, registry, device, weights, &shape, 0, &after_pos, &pos_x_buf, &pos_y_buf,
        n_patches,
    )?;
    encoder.memory_barrier();
    if super::vit_dump::is_armed() {
        super::vit_dump::record("03_block_00", &hidden_states);
    }
    for block_idx in 1..(cfg.num_hidden_layers as usize) {
        hidden_states = gemma4v_block_forward_gpu(
            encoder,
            registry,
            device,
            weights,
            &shape,
            block_idx,
            &hidden_states,
            &pos_x_buf,
            &pos_y_buf,
            n_patches,
        )?;
        encoder.memory_barrier();
        if super::vit_dump::is_armed() {
            super::vit_dump::record(&format!("03_block_{:02}", block_idx), &hidden_states);
        }
    }

    // --- Stage 5: 3×3 spatial avg-pool ---
    // The block output is `[n_patches, hidden]` row-major with patches
    // iterating row-major in (y, x) order (matching pos_y * n_x + pos_x
    // as set by `preprocess_gemma4v`). The pool kernel interprets this
    // as a `[n_y, n_x, hidden]` 3-D tensor — same backing buffer, just a
    // different shape view, no copy needed.
    let pooled =
        gemma4v_avg_pool_3x3_gpu(encoder, registry, device, &hidden_states, n_x, n_y, hidden)?;
    encoder.memory_barrier();
    super::vit_dump::record("30_final_pool", &pooled);

    let pooled_n = ((n_x / 3) as usize) * ((n_y / 3) as usize);
    let pooled_total = pooled_n * (hidden as usize);

    // --- Stage 6: scale by sqrt(hidden) ---
    vit_scale_gpu(
        encoder,
        registry,
        device,
        &pooled,
        pooled_total as u32,
        (hidden as f32).sqrt(),
    )?;
    encoder.memory_barrier();
    super::vit_dump::record("31_pool_sqrt_scale", &pooled);

    // --- Stage 7: std_bias / std_scale normalize ---
    let std_bias = weights
        .get("v.std_bias")
        .ok_or_else(|| anyhow!("gemma4v_apply_full_forward_gpu: missing v.std_bias"))?;
    let std_scale = weights
        .get("v.std_scale")
        .ok_or_else(|| anyhow!("gemma4v_apply_full_forward_gpu: missing v.std_scale"))?;
    let normed = vit_std_bias_scale_gpu(
        encoder,
        registry,
        device,
        &pooled,
        std_bias,
        std_scale,
        pooled_n as u32,
        hidden,
    )?;
    encoder.memory_barrier();
    super::vit_dump::record("32_std_bias_scale", &normed);

    // --- Stage 8: Gemma4ClippableLinear projection ---
    // W59 iter-128: derive `text_hidden` from `element_count()` so the
    // call site is dtype-agnostic. gemma4v stores
    // `mm.input_projection.weight` as F16; the matmul dispatch in
    // `vit_linear_gpu` (used inside `gemma4v_clippable_linear_gpu`)
    // branches on the buffer's dtype.
    let mm0 = weights
        .mm_0_weight()
        .map_err(|e| anyhow!("gemma4v_apply_full_forward_gpu: mm.0.weight: {e}"))?;
    let text_hidden = (mm0.element_count() / (hidden as usize)) as u32;
    if text_hidden == 0 {
        return Err(anyhow!(
            "gemma4v_apply_full_forward_gpu: text_hidden derived from mm.0.weight is 0"
        ));
    }
    let bounds = weights.mm_0_bounds();
    let projected = gemma4v_clippable_linear_gpu(
        encoder,
        registry,
        device,
        &normed,
        mm0,
        &bounds,
        pooled_n as u32,
        hidden,
        text_hidden,
    )?;
    encoder.memory_barrier();
    super::vit_dump::record("33_projector", &projected);

    // --- Stage 9: final no-gain RMSNorm (embedding_post_projection_norm) ---
    let ones = device
        .alloc_buffer(
            (text_hidden as usize) * 4,
            DType::F32,
            vec![text_hidden as usize],
        )
        .map_err(|e| anyhow!("alloc ones: {e}"))?;
    {
        // SAFETY: just-allocated f32 buffer.
        let s: &mut [f32] = unsafe {
            std::slice::from_raw_parts_mut(ones.contents_ptr() as *mut f32, text_hidden as usize)
        };
        for v in s.iter_mut() {
            *v = 1.0;
        }
    }
    let post_proj_rms = vit_rms_norm_gpu(
        encoder,
        registry,
        device,
        &projected,
        &ones,
        pooled_n as u32,
        text_hidden,
        cfg.layer_norm_eps,
    )?;
    super::vit_dump::record("34_post_proj_rms", &post_proj_rms);
    Ok(post_proj_rms)
}
