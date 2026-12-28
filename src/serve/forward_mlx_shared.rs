//! Shared quantized-weight primitives for all architecture forward passes.
//!
//! ADR-038 Step 1: extracted from `src/serve/forward_mlx.rs` to make
//! shared types available to both Gemma 4 and Qwen 3.5 paths without
//! coupling either to the other's module tree.
//!
//! External callers continue to resolve `crate::serve::forward_mlx_shared::X`
//! via the `pub use` shim in `forward_mlx.rs`; remove that shim after
//! ADR-038 Step 3 retires `forward_mlx.rs`.

use crate::core::mlx_safetensors_loader::MlxAffineLinear;
use crate::quantize::imatrix::{intercept_qmatmul_with_hint, ImatrixHint};
use crate::serve::gpu::QuantWeightInfo;
use anyhow::Result;
use mlx_native::ops::dense_gemm::DenseGemmF16Params;
use mlx_native::{
    GgmlQuantizedMatmulParams, GraphSession, MlxBuffer, MlxDevice,
};



pub use super::native_matrix_storage::map_native_gguf_tensor_view;
pub use super::native_projection::{dispatch_qmatmul_head_major_bf16, supports_native_perm021};

// ---------------------------------------------------------------------------
// Cluster 1 — Quantized weight types
// ---------------------------------------------------------------------------

/// ADR-020 AC#5 Iter B — extra metadata + buffers for an mlx-affine
/// (DWQ) packed-U32 weight.  When this is `Some`, the parent
/// [`MlxQWeight`]'s `buffer` is interpreted as packed-U32 affine-quant
/// codes (shape `[N, K/pack_factor]`, dtype `U32`) instead of GGML
/// block-format bytes; `info.ggml_dtype` is unused on the affine path.
///
/// `scales` and `biases` are the per-group `(s, b)` pairs from the
/// DWQ-trained safetensors.  Held as F32 buffers (cast at load time
/// from BF16/F32 depending on the on-disk safetensors dtype) so the
/// kernel can read them without an inline cast.
#[derive(Clone)]
pub struct MlxAffineExtra {
    /// Per-group scales, F32, shape `[N, K/group_size]`.
    pub scales: MlxBuffer,
    /// Per-group biases (zero-points), F32, shape `[N, K/group_size]`.
    pub biases: MlxBuffer,
    /// Quantization bit-width (currently only 4 supported).
    pub bits: u32,
    /// Per-group axis length (currently only 32 supported via `simd4_b4`).
    pub group_size: u32,
}

/// Pre-loaded quantized weight buffer paired with its GGML metadata
/// (or its mlx-affine metadata, when `affine` is `Some`).
pub struct MlxQWeight {
    pub buffer: MlxBuffer,
    pub info: QuantWeightInfo,
    /// `Some(...)` when this weight was loaded from a DWQ-trained mlx
    /// safetensors overlay.  `None` for the default GGML-block-loaded
    /// path.  Routing in `dispatch_qmatmul` checks `affine.is_some()`
    /// FIRST and skips both the F32 and GGML branches when set.
    pub affine: Option<MlxAffineExtra>,
    /// Legacy optional compute copy used by callers that explicitly provide
    /// F16 weights for prefill. Ordinary Gemma GGUF loading never populates
    /// this field and its storage inventory rejects it. The shared type keeps
    /// the field for existing family/overlay graph structures.
    pub f16_shadow: Option<MlxBuffer>,
    /// ADR-029 iter-175 Step 1d — pre-baked dispatch record for the
    /// Q6_K NR2 decode-m=1 mat-vec hot path.  Lazy-init on the first
    /// `dispatch_qmatmul` call (held in a `OnceLock` so the bake cost
    /// is amortized across the model's lifetime).
    ///
    /// `OnceLock<Option<DispatchRecord>>` encodes three states:
    ///   - `OnceLock` empty: not yet attempted (will try on first call)
    ///   - `Some(None)`: bake attempted but not applicable (wrong dtype,
    ///     env-flag off, etc.); caller falls back to the unbaked path
    ///   - `Some(Some(rec))`: bake succeeded; caller uses the fast path
    ///
    /// Gated by [`mlx_native::ops::quantized_matmul_ggml::build_q6k_nr2_m1_record`]
    /// — only Q6_K with `HF2Q_Q6K_MV_NR2` truthy is bakeable through
    /// this slot.  Other weight types (Q8_0, Q5_K, Q4_K, F32, affine,
    /// F16 shadow) keep using the legacy dispatch path until additional
    /// bake helpers land in later substeps.
    pub decode_record_q6k_m1: std::sync::OnceLock<Option<mlx_native::DispatchRecord>>,
}

impl Clone for MlxQWeight {
    fn clone(&self) -> Self {
        Self {
            buffer: self.buffer.clone(),
            info: self.info,
            affine: self.affine.clone(),
            f16_shadow: None,
            // Dispatch records are an execution cache, not matrix identity.
            // A cloned model-local handle lazily bakes its own record while
            // retaining the same underlying artifact-backed buffer owner.
            decode_record_q6k_m1: std::sync::OnceLock::new(),
        }
    }
}

/// How a head-major BF16 activation reached an ordinary native projection.
/// Both routes retain the weight's declared storage bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadMajorQmatmulRoute {
    /// The stored codec has a kernel that consumes `[heads, tokens, dim]`
    /// directly.
    DirectPerm021,
    /// Only the activation was permuted to `[tokens, hidden]` F32 before the
    /// ordinary stored-weight projection.
    ActivationPermute,
}

impl MlxQWeight {
    /// Build `GgmlQuantizedMatmulParams` for a mat-vec dispatch.
    ///
    /// `m` is the number of input tokens (1 for decode).
    pub fn matmul_params(&self, m: u32) -> Result<GgmlQuantizedMatmulParams> {
        Ok(GgmlQuantizedMatmulParams {
            m,
            n: self.info.rows as u32,
            k: self.info.cols as u32,
            ggml_type: self.info.ggml_dtype,
        })
    }

    /// AC#5 Iter B — construct an affine-mode `MlxQWeight` from a
    /// loaded `MlxAffineLinear` (the safetensors loader's runtime
    /// representation).  Uploads the packed-U32 weight + F32 scales +
    /// F32 biases to GPU buffers.
    ///
    /// The `info.ggml_dtype` is stamped to `GgmlType::F32` as a sentinel
    /// (unused on the affine path; routing gates on `affine.is_some()`
    /// before the F32 check).  `info.rows = N`, `info.cols = K`.
    pub fn from_mlx_affine_linear(device: &MlxDevice, linear: &MlxAffineLinear) -> Result<Self> {
        if linear.bits != 4 {
            anyhow::bail!(
                "MlxQWeight::from_mlx_affine_linear: only bits=4 supported in AC#5 Iter B; got {}",
                linear.bits
            );
        }
        if linear.group_size != 32 {
            anyhow::bail!(
                "MlxQWeight::from_mlx_affine_linear: only group_size=32 supported in AC#5 Iter B; got {}",
                linear.group_size
            );
        }
        let n = linear.n;
        let k = linear.k;
        let pack_factor = (32 / linear.bits) as usize;
        if k % pack_factor != 0 {
            anyhow::bail!(
                "MlxQWeight::from_mlx_affine_linear: K ({k}) must be divisible by pack_factor ({pack_factor})"
            );
        }
        let k_packed = k / pack_factor;
        let groups_per_row = k / linear.group_size;

        // Pack the unpacked u8 codes back to U32 mlx-on-disk layout
        // (low nibble at slot 0).  Mirrors mlx/ops.cpp:4762-4772.
        let mut packed = vec![0u32; n * k_packed];
        for row in 0..n {
            for kp in 0..k_packed {
                let mut word: u32 = 0;
                for j in 0..pack_factor {
                    let code = linear.q_int[row * k + kp * pack_factor + j] as u32;
                    debug_assert!(code <= 0xF);
                    word |= (code & 0xF) << (j * 4);
                }
                packed[row * k_packed + kp] = word;
            }
        }

        let mut weight_buf = device
            .alloc_buffer(
                n * k_packed * std::mem::size_of::<u32>(),
                mlx_native::DType::U32,
                vec![n, k_packed],
            )
            .map_err(|e| anyhow::anyhow!("affine weight alloc: {e}"))?;
        weight_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow::anyhow!("affine weight slice: {e}"))?
            .copy_from_slice(&packed);

        let mut scales_buf = device
            .alloc_buffer(
                n * groups_per_row * std::mem::size_of::<f32>(),
                mlx_native::DType::F32,
                vec![n, groups_per_row],
            )
            .map_err(|e| anyhow::anyhow!("affine scales alloc: {e}"))?;
        scales_buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("affine scales slice: {e}"))?
            .copy_from_slice(&linear.scales);

        let mut biases_buf = device
            .alloc_buffer(
                n * groups_per_row * std::mem::size_of::<f32>(),
                mlx_native::DType::F32,
                vec![n, groups_per_row],
            )
            .map_err(|e| anyhow::anyhow!("affine biases alloc: {e}"))?;
        biases_buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("affine biases slice: {e}"))?
            .copy_from_slice(&linear.biases);

        Ok(Self {
            buffer: weight_buf,
            info: QuantWeightInfo {
                ggml_dtype: mlx_native::GgmlType::F32, // sentinel; affine path bypasses it
                rows: n,
                cols: k,
            },
            affine: Some(MlxAffineExtra {
                scales: scales_buf,
                biases: biases_buf,
                bits: linear.bits,
                group_size: linear.group_size as u32,
            }),
            f16_shadow: None,
            decode_record_q6k_m1: std::sync::OnceLock::new(),
        })
    }
}

/// ADR-020 AC#5 Iter C2.2/C2.3 — stacked mlx-affine MoE expert weights
/// for one (role, layer) tuple.  Each buffer holds the full expert
/// stack in row-major order: `weight[e, n, k_packed]` U32,
/// `scales[e, n, k/group_size]` BF16, `biases[e, n, k/group_size]` BF16.
///
/// Consumed by the MoE-id dispatch path (Iter C2.3) via
/// `mlx_native::quantized_matmul_id_into` (same packed-U32 kernel
/// that mlx-lm uses).  BF16 scales/biases are the kernel's native
/// dtype — F32 input from `MlxAffineLinear::scales`/`biases` is cast
/// at upload time inside `MlxAffineMoeStack::from_per_expert_linears`.
#[derive(Clone)]

pub struct MlxAffineMoeStack {
    /// Packed-U32 weight stack `[n_experts, N, K/pack_factor]`.
    pub weight: MlxBuffer,
    /// BF16 scales stack `[n_experts, N, K/group_size]`.
    pub scales: MlxBuffer,
    /// BF16 biases stack `[n_experts, N, K/group_size]`.
    pub biases: MlxBuffer,
    /// Output dim per expert.
    pub n: usize,
    /// Input dim per expert.
    pub k: usize,
    /// Quant bit-width (4 in Iter C2.x).
    pub bits: u32,
    /// Per-group axis length (32 in Iter C2.x).
    pub group_size: u32,
    /// Number of experts.
    pub num_experts: usize,
}

/// Helper: load a GGUF tensor as raw quantized bytes into an MlxQWeight.
///
/// The tensor name is looked up in the GGUF file, its raw GGML block data
/// is copied into a new MlxBuffer, and the `QuantWeightInfo` is derived
/// from the tensor's metadata (shape and GGML type).
pub(crate) fn load_gguf_qweight(
    gguf: &mlx_native::gguf::GgufFile,
    name: &str,
    device: &MlxDevice,
) -> Result<MlxQWeight> {
    let full_name = if name.ends_with(".weight") {
        name.to_string()
    } else {
        format!("{name}.weight")
    };
    let info = gguf
        .tensor_info(&full_name)
        .ok_or_else(|| crate::serve::load_diagnostic::MissingGgufTensor::new(full_name.clone()))?;
    anyhow::ensure!(
        info.shape.len() == 2,
        "native GGUF weight {full_name} must be rank 2, got shape {:?}",
        info.shape
    );
    let buffer = gguf
        .load_tensor(&full_name, device)
        .map_err(|e| anyhow::anyhow!("load {}: {e}", full_name))?;

    // Shape: [rows, cols] for 2D weight matrices.
    let rows = info.shape[0];
    let cols = info.shape[1];

    Ok(MlxQWeight {
        buffer,
        info: QuantWeightInfo {
            ggml_dtype: info.ggml_type,
            rows,
            cols,
        },
        affine: None,
        f16_shadow: None,
        decode_record_q6k_m1: std::sync::OnceLock::new(),
    })
}

/// ADR-022 P1.9 — APEX-format Gemma4 GGUFs preserve `ffn_gate_inp.weight`
/// (router projection) as F32 for accuracy. mlx-native's
/// `quantized_matmul_ggml` correctly refuses F32 because the GGML block
/// kernels require block-format input; this wrapper routes F32 to the
/// dense F32 matmul kernel that mlx-native already ships.
///
/// Takes `registry` and `device` separately to avoid borrow conflicts on
/// `GpuContext` (registry is `&mut`, device is `&`).
#[allow(clippy::too_many_arguments)]

pub fn dispatch_qmatmul(
    session: &mut GraphSession<'_>,
    registry: &mut mlx_native::KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxQWeight,
    output: &MlxBuffer,
    m: u32,
    imatrix_hint: ImatrixHint<'_>,
) -> Result<()> {
    qmatmul_preamble(session, input, weight, output, m, imatrix_hint)?;

    // ADR-020 AC#5 Iter C — affine route MUST be checked first (before
    // F32/GGML).  When `weight.affine` is `Some`, the buffer holds
    // packed-U32 mlx-affine codes and `info.ggml_dtype` is a sentinel.
    if let Some(extra) = weight.affine.as_ref() {
        if extra.bits != 4 || extra.group_size != 32 {
            return Err(anyhow::anyhow!(
                "dispatch_qmatmul affine: only bits=4, group_size=32 supported in AC#5 Iter C; got bits={} gs={}",
                extra.bits,
                extra.group_size,
            ));
        }
        let n = weight.info.rows as u32;
        let k = weight.info.cols as u32;
        // Per-call meta buffer [M, N, K, group_size] — M varies per
        // dispatch (decode m=1 vs prefill m≥2), so it can't be cached
        // on the weight.
        let mut meta = device
            .alloc_buffer(16, mlx_native::DType::U32, vec![4])
            .map_err(|e| anyhow::anyhow!("affine meta alloc: {e}"))?;
        meta.as_mut_slice::<u32>()
            .map_err(|e| anyhow::anyhow!("affine meta slice: {e}"))?
            .copy_from_slice(&[m, n, k, extra.group_size]);
        return mlx_native::ops::qmm_affine::dispatch_qmm_affine_t_packed_simd4_b4(
            session.encoder_mut(),
            registry,
            device.metal_device(),
            input,
            &weight.buffer,
            &extra.scales,
            &extra.biases,
            output,
            &meta,
            m,
            n,
            k,
            extra.group_size,
            extra.bits,
        )
        .map_err(|e| anyhow::anyhow!("qmm_affine_t_packed_simd4_b4 failed: {e}"));
    }

    // ADR-029 iter-28 H29 / iter-30 H29-speed — F16 pre-dequant fast path.
    //
    // When a quantized weight has been pre-dequantized to F16 at load
    // by an explicit caller outside the ordinary Gemma GGUF loader,
    // route m > MM_ROUTING_THRESHOLD (= 8, prefill) through the V2-tile
    // F16-weight × F32-input mat-mat kernel (`hf2q_mul_mm_tensor_v2_f16`).
    // This is the F16-input analog of the V2 quantized kernel — same
    // 64×128 tile + direct-device B-read — without the per-call dequant
    // work inside the matmul.  Peer's gemma4 strategy.
    //
    // Decode m=1 still routes through the quantized branch below (the
    // dequant cost is amortized over fewer dispatches, and the m=1 mv
    // kernel is bandwidth-bound — no clear win for F16 there).
    if m > mlx_native::ops::quantized_matmul_ggml::MM_ROUTING_THRESHOLD {
        if let Some(ref f16w) = weight.f16_shadow {
            let n = weight.info.rows as u32;
            let k = weight.info.cols as u32;
            return mlx_native::ops::quantized_matmul_ggml::dispatch_mm_v2_f16(
                session.encoder_mut(),
                registry,
                device,
                f16w,
                input,
                output,
                m,
                n,
                k,
            )
            .map_err(|e| anyhow::anyhow!("dispatch_qmatmul F16-shadow V2 path failed: {e}"));
        }
    }

    if weight.info.ggml_dtype == mlx_native::GgmlType::BF16 {
        let params = mlx_native::DenseMmBf16F32Params {
            m,
            n: weight.info.rows as u32,
            k: weight.info.cols as u32,
            src0_batch: 1,
            src1_batch: 1,
        };
        return mlx_native::dense_matmul_bf16_f32_tensor(
            session.encoder_mut(),
            registry,
            device,
            &weight.buffer,
            input,
            output,
            &params,
        )
        .map_err(|e| anyhow::anyhow!("dense_matmul_bf16_f32_tensor failed: {e}"));
    }

    if weight.info.ggml_dtype == mlx_native::GgmlType::F32 {
        // F32 dense path.  Weight buffer holds [n_rows, k_cols] f32 row-major.
        //
        // ADR-029 iter-18 (H26): for m=1 (decode), the matrix-MATRIX tile
        // kernel `dense_matmul_f32_f32_tensor` wastes 87.5% of its 8x8 SIMD-
        // group-matrix tile (uses 1 row of input out of 8 loaded).  Route
        // m=1 dispatches through `dispatch_dense_matvec_f32` (mat-VECTOR
        // kernel, MTLSize threads=32x2, 4 rows/dst x 2 SGs) which matches
        // peer's `kernel_mul_mv_f32_f32` pattern.  Gemma4 router_proj
        // (ffn_gate_inp F32 [2816,128]) measured ~73 µs/layer via the
        // mat-mat kernel under HF2Q_FFN_SPLIT bisect; the mat-vec kernel
        // is bandwidth-bound at ~7-10 µs/layer = ~63 µs/layer x 30 layers
        // = ~1.9 ms/tok savings if H26 holds.  Opt-out via
        // HF2Q_F32_MATVEC=0 (legacy mat-mat path); default ON for m=1.
        let n = weight.info.rows as u32;
        let k = weight.info.cols as u32;
        let f32_matvec_default = std::env::var("HF2Q_F32_MATVEC")
            .ok()
            .map(|v| !matches!(v.as_str(), "0" | "false" | "off"))
            .unwrap_or(true);
        if m == 1 && f32_matvec_default {
            let params = DenseGemmF16Params { m, n, k };
            return mlx_native::ops::dense_gemm::dispatch_dense_matvec_f32(
                session.encoder_mut(),
                registry,
                device.metal_device(),
                input,
                &weight.buffer,
                output,
                &params,
            )
            .map_err(|e| anyhow::anyhow!("dispatch_dense_matvec_f32 failed: {e}"));
        }
        // m>=2 (prefill) or opt-out: fall back to mat-mat tile kernel.
        let params = mlx_native::DenseMmF32F32Params {
            m,
            n,
            k,
            src0_batch: 1,
            src1_batch: 1,
        };
        return mlx_native::dense_matmul_f32_f32_tensor(
            session.encoder_mut(),
            registry,
            device,
            &weight.buffer,
            input,
            output,
            &params,
        )
        .map_err(|e| anyhow::anyhow!("dense_matmul_f32_f32_tensor failed: {e}"));
    }

    // Native F16 weight tensor from GGUF (NOT the Q*→F16 shadow path above).
    //
    // Some convert pipelines, including hf2q's own (`should_emit_f16_for_kquant`
    // in `src/quantize/layer_mix.rs`), emit raw F16 for tensors whose row length
    // isn't a multiple of the K-quant super-block size (256) — e.g. Gemma 4
    // 26B-A4B's `ffn_down.weight` (intermediate=2112) and `ffn_down_exps.weight`
    // (moe_intermediate=704).  Community quants (bartowski, unsloth) instead
    // fall back to 32-aligned legacy quants (Q5_1 / IQ4_NL / Q8_0); both
    // patterns are valid per the GGUF spec and the peer accepts either.
    //
    // `quantized_matmul_ggml` below only handles Q-family block types, so
    // F16 weights would error there ("does not support F16").  Route them to
    // the matching F16 kernels — F16 weight × F32 input → F32 output — at
    // both prefill (m > 1, `dispatch_mm_v2_f16`) and decode (m = 1,
    // `dispatch_dense_matvec_f16w_f32io`).  These are the same kernels used
    // by the F16-shadow prefill path above, plus the decode-m=1 matvec
    // already used by lm_head's F16 weight when present.
    if weight.info.ggml_dtype == mlx_native::GgmlType::F16 {
        let n = weight.info.rows as u32;
        let k = weight.info.cols as u32;
        if m == 1 {
            let params = DenseGemmF16Params { m, n, k };
            return mlx_native::ops::dense_gemm::dispatch_dense_matvec_f16w_f32io(
                session.encoder_mut(),
                registry,
                device.metal_device(),
                input,
                &weight.buffer,
                output,
                &params,
            )
            .map_err(|e| {
                anyhow::anyhow!("dispatch_dense_matvec_f16w_f32io (native F16) failed: {e}")
            });
        }
        return mlx_native::ops::quantized_matmul_ggml::dispatch_mm_v2_f16(
            session.encoder_mut(),
            registry,
            device,
            &weight.buffer,
            input,
            output,
            m,
            n,
            k,
        )
        .map_err(|e| anyhow::anyhow!("dispatch_mm_v2_f16 (native F16) failed: {e}"));
    }

    // ADR-029 iter-175 Step 1d — Q6_K NR2 decode-m=1 fast path via
    // pre-baked DispatchRecord.  Eliminates per-call HashMap pipeline
    // lookup, MTLSize::new, ggml_type match arms, and
    // GgmlMatvecGpuParams struct construction.
    //
    // Falls through to the legacy path when:
    //   - bake returns None (HF2Q_Q6K_MV_NR2 disabled)
    //   - first call ever fails to compile the PSO
    // The legacy path is what handles all other dtypes (Q8_0, Q4_K,
    // Q5_K, etc.) — those gain fast paths in subsequent substeps.
    //
    // Pre-conditions established by earlier branches in this function:
    //   - weight.affine.is_none() (would have returned at affine block)
    //   - weight.f16_shadow not applicable at m=1 (only consulted at
    //     m > MM_ROUTING_THRESHOLD)
    //   - weight.info.ggml_dtype != F32 (would have returned at F32 block)
    //   - weight.info.ggml_dtype != F16 (would have returned at F16 block)
    if m == 1 && weight.info.ggml_dtype == mlx_native::GgmlType::Q6_K {
        let n = weight.info.rows as u32;
        let k = weight.info.cols as u32;
        let record_opt = weight.decode_record_q6k_m1.get_or_init(|| {
            mlx_native::ops::quantized_matmul_ggml::build_q6k_nr2_m1_record(
                registry,
                device.metal_device(),
                n,
                k,
            )
            .ok()
            .flatten()
        });
        if let Some(record) = record_opt {
            session
                .encoder_mut()
                .dispatch_record(record, &[&weight.buffer, input, output]);
            return Ok(());
        }
    }

    let params = weight.matmul_params(m)?;
    session
        .quantized_matmul_ggml(registry, device, input, &weight.buffer, output, &params)
        .map_err(|e| anyhow::anyhow!("quantized_matmul_ggml failed: {e}"))
}

/// Imatrix intercept and capture-mode range annotation of a dense matmul
/// dispatch, shared by [`dispatch_qmatmul`] and the Gemma 4 decode dense
/// selector (`gemma4::decode_dense`).
pub(crate) fn qmatmul_preamble(
    session: &mut GraphSession<'_>,
    input: &MlxBuffer,
    weight: &MlxQWeight,
    output: &MlxBuffer,
    m: u32,
    imatrix_hint: ImatrixHint<'_>,
) -> Result<()> {
    // ADR-033 §Pi Stage 2 — imatrix collector intercept (inline-hint API).
    //
    // When a Phase-B driver has installed an `ImatrixCollector`, capture
    // the input activations BEFORE the matmul fires. The hint is a
    // cheap inline enum (no thread-local, no allocation) that the
    // intercept formats lazily only when a collector is present.
    //
    // In the production decode path (no collector installed), the
    // intercept adds one `is_active()` load + branch and falls through —
    // the materialize closure (which would `commit_and_wait` and read
    // the input buffer to host) is never invoked.
    //
    // Per ADR-033 §Risk 2 amendment (2026-05-19): Metal-native
    // accumulation is acceptable; we read the input buffer post-sync on
    // this same Metal-backed GraphSession instead of re-running on CPU.
    intercept_qmatmul_with_hint(imatrix_hint, m as usize, weight.info.cols, || {
        // Materialize the input buffer. We must drain any pending GPU
        // work that wrote to `input` before reading it on the host,
        // AND rotate to a fresh CB so subsequent dispatches don't
        // hit Metal's `MTLCommandBufferStatusCommitted` assertion.
        // `commit_wait_and_rotate` is a hard sync — only acceptable
        // because this closure is gated on collector-present.
        if let Err(e) = session.encoder_mut().commit_wait_and_rotate() {
            eprintln!("[hf2q imatrix intercept] commit_wait_and_rotate failed: {e}");
            return None;
        }
        match input.as_slice::<f32>() {
            Ok(slice) => Some(slice.to_vec()),
            Err(e) => {
                eprintln!("[hf2q imatrix intercept] input.as_slice::<f32>() failed: {e}");
                None
            }
        }
    })
    .map_err(|e| anyhow::anyhow!("imatrix intercept: {e}"))?;

    // ADR-029 iter-40 H40 — annotate the next-captured dispatch with this
    // call's exact reads/writes so the graph_opt reorder pass (graph.rs
    // `ComputeGraph::reorder`) can detect non-conflicts between adjacent
    // dispatches (e.g. Q/K/V which write to disjoint outputs from the
    // same input).  Without per-dispatch annotation, the prior
    // `barrier_between` carries the union of write targets and the reorder
    // pass treats the dispatches as conflicting.  The annotation only
    // takes effect in `begin_recorded` mode (HF2Q_GRAPH_OPT_PREFILL=1).
    //
    // ADR-029 iter-175 Step 1c — gate on `is_capturing()`.  Previously
    // this block unconditionally heap-allocated two `Vec<MemRange>` per
    // `dispatch_qmatmul` call (~91/token: QKV proj × 3 × 30 layers +
    // lm_head). `CommandEncoder::set_pending_buffer_ranges` doc:
    // "Only meaningful in capture mode — has no effect on direct-dispatch."
    // In production decode (capture None), the allocated vectors were
    // taken + dropped on the next encode call — ~182 heap allocs/token
    // of pure waste. First substep of multi-week DispatchRecord refactor.
    //
    // Weights are read-only (never mutated post-load), so we annotate
    // reads=[input] only — weight RANGES would force conservative
    // RAW-conflict checks against the load-time dequant pass that ran
    // hours ago (already complete, no live dependency).
    {
        let encoder = session.encoder_mut();
        if encoder.is_capturing() {
            let input_range = {
                let start = input.contents_ptr() as usize;
                (start, start + input.byte_len())
            };
            let output_range = {
                let start = output.contents_ptr() as usize;
                (start, start + output.byte_len())
            };
            encoder.set_pending_buffer_ranges(vec![input_range], vec![output_range]);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Cluster 2 — DWQ overlay parsing
// ---------------------------------------------------------------------------

/// ADR-020 AC#5 Iter D — classification of `blk.{i}.<role>` stems
/// emitted by `hf2q dwq-train`.  Drives slot-routing in
/// [`MlxModelWeights::apply_dwq_overlay`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DwqOverlayRole {
    AttnQ,
    AttnK,
    AttnV,
    AttnOutput,
    FfnGate,
    FfnUp,
    FfnDown,
    /// Per-expert MoE tensor (`ffn_gate.{e}`, `ffn_up.{e}`,
    /// `ffn_down.{e}`); skipped in Iter D, handled in Iter C2.
    MoeExpert,
    /// Stem doesn't match any known DWQ role.
    Unknown,
}

/// ADR-020 AC#5 Iter D — parse the DWQ safetensors metadata header,
/// extracting `(bits, group_size)`.  Defaults `(4, 32)` if the
/// metadata is absent (legacy DWQ output).  Returns an error if a
/// `format` field is present but doesn't match `mlx-affine-dwq-v1`.
pub fn parse_dwq_overlay_metadata(
    metadata: Option<&std::collections::HashMap<String, String>>,
) -> Result<(u32, usize)> {
    match metadata {
        Some(meta) => {
            if let Some(format_str) = meta.get("format") {
                if format_str != "mlx-affine-dwq-v1" {
                    anyhow::bail!(
                        "DWQ overlay: unsupported format '{}' (expected 'mlx-affine-dwq-v1')",
                        format_str
                    );
                }
            }
            let bits = meta
                .get("bits")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(4u32);
            let group_size = meta
                .get("group_size")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(32usize);
            Ok((bits, group_size))
        }
        None => Ok((4u32, 32usize)),
    }
}

/// Classify a DWQ stem's role token (the part after `blk.{i}.`).
pub fn parse_dwq_overlay_role(role: &str) -> DwqOverlayRole {
    match role {
        "attn_q" => DwqOverlayRole::AttnQ,
        "attn_k" => DwqOverlayRole::AttnK,
        "attn_v" => DwqOverlayRole::AttnV,
        "attn_output" => DwqOverlayRole::AttnOutput,
        "ffn_gate" => DwqOverlayRole::FfnGate,
        "ffn_up" => DwqOverlayRole::FfnUp,
        "ffn_down" => DwqOverlayRole::FfnDown,
        r if r.starts_with("ffn_gate_up.")
            || r.starts_with("ffn_gate.")
            || r.starts_with("ffn_up.")
            || r.starts_with("ffn_down.") =>
        {
            DwqOverlayRole::MoeExpert
        }
        _ => DwqOverlayRole::Unknown,
    }
}

/// ADR-020 AC#5 Iter C2.2 — base role buckets for stacked MoE expert
/// loading.  An expert stem `ffn_gate_up.{N}` maps to `GateUp`,
/// `ffn_down.{N}` → `Down`, `ffn_gate.{N}` → `Gate`, `ffn_up.{N}` →
/// `Up`.  GateUp is the FUSED case (qwen3.5 GGUF `ffn_gate_up_exps`);
/// Gate + Up separately is the unfused case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeBaseRole {
    GateUp,
    Gate,
    Up,
    Down,
}

/// Parse a per-expert MoE stem's role suffix (e.g. `ffn_gate_up.13`)
/// into `(MoeBaseRole, expert_idx)`.  Returns `None` if the role does
/// not match a known per-expert pattern.
pub fn parse_dwq_moe_expert_role(role: &str) -> Option<(MoeBaseRole, usize)> {
    // `ffn_gate_up.` must be checked before `ffn_gate.` to avoid the
    // longer prefix being consumed as `Gate.up.{e}` (which would be
    // "Gate" with a stray `up.` suffix).
    let (base, rest) = if let Some(rest) = role.strip_prefix("ffn_gate_up.") {
        (MoeBaseRole::GateUp, rest)
    } else if let Some(rest) = role.strip_prefix("ffn_gate.") {
        (MoeBaseRole::Gate, rest)
    } else if let Some(rest) = role.strip_prefix("ffn_up.") {
        (MoeBaseRole::Up, rest)
    } else if let Some(rest) = role.strip_prefix("ffn_down.") {
        (MoeBaseRole::Down, rest)
    } else {
        return None;
    };
    rest.parse::<usize>().ok().map(|e| (base, e))
}

// ---------------------------------------------------------------------------
// Cluster 3 — Norm dispatch helpers
// ---------------------------------------------------------------------------

/// Buffers + shape for a single per-head RMS-norm dispatch.
///
/// Grouped out of `dispatch_rms_norm_unit_perhead` (was 8 positional
/// args). The I/O buffers and the `(rows, dim)` shape describe *what*
/// the kernel operates on; `encoder`/`registry`/`device` describe *where*
/// it runs. Separating the two groups makes call sites scannable.
pub struct RmsNormPerHeadArgs<'a> {
    /// F32 `[rows, dim]` input tensor.
    pub input: &'a MlxBuffer,
    /// F32 `[rows, dim]` output tensor (separate buffer; kernel does not
    /// support in-place).
    pub output: &'a MlxBuffer,
    /// Constant params buffer (`dim`, `eps`) — pre-populated at load time.
    pub params_buf: &'a MlxBuffer,
    /// Number of rows (per-layer: `num_kv_heads`, or `seq_len * num_kv_heads`
    /// in the batched prefill path).
    pub rows: u32,
    /// Per-row element count (per-layer `head_dim`).
    pub dim: u32,
}

/// Dispatch per-head RMS norm without learned scale (unit norm, f32).
///
/// Same as `dispatch_rms_norm_perhead` but uses `rms_norm_no_scale_f32`
/// (no weight buffer — just unit normalization).
///
/// ADR-028 iter-338 — env-gated V2 (float4 + simd_sum) variant when
/// `dim % 4 == 0`, mirroring mlx-native ops/rms_norm.rs:662-683 pattern
/// that the iter-310 V2 dispatcher uses.  This was a V2-bypass site:
/// the function was authored before the V2 dispatcher existed and
/// directly gets the v1 pipeline by name.  Default-ON via
/// `HF2Q_RMS_NORM_V2`; opt-out via `=0`/`false`/`off`.
pub fn dispatch_rms_norm_unit_perhead(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut mlx_native::KernelRegistry,
    device: &mlx_native::metal::DeviceRef,
    args: &RmsNormPerHeadArgs<'_>,
) -> Result<()> {
    // Inline V2 env-gate (mirrors iter-326 inline pattern; preserves
    // debug→serve module boundary).
    let v2_env_off = matches!(
        std::env::var("HF2Q_RMS_NORM_V2").ok().as_deref(),
        Some(v) if v.eq_ignore_ascii_case("0")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
    );
    let use_v2 = (args.dim % 4 == 0) && !v2_env_off;
    let kernel_name = if use_v2 {
        "rms_norm_no_scale_f32_v2"
    } else {
        "rms_norm_no_scale_f32"
    };
    let pipeline = registry
        .get_pipeline(kernel_name, device)
        .map_err(|e| anyhow::anyhow!("{kernel_name} pipeline: {e}"))?;
    let mut tg_size = std::cmp::min(256, args.dim.next_power_of_two()) as u64;
    if use_v2 && tg_size < 32 {
        tg_size = 32;
    }
    let shared_mem_bytes = if use_v2 {
        // V2 only needs n_sg = tg_size/32 floats; allocate at least 32
        // so partial-warp tg_sizes are safe (matches rms_norm.rs:679-681).
        (tg_size / 32).max(1) * 4
    } else {
        tg_size * 4
    };
    encoder.encode_threadgroups_with_shared(
        pipeline,
        &[(0, args.input), (1, args.output), (2, args.params_buf)],
        &[(0, shared_mem_bytes)],
        mlx_native::MTLSize::new(args.rows as u64, 1, 1),
        mlx_native::MTLSize::new(tg_size, 1, 1),
    );
    Ok(())
}

/// ADR-029 iter-175 Step 1f — cached fast-path wrapper for hidden-size
/// F32 `rms_norm` decode dispatches.
///
/// On first call, lazily bakes a `DispatchRecord` via
/// `build_rms_norm_decode_record(F32, 1, hs)` into the shared `cache`
/// slot.  On subsequent calls (the steady state), the encoder fires
/// `dispatch_record` directly — skipping the `KernelRegistry::get_pipeline`
/// HashMap lookup, `MTLSize::new` × 2, `dim.next_power_of_two`, shmem
/// calculation, and `set_op_kind` indirection (~50 ns total per call).
///
/// Caller contract: input/weight/output dtype must all be F32, rows=1,
/// dim=hs.  These match the four production `rms_norm` call sites in
/// `encode_one_layer` (pre-FF norm, pre-FF norm 2, router norm,
/// post-FF norm 1) which hit ~120 dispatches/decode-tok on gemma4 APEX-Q5_K_M.
///
/// Falls through to unbaked `session.rms_norm` when the bake returns
/// None (unsupported dtype, pipeline-lookup failure).
///
/// `#[inline(always)]` per ADR-029 Step 1f2 — the call-site inlining
/// is the load-bearing optimization (without it, Step 1f bench was
/// neutral despite ~120 dispatches/tok coverage).  Step 1d's win at
/// the inline `dispatch_qmatmul` fast-path branch motivated this.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rms_norm_f32_hs_cached(
    cache: &std::sync::OnceLock<Option<mlx_native::DispatchRecord>>,
    session: &mut mlx_native::graph::GraphSession<'_>,
    reg: &mut mlx_native::KernelRegistry,
    metal_dev: &mlx_native::metal::DeviceRef,
    input: &mlx_native::MlxBuffer,
    weight: &mlx_native::MlxBuffer,
    output: &mlx_native::MlxBuffer,
    params: &mlx_native::MlxBuffer,
    hs: u32,
) -> Result<()> {
    let rec = cache.get_or_init(|| {
        mlx_native::ops::rms_norm::build_rms_norm_decode_record(
            reg,
            metal_dev,
            mlx_native::DType::F32,
            1,
            hs,
        )
        .ok()
        .flatten()
    });
    if let Some(r) = rec {
        session
            .encoder_mut()
            .dispatch_record(r, &[input, weight, output, params]);
        return Ok(());
    }
    session
        .rms_norm(reg, metal_dev, input, weight, output, params, 1, hs)
        .map_err(|e| anyhow::anyhow!("rms_norm cached fallback: {e}"))
}

// ---------------------------------------------------------------------------
// Cluster 4 — cosine_pairwise_f32 (standalone)
// ---------------------------------------------------------------------------

/// dumps of the same SDPA-output shape.
///
/// (Wired by iter-108b's release-check.sh Gate 5 harness; the audit
/// binaries iter23/24_audit.rs will switch from `python3 cosine_sim.py`
/// to a direct call into this function in iter-108b.  No in-tree
/// caller as of iter-108a — the surface is designed for the iter-108b
/// release-check entry point + the unit tests below.)
#[allow(dead_code)]
pub fn cosine_pairwise_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "cosine vectors must match length");
    let n = a.len().min(b.len());
    let mut dot: f64 = 0.0;
    let mut na2: f64 = 0.0;
    let mut nb2: f64 = 0.0;
    for i in 0..n {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na2 += x * x;
        nb2 += y * y;
    }
    let na = na2.sqrt();
    let nb = nb2.sqrt();
    if na == 0.0 || nb == 0.0 {
        f32::NAN
    } else {
        (dot / (na * nb)) as f32
    }
}
