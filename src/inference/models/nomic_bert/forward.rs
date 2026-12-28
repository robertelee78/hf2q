//! nomic-bert encoder forward pass on Metal GPU (ADR-005 Phase 2b, Task #16).
//!
//! Composes the per-block topology that matches the peer's `llm_build_bert`
//! with `arch == LLM_ARCH_NOMIC_BERT`:
//!
//! ```text
//!   inpL  = LayerNorm(token_embd[ids] + maybe token_types[type_ids])
//!   for il in 0..N:
//!       cur = inpL
//!       qkv  = ffn_up_style_linear(cur, attn_qkv.weight)   // [seq, 3*hidden]
//!       q, k, v = split_qkv(qkv)                             // each [seq, hidden]
//!       q = rope_neox(q, freq_base, n_rot=head_dim)
//!       k = rope_neox(k, freq_base, n_rot=head_dim)
//!       y = bidirectional_attn_with_mask(q, k, v)            // [seq, hidden]
//!       y = linear(y, attn_output.weight, attn_output.bias?)  // [seq, hidden]
//!       cur = LayerNorm(y + cur, attn_output_norm)            // post-attn LN
//!       up    = linear(cur, ffn_up.weight)                    // [seq, n_ff]
//!       gate  = linear(cur, ffn_gate.weight)                  // [seq, n_ff]
//!       gated = silu(gate) * up                               // SwiGLU
//!       down  = linear(gated, ffn_down.weight)                // [seq, hidden]
//!       inpL  = LayerNorm(down + cur, layer_output_norm)      // post-FFN LN
//!   pooled = pool(inpL, pooling_type)                          // [hidden]
//!   return l2_normalize(pooled)                                // unit-norm
//! ```
//!
//! Three structural deltas vs. the BERT lane (per `bert.cpp:60-68, 131-138`):
//!
//! 1. **Position encoding.** RoPE-NeoX on Q and K (V unrotated), no
//!    `position_embd` lookup at the embed stage.
//! 2. **MLP.** `silu(gate(x)) * up(x) → down`. Three linears per block
//!    (`ffn_up`, `ffn_gate`, `ffn_down`). BERT uses two with GeLU.
//! 3. **Tensor manifest.** Fused `attn_qkv.weight [hidden, 3*hidden]`
//!    instead of separate `attn_q/k/v.weight`. Split via `MlxBuffer::slice_view`
//!    + three independent `bert_linear_gpu` calls — each cast-to-bf16 +
//!    matmul produces its own logical Q / K / V projection.
//!
//! GPU primitives are reused from `bert::bert_gpu` (linear, layer_norm,
//! attention with mask, residual_add, embed_gather, pool, l2_normalize).
//! mlx-native ops are imported directly: `dispatch_rope_neox_f32` for the
//! RoPE step, `dispatch_silu_mul` for the SwiGLU step, `cast` is internal
//! to `bert_linear_gpu`.
//!
//! # Concurrent-dispatch barriers
//!
//! mlx-native's command encoder uses `MTLDispatchType::Concurrent`, so
//! every read-after-write between dispatches needs an explicit
//! `encoder.memory_barrier()`. Without it the next dispatch can read
//! pre-write garbage. This composer inserts barriers at every RAW point;
//! callers MUST preserve them when refactoring.

#![allow(dead_code)] // handler wiring lands in iter 77+

use anyhow::{anyhow, Context, Result};

use mlx_native::ops::elementwise::{cast, CastDirection};
use mlx_native::ops::flash_attn_prefill::{
    self as flash_attn_prefill, dispatch_flash_attn_prefill_bf16_d64, FlashAttnPrefillLayout,
    FlashAttnPrefillParams,
};
use mlx_native::ops::rope::dispatch_rope_neox_f32;
use mlx_native::ops::silu_mul::dispatch_silu_mul;
use mlx_native::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice};

use super::super::bert::bert_gpu::{
    bert_embed_gather_gpu, bert_l2_normalize_gpu, bert_layer_norm_gpu, bert_linear_bf16_gpu,
    bert_linear_gpu, bert_pool_gpu, bert_residual_add_gpu, bert_residual_layer_norm_gpu,
    register_bert_custom_shaders, BertPoolKind,
};
use super::super::bert::config::PoolingType;
use super::config::NomicBertConfig;
use super::weights::LoadedNomicBertWeights;

// ---------------------------------------------------------------------------
// Kernel registration
// ---------------------------------------------------------------------------

/// Register every kernel `apply_nomic_bert_*` dispatches. Idempotent —
/// safe to call multiple times on the same registry. Callers MUST run
/// this once before the first encode in any session.
///
/// Includes the BERT custom shaders (LayerNorm, mask-add, mean-pool,
/// bias-add) plus the mlx-native RoPE-NeoX-F32 and SiLU-mul-F32
/// shaders. Shaders that the BERT lane registers under different names
/// (`bert_*_f32`) are NOT duplicated here — `register_bert_custom_shaders`
/// is the single source.
pub fn register_nomic_bert_kernels(registry: &mut KernelRegistry) {
    register_bert_custom_shaders(registry);
    mlx_native::ops::rope::register(registry);
    mlx_native::ops::silu_mul::register(registry);
    // `cast_f32_to_bf16` / `cast_bf16_to_f32` are auto-registered by
    // `KernelRegistry::new()` via the elementwise default sources, so no
    // explicit register call is needed for the BF16 casts feeding flash-attn.
    flash_attn_prefill::register(registry);
}

// ---------------------------------------------------------------------------
// Embedding stage (no position embedding)
// ---------------------------------------------------------------------------

/// nomic-bert embedding stage:
/// `out = LayerNorm(token_embd[input_ids] + maybe token_types[type_ids])`.
///
/// Differs from `bert_embeddings_gpu` in that there is NO `position_embd`
/// gather — RoPE inside each attention block carries the position
/// information instead.
///
/// Inputs (F32 on device unless noted):
/// - `input_ids`           U32 `[seq_len]`
/// - `type_ids_opt`        U32 `[seq_len]` — optional
/// - `token_embd`          F32 `[vocab, hidden]`
/// - `token_types_opt`     F32 `[type_vocab, hidden]` — must accompany
///                          `type_ids_opt` (one None implies the other None)
/// - `embed_norm_gamma`,
///   `embed_norm_beta`     F32 `[hidden]`
///
/// Returns F32 `[seq_len, hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn nomic_bert_embeddings_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input_ids: &MlxBuffer,
    type_ids_opt: Option<&MlxBuffer>,
    token_embd: &MlxBuffer,
    token_types_opt: Option<&MlxBuffer>,
    embed_norm_gamma: &MlxBuffer,
    embed_norm_beta: &MlxBuffer,
    eps: f32,
    seq_len: u32,
    hidden: u32,
    vocab: u32,
    type_vocab: u32,
) -> Result<MlxBuffer> {
    if seq_len == 0 || hidden == 0 {
        return Err(anyhow!(
            "nomic_bert_embeddings_gpu: seq_len ({}) and hidden ({}) must be > 0",
            seq_len,
            hidden
        ));
    }
    match (type_ids_opt.is_some(), token_types_opt.is_some()) {
        (true, true) | (false, false) => {}
        (a, b) => {
            return Err(anyhow!(
                "nomic_bert_embeddings_gpu: type_ids and token_types must both be Some or both None (got {} / {})",
                a, b
            ));
        }
    }

    let n_hidden = (seq_len as usize) * (hidden as usize);

    // 1. Token embedding gather.
    let tok = bert_embed_gather_gpu(
        encoder, registry, device, token_embd, input_ids, vocab, hidden, seq_len,
    )
    .context("nomic embeddings: token gather")?;
    encoder.memory_barrier();

    // 2. Optional segment-type embedding gather + add. nomic-embed-text-v1.5
    //    has type_vocab_size=2 and the loader synthesizes an all-zero
    //    type_ids buffer when caller passes None (mirrors BERT's behavior
    //    via apply_nomic_bert_full_forward_gpu).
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
        .context("nomic embeddings: type gather")?;
        encoder.memory_barrier();
        let s = bert_residual_add_gpu(encoder, registry, device, &tok, &typ, n_hidden as u32)
            .context("nomic embeddings: token + type add")?;
        encoder.memory_barrier();
        s
    } else {
        tok
    };

    // 3. LayerNorm finalize.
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
    .context("nomic embeddings: post-sum LayerNorm")
}

// ---------------------------------------------------------------------------
// Position-id + RoPE-params helpers
// ---------------------------------------------------------------------------

/// Build a U32 buffer holding `[0, 1, 2, ..., seq_len - 1]`. Used as the
/// RoPE positions buffer inside each attention block. Allocated on the
/// device's unified memory; populated via the CPU pointer view (Apple
/// Silicon: same bytes the GPU sees).
fn alloc_rope_positions(device: &MlxDevice, seq_len: u32) -> Result<MlxBuffer> {
    let n = seq_len as usize;
    let buf = device
        .alloc_buffer(n * 4, DType::U32, vec![n])
        .map_err(|e| anyhow!("alloc rope positions: {e}"))?;
    // SAFETY: just-allocated u32 buffer; exclusive access.
    let slice: &mut [u32] =
        unsafe { std::slice::from_raw_parts_mut(buf.contents_ptr() as *mut u32, n) };
    for (i, slot) in slice.iter_mut().enumerate() {
        *slot = i as u32;
    }
    Ok(buf)
}

/// Build a U32 buffer holding `[0, 0, ..., 0]` of length `seq_len` —
/// used when the model has a `token_types.weight` table but the caller
/// didn't supply explicit type_ids (the BERT-family default for
/// single-segment input is segment-id 0 for every token).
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

/// Build the F32 RoPE params buffer expected by `dispatch_rope_neox_f32`
/// at buffer-binding(2): `[theta, head_dim, rope_dim, 0]` (16 bytes).
fn alloc_rope_params(
    device: &MlxDevice,
    theta: f32,
    head_dim: u32,
    rope_dim: u32,
) -> Result<MlxBuffer> {
    let buf = device
        .alloc_buffer(16, DType::F32, vec![4])
        .map_err(|e| anyhow!("alloc rope params: {e}"))?;
    // SAFETY: just-allocated 4-element f32 buffer; exclusive access.
    let slice: &mut [f32] =
        unsafe { std::slice::from_raw_parts_mut(buf.contents_ptr() as *mut f32, 4) };
    slice[0] = theta;
    slice[1] = head_dim as f32;
    slice[2] = rope_dim as f32;
    slice[3] = 0.0;
    Ok(buf)
}

/// Build a BF16 padding mask of shape `[seq_len, seq_len]` for
/// `flash_attn_prefill_bf16_d64` SeqMajor.  Attended positions hold `0.0`,
/// masked positions hold `-INFINITY` (the peer's convention — see
/// `flash_attn_prefill.rs` module doc).
///
/// Built once per request from `valid_token_count`; broadcast across heads
/// + batch via the dispatcher's rank-2 stride detection.  Replaces the
/// per-block `bert_attention_mask_add_gpu` step that the F32 attention
/// path used.
fn alloc_nomic_attn_mask_bf16(
    device: &MlxDevice,
    seq_len: u32,
    valid_len: u32,
) -> Result<MlxBuffer> {
    if seq_len == 0 {
        return Err(anyhow!("alloc_nomic_attn_mask_bf16: seq_len must be > 0"));
    }
    let n = (seq_len as usize) * (seq_len as usize);
    let buf = device
        .alloc_buffer(n * 2, DType::BF16, vec![seq_len as usize, seq_len as usize])
        .map_err(|e| anyhow!("alloc bf16 attention mask: {e}"))?;
    // SAFETY: just-allocated bf16 buffer; exclusive access.
    let s: &mut [half::bf16] =
        unsafe { std::slice::from_raw_parts_mut(buf.contents_ptr() as *mut half::bf16, n) };
    let valid = valid_len.min(seq_len) as usize;
    let seq = seq_len as usize;
    let zero = half::bf16::from_f32(0.0);
    let neg_inf = half::bf16::from_f32(f32::NEG_INFINITY);
    for r in 0..seq {
        for c in 0..seq {
            s[r * seq + c] = if c < valid { zero } else { neg_inf };
        }
    }
    Ok(buf)
}

/// Build the U32 params buffer expected by `dispatch_silu_mul`: a single
/// `n` (4 bytes). Caller MUST keep this alive until the encoder commits.
fn alloc_silu_mul_params(device: &MlxDevice, n: u32) -> Result<MlxBuffer> {
    let buf = device
        .alloc_buffer(4, DType::U32, vec![1])
        .map_err(|e| anyhow!("alloc silu_mul params: {e}"))?;
    // SAFETY: just-allocated 1-element u32 buffer; exclusive access.
    let slice: &mut [u32] =
        unsafe { std::slice::from_raw_parts_mut(buf.contents_ptr() as *mut u32, 1) };
    slice[0] = n;
    Ok(buf)
}

// ---------------------------------------------------------------------------
// Per-block tensor bundle
// ---------------------------------------------------------------------------

/// Per-layer tensor refs that drive `apply_nomic_bert_encoder_block_gpu`.
/// Caller pulls each tensor from `LoadedNomicBertWeights`. Biases are
/// optional (nomic-embed-text-v1.5 ships zero biases on its linears).
pub struct NomicBertEncoderBlockTensors<'a> {
    /// Fused QKV projection: `[3*hidden, hidden]` F32 weight + optional
    /// `[3*hidden]` bias. Splitting happens at use site via `slice_view`.
    pub qkv_w: &'a MlxBuffer,
    pub qkv_b: Option<&'a MlxBuffer>,
    /// Pre-cast BF16 fused QKV weight (`[3*hidden, hidden]`, 2 bytes/elem).
    /// When `Some`, the composer slices this BF16 buffer for Q/K/V and
    /// dispatches `bert_linear_bf16_gpu` (no per-call cast). When `None`,
    /// falls back to the F32 path via `bert_linear_gpu`. Iter-83 perf
    /// optimization — populated by `LoadedNomicBertWeights::block_weight_bf16`.
    pub qkv_w_bf16: Option<&'a MlxBuffer>,
    /// Attention output projection: `[hidden, hidden]` F32 + optional bias.
    pub o_w: &'a MlxBuffer,
    pub o_b: Option<&'a MlxBuffer>,
    /// Pre-cast BF16 attention output weight (`[hidden, hidden]`).
    pub o_w_bf16: Option<&'a MlxBuffer>,
    /// Post-attention LayerNorm γ, β. Both `[hidden]` F32.
    pub attn_norm_gamma: &'a MlxBuffer,
    pub attn_norm_beta: &'a MlxBuffer,
    /// FFN up projection: `[intermediate, hidden]` F32 + optional bias.
    pub up_w: &'a MlxBuffer,
    pub up_b: Option<&'a MlxBuffer>,
    pub up_w_bf16: Option<&'a MlxBuffer>,
    /// FFN gate projection: `[intermediate, hidden]` F32 + optional bias.
    pub gate_w: &'a MlxBuffer,
    pub gate_b: Option<&'a MlxBuffer>,
    pub gate_w_bf16: Option<&'a MlxBuffer>,
    /// FFN down projection: `[hidden, intermediate]` F32 + optional bias.
    pub down_w: &'a MlxBuffer,
    pub down_b: Option<&'a MlxBuffer>,
    pub down_w_bf16: Option<&'a MlxBuffer>,
    /// Post-FFN LayerNorm γ, β. Both `[hidden]` F32.
    pub ffn_norm_gamma: &'a MlxBuffer,
    pub ffn_norm_beta: &'a MlxBuffer,
}

// ---------------------------------------------------------------------------
// One encoder block forward pass
// ---------------------------------------------------------------------------

/// One nomic-bert encoder block forward pass on GPU.
///
/// Topology (post-norm, RoPE-on-Q/K, SwiGLU MLP):
///
/// ```text
///   q, k, v = split_qkv(linear(x, qkv_w))      // 3 contiguous weight slices
///   q       = rope_neox(q)                      // [seq, n_heads, head_dim]
///   k       = rope_neox(k)
///   y       = bidirectional_attn_with_mask(q, k, v)
///   y       = linear(y, o_w, o_b?)
///   x'      = LayerNorm(x + y, attn_out_norm)
///   up      = linear(x', up_w, up_b?)
///   gate    = linear(x', gate_w, gate_b?)
///   gated   = silu(gate) * up                  // mlx-native silu_mul
///   down    = linear(gated, down_w, down_b?)
///   x''     = LayerNorm(x' + down, layer_out_norm)
///   return x''
/// ```
///
/// Inputs:
/// - `input`     F32 `[seq_len, hidden]`
/// - `tensors`   per-layer weight bundle
/// - `mask_bf16` BF16 `[seq_len, seq_len]` additive padding mask
///               (`0.0` = attend, `-INFINITY` = mask out, the peer's
///               convention).  Built once per request via
///               `alloc_nomic_attn_mask_bf16` and broadcast across heads
///               + batch by the flash-attn dispatcher's rank-2 stride
///               detection.  Iter-90 contract: BF16 (was F32 pre-iter-90).
/// - `rope_positions` U32 `[seq_len]` — `[0, 1, ..., seq_len-1]`
/// - `rope_params`    F32 `[4]` — `[theta, head_dim, rope_dim, 0]`
///
/// Returns F32 `[seq_len, hidden]`.
///
/// `seq_len ≥ 1` accepted (iter-90: flash_attn_prefill has no K-floor; the
/// pre-iter-90 `seq_len ≥ 32` constraint came from
/// `bert_attention_with_mask_gpu`'s post-softmax matmul tile-K floor and
/// is now obsolete).
/// `head_dim` MUST be 64 (the only D=64 instantiation of
/// `flash_attn_prefill_bf16_d64` registered).
#[allow(clippy::too_many_arguments)]
pub fn apply_nomic_bert_encoder_block_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    tensors: &NomicBertEncoderBlockTensors<'_>,
    mask_bf16: &MlxBuffer,
    rope_positions: &MlxBuffer,
    rope_params: &MlxBuffer,
    seq_len: u32,
    hidden: u32,
    num_heads: u32,
    intermediate: u32,
    eps: f32,
) -> Result<MlxBuffer> {
    if hidden % num_heads != 0 {
        return Err(anyhow!(
            "apply_nomic_bert_encoder_block_gpu: hidden ({}) not divisible by num_heads ({})",
            hidden,
            num_heads
        ));
    }
    let head_dim = hidden / num_heads;
    let n_hidden_elems = (seq_len as usize) * (hidden as usize);

    // ---- 1. Fused QKV projection: split via slice_view + 3 matmuls ----
    //
    // GGUF layout for fused QKV: weight shape `[3*hidden, hidden]` with
    // out_dim contiguous in memory (out_dim 0..hidden = Q, hidden..2*hidden
    // = K, 2*hidden..3*hidden = V). Per-block sub-slice:
    //   Q weight = bytes [0 .. hidden*hidden*4)
    //   K weight = bytes [hidden*hidden*4 .. 2*hidden*hidden*4)
    //   V weight = bytes [2*hidden*hidden*4 .. 3*hidden*hidden*4)
    //
    // `MlxBuffer::slice_view` returns a sub-buffer that, when bound to a
    // kernel, passes the byte offset via `setBuffer:offset:atIndex:`.
    // The matmul kernel reads `out_features × in_features` from the
    // bound buffer and stays within the slice region.
    // **Iter 83 perf fast path: BF16 pre-cast.** When `qkv_w_bf16` is
    // present (production lane via `LoadedNomicBertWeights::load`), slice
    // it directly into Q/K/V BF16 sub-views and dispatch
    // `bert_linear_bf16_gpu` (no per-call cast, no per-call BF16 alloc).
    // Eliminates 3 × 12 = 36 cast dispatches per request for the QKV
    // step alone. Falls back to F32 path when BF16 is absent (test
    // scaffolding only). Slice math: BF16 is 2 bytes/elem so per-block
    // byte offsets are half the F32 ones, while element counts stay
    // the same.
    //
    // **Iter 80 enabling fix (mlx-native v0.4.3+):** `MlxBuffer::slice_view`
    // now propagates `byte_offset` through `KernelArg::Buffer` (was
    // hardcoded 0 pre-fix), making the documented slice contract honored
    // end-to-end through the matmul kernel.
    let weight_elems_per_block = (hidden as usize) * (hidden as usize);
    let weight_bytes_per_block_f32 = weight_elems_per_block * 4;
    let weight_bytes_per_block_bf16 = weight_elems_per_block * 2;

    let q_w = tensors.qkv_w.slice_view(0, weight_elems_per_block);
    let k_w = tensors
        .qkv_w
        .slice_view(weight_bytes_per_block_f32 as u64, weight_elems_per_block);
    let v_w = tensors.qkv_w.slice_view(
        (2 * weight_bytes_per_block_f32) as u64,
        weight_elems_per_block,
    );

    // Optional bias also slices three ways (each is `[hidden]` of the
    // `[3*hidden]` fused bias). nomic-embed-text-v1.5 has none, but a
    // future variant might.
    let (q_b, k_b, v_b) = match tensors.qkv_b {
        None => (None, None, None),
        Some(qkvb) => {
            let q = qkvb.slice_view(0, hidden as usize);
            let k = qkvb.slice_view((hidden as usize * 4) as u64, hidden as usize);
            let v = qkvb.slice_view((2 * hidden as usize * 4) as u64, hidden as usize);
            (Some(q), Some(k), Some(v))
        }
    };
    let q_b_ref = q_b.as_ref();
    let k_b_ref = k_b.as_ref();
    let v_b_ref = v_b.as_ref();

    // Dispatch QKV via BF16 fast path when pre-cast is available; else
    // F32 (the cast happens inside bert_linear_gpu per-call).
    let (q_proj, k_proj, v_proj) = if let Some(qkv_bf16) = tensors.qkv_w_bf16 {
        let q_w_bf16 = qkv_bf16.slice_view(0, weight_elems_per_block);
        let k_w_bf16 =
            qkv_bf16.slice_view(weight_bytes_per_block_bf16 as u64, weight_elems_per_block);
        let v_w_bf16 = qkv_bf16.slice_view(
            (2 * weight_bytes_per_block_bf16) as u64,
            weight_elems_per_block,
        );
        // Iter-87 perf: Q/K/V matmuls all read `input` and write to
        // disjoint output buffers (q_proj, k_proj, v_proj). No RAW
        // hazard between them — Metal's MTLDispatchType::Concurrent
        // can overlap their execution. The single barrier AFTER V is
        // sufficient: it gates the RoPE/attention reads of all three
        // outputs that follow. Removing the inter-QKV barriers lets
        // the GPU schedule the three matmuls concurrently when
        // hardware resources allow.
        let q = bert_linear_bf16_gpu(
            encoder, registry, device, input, &q_w_bf16, q_b_ref, seq_len, hidden, hidden,
        )
        .context("nomic block: q_proj bf16 linear")?;
        let k = bert_linear_bf16_gpu(
            encoder, registry, device, input, &k_w_bf16, k_b_ref, seq_len, hidden, hidden,
        )
        .context("nomic block: k_proj bf16 linear")?;
        let v = bert_linear_bf16_gpu(
            encoder, registry, device, input, &v_w_bf16, v_b_ref, seq_len, hidden, hidden,
        )
        .context("nomic block: v_proj bf16 linear")?;
        encoder.memory_barrier();
        (q, k, v)
    } else {
        let q = bert_linear_gpu(
            encoder, registry, device, input, &q_w, q_b_ref, seq_len, hidden, hidden,
        )
        .context("nomic block: q_proj linear (f32 fallback)")?;
        let k = bert_linear_gpu(
            encoder, registry, device, input, &k_w, k_b_ref, seq_len, hidden, hidden,
        )
        .context("nomic block: k_proj linear (f32 fallback)")?;
        let v = bert_linear_gpu(
            encoder, registry, device, input, &v_w, v_b_ref, seq_len, hidden, hidden,
        )
        .context("nomic block: v_proj linear (f32 fallback)")?;
        encoder.memory_barrier();
        (q, k, v)
    };

    // ---- 2. RoPE-NeoX on Q and K (V unrotated) ----
    //
    // `dispatch_rope_neox_f32` reads from `input` and writes to `output`;
    // both are `[seq_len * n_heads, head_dim]` in element layout. The
    // `[seq_len, hidden]` row-major layout above is byte-identical
    // because `hidden = n_heads * head_dim` and per-row the heads are
    // contiguous.
    //
    // `rope_dim = head_dim` for nomic-bert (full rotary, every dimension
    // rotated). The peer passes `n_rot` which is
    // `n_embd_head` (the head_dim).
    let q_rotated = device
        .alloc_buffer(
            n_hidden_elems * 4,
            DType::F32,
            vec![seq_len as usize, hidden as usize],
        )
        .map_err(|e| anyhow!("alloc q_rotated: {e}"))?;
    let k_rotated = device
        .alloc_buffer(
            n_hidden_elems * 4,
            DType::F32,
            vec![seq_len as usize, hidden as usize],
        )
        .map_err(|e| anyhow!("alloc k_rotated: {e}"))?;

    dispatch_rope_neox_f32(
        encoder,
        registry,
        device.metal_device(),
        &q_proj,
        &q_rotated,
        rope_params,
        rope_positions,
        None,
        seq_len,
        num_heads,
        head_dim,
        head_dim,
    )
    .map_err(|e| anyhow!("nomic block: rope on Q: {e}"))?;
    dispatch_rope_neox_f32(
        encoder,
        registry,
        device.metal_device(),
        &k_proj,
        &k_rotated,
        rope_params,
        rope_positions,
        None,
        seq_len,
        num_heads,
        head_dim,
        head_dim,
    )
    .map_err(|e| anyhow!("nomic block: rope on K: {e}"))?;
    encoder.memory_barrier();

    // ---- 3. Flash-attention with padding mask (BF16 SeqMajor) ----
    //
    // Iter-90: replaces the 8-stage `bert_attention_with_mask_gpu` chain
    // (Q@K^T → mask-add → softmax → V permute → V cast → V transpose →
    // scores@V → output permute) with a single fused flash-attn kernel.
    //
    // Layout: nomic-bert linear projections produce `[seq, n_heads, head_dim]`
    // (a.k.a. `[seq, hidden]` with hidden = n_heads × head_dim contiguous
    // along the row).  This is the SeqMajor convention defined in
    // `mlx_native::ops::flash_attn_prefill::FlashAttnPrefillLayout`, so we
    // pass through without any host-side transpose: the kernel reads via
    // strides directly.
    //
    // Cast Q/K/V to BF16 first — flash_attn_prefill_bf16_d64 requires
    // bf16 I/O.  Each cast is one dispatch, three casts total per layer
    // (+ one for the output back to F32).  Net dispatch count vs the
    // F32 path: 5 (3 casts + 1 FA + 1 output cast) vs 8 (the F32 path's
    // permute/cast/transpose/matmul sequence) — saves 3 dispatches +
    // multiple intermediate allocations per layer.
    let n_attn_elems = (seq_len as usize) * (hidden as usize);
    let q_bf16 = device
        .alloc_buffer(
            n_attn_elems * 2,
            DType::BF16,
            vec![seq_len as usize, hidden as usize],
        )
        .map_err(|e| anyhow!("alloc q_bf16: {e}"))?;
    let k_bf16 = device
        .alloc_buffer(
            n_attn_elems * 2,
            DType::BF16,
            vec![seq_len as usize, hidden as usize],
        )
        .map_err(|e| anyhow!("alloc k_bf16: {e}"))?;
    let v_bf16 = device
        .alloc_buffer(
            n_attn_elems * 2,
            DType::BF16,
            vec![seq_len as usize, hidden as usize],
        )
        .map_err(|e| anyhow!("alloc v_bf16: {e}"))?;
    cast(
        encoder,
        registry,
        device.metal_device(),
        &q_rotated,
        &q_bf16,
        n_attn_elems,
        CastDirection::F32ToBF16,
    )
    .context("nomic block: cast Q F32→BF16")?;
    cast(
        encoder,
        registry,
        device.metal_device(),
        &k_rotated,
        &k_bf16,
        n_attn_elems,
        CastDirection::F32ToBF16,
    )
    .context("nomic block: cast K F32→BF16")?;
    cast(
        encoder,
        registry,
        device.metal_device(),
        &v_proj,
        &v_bf16,
        n_attn_elems,
        CastDirection::F32ToBF16,
    )
    .context("nomic block: cast V F32→BF16")?;
    // The three Q/K/V casts write to disjoint output buffers and read
    // from disjoint input buffers (q_rotated / k_rotated / v_proj are
    // distinct allocations).  Concurrent dispatch can run them in
    // parallel; we only need ONE barrier before flash_attn reads any
    // of them.
    encoder.memory_barrier();

    let mut attn_out_bf16 = device
        .alloc_buffer(
            n_attn_elems * 2,
            DType::BF16,
            vec![seq_len as usize, hidden as usize],
        )
        .map_err(|e| anyhow!("alloc attn_out_bf16: {e}"))?;

    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let fa_params = FlashAttnPrefillParams {
        n_heads: num_heads,
        n_kv_heads: num_heads, // self-attention, no GQA
        head_dim,
        seq_len_q: seq_len,
        seq_len_k: seq_len,
        batch: 1,
        scale,
        do_causal: false, // bidirectional encoder
    };
    dispatch_flash_attn_prefill_bf16_d64(
        encoder,
        device,
        registry,
        &q_bf16,
        &k_bf16,
        &v_bf16,
        Some(mask_bf16),
        &mut attn_out_bf16,
        &fa_params,
        FlashAttnPrefillLayout::SeqMajor,
    )
    .map_err(|e| anyhow!("nomic block: flash_attn_prefill_bf16_d64: {e}"))?;
    encoder.memory_barrier();

    // Cast output back to F32 so the rest of the encoder block (output
    // projection + residual + LN) runs unchanged on F32.
    let attn_out = device
        .alloc_buffer(
            n_attn_elems * 4,
            DType::F32,
            vec![seq_len as usize, hidden as usize],
        )
        .map_err(|e| anyhow!("alloc attn_out F32: {e}"))?;
    cast(
        encoder,
        registry,
        device.metal_device(),
        &attn_out_bf16,
        &attn_out,
        n_attn_elems,
        CastDirection::BF16ToF32,
    )
    .context("nomic block: cast attn_out BF16→F32")?;
    encoder.memory_barrier();

    // ---- 4. Output projection ----
    let attn_proj = if let Some(o_w_bf16) = tensors.o_w_bf16 {
        bert_linear_bf16_gpu(
            encoder,
            registry,
            device,
            &attn_out,
            o_w_bf16,
            tensors.o_b,
            seq_len,
            hidden,
            hidden,
        )
        .context("nomic block: attention output bf16 projection")?
    } else {
        bert_linear_gpu(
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
        .context("nomic block: attention output projection (f32 fallback)")?
    };
    encoder.memory_barrier();

    // ---- 5. Fused residual + post-attention LayerNorm ----
    // Iter-86 perf optimization: replaces the bert_residual_add_gpu →
    // bert_layer_norm_gpu pair with one fused dispatch. Saves the
    // intermediate `after_attn_resid` writethrough + one Metal
    // dispatch + one barrier.
    let _ = n_hidden_elems; // shape arithmetic preserved for the embed-stage caller
    let after_attn_norm = bert_residual_layer_norm_gpu(
        encoder,
        registry,
        device,
        &attn_proj,
        input,
        tensors.attn_norm_gamma,
        tensors.attn_norm_beta,
        eps,
        seq_len,
        hidden,
    )
    .context("nomic block: post-attention residual+LayerNorm (fused)")?;
    encoder.memory_barrier();

    // ---- 6. SwiGLU FFN ----
    //
    // Per the peer's `build_ffn(LLM_FFN_SILU, LLM_FFN_PAR)` semantics:
    //   tmp  = up(cur)            // ffn_up linear
    //   cur  = gate(cur)          // ffn_gate linear (PAR: from input, not tmp)
    //   cur  = swiglu_split(cur, tmp) = silu(cur) * tmp
    //   cur  = down(cur)          // ffn_down linear
    //
    // mlx-native's `dispatch_silu_mul(gate, up, output)` computes
    // `output[i] = silu(gate[i]) * up[i]` exactly per the doc-comment at
    // `ops/silu_mul.rs:25-26`.
    let n_ffn = (seq_len as usize) * (intermediate as usize);

    // Iter-87 perf: ffn_up and ffn_gate matmuls both read
    // after_attn_norm and write to disjoint outputs (up_proj,
    // gate_proj). No RAW between them — Metal can overlap the two
    // matmuls. Single barrier AFTER both gates the silu_mul read of
    // both outputs that follows.
    let up_proj = if let Some(up_w_bf16) = tensors.up_w_bf16 {
        bert_linear_bf16_gpu(
            encoder,
            registry,
            device,
            &after_attn_norm,
            up_w_bf16,
            tensors.up_b,
            seq_len,
            hidden,
            intermediate,
        )
        .context("nomic block: ffn_up bf16 linear")?
    } else {
        bert_linear_gpu(
            encoder,
            registry,
            device,
            &after_attn_norm,
            tensors.up_w,
            tensors.up_b,
            seq_len,
            hidden,
            intermediate,
        )
        .context("nomic block: ffn_up linear (f32 fallback)")?
    };

    let gate_proj = if let Some(gate_w_bf16) = tensors.gate_w_bf16 {
        bert_linear_bf16_gpu(
            encoder,
            registry,
            device,
            &after_attn_norm,
            gate_w_bf16,
            tensors.gate_b,
            seq_len,
            hidden,
            intermediate,
        )
        .context("nomic block: ffn_gate bf16 linear")?
    } else {
        bert_linear_gpu(
            encoder,
            registry,
            device,
            &after_attn_norm,
            tensors.gate_w,
            tensors.gate_b,
            seq_len,
            hidden,
            intermediate,
        )
        .context("nomic block: ffn_gate linear (f32 fallback)")?
    };
    encoder.memory_barrier();

    let silu_gated = device
        .alloc_buffer(
            n_ffn * 4,
            DType::F32,
            vec![seq_len as usize, intermediate as usize],
        )
        .map_err(|e| anyhow!("alloc silu_gated: {e}"))?;
    // The silu_mul params buffer must outlive the encoder commit.
    // `_silu_params` keeps it on the local stack frame for the
    // remainder of this function — long enough because the caller's
    // `encoder.commit_and_wait()` must run before this function's
    // returned buffer can be used.
    let _silu_params = alloc_silu_mul_params(device, n_ffn as u32)?;
    // Operand order verified iter 79: `silu_mul(gate, up, out)` =
    // `silu(gate) * up`. Swapping to (up, gate) made cosine WORSE
    // (0.098 → 0.039), confirming `silu(gate)*up` is correct.
    dispatch_silu_mul(
        encoder,
        registry,
        device.metal_device(),
        &gate_proj,
        &up_proj,
        &silu_gated,
        &_silu_params,
        n_ffn as u32,
    )
    .map_err(|e| anyhow!("nomic block: silu_mul: {e}"))?;
    encoder.memory_barrier();

    let down_proj = if let Some(down_w_bf16) = tensors.down_w_bf16 {
        bert_linear_bf16_gpu(
            encoder,
            registry,
            device,
            &silu_gated,
            down_w_bf16,
            tensors.down_b,
            seq_len,
            intermediate,
            hidden,
        )
        .context("nomic block: ffn_down bf16 linear")?
    } else {
        bert_linear_gpu(
            encoder,
            registry,
            device,
            &silu_gated,
            tensors.down_w,
            tensors.down_b,
            seq_len,
            intermediate,
            hidden,
        )
        .context("nomic block: ffn_down linear (f32 fallback)")?
    };
    encoder.memory_barrier();

    // ---- 7. Fused residual + post-FFN LayerNorm ----
    // Same fusion as step 5 — saves the intermediate writethrough +
    // one dispatch + one barrier.
    let block_out = bert_residual_layer_norm_gpu(
        encoder,
        registry,
        device,
        &down_proj,
        &after_attn_norm,
        tensors.ffn_norm_gamma,
        tensors.ffn_norm_beta,
        eps,
        seq_len,
        hidden,
    )
    .context("nomic block: post-FFN residual+LayerNorm (fused)")?;
    encoder.memory_barrier();

    // The silu_mul params buffer is dropped at function exit, AFTER
    // the encoder records all dispatches. Caller's `commit_and_wait`
    // must come before any use of the returned `block_out` — the params
    // buffer lifetime concern is bounded by THIS function call, not by
    // the buffer's eventual consumer.
    drop(_silu_params);

    Ok(block_out)
}

// ---------------------------------------------------------------------------
// Full forward pass
// ---------------------------------------------------------------------------

/// nomic-bert full-encoder forward pass on GPU. Embeds tokens, runs N
/// encoder blocks with RoPE+SwiGLU, pools, and L2-normalizes.
///
/// `valid_token_count` controls the attention mask: positions
/// `[valid_token_count, seq_len)` are masked out (mask value −1e30 →
/// post-softmax weight ≈ 0). For unpadded inputs pass
/// `valid_token_count = seq_len`. The mask is built unconditionally
/// because the empirical finding from BERT iter 67 is that the no-mask
/// path (`vit_attention_gpu` delegate) drops cosine to ~0.75-0.92 vs
/// llama-embedding while the masked path stays ≥ 0.99999.
///
/// Returns F32 `[hidden]` unit-norm vector.
pub fn apply_nomic_bert_full_forward_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input_ids: &MlxBuffer,
    type_ids_opt: Option<&MlxBuffer>,
    weights: &LoadedNomicBertWeights,
    cfg: &NomicBertConfig,
    seq_len: u32,
    valid_token_count: u32,
) -> Result<MlxBuffer> {
    let pool_kind = match cfg.pooling_type {
        PoolingType::Mean => BertPoolKind::Mean,
        PoolingType::Cls => BertPoolKind::Cls,
        PoolingType::Last => BertPoolKind::Last,
        PoolingType::None => {
            return Err(anyhow!(
                "apply_nomic_bert_full_forward_gpu: pooling_type=None is not a single-vector embedding"
            ));
        }
        PoolingType::Rank => {
            return Err(anyhow!(
                "apply_nomic_bert_full_forward_gpu: pooling_type=Rank is reranker-only (out of scope for /v1/embeddings)"
            ));
        }
    };

    let hidden = cfg.hidden_size as u32;
    let num_heads = cfg.num_attention_heads as u32;
    let intermediate = cfg.intermediate_size as u32;
    let vocab = cfg.vocab_size as u32;
    let max_pos = cfg.max_position_embeddings as u32;
    let type_vocab = cfg.type_vocab_size as u32;
    let head_dim = (hidden / num_heads) as u32;
    let eps = cfg.layer_norm_eps;

    // Iter-90: seq_len ≥ 1 accepted (the prior ≥ 32 floor was a tile-K
    // limit of bert_attention_with_mask_gpu's post-softmax matmul, which
    // is gone now that flash-attn replaces that path).  Check kept as a
    // sanity guard rather than a hard floor.
    if seq_len == 0 {
        return Err(anyhow!(
            "apply_nomic_bert_full_forward_gpu: seq_len must be > 0"
        ));
    }
    if head_dim != 64 {
        return Err(anyhow!(
            "apply_nomic_bert_full_forward_gpu: head_dim must be 64 \
             (only `flash_attn_prefill_bf16_d64` instantiation registered); got {}",
            head_dim
        ));
    }
    if seq_len > max_pos {
        return Err(anyhow!(
            "apply_nomic_bert_full_forward_gpu: seq_len ({}) > max_position_embeddings ({})",
            seq_len,
            max_pos
        ));
    }

    // ---- Embeddings ----
    //
    // BERT-family GGUFs that ship `token_types.weight` need a synthetic
    // all-zero type_ids buffer when caller passes None — single-segment
    // is the universal default and llama-embedding's behavior locked.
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

    let mut hidden_states = nomic_bert_embeddings_gpu(
        encoder,
        registry,
        device,
        input_ids,
        effective_type_ids,
        weights.token_embd_weight()?,
        token_types_for_call,
        weights.embed_norm_weight()?,
        weights.embed_norm_bias()?,
        eps,
        seq_len,
        hidden,
        vocab,
        type_vocab,
    )
    .context("nomic full-forward: embeddings")?;
    encoder.memory_barrier();

    // ---- Padding mask + RoPE positions + RoPE params (built once) ----
    //
    // Iter-90: mask is BF16 directly (was F32 + per-layer cast pre-iter-90).
    // The flash-attn dispatcher consumes a rank-2 BF16 mask broadcast across
    // batch + heads — see `FlashAttnPrefillLayout::SeqMajor` doc.
    let mask_bf16 = alloc_nomic_attn_mask_bf16(device, seq_len, valid_token_count)?;
    let rope_positions = alloc_rope_positions(device, seq_len)?;
    let rope_params = alloc_rope_params(device, cfg.rope_freq_base, head_dim, head_dim)?;

    // ---- N encoder blocks ----
    for layer_idx in 0..cfg.num_hidden_layers {
        let tensors = NomicBertEncoderBlockTensors {
            qkv_w: weights.block_required(layer_idx, "attn_qkv.weight")?,
            qkv_b: weights.block_optional(layer_idx, "attn_qkv.bias"),
            qkv_w_bf16: weights.block_weight_bf16(layer_idx, "attn_qkv.weight"),
            o_w: weights.block_required(layer_idx, "attn_output.weight")?,
            o_b: weights.block_optional(layer_idx, "attn_output.bias"),
            o_w_bf16: weights.block_weight_bf16(layer_idx, "attn_output.weight"),
            attn_norm_gamma: weights.block_required(layer_idx, "attn_output_norm.weight")?,
            attn_norm_beta: weights.block_required(layer_idx, "attn_output_norm.bias")?,
            up_w: weights.block_required(layer_idx, "ffn_up.weight")?,
            up_b: weights.block_optional(layer_idx, "ffn_up.bias"),
            up_w_bf16: weights.block_weight_bf16(layer_idx, "ffn_up.weight"),
            gate_w: weights.block_required(layer_idx, "ffn_gate.weight")?,
            gate_b: weights.block_optional(layer_idx, "ffn_gate.bias"),
            gate_w_bf16: weights.block_weight_bf16(layer_idx, "ffn_gate.weight"),
            down_w: weights.block_required(layer_idx, "ffn_down.weight")?,
            down_b: weights.block_optional(layer_idx, "ffn_down.bias"),
            down_w_bf16: weights.block_weight_bf16(layer_idx, "ffn_down.weight"),
            ffn_norm_gamma: weights.block_required(layer_idx, "layer_output_norm.weight")?,
            ffn_norm_beta: weights.block_required(layer_idx, "layer_output_norm.bias")?,
        };
        hidden_states = apply_nomic_bert_encoder_block_gpu(
            encoder,
            registry,
            device,
            &hidden_states,
            &tensors,
            &mask_bf16,
            &rope_positions,
            &rope_params,
            seq_len,
            hidden,
            num_heads,
            intermediate,
            eps,
        )
        .with_context(|| format!("nomic full-forward: block {}", layer_idx))?;
        encoder.memory_barrier();
    }

    // ---- Pool ----
    //
    // Pass `valid_token_count` (not `seq_len`) so:
    //   - Mean averages over real positions only (sum 0..valid / valid).
    //     The existing `bert_pool_mean_f32` kernel iterates `[0, seq_len)`
    //     of the kernel-binding param and divides by that value — passing
    //     `valid_token_count` yields the correct masked mean over real
    //     positions, with no kernel change needed.
    //   - Last reads row `valid_token_count - 1` (the actual last token,
    //     not a padded position).
    //   - Cls reads row 0 unconditionally — unaffected by either argument.
    //
    // Without this, mean-pooled output diverges from llama-embedding on
    // any input shorter than `seq_len` (which is essentially every input
    // due to the K=32 floor). nomic-embed-text-v1.5 uses Mean pool per
    // its GGUF metadata `nomic-bert.pooling_type = 1`, so this fix is
    // load-bearing for cosine parity.
    let pooled = bert_pool_gpu(
        encoder,
        registry,
        device,
        &hidden_states,
        pool_kind,
        valid_token_count,
        hidden,
    )
    .context("nomic full-forward: pool")?;
    encoder.memory_barrier();

    // ---- L2 normalize ----
    //
    // After mean / cls pooling the buffer is `[1, hidden]` (one row per
    // request). `bert_l2_normalize_gpu` takes (rows, dim, eps); pass
    // rows=1 for a single embedding output. Eps mirrors the BERT lane's
    // l2 normalize eps to keep the post-norm scale consistent across
    // embedding models.
    bert_l2_normalize_gpu(encoder, registry, device, &pooled, 1e-12, 1, hidden)
        .context("nomic full-forward: l2 normalize")
}
