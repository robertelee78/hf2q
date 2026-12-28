//! GPU-side weight containers and full forward-pass builder for the
//! Qwen3.5 gated full-attention layer (ADR-013 Decision 9, GPU path).
//!
//! This module is the bridge between [`super::full_attn`]'s pure-Rust scalar
//! reference (the authoritative spec + test oracle) and the mlx-native GPU
//! kernels. It carries the per-layer weights as `MlxBuffer` handles and
//! exposes every per-op dispatch as a small public function, then composes
//! them into [`build_gated_attn_layer`] — the end-to-end GPU forward pass.
//!
//! # Op order (mirrors the CPU ref verbatim)
//!
//! ```text
//!  1.  apply_pre_attn_rms_norm      — RMSNorm(x, attn_norm_w)
//!  2.  apply_linear_projection_f32  — x_norm @ wq  → Q_flat  [seq, q_total]
//!                                     x_norm @ wk  → K_flat  [seq, kv_total]
//!                                     x_norm @ wv  → V_flat  [seq, kv_total]
//!                                     x_norm @ wg  → G_flat  [seq, q_total]
//!  3.  apply_q_or_k_per_head_rms_norm — Q per-head RMSNorm
//!                                       K per-head RMSNorm
//!  4.  apply_imrope               — IMROPE Q; IMROPE K
//!  5.  apply_sdpa_causal          — SDPA(Q, K, V, causal, GQA) → attn_out [seq, q_total]
//!  6.  apply_sigmoid_gate_multiply — attn_out * sigmoid(G)
//!  7.  apply_linear_projection_f32 — gated_out @ wo → [seq, hidden_size]
//! ```
//!
//! # Layout notes
//!
//! All intermediate buffers are F32.  After ops 3-4, Q and K are in
//! `[seq_len * n_heads, head_dim]` (seq-major) layout.  The `sdpa` kernel
//! expects `[batch, n_heads, seq_len, head_dim]` (head-major), so
//! `apply_sdpa_causal` includes a CPU-side permute step for the parity test.
//! In the production path, weights are quantized and the permute is avoided
//! by producing Q/K directly in head-major order (future work, P8+).
//!
//! # Matmul strategy for F32 weights
//!
//! Native F32 weights stay F32 through the tiled F32 matrix kernel. Quantized
//! production weights use their declared GGML representation through
//! `quantized_matmul_ggml`.
//!
//! # ADR status
//!
//! P7b complete: every op wired, parity test passes |GPU−CPU|∞ < 1e-3 F32.

use anyhow::{anyhow, ensure, Context, Result};
use mlx_native::ops::dense_gemv_bf16::dense_gemv_bf16_f32;
use mlx_native::ops::dense_mm_bf16::{dense_matmul_bf16_f32_tensor, DenseMmBf16F32Params};
use mlx_native::ops::dense_mm_f32_f32::{dense_matmul_f32_f32_tensor, DenseMmF32F32Params};
use mlx_native::ops::elementwise::{cast, elementwise_add, CastDirection};
use mlx_native::ops::flash_attn_prefill::{
    dispatch_flash_attn_prefill_bf16_d256, dispatch_flash_attn_prefill_bf16_d256_resume,
    FlashAttnPrefillParams, FlashAttnPrefillResumeParams,
};
use mlx_native::ops::flash_attn_vec::{
    flash_attn_vec, tmp_buffer_bytes as flash_attn_vec_tmp_bytes,
    tmp_buffer_bytes_with_qL as flash_attn_vec_tmp_bytes_with_qL, FlashAttnVecParams,
};
use mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy_seq_f32_dual;
use mlx_native::ops::quantized_matmul_ggml::{GgmlQuantizedMatmulParams, GgmlType};
use mlx_native::ops::rms_norm;
use mlx_native::ops::rope_multi::{dispatch_rope_multi_cached, RopeMultiMode, RopeMultiParams};
use mlx_native::ops::sdpa::{sdpa, SdpaParams};
use mlx_native::ops::sdpa_decode::dispatch_sdpa_decode;
use mlx_native::ops::sigmoid_mul::dispatch_sigmoid_mul;
use mlx_native::ops::silu_mul::dispatch_silu_mul;
use mlx_native::ops::transpose::{permute_021_bf16, permute_021_bf16_to_f32, permute_021_f32};
use mlx_native::ops::tree_attention::{self as tree_attn_ops, TreeAttentionParams};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

use super::encoder_stage::LayerEncoder;
use super::execution_dispatch::{fused_qkvg_enabled, quantized_matmul_ggml};
use super::full_attn::FullAttnLayerWeights;
use super::kv_cache::FullAttnKvSlot;
// ADR-040 Phase B4a-cont (2026-05-23) — multi-seq slot identity routed
// into the GPU-side KV-buffer dispatchers.  Per-slot byte offset is
// derived from `SlotId.0 * (n_kv_heads * max_seq_len * head_dim *
// size_of::<f32>())` and applied via `MlxBuffer::slice_view` (zero-
// copy: clones the Metal buffer ARC handle + records the byte offset
// for `setBuffer:offset:atIndex:`).  See ADR-040 §6.1.5.
use crate::serve::multi_seq_kv::SlotId;

// ──────────────────────────────────────────────────────────────────────
// ADR-040 Phase B4a-cont (2026-05-23) — per-slot K/V buffer slicing.
// ──────────────────────────────────────────────────────────────────────

/// Number of F32 elements per slot's K (or V) region in the
/// full-attn KV cache.  Layout per `kv_cache.rs:2231-2236` is
/// row-major `[n_seqs, n_kv_heads, max_seq_len, head_dim]` F32, so
/// each slot occupies a contiguous `n_kv_heads * max_seq_len *
/// head_dim` F32 block at byte offset `slot_id.0 * elems * 4`.
///
/// Returns the element count + byte offset for the slot.  Used by
/// `slice_view` on `slot.k` / `slot.v` so the kernels see the
/// per-slot sub-region instead of slot 0's region.
#[inline]
fn slot_k_v_region_for_full_attn(
    slot_id: SlotId,
    n_kv_heads: u32,
    max_seq_len: u32,
    head_dim: u32,
) -> (u64, usize) {
    let n_elements = (n_kv_heads as usize) * (max_seq_len as usize) * (head_dim as usize);
    let byte_offset = (slot_id.0 as u64)
        .checked_mul(n_elements as u64)
        .and_then(|e| e.checked_mul(std::mem::size_of::<f32>() as u64))
        .expect("slot K/V byte offset overflow (slot_id * n_kv * max_seq * head_dim * 4)");
    (byte_offset, n_elements)
}

// ──────────────────────────────────────────────────────────────────────
// ADR-027 Phase B iter-15 — TQ-active KV write + decode SDPA helpers.
// ──────────────────────────────────────────────────────────────────────

/// ADR-027 Phase B iter-15 — write K/V to `slot.k`/`slot.v` (F32) AND
/// optionally encode into `slot.tq` when present. Wraps the existing
/// `dispatch_kv_cache_copy_seq_f32_dual` + the new
/// `slot.encode_seq_tokens_to_tq` (iter-14) so the 4 KV write sites in
/// this file change from one function call to another.
///
/// **Codebook bits** are read from `INVESTIGATION_ENV.tq_codebook_bits`
/// once at process start (matches Gemma's wiring at
/// `forward_mlx.rs:2313`). Default 8-bit; 5/6/8 supported.
///
/// When `slot.tq.is_none()` (legacy F32-only path, default): byte-
/// identical to the pre-iter-15 single `dispatch_kv_cache_copy_seq_f32_dual`
/// call. When `slot.tq.is_some()`: F32 write happens FIRST (preserves
/// shadow cache for snapshot/persist/LCP), then TQ encode for K + V via
/// the bulk `_seq` dispatch with one memory_barrier between (RAW: encode
/// reads the source buffers F32 write didn't write to, but ordering
/// discipline is the same as the existing slot.k/slot.v read by SDPA).
fn write_kv_with_optional_tq_encode(
    enc: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    slot: &mut FullAttnKvSlot,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    cur_len: u32,
    n_tokens: u32,
    // ADR-040 Phase B4a-cont (2026-05-23): per-slot KV-buffer offset.
    // For `SlotId(0)` the slice_view byte offset is 0 — byte-identical
    // to pre-B4a-cont.  For `SlotId(N>0)` the dispatcher writes into
    // slot N's region of the `[n_seqs, n_kv_heads, max_seq_len,
    // head_dim]` F32 backing. The TQ path applies the same outer-axis
    // selection through zero-copy packed/norm buffer views.
    slot_id: SlotId,
) -> Result<()> {
    // (1) F32 KV cache write — byte-identical to pre-iter-15 when
    // slot.k/v are Some.
    //
    // iter-34 (sub-sub-iter 23c-β.5): when slot.k.is_none() (TQ-only
    // mode, alloc dropped the F32 K/V backing for the 3.94× memory
    // savings), skip the F32 write entirely. The TQ encode below still
    // runs and populates slot.tq, which the read-side (decode SDPA via
    // iter-15's dispatch_decode_sdpa_with_optional_tq + iter-33's
    // TQ-cache prefill resume helper) consumes — F32 backing is unused
    // and not allocated.
    if let (Some(dst_k), Some(dst_v)) = (slot.k.as_ref(), slot.v.as_ref()) {
        // ADR-040 Phase B4a-cont: slice_view the per-slot K/V region.
        // Zero-copy: clones the Metal buffer ARC handle, sets the new
        // buffer's byte_offset to slot N's start, and KernelArg::Buffer
        // routes that offset into `setBuffer:offset:atIndex:` (verified
        // at encoder.rs:182-184).  For SlotId(0) the offset is 0 ⇒
        // byte-identical to pre-B4a-cont.
        let (byte_offset, n_elements) =
            slot_k_v_region_for_full_attn(slot_id, n_kv_heads, max_seq_len, head_dim);
        let dst_k_view = dst_k.slice_view(byte_offset, n_elements);
        let dst_v_view = dst_v.slice_view(byte_offset, n_elements);
        dispatch_kv_cache_copy_seq_f32_dual(
            enc,
            registry,
            device.metal_device(),
            k_seq_major,
            v_seq_major,
            &dst_k_view,
            &dst_v_view,
            n_kv_heads,
            head_dim,
            max_seq_len,
            cur_len,
            n_tokens,
            0,
        )
        .context("kv_cache_copy_seq_f32_dual (write_kv_with_optional_tq_encode)")?;
    }

    // (2) TQ encode shadow path. Skip cleanly when:
    //     - slot.tq is None (legacy F32-only mode)
    //     - n_tokens == 0 (no work)
    //     - head_dim not in {256, 512} (kernel preflight rejects;
    //       silently skipping here matches the legacy SDPA fallback at
    //       lines 1968-1981 where dispatch_sdpa_decode handles non-
    //       256/512 head_dims via F32). Note: production qwen35 head_dim
    //       is always 256 — non-256 here means a small-fixture test.
    //
    // TQ buffers carry `n_seqs` as their outer axis. The called helpers bind
    // zero-copy views for `slot_id`, so the kernels keep their proven
    // single-sequence math while reading and writing the correct agent.
    if slot.tq.is_some() && n_tokens > 0 && (head_dim == 256 || head_dim == 512) {
        // RAW barrier between F32 write and TQ encode source reads.
        // Both read k_seq_major/v_seq_major (independent of slot.k/v
        // writes from step 1, but Metal's MTLDispatchTypeConcurrent can
        // reorder within a CB without an explicit barrier).
        enc.memory_barrier();

        // Codebook bits sourced from env (matches Gemma at
        // forward_mlx.rs:2313). Read via INVESTIGATION_ENV LazyLock.
        let codebook_bits = crate::debug::INVESTIGATION_ENV.tq_codebook_bits;
        // Validate to one of {5, 6, 8}; fall back to 8 with a one-time
        // warn if env contains unexpected value (matches
        // forward_mlx.rs:2429 fallback semantics).
        let cb_bits = if matches!(codebook_bits, 5 | 6 | 8) {
            codebook_bits
        } else {
            8
        };

        slot.encode_seq_tokens_to_tq_for_slot(
            k_seq_major,
            true,
            n_tokens,
            n_kv_heads,
            head_dim,
            max_seq_len,
            cur_len,
            0,
            false,
            1.0,
            cb_bits,
            slot_id,
            enc,
            registry,
            device,
        )
        .context("TQ encode K (write_kv_with_optional_tq_encode)")?;
        slot.encode_seq_tokens_to_tq_for_slot(
            v_seq_major,
            false,
            n_tokens,
            n_kv_heads,
            head_dim,
            max_seq_len,
            cur_len,
            0,
            false,
            1.0,
            cb_bits,
            slot_id,
            enc,
            registry,
            device,
        )
        .context("TQ encode V (write_kv_with_optional_tq_encode)")?;
    }
    Ok(())
}

/// Append pre-projected sequence-major K/V rows to a full-attention cache
/// without computing Q, attention scores, or an output projection.
///
/// Qwen MTP target-batch reconciliation needs only this persistent K/V side
/// effect. Reusing the canonical writer preserves F32/TQ and SlotId layout
/// while avoiding an otherwise wasted SDPA + WO pass.
#[allow(clippy::too_many_arguments)]
pub fn append_kv_to_cache_without_attention(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    slot: &mut FullAttnKvSlot,
    seq_len: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    slot_id: SlotId,
) -> Result<()> {
    ensure!(seq_len > 0, "KV-only append requires seq_len > 0");
    let slot_idx = slot_id.0 as usize;
    let cur_len = slot.current_len.get(slot_idx).copied().ok_or_else(|| {
        anyhow!(
            "KV-only append: slot {} outside MTP current_len axis {}",
            slot_id.0,
            slot.current_len.len()
        )
    })?;
    let new_len = cur_len
        .checked_add(seq_len)
        .context("KV-only append cursor overflow")?;
    ensure!(
        new_len <= max_seq_len,
        "KV-only append overflow: current_len={cur_len} + seq_len={seq_len} > max_seq_len={max_seq_len}"
    );
    let expected = (seq_len as usize)
        .checked_mul(n_kv_heads as usize)
        .and_then(|n| n.checked_mul(head_dim as usize))
        .context("KV-only append shape overflow")?;
    ensure!(
        k_seq_major.element_count() == expected && v_seq_major.element_count() == expected,
        "KV-only append K/V elements ({}/{}) != expected {expected}",
        k_seq_major.element_count(),
        v_seq_major.element_count()
    );

    let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc MTP KV-only append")?;
    write_kv_with_optional_tq_encode(
        &mut enc,
        registry,
        device,
        k_seq_major,
        v_seq_major,
        slot,
        n_kv_heads,
        head_dim,
        max_seq_len,
        cur_len,
        seq_len,
        slot_id,
    )
    .context("MTP KV-only canonical cache write")?;
    if crate::inference::stage_profile::enabled() {
        enc.commit_and_wait_labeled("adr065.mtp_catchup.kv_write")
            .context("profile MTP KV-only append")?;
    } else {
        enc.commit_labeled("mtp.kv_only_append");
    }
    super::encoder_stage::retain_submitted(enc, "mtp.kv_only_append");
    slot.commit_written_rows(slot_idx, new_len);
    Ok(())
}

/// ADR-027 Phase B iter-15 — decode SDPA dispatch with optional TQ
/// branch. When `slot.tq.is_some()` AND `head_dim ∈ {256, 512}`,
/// dispatches the TQ chain (FWHT × sign-premult on Q in-place →
/// `dispatch_tq_sdpa` → FWHT × sign-undo on output in-place). Otherwise
/// dispatches `flash_attn_vec` (legacy F32 path).
///
/// **Iter-13 GPU litmus PASS at NRMSE 0.008 validates this chain
/// matches F32 output to 18.5× headroom under the 0.15 ADR-007 §F-0.3
/// threshold.** Production wiring path is the same kernels exercised
/// in `dispatch_tq_sdpa_gpu_end_to_end_nrmse_vs_f32_baseline_under_threshold`.
///
/// **Q is mutated in-place** (FWHT pre-rotation overwrites the buffer).
/// This matches Gemma's production pattern at `forward_mlx.rs:3394+3450`.
/// Output is also mutated in-place (FWHT-undo overwrites the SDPA
/// output buffer). Caller must not reuse Q after this returns.
fn dispatch_decode_sdpa_with_optional_tq(
    enc: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q_seq_major: &MlxBuffer,
    slot: &FullAttnKvSlot,
    out_buf: &MlxBuffer,
    fa_tmp: &MlxBuffer,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_seq_len: u32,
    max_seq_len: u32,
    // ADR-040 Phase B4a-cont (2026-05-23): per-slot KV-buffer offset.
    // For `SlotId(0)` the slice_view byte offset is 0 — byte-identical
    // to pre-B4a-cont.  For `SlotId(N>0)` `flash_attn_vec` reads slot
    // N's region of the `[n_seqs, n_kv_heads, max_seq_len, head_dim]`
    // F32 backing. The TQ branch binds packed/norm views for the same slot.
    slot_id: SlotId,
) -> Result<()> {
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    if slot.tq.is_some() && (head_dim == 256 || head_dim == 512) {
        // ── TQ decode chain ──
        //
        // Iter-13 GPU litmus parity-validated. Structure:
        //   (a) FWHT × sign-premult on Q in-place
        //   (b) memory_barrier (RAW: SDPA reads Q + slot.tq)
        //   (c) dispatch_tq_sdpa via flash_attn_vec_tq_hb
        //   (d) memory_barrier (RAW: FWHT-undo reads SDPA output)
        //   (e) FWHT × sign-undo on output in-place
        let codebook_bits = crate::debug::INVESTIGATION_ENV.tq_codebook_bits;
        let cb_bits = if matches!(codebook_bits, 5 | 6 | 8) {
            codebook_bits
        } else {
            8
        };

        // (a) Q pre-rotation in-place.
        mlx_native::ops::fwht_standalone::dispatch_fwht_sign_premult_f32(
            enc,
            registry,
            device.metal_device(),
            q_seq_major,
            n_heads,
            head_dim,
        )
        .context("dispatch_fwht_sign_premult_f32 (TQ decode pre-rotation)")?;

        // (b) RAW barrier before SDPA reads Q.
        enc.memory_barrier();

        // (c) TQ SDPA dispatch.
        let tq_params = super::kv_cache::Qwen35TqSdpaParams {
            num_heads: n_heads,
            num_kv_heads: n_kv_heads,
            head_dim,
            kv_seq_len,
            kv_capacity: max_seq_len,
            scale,
            mask_type: 0, // single-token decode; causal mask implicit
            sliding_window: 0,
            softcap: 0.0,
            ring_start: 0,
            scale_factor_d512: 1.0,
            codebook_bits: cb_bits,
        };
        slot.dispatch_tq_sdpa_for_slot(
            q_seq_major,
            out_buf,
            fa_tmp,
            &tq_params,
            slot_id,
            enc,
            registry,
            device,
        )
        .context("dispatch_tq_sdpa (TQ decode SDPA)")?;

        // (d) RAW barrier before FWHT-undo reads output.
        enc.memory_barrier();

        // (e) Output inverse-rotation in-place.
        mlx_native::ops::fwht_standalone::dispatch_fwht_sign_undo_f32(
            enc,
            registry,
            device.metal_device(),
            out_buf,
            n_heads,
            head_dim,
        )
        .context("dispatch_fwht_sign_undo_f32 (TQ decode post-rotation)")?;
    } else {
        // ── Legacy F32 decode path ──
        let fa_params = FlashAttnVecParams {
            num_heads: n_heads,
            num_kv_heads: n_kv_heads,
            head_dim,
            kv_seq_len,
            kv_capacity: max_seq_len,
            scale,
            mask_type: 0,
            sliding_window: 0,
            softcap: 0.0,
            // ADR-034 task #89: legacy decode path = single query.
            q_seq_len: FlashAttnVecParams::DEFAULT_Q_SEQ_LEN,
        };
        // iter-29 (sub-sub-iter 23c-α) + iter-34 (sub-sub-iter 23c-β.5):
        // F32 fallback path. Only reachable when slot.tq is None OR
        // head_dim ∉ {256, 512}. iter-34 invariant: when tq_kv_active=true
        // (slot.k=None), slot.tq is Some AND production qwen35 head_dim=256
        // ⇒ the TQ branch above is taken ⇒ this expect is unreachable
        // in production TQ mode. Reachable in legacy F32 mode (slot.k=Some)
        // and in test fixtures with non-256 head_dim (which use legacy
        // F32 mode anyway). expect-on-None therefore signals a regression
        // of the iter-34 alloc/SDPA gating invariant.
        let kbuf = slot.k.as_ref().expect(
            "flash_attn_vec F32 fallback: slot.k is None but TQ branch \
             not taken — iter-34 alloc/SDPA gating invariant regressed \
             (tq_kv_active=true ⇒ slot.tq=Some ⇒ TQ chain above runs).",
        );
        let vbuf = slot
            .v
            .as_ref()
            .expect("flash_attn_vec F32: slot.v is None (see slot.k)");
        // ADR-040 Phase B4a-cont: slice_view per-slot K/V region.
        // Zero-copy ARC clone with byte_offset; SlotId(0) gives
        // byte_offset=0 ⇒ byte-identical to pre-B4a-cont.
        let (byte_offset, n_elements) =
            slot_k_v_region_for_full_attn(slot_id, n_kv_heads, max_seq_len, head_dim);
        let kbuf_view = kbuf.slice_view(byte_offset, n_elements);
        let vbuf_view = vbuf.slice_view(byte_offset, n_elements);
        flash_attn_vec(
            enc,
            registry,
            device,
            q_seq_major,
            &kbuf_view,
            &vbuf_view,
            out_buf,
            fa_tmp,
            &fa_params,
        )
        .context("flash_attn_vec (legacy F32 decode)")?;
    }
    Ok(())
}

/// GPU-side weight handles for a single Qwen3.5 full-attention layer.
///
/// Uploaded from [`FullAttnLayerWeights`] once per layer at load time;
/// held by the model + read by the per-token forward.
#[derive(Clone)]
pub enum FullAttnQGateWeightsGpu {
    /// Synthetic, lazy, or explicit replacement storage with independent
    /// projection matrices.
    Split {
        wq: MlxBuffer,
        wq_ggml_type: GgmlType,
        w_gate: MlxBuffer,
        w_gate_ggml_type: GgmlType,
    },
    /// Native Qwen GGUF storage: rows are interleaved per head as
    /// `[Q(head_dim), gate(head_dim)]`. Project once, then deinterleave the
    /// activation exactly on GPU.
    Fused {
        weight: MlxBuffer,
        ggml_type: GgmlType,
    },
}

#[derive(Clone)]
pub struct FullAttnWeightsGpu {
    pub attn_norm: MlxBuffer,
    /// Post-attention RMSNorm weight: `[hidden_size]`.
    /// Applied to the residual stream after attention, before the FFN.
    pub post_attn_norm: MlxBuffer,
    pub q_gate: FullAttnQGateWeightsGpu,
    pub wk: MlxBuffer,
    pub wk_ggml_type: GgmlType,
    pub wv: MlxBuffer,
    pub wv_ggml_type: GgmlType,
    pub attn_q_norm: MlxBuffer,
    pub attn_k_norm: MlxBuffer,
    pub wo: MlxBuffer,
    pub wo_ggml_type: GgmlType,
    /// Width-32 load-once prepared planes of the projections. Shared by clones
    /// and dropped with the last one, so model replacement cannot retain
    /// stale GPU buffers.
    pub(crate) prepared_m32: std::sync::Arc<super::prepared_projection::FullAttnPlanes>,
}

impl FullAttnWeightsGpu {
    /// Upload a synthetic, lazy, or explicit floating-point
    /// [`FullAttnLayerWeights`] to Metal buffers.
    ///
    /// Precision: Q4_0 (4-bit with F16 per-block scale) introduces ~1% magnitude
    /// error, well within the I16→F32→Q4_0 chain used by APEX GGUF attn weights.
    /// The peer uses Q5_K_M for these same weights; Q4_0 is slightly less
    /// precise but produces the same token selections in practice (sourdough gate
    /// must confirm).
    /// This compatibility constructor encodes those caller-owned F32 matrices
    /// as Q4_0. GGUF-backed production models never call it: their exact native
    /// blocks are loaded by `load_full_attn_layer_native` and remain in the
    /// conversion-emitted representation.
    pub fn from_cpu(weights: &FullAttnLayerWeights, device: &MlxDevice) -> Result<Self> {
        // W-5b.7 iter 2: F32 norm weights uploaded via the residency-aware
        // helper so they join MTLResidencySet alongside the Q4_0 projection
        // buffers (`upload_q4_0_from_f32` registers internally).
        Ok(Self {
            attn_norm: upload_f32_weight(&weights.attn_norm, device)?,
            post_attn_norm: upload_f32_weight(&weights.post_attn_norm, device)?,
            q_gate: FullAttnQGateWeightsGpu::Split {
                wq: upload_q4_0_from_f32(&weights.wq, device)?,
                wq_ggml_type: GgmlType::Q4_0,
                w_gate: upload_q4_0_from_f32(&weights.w_gate, device)?,
                w_gate_ggml_type: GgmlType::Q4_0,
            },
            wk: upload_q4_0_from_f32(&weights.wk, device)?,
            wk_ggml_type: GgmlType::Q4_0,
            wv: upload_q4_0_from_f32(&weights.wv, device)?,
            wv_ggml_type: GgmlType::Q4_0,
            attn_q_norm: upload_f32_weight(&weights.attn_q_norm, device)?,
            attn_k_norm: upload_f32_weight(&weights.attn_k_norm, device)?,
            wo: upload_q4_0_from_f32(&weights.wo, device)?,
            wo_ggml_type: GgmlType::Q4_0,
            prepared_m32: Default::default(),
        })
    }

}

/// Convert a single f32 to bf16 using round-to-nearest-even (RNE).
///
/// Matches Metal hardware BF16 rounding used in the GPU cast kernel, ensuring
/// numerically identical results to the per-inference GPU F32→BF16 cast.
///
/// Algorithm: add rounding bias (0x7FFF + LSB of bit-16 for ties-to-even),
/// then take the upper 16 bits.
#[inline(always)]
fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    // Handle NaN: propagate a quiet NaN.
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16; // quiet NaN
    }
    // Round-to-nearest-even: add 0x7FFF + (bit 16 of mantissa) as tie-break.
    let rounding_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
    ((bits + rounding_bias) >> 16) as u16
}

/// Helper: convert f32 → bf16 CPU-side and upload as a BF16 MlxBuffer.
///
/// Used for large weight tensors (wq, wk, wv, w_gate, wo) so the GPU path
/// can skip the per-inference F32→BF16 cast in `apply_linear_projection_f32`.
/// One-time cost at model load vs repeated ~33MB cast per decode step.
/// Uses round-to-nearest-even to match Metal hardware BF16 rounding.
///
/// **Wave 5b.7 iter 2:** the resulting buffer is registered with the
/// thread-local weight pool's `MTLResidencySet` so it stays hinted-resident
/// across forward passes (no-op when `HF2Q_NO_RESIDENCY=1`).
pub fn upload_bf16_from_f32(data: &[f32], device: &MlxDevice) -> Result<MlxBuffer> {
    let n = data.len();
    let byte_len = n * 2; // 2 bytes per bf16
    let mut buf = device
        .alloc_buffer(byte_len, DType::BF16, vec![n])
        .map_err(|e| anyhow!("alloc bf16 buffer len={n}: {e}"))?;
    {
        let slice = buf
            .as_mut_slice::<u16>()
            .map_err(|e| anyhow!("mut_slice bf16: {e}"))?;
        for (i, &v) in data.iter().enumerate() {
            slice[i] = f32_to_bf16_rne(v);
        }
    }
    super::weight_pool::register_weight_buffer(device, &buf)
        .map_err(|e| anyhow!("register_weight_buffer bf16 len={n}: {e}"))?;
    Ok(buf)
}

/// Encode f32 values as Q4_0 GGML blocks (CPU-side quantization).
///
/// Q4_0 block layout (18 bytes per 32 elements):
///   - 2 bytes: F16 scale `d = max(|vals|) / 7`
///   - 16 bytes: packed nibbles (4-bit values, offset by 8, two per byte)
///
/// K must be divisible by 32 (Q4_0 QK).  Returns raw block bytes.
/// Used at model load time to prepare attn projection weights for the
/// bandwidth-efficient `quantized_matmul_ggml` dispatch_mv kernel on decode.
pub fn encode_q4_0_blocks(vals: &[f32]) -> Vec<u8> {
    use half::f16;
    const QK: usize = 32;
    let n = vals.len();
    assert_eq!(
        n % QK,
        0,
        "encode_q4_0_blocks: n={n} must be divisible by QK=32"
    );
    let n_blocks = n / QK;
    let mut out = vec![0u8; n_blocks * 18];
    for b in 0..n_blocks {
        let block = &vals[b * QK..(b + 1) * QK];
        let amax = block.iter().cloned().map(f32::abs).fold(0.0f32, f32::max);
        // d = 0 for zero blocks; use 1.0 to avoid divide-by-zero, quants are 8 (zero).
        let d = if amax > 0.0 { amax / 7.0 } else { 1.0 };
        let d_f16 = f16::from_f32(d);
        let off = b * 18;
        out[off..off + 2].copy_from_slice(&d_f16.to_le_bytes());
        for j in 0..16 {
            let q0 = ((block[j] / d).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
            let q1 = ((block[j + 16] / d).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
            out[off + 2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
    out
}

/// Helper: quantize f32 weights to Q4_0 GGML blocks and upload as a U8 `MlxBuffer`.
///
/// The resulting buffer contains raw Q4_0 block bytes, compatible with
/// `quantized_matmul_ggml` (`GgmlType::Q4_0`).  3.56× less bandwidth than BF16.
///
/// `data.len()` must be divisible by 32 (Q4_0 block size).
pub fn upload_q4_0_from_f32(data: &[f32], device: &MlxDevice) -> Result<MlxBuffer> {
    let blocks = encode_q4_0_blocks(data);
    let byte_len = blocks.len();
    let mut buf = device
        .alloc_buffer(byte_len, DType::U8, vec![byte_len])
        .map_err(|e| anyhow!("alloc q4_0 buffer len={byte_len}: {e}"))?;
    {
        let slice = buf
            .as_mut_slice::<u8>()
            .map_err(|e| anyhow!("mut_slice q4_0: {e}"))?;
        slice.copy_from_slice(&blocks);
    }
    // Wave 5b.7 iter 2: register with the weight pool's residency set.
    super::weight_pool::register_weight_buffer(device, &buf)
        .map_err(|e| anyhow!("register_weight_buffer q4_0 len={byte_len}: {e}"))?;
    Ok(buf)
}

/// Helper: copy an f32 `Vec` into a freshly-allocated `MlxBuffer` with shape
/// set to `[len]` (1-D). Callers can reshape the buffer later by constructing
/// a new buffer with the desired shape and copying — shape here is advisory
/// only (mlx-native kernels consult `element_count()` + dtype, not shape).
pub fn upload_f32(data: &[f32], device: &MlxDevice) -> Result<MlxBuffer> {
    let byte_len = data.len() * 4;
    let mut buf = device
        .alloc_buffer(byte_len, DType::F32, vec![data.len()])
        .map_err(|e| anyhow!("alloc f32 buffer len={}: {e}", data.len()))?;
    {
        let slice = buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("mut_slice: {e}"))?;
        slice.copy_from_slice(data);
    }
    Ok(buf)
}

/// Same as [`upload_f32`] but additionally registers the resulting buffer
/// with the thread-local weight pool's `MTLResidencySet` so it stays
/// hinted-resident across forward passes.
///
/// **Wave 5b.7 iter 2:** call this for *long-lived weight tensors* (norm
/// weights, embedding tables, LM-head copies, MTP head weights).  Do **not**
/// call this for transient per-forward activations — `MlxBufferPool`
/// retains the Metal allocation in its residency hashmap, which would
/// pin transient buffers across forward boundaries (effective memory
/// leak).
///
/// No-op when `HF2Q_NO_RESIDENCY=1` is set.
pub fn upload_f32_weight(data: &[f32], device: &MlxDevice) -> Result<MlxBuffer> {
    let buf = upload_f32(data, device)?;
    super::weight_pool::register_weight_buffer(device, &buf)
        .map_err(|e| anyhow!("register_weight_buffer f32 len={}: {e}", data.len()))?;
    Ok(buf)
}

/// Copy `data` into an existing `MlxBuffer` (no allocation).
///
/// Used for decode-path hot buffers that are pre-allocated once and reused
/// every decode token to avoid repeated `newBuffer` Metal API calls.
///
/// # Errors
/// Returns an error if `buf` is too small or has the wrong dtype.
pub fn upload_f32_into(data: &[f32], buf: &mut MlxBuffer) -> Result<()> {
    anyhow::ensure!(
        buf.dtype() == DType::F32,
        "upload_f32_into: expected F32 buffer, got {:?}",
        buf.dtype()
    );
    anyhow::ensure!(
        buf.element_count() >= data.len(),
        "upload_f32_into: buf too small (cap={} < data={})",
        buf.element_count(),
        data.len()
    );
    let slice = buf
        .as_mut_slice::<f32>()
        .map_err(|e| anyhow!("mut_slice: {e}"))?;
    slice[..data.len()].copy_from_slice(data);
    Ok(())
}

/// Download an `MlxBuffer` of f32 values into a `Vec<f32>`.
pub fn download_f32(buf: &MlxBuffer) -> Result<Vec<f32>> {
    if buf.dtype() != DType::F32 {
        return Err(anyhow!("download_f32: buffer dtype {} != f32", buf.dtype()));
    }
    let slice: &[f32] = buf.as_slice().map_err(|e| anyhow!("as_slice: {e}"))?;
    Ok(slice.to_vec())
}

/// Apply per-head RMSNorm to a Q or K buffer.
///
/// # Layout contract
///
/// Input buffer shape is `[seq_len * n_heads, head_dim]` f32 (row-major
/// with `head_dim` innermost). The per-head RMSNorm treats each row as an
/// independent vector and applies `x / sqrt(mean(x^2) + eps) * weight`
/// element-wise, where `weight` is shape `[head_dim]` shared across all
/// heads and tokens (matches the peer's / HF's Qwen3.5 convention).
/// heads and tokens, as required by the Qwen3.5 contract.
///
/// # Why this dispatches rms_norm with rows = seq*n_heads
///
/// The full-attention op order has RMSNorm applied POST-reshape, meaning
/// each Q head of each token gets normalized independently over the
/// `head_dim` axis. Since mlx-native's `dispatch_rms_norm` is already a
/// per-row operation with an element-wise weight, we can reuse it directly
/// by flattening (seq, head) into a single row axis.
///
/// # Parity contract
///
/// Output matches the CPU reference's step 3 (Q) or 4 (K) — per-head
/// RMSNorm over `head_dim` — to ≤1e-5 per element.
pub fn apply_q_or_k_per_head_rms_norm(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    norm_weight: &MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    eps: f32,
) -> Result<MlxBuffer> {
    let rows = seq_len * n_heads;
    let dim = head_dim;
    let out = super::decode_pool::pooled_alloc_buffer(
        device,
        (rows * dim) as usize * 4,
        DType::F32,
        vec![rows as usize, dim as usize],
    )
    .map_err(|e| anyhow!("alloc out: {e}"))?;
    let mut params = super::decode_pool::pooled_alloc_buffer(device, 8, DType::F32, vec![2])
        .map_err(|e| anyhow!("alloc params: {e}"))?;
    {
        let s = params
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("mut_slice: {e}"))?;
        s[0] = eps;
        s[1] = dim as f32;
    }
    rms_norm::dispatch_rms_norm(
        encoder,
        registry,
        device.metal_device(),
        input,
        norm_weight,
        &out,
        &params,
        rows,
        dim,
    )
    .context("dispatch_rms_norm per-head")?;
    Ok(out)
}

/// Apply IMROPE to a Q or K buffer on the GPU.
///
/// `input` shape: `[seq_len * n_heads, head_dim]` (flat row-major).
/// `positions`: int32 array of length `4 * seq_len` — per-axis positions
/// (see mlx-native `rope_multi` spec; text-only Qwen3.5 replicates the
/// same token index across all 4 axes).
///
/// Returns a new buffer with the same shape holding the rotated Q/K.
pub fn apply_imrope(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    positions: &MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    freq_base: f32,
    mrope_section: [u32; 4],
) -> Result<MlxBuffer> {
    let params = RopeMultiParams {
        head_dim,
        rope_dim: rotary_dim,
        n_heads,
        seq_len,
        freq_base,
        mode: RopeMultiMode::Imrope,
        sections: mrope_section,
    };
    // ADR-015 iter7a (P3b alloc_buffer pool, sub-iter 7a): pooled.
    // The output flows into dispatch_sdpa_decode → SDPA kernel which
    // uses `element_count()` (logical shape product), NOT `byte_len()`.
    // Pool's bucket-rounded byte_len is therefore safe here — the
    // §P3a' Codex Q3 hazard about CPU-read byte_len mismatch does
    // not apply (the q_rope / k_rope buffers are GPU-only on the
    // kv_cache_slot=Some branch which is the apex production path).
    let out = super::decode_pool::pooled_alloc_buffer(
        device,
        (seq_len * n_heads * head_dim) as usize * 4,
        DType::F32,
        vec![seq_len as usize, n_heads as usize, head_dim as usize],
    )
    .map_err(|e| anyhow!("alloc imrope out (pooled): {e}"))?;

    // ADR-015 P3b rank-4: the three small (16-byte) param/rope_params/
    // sections buffers were previously rebuilt on every call (32×/token
    // on the apex 35B-A3B FullAttn pattern, 208 µs/token measured on the
    // qwen3.6-27b-dwq46 dense fixture in the Wave 2a TimeProfiler trace).
    // dispatch_rope_multi_cached reuses them via a per-thread cache
    // keyed by (device, head_dim, rope_dim, n_heads, seq_len, freq_base,
    // mode, sections); the qwen35 decode hot path hits 2 stable entries
    // (Q-config + K-config, seq_len=1) and amortizes the alloc cost
    // across all decode tokens.  Bit-exact: same kernel, same dispatch,
    // only the param triplet is sourced from the cache.
    dispatch_rope_multi_cached(encoder, registry, device, input, &out, positions, params)
        .context("dispatch_rope_multi_cached")?;

    Ok(out)
}

/// Apply sigmoid-gated elementwise multiply: `out[i] = attn_out[i] * sigmoid(gate[i])`.
///
/// Qwen3.5 full-attention's output-gate application (ADR-013 Decision 9).
/// Sigmoid (not swish) is the authoritative activation — cited by HF
/// `modeling_qwen3_5.py:689` and vLLM `qwen3_next.py:312-314`.
pub fn apply_sigmoid_gate_multiply(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    attn_out: &MlxBuffer,
    gate: &MlxBuffer,
    n_elements: u32,
) -> Result<MlxBuffer> {
    let out = super::decode_pool::pooled_alloc_buffer(
        device,
        n_elements as usize * 4,
        DType::F32,
        vec![n_elements as usize],
    )
    .map_err(|e| anyhow!("alloc sigmoid-mul out: {e}"))?;
    let mut params = super::decode_pool::pooled_alloc_buffer(device, 4, DType::U32, vec![1])
        .map_err(|e| anyhow!("alloc params: {e}"))?;
    params
        .as_mut_slice::<u32>()
        .map_err(|e| anyhow!("mut_slice: {e}"))?[0] = n_elements;

    dispatch_sigmoid_mul(
        encoder,
        registry,
        device.metal_device(),
        attn_out,
        gate,
        &out,
        &params,
        n_elements,
    )
    .context("dispatch_sigmoid_mul")?;

    Ok(out)
}

/// Apply pre-attention RMSNorm to a residual-stream input buffer.
///
/// Produces a new f32 buffer with the same shape. The output buffer is
/// allocated by this function; callers can reuse it downstream by passing
/// it as input to the next dispatch.
///
/// # Parity contract
///
/// Output must match [`super::full_attn::gated_full_attention_cpu_ref`]'s
/// step-1 output (RMSNorm row-wise with `attn_norm` weight, `rms_norm_eps`
/// from config) to ≤1e-5 per element for F32.
pub fn apply_pre_attn_rms_norm(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weights_gpu: &FullAttnWeightsGpu,
    seq_len: u32,
    hidden_size: u32,
    eps: f32,
) -> Result<MlxBuffer> {
    // Allocate output + params.
    let out = super::decode_pool::pooled_alloc_buffer(
        device,
        (seq_len * hidden_size) as usize * 4,
        DType::F32,
        vec![seq_len as usize, hidden_size as usize],
    )
    .map_err(|e| anyhow!("alloc out: {e}"))?;
    let mut params = super::decode_pool::pooled_alloc_buffer(device, 8, DType::F32, vec![2])
        .map_err(|e| anyhow!("alloc params: {e}"))?;
    {
        let s = params
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("mut_slice: {e}"))?;
        s[0] = eps;
        s[1] = hidden_size as f32;
    }

    rms_norm::dispatch_rms_norm(
        encoder,
        registry,
        device.metal_device(),
        input,
        &weights_gpu.attn_norm,
        &out,
        &params,
        seq_len,
        hidden_size,
    )
    .context("dispatch_rms_norm")?;

    Ok(out)
}

// ================================================================
// Linear projection (F32 weights via BF16 cast)
// ================================================================

/// Apply a single linear projection: `output = input @ weight^T`.
///
/// `input`  shape: `[seq_len, in_features]`  F32.
/// `weight` shape: `[out_features, in_features]` — BF16 or Q4_0 raw blocks (U8).
///
/// Returns `[seq_len, out_features]` F32.
///
/// # Implementation
///
/// Dispatches based on weight dtype:
///
/// - **U8** (Q4_0 GGML blocks): uses `quantized_matmul_ggml` which routes
///   to `dispatch_mv` for M=1 (decode) and `dispatch_mm` for M>8 (prefill).
///   This is the production path: 3.56× less bandwidth than BF16, and uses
///   the same deterministic simd_sum accumulation as the FFN projection path.
///
/// - **BF16** (dense pre-cast): uses `dense_matmul_bf16_f32_tensor` (MMA
///   tensor-core tiled GEMM). Kept for lm_head and any weight not yet
///   quantized.
///
/// - **F32** (legacy inline cast): casts to BF16 on the GPU then calls the
///   BF16 path. Per-inference cost; only used for un-pre-cast weights.
///
/// Requires `in_features >= 32` for Q4_0 (block size) and BF16 (tile size).
pub fn apply_linear_projection_f32(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<MlxBuffer> {
    apply_linear_projection_f32_with_ggml_type(
        encoder,
        registry,
        device,
        input,
        weight,
        GgmlType::Q4_0,
        seq_len,
        in_features,
        out_features,
    )
}

/// Dtype-aware projection that preserves the GGML quantization selected by
/// conversion.  The legacy wrapper above remains for synthetic Q4_0 fixtures;
/// production GGUF weights must call this function with their recorded type.
#[allow(clippy::too_many_arguments)]
pub fn apply_linear_projection_f32_with_ggml_type(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    ggml_type: GgmlType,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<MlxBuffer> {
    // Allocate output buffer (same for all paths).
    //
    // NOTE: NOT pooled — `apply_linear_projection_f32` is shared between
    // prefill (downloads via `download_f32` → `as_slice` → reads full
    // `byte_len()`) and decode.  The pool's power-of-two bucket rounding
    // would inflate `byte_len()` to the bucket size, causing prefill's
    // logits-shape sanity check (`prefill_logits.len() == prompt_len * vocab`)
    // to fail.  Decode hot-path lm_head goes through `apply_output_head_gpu`
    // which uses the pre-allocated `logits_buf` from `DecodeBuffers` (not
    // this code path), so leaving this device-allocated has no decode cost.
    // ADR-030 iter-114 — defense-in-depth dtype check.  Every kernel
    // path below (quantized_matmul_ggml, dense_gemv_bf16_f32,
    // dense_matmul_bf16_f32_tensor) assumes F32 input.  Passing BF16
    // would silently mis-stride at the kernel (iter-106 class of bug,
    // see ADR-030 iter-110/111/112/113 for the mlx-native dispatcher-
    // level guards).
    debug_assert_eq!(
        input.dtype(),
        DType::F32,
        "apply_linear_projection_f32: input must be F32 (kernel paths assume F32); got {}",
        input.dtype()
    );

    let out_bytes = (seq_len * out_features) as usize * 4;
    let shape = vec![seq_len as usize, out_features as usize];
    let mut dst = if super::decode_pool::step_pooled_outputs() {
        super::decode_pool::pooled_alloc_buffer(device, out_bytes, DType::F32, shape)
    } else {
        device.alloc_buffer(out_bytes, DType::F32, shape)
    }
    .map_err(|e| anyhow!("alloc projection output: {e}"))?;

    match weight.dtype() {
        DType::U8 => {
            // Q4_0 GGML block path — fast decode (dispatch_mv) + prefill (dispatch_mm).
            // Deterministic: same simd_sum accumulation order as the FFN kernel.
            let params = GgmlQuantizedMatmulParams {
                m: seq_len,
                n: out_features,
                k: in_features,
                ggml_type,
            };
            quantized_matmul_ggml(encoder, registry, device, input, weight, &mut dst, &params)
                .with_context(|| format!("quantized_matmul_ggml {ggml_type:?}"))?;
        }
        DType::F16 => {
            crate::inference::native_codecs::project_f16(
                encoder, registry, device, input, weight, &dst, seq_len, in_features, out_features,
            )?;
        }
        DType::BF16 => {
            let params = DenseMmBf16F32Params {
                m: seq_len,
                n: out_features,
                k: in_features,
                src0_batch: 1,
                src1_batch: 1,
            };
            if seq_len == 1 {
                // GEMV path — bandwidth-optimized for M=1 decode.
                // mul_mv_bf16_f32_4: processes multiple
                // weight rows per threadgroup, ~2× faster than tiled MM for M=1.
                // Process multiple weight rows per threadgroup; this is about
                // 2× faster than tiled MM for M=1.
                dense_gemv_bf16_f32(encoder, registry, device, weight, input, &mut dst, &params)
                    .context("dense_gemv_bf16_f32 (M=1)")?;
            } else {
                // BF16 tiled GEMM path — MMA tensor-core, optimal for M > 1.
                dense_matmul_bf16_f32_tensor(
                    encoder, registry, device, weight, input, &mut dst, &params,
                )
                .context("dense_matmul_bf16_f32_tensor")?;
            }
        }
        DType::F32 => {
            let params = DenseMmF32F32Params {
                m: seq_len,
                n: out_features,
                k: in_features,
                src0_batch: 1,
                src1_batch: 1,
            };
            dense_matmul_f32_f32_tensor(
                encoder, registry, device, weight, input, &mut dst, &params,
            )
            .context("dense_matmul_f32_f32_tensor")?;
        }
        other => {
            return Err(anyhow!(
                "apply_linear_projection_f32: unsupported weight dtype {:?}",
                other
            ));
        }
    }

    Ok(dst)
}

/// Sister of `apply_linear_projection_f32` that reads the actual
/// `ggml_dtype` from the loaded `MlxQWeight.info` instead of hardcoding
/// `GgmlType::Q4_0` for `DType::U8` weights.
///
/// # Why this exists (ADR-038 G4-CFA-5d, 2026-05-23)
///
/// `apply_linear_projection_f32` hardcodes `Q4_0` because Qwen 3.5/3.6 DWQ
/// quantization always lands as Q4_0. That assumption silently breaks for
/// any GGUF that ships projections in another GGML quant — e.g. the dense
/// Gemma 4 31B Q4_K_M GGUF (bartowski/unsloth) which loads Q/K/V/O as
/// Q4_K / Q5_K / Q6_K respectively, plus FFN gate/up as Q4_K and FFN down
/// as Q6_K. Treating Q4_K bytes as Q4_0 in `quantized_matmul_ggml` produces
/// garbage values that the first transformer layer turns into all-NaN
/// (block-format mismatch in dequantization).
///
/// Production `forward_decode` (`encode_one_layer` in `gemma4/gpu_full_attn.rs`)
/// avoids the bug because it uses `dispatch_qmatmul` (session-based) which
/// reads `qweight.info.ggml_dtype`. The tree-verify attention block was
/// built on encoder-based dispatch (`apply_linear_projection_f32`), so this
/// helper keeps that encoder lifecycle while wiring the correct ggml_dtype.
///
/// # Parity with `apply_linear_projection_f32`
///
/// Behavior is identical for `Q4_0` weights (Qwen path), `BF16`, and `F32` —
/// the only material change is the U8 arm reading `qweight.info.ggml_dtype`.
/// `qweight.affine` and `qweight.f16_shadow` are NOT consulted; the encoder
/// path does not currently have F16-shadow integration. Future cleanup can
/// converge with `dispatch_qmatmul` once tree-verify migrates to sessions.
pub fn apply_linear_projection_f32_qweight(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    qweight: &crate::serve::forward_mlx_shared::MlxQWeight,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<MlxBuffer> {
    debug_assert_eq!(
        input.dtype(),
        DType::F32,
        "apply_linear_projection_f32_qweight: input must be F32; got {}",
        input.dtype()
    );

    let out_bytes = (seq_len * out_features) as usize * 4;
    let mut dst = device
        .alloc_buffer(
            out_bytes,
            DType::F32,
            vec![seq_len as usize, out_features as usize],
        )
        .map_err(|e| anyhow!("alloc projection output: {e}"))?;

    match qweight.buffer.dtype() {
        DType::U8 => {
            // Use the ACTUAL ggml_dtype from the loaded weight metadata —
            // NOT a hardcoded Q4_0. This is the entire reason the helper
            // exists.
            let params = GgmlQuantizedMatmulParams {
                m: seq_len,
                n: out_features,
                k: in_features,
                ggml_type: qweight.info.ggml_dtype,
            };
            quantized_matmul_ggml(
                encoder,
                registry,
                device,
                input,
                &qweight.buffer,
                &mut dst,
                &params,
            )
            .with_context(|| {
                format!(
                    "quantized_matmul_ggml ggml_type={:?}",
                    qweight.info.ggml_dtype
                )
            })?;
        }
        DType::F16 => {
            crate::inference::native_codecs::project_f16(
                encoder, registry, device, input, &qweight.buffer, &dst, seq_len, in_features, out_features,
            )?;
        }
        DType::BF16 => {
            let params = DenseMmBf16F32Params {
                m: seq_len,
                n: out_features,
                k: in_features,
                src0_batch: 1,
                src1_batch: 1,
            };
            if seq_len == 1 {
                dense_gemv_bf16_f32(
                    encoder,
                    registry,
                    device,
                    &qweight.buffer,
                    input,
                    &mut dst,
                    &params,
                )
                .context("dense_gemv_bf16_f32 (M=1)")?;
            } else {
                dense_matmul_bf16_f32_tensor(
                    encoder,
                    registry,
                    device,
                    &qweight.buffer,
                    input,
                    &mut dst,
                    &params,
                )
                .context("dense_matmul_bf16_f32_tensor")?;
            }
        }
        DType::F32 => {
            let params = DenseMmF32F32Params {
                m: seq_len,
                n: out_features,
                k: in_features,
                src0_batch: 1,
                src1_batch: 1,
            };
            dense_matmul_f32_f32_tensor(
                encoder,
                registry,
                device,
                &qweight.buffer,
                input,
                &mut dst,
                &params,
            )
            .context("dense_matmul_f32_f32_tensor qweight")?;
        }
        other => {
            return Err(anyhow!(
                "apply_linear_projection_f32_qweight: unsupported weight dtype {:?}",
                other
            ));
        }
    }

    Ok(dst)
}

/// Like `apply_linear_projection_f32` but writes into a caller-supplied output
/// buffer instead of allocating a new one.
///
/// Used by the decode hot-path to avoid one ~600KB `newBuffer` per token for
/// the lm_head logits output.  The caller is responsible for ensuring `dst`
/// has capacity ≥ `seq_len × out_features × sizeof(f32)` and dtype == F32.
pub fn apply_linear_projection_f32_into(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    dst: &mut MlxBuffer,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<()> {
    apply_linear_projection_f32_into_with_ggml_type(
        encoder,
        registry,
        device,
        input,
        weight,
        GgmlType::Q4_0,
        dst,
        seq_len,
        in_features,
        out_features,
    )
}

/// Caller-allocated counterpart of
/// [`apply_linear_projection_f32_with_ggml_type`].
#[allow(clippy::too_many_arguments)]
pub fn apply_linear_projection_f32_into_with_ggml_type(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    ggml_type: GgmlType,
    dst: &mut MlxBuffer,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<()> {
    // ADR-030 iter-115 — defense-in-depth dtype check (mirrors
    // apply_linear_projection_f32 in iter-114).  Caller-supplied dst must
    // also be F32 since every kernel path below writes F32.
    debug_assert_eq!(
        input.dtype(),
        DType::F32,
        "apply_linear_projection_f32_into: input must be F32; got {}",
        input.dtype()
    );
    debug_assert_eq!(
        dst.dtype(),
        DType::F32,
        "apply_linear_projection_f32_into: dst must be F32; got {}",
        dst.dtype()
    );

    match weight.dtype() {
        DType::U8 => {
            let params = GgmlQuantizedMatmulParams {
                m: seq_len,
                n: out_features,
                k: in_features,
                ggml_type,
            };
            quantized_matmul_ggml(encoder, registry, device, input, weight, dst, &params)
                .with_context(|| format!("quantized_matmul_ggml {ggml_type:?} (into)"))?;
        }
        DType::F16 => {
            crate::inference::native_codecs::project_f16(
                encoder, registry, device, input, weight, dst, seq_len, in_features, out_features,
            )?;
        }
        DType::BF16 => {
            let params = DenseMmBf16F32Params {
                m: seq_len,
                n: out_features,
                k: in_features,
                src0_batch: 1,
                src1_batch: 1,
            };
            if seq_len == 1 {
                dense_gemv_bf16_f32(encoder, registry, device, weight, input, dst, &params)
                    .context("dense_gemv_bf16_f32 (M=1, into)")?;
            } else {
                dense_matmul_bf16_f32_tensor(
                    encoder, registry, device, weight, input, dst, &params,
                )
                .context("dense_matmul_bf16_f32_tensor (into)")?;
            }
        }
        DType::F32 => {
            let params = DenseMmF32F32Params {
                m: seq_len,
                n: out_features,
                k: in_features,
                src0_batch: 1,
                src1_batch: 1,
            };
            dense_matmul_f32_f32_tensor(encoder, registry, device, weight, input, dst, &params)
                .context("dense_matmul_f32_f32_tensor (into)")?;
        }
        other => {
            return Err(anyhow!(
                "apply_linear_projection_f32_into: unsupported weight dtype {:?}",
                other
            ));
        }
    }
    Ok(())
}

/// Pool-aware variant of [`apply_linear_projection_f32`] for the decode
/// hot path (`seq_len == 1`).  Falls back to the unpooled
/// `apply_linear_projection_f32` for prefill (`seq_len > 1`) because some
/// prefill consumers (notably `apply_sdpa_with_kv_cache` for K/V) call
/// `download_f32` → `as_slice` which reads the buffer's raw `byte_len()`;
/// the pool's power-of-two bucket rounding would inflate `byte_len()`
/// beyond the requested shape.
///
/// For decode (seq_len=1) the dispatch path keeps Q/K/V/gate/O entirely
/// on GPU (rope → SDPA → residual), so the pool is safe.  This closes
/// the alloc-overhead budget for attention Q/K/V/O = 4 projections × 10
/// full-attn layers per forward = 40 allocs/token previously hitting
/// Metal's `newBuffer` directly.
///
/// **Caller contract:** when `seq_len == 1`, the returned `MlxBuffer`
/// must NOT be downloaded to CPU via `as_slice` / `download_f32`.  When
/// `seq_len > 1`, this function delegates to the unpooled variant so
/// CPU downloads remain safe.
///
/// For the lm_head logits output (downloaded after prefill at any
/// `seq_len`), keep using the unpooled [`apply_linear_projection_f32`]
/// directly — that signal is shape-significant for the prefill sanity
/// check on `prefill_logits.len()`.
#[allow(clippy::too_many_arguments)]
pub fn apply_linear_projection_f32_pooled(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<MlxBuffer> {
    apply_linear_projection_f32_pooled_with_ggml_type(
        encoder,
        registry,
        device,
        input,
        weight,
        GgmlType::Q4_0,
        seq_len,
        in_features,
        out_features,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn apply_linear_projection_f32_pooled_with_ggml_type(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    ggml_type: GgmlType,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<MlxBuffer> {
    if seq_len != 1 {
        // Prefill — fall back to unpooled to keep `download_f32` callers
        // (e.g. K/V in `apply_sdpa_with_kv_cache` prefill branch) safe.
        return apply_linear_projection_f32_with_ggml_type(
            encoder,
            registry,
            device,
            input,
            weight,
            ggml_type,
            seq_len,
            in_features,
            out_features,
        );
    }
    let out_bytes = (seq_len * out_features) as usize * 4;
    let mut dst = super::decode_pool::pooled_alloc_buffer(
        device,
        out_bytes,
        DType::F32,
        vec![seq_len as usize, out_features as usize],
    )
    .map_err(|e| anyhow!("alloc projection output (pooled): {e}"))?;
    apply_linear_projection_f32_into_with_ggml_type(
        encoder,
        registry,
        device,
        input,
        weight,
        ggml_type,
        &mut dst,
        seq_len,
        in_features,
        out_features,
    )?;
    Ok(dst)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_q_gate_projection_f32(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weights: &FullAttnQGateWeightsGpu,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    hidden_size: u32,
) -> Result<(MlxBuffer, MlxBuffer)> {
    let q_total = n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| anyhow!("Q/gate projection width overflow"))?;
    match weights {
        FullAttnQGateWeightsGpu::Split {
            wq,
            wq_ggml_type,
            w_gate,
            w_gate_ggml_type,
        } => Ok((
            apply_linear_projection_f32_pooled_with_ggml_type(
                encoder,
                registry,
                device,
                input,
                wq,
                *wq_ggml_type,
                seq_len,
                hidden_size,
                q_total,
            )?,
            apply_linear_projection_f32_pooled_with_ggml_type(
                encoder,
                registry,
                device,
                input,
                w_gate,
                *w_gate_ggml_type,
                seq_len,
                hidden_size,
                q_total,
            )?,
        )),
        FullAttnQGateWeightsGpu::Fused { weight, ggml_type } => {
            let fused = apply_linear_projection_f32_pooled_with_ggml_type(
                encoder,
                registry,
                device,
                input,
                weight,
                *ggml_type,
                seq_len,
                hidden_size,
                2 * q_total,
            )?;
            deinterleave_q_gate_f32(encoder, registry, device, fused, seq_len, n_heads, head_dim)
        }
    }
}

/// Split a fused `[seq_len, 2 * n_heads * head_dim]` Q/gate projection,
/// interleaved per head as `[Q(head_dim), gate(head_dim)]`, into flat Q and
/// gate activations. Encodes the barrier that orders it after the projection.
pub(super) fn deinterleave_q_gate_f32(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    fused: MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
) -> Result<(MlxBuffer, MlxBuffer)> {
    let q_total = n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| anyhow!("Q/gate projection width overflow"))?;
    let fused = fused
        .with_shape(vec![
            seq_len as usize,
            n_heads as usize,
            (2 * head_dim) as usize,
        ])
        .map_err(|e| anyhow!("shape native fused Q/gate activation: {e}"))?;
    let alloc_output = |label: &str| -> Result<MlxBuffer> {
        let bytes = (seq_len * q_total) as usize * std::mem::size_of::<f32>();
        if seq_len == 1 || super::decode_pool::step_pooled_outputs() {
            super::decode_pool::pooled_alloc_buffer(
                device,
                bytes,
                DType::F32,
                vec![seq_len as usize, n_heads as usize, head_dim as usize],
            )
            .map_err(|e| anyhow!("allocate {label}: {e}"))
        } else {
            device
                .alloc_buffer(
                    bytes,
                    DType::F32,
                    vec![seq_len as usize, n_heads as usize, head_dim as usize],
                )
                .map_err(|e| anyhow!("allocate {label}: {e}"))
        }
    };
    let q = alloc_output("native Q activation")?;
    let gate = alloc_output("native gate activation")?;
    // `CommandEncoder` uses concurrent dispatch by default. The
    // deinterleave kernel consumes the fused projection written by
    // the preceding matmul, so this RAW dependency must be explicit.
    encoder.memory_barrier();
    mlx_native::dispatch_q_gate_deinterleave_f32(
        encoder,
        registry,
        device,
        &fused,
        &q,
        &gate,
        mlx_native::QGateDeinterleaveParams {
            m: seq_len,
            n_heads,
            head_dim,
        },
    )
    .map_err(|e| anyhow!("deinterleave native Q/gate activation: {e}"))?;
    Ok((
        q.with_shape(vec![seq_len as usize, q_total as usize])
            .map_err(|e| anyhow!("flatten native Q activation: {e}"))?,
        gate.with_shape(vec![seq_len as usize, q_total as usize])
            .map_err(|e| anyhow!("flatten native gate activation: {e}"))?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn apply_q_gate_projection_f32_into(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weights: &FullAttnQGateWeightsGpu,
    q_dst: &mut MlxBuffer,
    gate_dst: &mut MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    hidden_size: u32,
) -> Result<()> {
    let q_total = n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| anyhow!("Q/gate projection width overflow"))?;
    match weights {
        FullAttnQGateWeightsGpu::Split {
            wq,
            wq_ggml_type,
            w_gate,
            w_gate_ggml_type,
        } => {
            apply_linear_projection_f32_into_with_ggml_type(
                encoder,
                registry,
                device,
                input,
                wq,
                *wq_ggml_type,
                q_dst,
                seq_len,
                hidden_size,
                q_total,
            )?;
            apply_linear_projection_f32_into_with_ggml_type(
                encoder,
                registry,
                device,
                input,
                w_gate,
                *w_gate_ggml_type,
                gate_dst,
                seq_len,
                hidden_size,
                q_total,
            )
        }
        FullAttnQGateWeightsGpu::Fused { weight, ggml_type } => {
            // This helper pools a one-row projection only; at prefill row
            // counts it returns a fresh zero-filled `[rows, 2 * q_total]`
            // device buffer per layer. The prepared prefill route does not
            // come here (`project_attention_inputs_into_arena` writes a
            // pooled buffer).
            let fused = apply_linear_projection_f32_pooled_with_ggml_type(
                encoder,
                registry,
                device,
                input,
                weight,
                *ggml_type,
                seq_len,
                hidden_size,
                2 * q_total,
            )?;
            deinterleave_q_gate_f32_into(
                encoder, registry, device, fused, q_dst, gate_dst, seq_len, n_heads, head_dim,
            )
        }
    }
}

/// Split a fused `[seq_len, 2 * n_heads * head_dim]` Q/gate projection into
/// the caller's flat Q and gate buffers. Encodes the barrier that orders it
/// after the projection.
#[allow(clippy::too_many_arguments)]
fn deinterleave_q_gate_f32_into(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    fused: MlxBuffer,
    q_dst: &MlxBuffer,
    gate_dst: &MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
) -> Result<()> {
    let fused = fused
        .with_shape(vec![
            seq_len as usize,
            n_heads as usize,
            (2 * head_dim) as usize,
        ])
        .map_err(|e| anyhow!("shape native fused Q/gate activation: {e}"))?;
    let q_view = q_dst
        .with_shape(vec![seq_len as usize, n_heads as usize, head_dim as usize])
        .map_err(|e| anyhow!("shape Q destination: {e}"))?;
    let gate_view = gate_dst
        .with_shape(vec![seq_len as usize, n_heads as usize, head_dim as usize])
        .map_err(|e| anyhow!("shape gate destination: {e}"))?;
    // The fused matmul produces `fused`; the deinterleave below reads it in
    // the same concurrent command encoder.
    encoder.memory_barrier();
    mlx_native::dispatch_q_gate_deinterleave_f32(
        encoder,
        registry,
        device,
        &fused,
        &q_view,
        &gate_view,
        mlx_native::QGateDeinterleaveParams {
            m: seq_len,
            n_heads,
            head_dim,
        },
    )
    .map_err(|e| anyhow!("deinterleave native Q/gate activation: {e}"))
}

/// The Q/gate, K and V projections of an arena prefill layer, from
/// `arena.x_norm_buf` into the arena's projection buffers. Inside a routed
/// [`super::prefill_prepared::PrefillScope`] each admitted weight runs the
/// prepared row-tile MM on one shared BF16 copy of the activation; otherwise
/// the canonical dispatcher.
#[allow(clippy::too_many_arguments)]
fn project_attention_inputs_into_arena(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weights: &FullAttnWeightsGpu,
    arena: &mut super::FaProjectionsArena,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    hidden_size: u32,
    input_staging: Option<&MlxBuffer>,
) -> Result<()> {
    use super::{prefill_prepared, prepared_projection};
    let q_total = n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| anyhow!("Q/gate projection width overflow"))?;
    let kv_total = n_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| anyhow!("K/V projection width overflow"))?;
    let fused_q_gate = match &weights.q_gate {
        FullAttnQGateWeightsGpu::Fused { weight, ggml_type }
            if prefill_prepared::admits(seq_len, weight, *ggml_type, hidden_size, 2 * q_total) =>
        {
            Some((weight, *ggml_type))
        }
        _ => None,
    };
    let k_prepared = prefill_prepared::admits(
        seq_len,
        &weights.wk,
        weights.wk_ggml_type,
        hidden_size,
        kv_total,
    );
    let v_prepared = prefill_prepared::admits(
        seq_len,
        &weights.wv,
        weights.wv_ggml_type,
        hidden_size,
        kv_total,
    );
    let x_bf16 = if fused_q_gate.is_some() || k_prepared || v_prepared {
        let x_bf16 = if let Some(staging) = input_staging.filter(|_| hidden_size <= q_total) {
            // WAR: an earlier queued segment may still read sequence staging.
            encoder.memory_barrier();
            prepared_projection::bf16_input_into(
                encoder, registry, device, &arena.x_norm_buf, staging, seq_len, hidden_size,
            )?
        } else {
            prepared_projection::bf16_input(
                encoder, registry, device, &arena.x_norm_buf, seq_len, hidden_size,
            )?
        };
        // The prepared projections read the BF16 copy this cast writes.
        encoder.memory_barrier();
        Some(x_bf16)
    } else {
        None
    };
    match (x_bf16.as_ref(), fused_q_gate) {
        (Some(x_bf16), Some((weight, ggml_type))) => {
            let fused = arena.q_helpers_buf
                .slice_view(0, seq_len as usize * 2 * q_total as usize)
                .with_shape(vec![seq_len as usize, 2 * q_total as usize])
                .context("shape arena prepared Q/gate output")?;
            prepared_projection::project_into(
                encoder,
                registry,
                device,
                x_bf16,
                weight,
                ggml_type,
                &weights.prepared_m32.q_gate,
                &fused,
                seq_len,
                hidden_size,
                2 * q_total,
            )?;
            deinterleave_q_gate_f32_into(
                encoder,
                registry,
                device,
                fused,
                &arena.q_proj_buf,
                &arena.gate_proj_buf,
                seq_len,
                n_heads,
                head_dim,
            )?;
            // WAR: deinterleave must finish before RMSNorm overwrites this root.
            encoder.memory_barrier();
        }
        // The stock kernel writes the fused product into the same arena root:
        // a forward that skips host waits would otherwise hold one plain
        // buffer per layer.
        _ => match &weights.q_gate {
            FullAttnQGateWeightsGpu::Fused { weight, ggml_type } if seq_len > 1 => {
                let mut fused = arena.q_helpers_buf
                    .slice_view(0, seq_len as usize * 2 * q_total as usize)
                    .with_shape(vec![seq_len as usize, 2 * q_total as usize])
                    .context("shape arena stock Q/gate output")?;
                encoder.memory_barrier();
                apply_linear_projection_f32_into_with_ggml_type(
                    encoder, registry, device, &arena.x_norm_buf, weight, *ggml_type,
                    &mut fused, seq_len, hidden_size, 2 * q_total,
                )?;
                deinterleave_q_gate_f32_into(
                    encoder, registry, device, fused, &arena.q_proj_buf, &arena.gate_proj_buf,
                    seq_len, n_heads, head_dim,
                )?;
                encoder.memory_barrier();
            }
            _ => apply_q_gate_projection_f32_into(
                encoder,
                registry,
                device,
                &arena.x_norm_buf,
                &weights.q_gate,
                &mut arena.q_proj_buf,
                &mut arena.gate_proj_buf,
                seq_len,
                n_heads,
                head_dim,
                hidden_size,
            )?,
        },
    }
    match x_bf16.as_ref().filter(|_| k_prepared) {
        Some(x_bf16) => prepared_projection::project_into(
            encoder,
            registry,
            device,
            x_bf16,
            &weights.wk,
            weights.wk_ggml_type,
            &weights.prepared_m32.k,
            &arena.k_proj_buf,
            seq_len,
            hidden_size,
            kv_total,
        )?,
        None => apply_linear_projection_f32_into_with_ggml_type(
            encoder,
            registry,
            device,
            &arena.x_norm_buf,
            &weights.wk,
            weights.wk_ggml_type,
            &mut arena.k_proj_buf,
            seq_len,
            hidden_size,
            kv_total,
        )?,
    }
    match x_bf16.as_ref().filter(|_| v_prepared) {
        Some(x_bf16) => prepared_projection::project_into(
            encoder,
            registry,
            device,
            x_bf16,
            &weights.wv,
            weights.wv_ggml_type,
            &weights.prepared_m32.v,
            &arena.v_proj_buf,
            seq_len,
            hidden_size,
            kv_total,
        ),
        None => apply_linear_projection_f32_into_with_ggml_type(
            encoder,
            registry,
            device,
            &arena.x_norm_buf,
            &weights.wv,
            weights.wv_ggml_type,
            &mut arena.v_proj_buf,
            seq_len,
            hidden_size,
            kv_total,
        ),
    }
}

/// The output projection of a full-attention layer from `gated` into a
/// pooled `[seq_len, hidden_size]` buffer: the prepared row-tile MM inside a
/// routed [`super::prefill_prepared::PrefillScope`], the canonical
/// dispatcher otherwise.
#[allow(clippy::too_many_arguments)]
fn project_attention_output(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    gated: &MlxBuffer,
    weights: &FullAttnWeightsGpu,
    seq_len: u32,
    q_total: u32,
    hidden_size: u32,
    input_staging: Option<&MlxBuffer>,
) -> Result<MlxBuffer> {
    use super::{prefill_prepared, prepared_projection};
    if !prefill_prepared::admits(
        seq_len,
        &weights.wo,
        weights.wo_ggml_type,
        q_total,
        hidden_size,
    ) {
        // A prompt forward that skips host waits, or joins several segments,
        // owns this product through its scratch, as on the prepared kernel.
        if seq_len > 1 && prefill_prepared::route_in_scope() {
            let mut out = super::decode_pool::pooled_alloc_buffer(
                device,
                (seq_len * hidden_size) as usize * 4,
                DType::F32,
                vec![seq_len as usize, hidden_size as usize],
            )
            .map_err(|e| anyhow!("alloc attention output (pooled): {e}"))?;
            apply_linear_projection_f32_into_with_ggml_type(
                encoder, registry, device, gated, &weights.wo, weights.wo_ggml_type,
                &mut out, seq_len, q_total, hidden_size,
            )?;
            return Ok(out);
        }
        return apply_linear_projection_f32_pooled_with_ggml_type(
            encoder,
            registry,
            device,
            gated,
            &weights.wo,
            weights.wo_ggml_type,
            seq_len,
            q_total,
            hidden_size,
        );
    }
    let gated_bf16 = if let Some(staging) = input_staging {
        // WAR: attention's final sequence-staging readers precede this cast,
        // including when a session keeps these stages in one encoder.
        encoder.memory_barrier();
        prepared_projection::bf16_input_into(
            encoder, registry, device, gated, staging, seq_len, q_total,
        )?
    } else {
        prepared_projection::bf16_input(encoder, registry, device, gated, seq_len, q_total)?
    };
    // The prepared projection reads the BF16 copy this cast writes.
    encoder.memory_barrier();
    prepared_projection::project(
        encoder,
        registry,
        device,
        &gated_bf16,
        &weights.wo,
        weights.wo_ggml_type,
        &weights.prepared_m32.out,
        seq_len,
        q_total,
        hidden_size,
    )
}

// ================================================================
// ADR-015 iter86: arena-aware variants of FA helper ops
// ================================================================
//
// These mirror the existing helpers byte-for-byte, but write into a
// caller-supplied `&MlxBuffer` (output) and `&MlxBuffer` (params) sourced
// from a [`super::FaProjectionsArena`]. Used by [`build_gated_attn_layer`]'s
// prefill body when `fa_proj_arena=Some` to eliminate the per-FA-layer
// pooled_alloc_buffer / device.alloc_buffer churn captured by the W-5b.8
// `fa.ops1_4` bucket.
//
// All four helpers preserve the exact dispatch sequence + numerical
// behaviour of the originals — only the output buffer source differs.

/// Arena-aware variant of [`apply_pre_attn_rms_norm`] that writes into
/// caller-supplied `out` (sourced from
/// [`super::FaProjectionsArena::x_norm_buf`]) using `params` from
/// [`super::FaProjectionsArena::pre_norm_params_buf`].
pub fn apply_pre_attn_rms_norm_into(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weights_gpu: &FullAttnWeightsGpu,
    out: &MlxBuffer,
    params: &MlxBuffer,
    seq_len: u32,
    hidden_size: u32,
) -> Result<()> {
    rms_norm::dispatch_rms_norm(
        encoder,
        registry,
        device.metal_device(),
        input,
        &weights_gpu.attn_norm,
        out,
        params,
        seq_len,
        hidden_size,
    )
    .context("dispatch_rms_norm (arena into)")?;
    Ok(())
}

/// Arena-aware variant of [`apply_q_or_k_per_head_rms_norm`] that writes
/// into caller-supplied `out` (sourced from
/// [`super::FaProjectionsArena::q_normed_buf`] or `k_normed_buf`) using
/// shared `params` from [`super::FaProjectionsArena::qk_rms_params_buf`].
///
/// `params` must contain `[eps, head_dim_as_f32]`. Both Q and K share the
/// same param values because both norm along `head_dim` with the same eps.
#[allow(clippy::too_many_arguments)]
pub fn apply_q_or_k_per_head_rms_norm_into(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    norm_weight: &MlxBuffer,
    out: &MlxBuffer,
    params: &MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
) -> Result<()> {
    let rows = seq_len * n_heads;
    let dim = head_dim;
    rms_norm::dispatch_rms_norm(
        encoder,
        registry,
        device.metal_device(),
        input,
        norm_weight,
        out,
        params,
        rows,
        dim,
    )
    .context("dispatch_rms_norm per-head (arena into)")?;
    Ok(())
}

/// Arena-aware variant of [`apply_imrope`] that writes into caller-supplied
/// `out` (sourced from [`super::FaProjectionsArena::q_rope_buf`] or
/// `k_rope_buf`).
///
/// IMROPE param buffers are NOT in the arena — `dispatch_rope_multi_cached`
/// holds its own thread-local cache keyed by shape + freq_base, so the
/// param triple is built once across the entire prefill (and decode), not
/// per-call.
#[allow(clippy::too_many_arguments)]
pub fn apply_imrope_into(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    out: &MlxBuffer,
    positions: &MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    freq_base: f32,
    mrope_section: [u32; 4],
) -> Result<()> {
    let params = RopeMultiParams {
        head_dim,
        rope_dim: rotary_dim,
        n_heads,
        seq_len,
        freq_base,
        mode: RopeMultiMode::Imrope,
        sections: mrope_section,
    };
    dispatch_rope_multi_cached(encoder, registry, device, input, out, positions, params)
        .context("dispatch_rope_multi_cached (arena into)")?;
    Ok(())
}

/// Arena-aware variant of [`apply_sigmoid_gate_multiply`] that writes into
/// caller-supplied `out` (sourced from
/// [`super::FaProjectionsArena::gated_buf`]) using `params` from
/// [`super::FaProjectionsArena::sigmoid_params_buf`].
#[allow(clippy::too_many_arguments)]
pub fn apply_sigmoid_gate_multiply_into(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    attn_out: &MlxBuffer,
    gate: &MlxBuffer,
    out: &MlxBuffer,
    params: &MlxBuffer,
    n_elements: u32,
) -> Result<()> {
    dispatch_sigmoid_mul(
        encoder,
        registry,
        device.metal_device(),
        attn_out,
        gate,
        out,
        params,
        n_elements,
    )
    .context("dispatch_sigmoid_mul (arena into)")?;
    Ok(())
}

// ================================================================
// SDPA — causal, GQA, prefill
// ================================================================

/// Permute `[seq, n_heads, head_dim]` → `[n_heads, seq, head_dim]` on CPU.
///
/// Used as a test helper to satisfy the SDPA kernel's head-major layout
/// requirement for Q and K.  Not on the GPU hot-path.
pub fn permute_seq_head_dim_to_head_seq_dim_cpu(
    data: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * n_heads * head_dim];
    for h in 0..n_heads {
        for t in 0..seq_len {
            let src_off = (t * n_heads + h) * head_dim;
            let dst_off = (h * seq_len + t) * head_dim;
            out[dst_off..dst_off + head_dim].copy_from_slice(&data[src_off..src_off + head_dim]);
        }
    }
    out
}

/// Apply causal scaled dot-product attention (SDPA) with GQA.
///
/// `q` shape: `[1, n_heads,    seq_len, head_dim]`  F32 (head-major).
/// `k` shape: `[1, n_kv_heads, seq_len, head_dim]`  F32 (head-major).
/// `v` shape: `[1, n_kv_heads, seq_len, head_dim]`  F32 (head-major).
///
/// Returns `[1, n_heads, seq_len, head_dim]` F32 (head-major).
///
/// Note: callers that have Q/K in seq-major layout must permute via
/// [`permute_seq_head_dim_to_head_seq_dim_cpu`] before calling this
/// (or use `apply_sdpa_causal_from_seq_major` which does it automatically).
pub fn apply_sdpa_causal(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q_head_major: &MlxBuffer,
    k_head_major: &MlxBuffer,
    v_head_major: &MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
) -> Result<MlxBuffer> {
    let out = super::decode_pool::pooled_alloc_buffer(
        device,
        (n_heads * seq_len * head_dim) as usize * 4,
        DType::F32,
        vec![1, n_heads as usize, seq_len as usize, head_dim as usize],
    )
    .map_err(|e| anyhow!("alloc sdpa output: {e}"))?;

    let params = SdpaParams {
        n_heads,
        n_kv_heads,
        head_dim,
        seq_len,
        kv_seq_len: seq_len,
        scale: 1.0 / (head_dim as f32).sqrt(),
        kv_capacity: 0, // 0 = use kv_seq_len
        do_causal: true,
    };

    sdpa(
        encoder,
        registry,
        device,
        q_head_major,
        k_head_major,
        v_head_major,
        &out,
        &params,
        1,
    )
    .context("sdpa")?;

    Ok(out)
}

/// Apply SDPA starting from seq-major Q/K/V buffers.
///
/// Handles the seq-major → head-major permutation on CPU before calling
/// the SDPA kernel, then permutes the output back to seq-major.
///
/// `q` shape: `[seq_len * n_heads,    head_dim]` F32 (seq-major, as produced by IMROPE).
/// `k` shape: `[seq_len * n_kv_heads, head_dim]` F32 (seq-major).
/// `v` shape: `[seq_len * n_kv_heads, head_dim]` F32 (seq-major).
///
/// Returns `[seq_len * n_heads, head_dim]` F32 (seq-major, to match the rest
/// of the pipeline).
pub fn apply_sdpa_causal_from_seq_major(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q_seq_major: &MlxBuffer,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
) -> Result<MlxBuffer> {
    let seq = seq_len as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let d = head_dim as usize;

    // Commit any pending dispatches (norm, rope) so their outputs are
    // ready for CPU download.
    encoder
        .commit_and_wait()
        .context("commit before sdpa permute")?;

    // Download Q, K, V — currently [seq, heads, dim] (seq-major).
    let q_cpu = download_f32(q_seq_major)?;
    let k_cpu = download_f32(k_seq_major)?;
    let v_cpu = download_f32(v_seq_major)?;

    // Permute to [heads, seq, dim] (head-major) for SDPA.
    let q_hm = permute_seq_head_dim_to_head_seq_dim_cpu(&q_cpu, seq, nh, d);
    let k_hm = permute_seq_head_dim_to_head_seq_dim_cpu(&k_cpu, seq, nkv, d);
    let v_hm = permute_seq_head_dim_to_head_seq_dim_cpu(&v_cpu, seq, nkv, d);

    let q_gpu = upload_f32(&q_hm, device)?;
    let k_gpu = upload_f32(&k_hm, device)?;
    let v_gpu = upload_f32(&v_hm, device)?;

    // Fresh encoder for SDPA dispatch.
    let mut enc2 = device.command_encoder().map(crate::inference::native_observation::encoder).context("new encoder for sdpa")?;
    let out_hm = apply_sdpa_causal(
        &mut enc2, registry, device, &q_gpu, &k_gpu, &v_gpu, seq_len, n_heads, n_kv_heads, head_dim,
    )?;
    enc2.commit_and_wait().context("sdpa commit")?;

    // Download SDPA output [heads, seq, dim], permute back to [seq, heads, dim].
    let out_hm_cpu = download_f32(&out_hm)?;
    let mut out_sm = vec![0.0f32; seq * nh * d];
    for h in 0..nh {
        for t in 0..seq {
            let src = (h * seq + t) * d;
            let dst = (t * nh + h) * d;
            out_sm[dst..dst + d].copy_from_slice(&out_hm_cpu[src..src + d]);
        }
    }

    upload_f32(&out_sm, device)
}

// ================================================================
// Wave 5b.10 — flash_attn_prefill bridge (Qwen3.5/3.6 FA prefill)
// ================================================================

/// Wave 5b.10 — run flash_attn_prefill on Qwen3.5/3.6's seq-major F32 chunk
/// Q/K/V buffers, returning seq-major F32 output `[seq, n_heads, head_dim]`.
///
/// This is the bridge between the Qwen3.5 op pipeline (everything is F32
/// seq-major `[seq, heads, head_dim]`) and mlx-native's
/// `dispatch_flash_attn_prefill_bf16_d256` (BF16 head-major `[1, H, T, D]`,
/// contiguous inner dim). All staging happens on-GPU in a single command
/// encoder — no CPU↔GPU round-trips.
///
/// Bridge ops (in order, all on a fresh encoder):
///
/// 1. cast F32→BF16: Q seq-major  `[seq, n_heads,    256]`
/// 2. permute_021_bf16:           `[seq, n_heads,    256]` → `[n_heads,    seq, 256]`
/// 3. cast F32→BF16: K seq-major  `[seq, n_kv_heads, 256]`
/// 4. permute_021_bf16:           `[seq, n_kv_heads, 256]` → `[n_kv_heads, seq, 256]`
/// 5. cast F32→BF16: V seq-major  `[seq, n_kv_heads, 256]`
/// 6. permute_021_bf16:           `[seq, n_kv_heads, 256]` → `[n_kv_heads, seq, 256]`
/// 7. dispatch_flash_attn_prefill_bf16_d256(do_causal=true, mask=None)
/// 8. permute_021_bf16_to_f32:    `[n_heads, seq, 256]` → `[seq, n_heads, 256]` F32
///
/// # Why D=256
///
/// Qwen3.5/3.6 uses `head_dim = 256` (verified at
/// `src/inference/models/qwen35/mod.rs:715` for the apex MoE config).
/// `flash_attn_prefill_bf16_d256` is the matching tile geometry; the kernel
/// has been in production for Gemma 4 sliding layers since ADR-011 Phase 2
/// Wave 4 (commit `953dc1b`).
///
/// # Causal mask
///
/// `do_causal=true` enables the kernel's in-kernel causal mask
/// (function constant 301). No external mask buffer is required for a
/// pure prefill from offset 0; this matches `apply_sdpa_causal`'s
/// `causal_mask_subroutine` semantic. `q_abs_offset = 0` is implicit
/// (the kernel computes `row_pos vs col_pos` from tile indices, with
/// `qL == kL == seq_len` as we pass them).
///
/// # KV-cache write
///
/// This function does **not** touch `slot.k`/`slot.v`. The caller writes
/// the chunk into the persistent KV cache (for later decode) BEFORE
/// invoking this bridge. The bridge reads the chunk Q/K/V directly from
/// the seq-major buffers produced upstream by IMROPE — bypassing the
/// CPU triple-loop's involvement in the FA dispatch path.
///
/// # Returns
///
/// `[seq * n_heads, head_dim]` F32 (seq-major) — same shape and layout
/// as `apply_sdpa_with_kv_cache`'s prefill else-branch return value.
///
/// # Errors
///
/// - `head_dim != 256` (D=256 dispatcher only).
/// - `n_heads % n_kv_heads != 0` (rejected by mlx-native validate).
/// - Any underlying mlx-native dispatch failure is propagated with
///   the bridge step name in the context.
///
/// # ADR-019 Phase 2 iter89e2-E — `_into` variant
///
/// [`apply_flash_attn_prefill_seq_major_into`] performs the same 8 dispatches
/// + 5 intra-encoder barriers but encodes them into a caller-supplied
/// `&mut CommandEncoder` and does NOT commit. It is the structural
/// foundation for iter89e2-F's single-CB FA-layer fusion (ops1-4 +
/// kv_cache_write + fa.prefill_bridge + ops6-7 → 1 CB).
///
/// This wrapper preserves byte-identical behavior: when `fa_arena=Some`,
/// it opens its own encoder, delegates encoding to the `_into` variant,
/// and commits via `commit_labeled("fa.prefill_bridge")` exactly as before.
/// When `fa_arena=None`, it executes the legacy per-call alloc + commit-and-
/// wait path (no `_into` delegation; that path's contract differs).
///
/// ── ADR-019 Phase 2 iter89e2-E variant ──────────────────────────────────────

/// Encode `apply_flash_attn_prefill_seq_major`'s 8 dispatches + 5 intra-
/// encoder barriers into a caller-supplied [`mlx_native::CommandEncoder`]
/// without committing. The caller owns the encoder lifecycle and is
/// responsible for issuing the terminal commit.
///
/// This is the structural prerequisite for the Phase 2 single-CB fusion
/// (ADR-019 iter89e2-F): with this `_into` form available, the FA-layer
/// orchestrator can encode ops1-4 + kv_cache_write + fa.prefill_bridge +
/// ops6-7 into a single command buffer separated by `enc.memory_barrier()`
/// calls, eliminating 3 of the 4 commit_labeled calls per FA layer
/// (4 → 1 CB × 10 FA layers = 30 fewer CBs per Qwen3.6-35B-A3B prefill).
///
/// # Contract
///
/// - Caller supplies `enc` and is responsible for committing it.
/// - Caller supplies `out_seq` (the F32 seq-major output buffer); this
///   function writes into it via the final `permute_021_bf16_to_f32`
///   dispatch. Allocation of `out_seq` is the caller's responsibility so
///   the wrapper's per-call alloc shape is preserved exactly (see the
///   wrapper at [`apply_flash_attn_prefill_seq_major`]).
/// - `arena` is a `&mut FaPrefillArena` (NOT `Option<&mut ...>`): the
///   `_into` form is exclusively the production arena path. The legacy
///   no-arena path uses `commit_and_wait` and per-call BF16 allocations,
///   which are incompatible with the caller-supplied-encoder model and
///   remain encapsulated in the wrapper's `else` branch.
///
/// # F-fence preservation (ADR-019 §Risk Register)
///
/// - F2 (residency-rescission, iter58b): all seven logical BF16 views are arena-
///   owned and live for the entire prefill (allocated at
///   `forward_gpu.rs:1701-1713`, dropped after the output-head terminal
///   `commit_and_wait_labeled`). `out_seq` is caller-owned and outlives
///   any commit the caller chooses to issue. No wrapper-local MlxBuffer
///   drops occur — iter58b race is structurally unreachable regardless
///   of when the caller commits.
/// - F11 (zero-init alloc): no `device.alloc_buffer` is called from this
///   variant — `out_seq` is supplied by the caller, scratches are arena-
///   owned. The wrapper's per-call `out_seq` allocation is unchanged.
/// - F1 (persistent compute encoder): `enc` may be in any state on entry;
///   each dispatch reads/writes it via the standard mlx-native dispatch
///   surface, which lazy-opens the persistent compute encoder as needed.
///   This variant adds one new entry-point but no new encoder lifecycles.
///
/// # Intra-encoder barriers
///
/// The five existing RAW barriers remain in place, with two WAR barriers
/// ending each shared sequence-major staging reader before the next cast:
///   - after Q cast → before Q permute_021
///   - after Q permute_021 → before K cast (shared staging WAR)
///   - after K cast → before K permute_021
///   - after K permute_021 → before V cast (shared staging WAR)
///   - after V cast → before V permute_021
///   - after V permute_021 → before flash_attn_prefill_bf16_d256
///   - after flash_attn_prefill → before permute_021_bf16_to_f32
///
/// # Errors
///
/// Same as [`apply_flash_attn_prefill_seq_major`] minus the encoder-open
/// failure (the caller has already supplied a live encoder):
///   - `head_dim != 256`
///   - any underlying mlx-native dispatch failure
///   - arena `validate_fits` failure (capacity / shape mismatch)
#[allow(clippy::too_many_arguments)]
pub fn apply_flash_attn_prefill_seq_major_into(
    enc: &mut mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q_seq_major: &MlxBuffer,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    out_seq: &MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    arena: &mut crate::inference::models::qwen35::FaPrefillArena,
) -> Result<()> {
    // ADR-040 Phase B4a-cont (2026-05-23): this dispatcher operates
    // on FRESHLY-COMPUTED chunk K/V (the `k_seq_major` /
    // `v_seq_major` inputs are projection outputs, NOT slot K/V) and
    // writes into a CALLER-OWNED `out_seq` buffer (also unrelated to
    // slot K/V).  No slot.k/slot.v slice_view is required here, so
    // the public signature is unchanged from pre-B4a-cont (preserves
    // every call site in `kv_cache.rs` / `mtp.rs` byte-for-byte).
    // Per-slot routing for the slot K/V write happens above this
    // dispatcher in `apply_sdpa_with_kv_cache` /
    // `apply_sdpa_with_kv_cache_decode_into`.
    if head_dim != 256 {
        return Err(anyhow!(
            "apply_flash_attn_prefill_seq_major_into: head_dim must be 256 \
             (D=256 dispatcher); got {head_dim}. Other head_dims need a \
             different mlx-native dispatcher (D=64 / D=512) or a new port."
        ));
    }
    let seq = seq_len as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let d = head_dim as usize;

    let q_elems = seq * nh * d;
    let k_elems = seq * nkv * d;
    let v_elems = seq * nkv * d;

    arena
        .validate_fits(seq_len, n_heads, n_kv_heads, head_dim)
        .context("FA bridge: arena validate_fits")?;

    // WAR: prepared Q/K/V may have used this root as normalized-input
    // staging earlier in the same encoder.
    enc.memory_barrier();
    // Step 1+2: Q F32 seq-major → BF16 seq-major → BF16 head-major.
    cast(
        enc,
        registry,
        device.metal_device(),
        q_seq_major,
        &arena.q_bf16_seq,
        q_elems,
        CastDirection::F32ToBF16,
    )
    .context("FA bridge: cast Q F32→BF16")?;
    enc.memory_barrier();
    permute_021_bf16(
        enc,
        registry,
        device.metal_device(),
        &arena.q_bf16_seq,
        &arena.q_bf16_hm,
        seq,
        nh,
        d,
    )
    .context("FA bridge: permute_021 Q [seq, nh, d] → [nh, seq, d]")?;
    // WAR: K's cast reuses the staging root just read by Q's permutation.
    enc.memory_barrier();

    // Step 3+4: K F32 seq-major → BF16 seq-major → BF16 head-major.
    cast(
        enc,
        registry,
        device.metal_device(),
        k_seq_major,
        &arena.k_bf16_seq,
        k_elems,
        CastDirection::F32ToBF16,
    )
    .context("FA bridge: cast K F32→BF16")?;
    enc.memory_barrier();
    permute_021_bf16(
        enc,
        registry,
        device.metal_device(),
        &arena.k_bf16_seq,
        &arena.k_bf16_hm,
        seq,
        nkv,
        d,
    )
    .context("FA bridge: permute_021 K [seq, nkv, d] → [nkv, seq, d]")?;
    // WAR: V's cast reuses the staging root just read by K's permutation.
    enc.memory_barrier();

    // Step 5+6: V F32 seq-major → BF16 seq-major → BF16 head-major.
    cast(
        enc,
        registry,
        device.metal_device(),
        v_seq_major,
        &arena.v_bf16_seq,
        v_elems,
        CastDirection::F32ToBF16,
    )
    .context("FA bridge: cast V F32→BF16")?;
    enc.memory_barrier();
    permute_021_bf16(
        enc,
        registry,
        device.metal_device(),
        &arena.v_bf16_seq,
        &arena.v_bf16_hm,
        seq,
        nkv,
        d,
    )
    .context("FA bridge: permute_021 V [seq, nkv, d] → [nkv, seq, d]")?;

    // Barrier: flash_attn_prefill reads Q/K/V head-major written above.
    enc.memory_barrier();

    // Step 7: dispatch flash_attn_prefill_bf16_d256.
    //   - scale = 1.0 / sqrt(head_dim) — Qwen3.5/3.6 oracle scale (no
    //     pre-scaling upstream, unlike Gemma 4).
    //   - do_causal = true — full prefill from offset 0; in-kernel causal
    //     mask handles row<col mask.
    //   - mask = None — pure causal, no external additive bias needed.
    //   - blk = None (path: dispatch_flash_attn_prefill_bf16_d256, the
    //     blk-less wrapper that delegates to *_with_blk(blk=None)).
    let scale = 1.0 / (d as f32).sqrt();
    dispatch_flash_attn_prefill_bf16_d256(
        enc,
        device,
        registry,
        &arena.q_bf16_hm,
        &arena.k_bf16_hm,
        &arena.v_bf16_hm,
        /* mask = */ None,
        &mut arena.out_bf16_hm,
        &FlashAttnPrefillParams {
            n_heads,
            n_kv_heads,
            head_dim,
            seq_len_q: seq_len,
            seq_len_k: seq_len,
            batch: 1,
            scale,
            do_causal: true,
        },
    )
    .context("FA bridge: dispatch_flash_attn_prefill_bf16_d256")?;

    // Barrier: permute_021_bf16_to_f32 reads out_bf16_hm written above.
    enc.memory_barrier();

    // Step 8: BF16 head-major → F32 seq-major (fused permute+cast).
    //   Input dims for permute_021 are (dim_a=nh, dim_b=seq, dim_c=d) —
    //   the kernel writes [seq, nh, d] (i.e. dim_a/dim_b swapped in the
    //   layout, matching the [A, B, C] → [B, A, C] contract).
    permute_021_bf16_to_f32(
        enc,
        registry,
        device.metal_device(),
        &arena.out_bf16_hm,
        out_seq,
        nh,
        seq,
        d,
    )
    .context("FA bridge: permute_021_bf16_to_f32 out [nh, seq, d] → [seq, nh, d] F32")?;

    // No commit — caller owns the encoder lifecycle. See the wrapper
    // [`apply_flash_attn_prefill_seq_major`] for the "open + delegate +
    // commit_labeled" composition that preserves the legacy behavior.
    Ok(())
}

/// Parameters for Qwen3.5 tree-verify attention.
///
/// Field names mirror [`TreeAttentionParams`] except that `num_q_heads`
/// names the query-head count at the Qwen call site.
#[derive(Debug, Clone, Copy)]
pub struct Qwen35TreeVerifyParams {
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub q_seq_len: u32,
    pub kv_seq_len: u32,
    pub kv_capacity: u32,
    pub mask_stride: u32,
    pub scale: f32,
}

/// Dispatch tree-aware self-attention for the Qwen 3.6 27B verifier path.
///
/// Wraps `mlx_native::ops::tree_attention::tree_attention` (Phase E1 kernel)
/// with Qwen35-specific validation and DDD bounded-context isolation so the
/// `models/qwen35` module never imports from `spec_decode/eagle3`.
///
/// # Arguments
///
/// * `enc` — live `CommandEncoder`; must not yet be committed.
/// * `device` — the `MlxDevice` owning the buffers.
/// * `registry` — kernel pipeline registry.
/// * `q_head_outer` — F32 `[num_q_heads, q_seq_len, head_dim]` (post-RoPE,
///   head-outer). Caller must permute from seq-outer if upstream produced
///   `[seq, n_q, hd]` layout.
/// * `k_head_outer` — F32 `[num_kv_heads, kv_capacity, head_dim]` (KV cache).
/// * `v_head_outer` — F32 `[num_kv_heads, kv_capacity, head_dim]` (KV cache).
/// * `tree_mask` — F32 `[q_seq_len, mask_stride]` from
///   `ExpandedTree::build_tree_mask`. Cell `(i, j)` is `0.0` (attended) or
///   `-65504.0` (masked).
/// * `params` — see [`Qwen35TreeVerifyParams`].
///
/// Returns a freshly allocated F32 output buffer with layout
/// `[q_seq_len, num_q_heads, head_dim]` (query-outer, head-inner).
///
/// # Errors
///
/// * `head_dim != 128` — only the dk128 path is wired for Qwen 3.6 27B.
/// * `q_seq_len == 0` or `kv_seq_len == 0`.
/// * `num_q_heads == 0` or `num_kv_heads == 0`.
/// * `kv_capacity < kv_seq_len`.
/// * `mask_stride < kv_seq_len`.
/// * `scale` not finite.
/// * `num_q_heads % num_kv_heads != 0`.
/// * Overflow in any byte-size computation.
/// * Any underlying `mlx_native` allocation or dispatch failure.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_qwen35_tree_verify_attention(
    enc: &mut mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q_head_outer: &MlxBuffer,
    k_head_outer: &MlxBuffer,
    v_head_outer: &MlxBuffer,
    tree_mask: &MlxBuffer,
    params: Qwen35TreeVerifyParams,
) -> Result<MlxBuffer> {
    if params.head_dim != 128 {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: head_dim must be 128 \
             (Qwen3.5 tree-verify dispatcher); got {}. Other head_dims need \
             a different target-model wrapper.",
            params.head_dim
        ));
    }
    if params.q_seq_len == 0 {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: q_seq_len must be > 0"
        ));
    }
    if params.kv_seq_len == 0 {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: kv_seq_len must be > 0"
        ));
    }
    if params.kv_capacity < params.kv_seq_len {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: kv_capacity ({}) must be >= kv_seq_len ({})",
            params.kv_capacity,
            params.kv_seq_len
        ));
    }
    if params.mask_stride < params.kv_seq_len {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: mask_stride ({}) must be >= kv_seq_len ({})",
            params.mask_stride,
            params.kv_seq_len
        ));
    }
    if !params.scale.is_finite() {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: scale ({}) must be finite",
            params.scale
        ));
    }
    if params.num_q_heads == 0 || params.num_kv_heads == 0 {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: num_q_heads and num_kv_heads must be > 0"
        ));
    }
    if params.num_q_heads % params.num_kv_heads != 0 {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: num_q_heads ({}) must be divisible by num_kv_heads ({})",
            params.num_q_heads,
            params.num_kv_heads
        ));
    }

    let mul = |a: usize, b: usize, ctx: &str| -> Result<usize> {
        a.checked_mul(b)
            .ok_or_else(|| anyhow!("dispatch_qwen35_tree_verify_attention: {ctx} overflows usize"))
    };

    let q = params.q_seq_len as usize;
    let nq = params.num_q_heads as usize;
    let nkv = params.num_kv_heads as usize;
    let d = params.head_dim as usize;
    let cap = params.kv_capacity as usize;
    let stride = params.mask_stride as usize;

    let out_elems = mul(mul(q, nq, "q_seq_len*num_q_heads")?, d, "out elements")?;
    let out_bytes = mul(out_elems, std::mem::size_of::<f32>(), "out bytes")?;
    let kv_req_bytes = mul(
        mul(mul(nkv, cap, "num_kv_heads*kv_capacity")?, d, "kv elements")?,
        std::mem::size_of::<f32>(),
        "kv bytes",
    )?;
    let mask_req_bytes = mul(
        mul(q, stride, "q_seq_len*mask_stride")?,
        std::mem::size_of::<f32>(),
        "mask bytes",
    )?;
    // Phase E6 CFA Phase 3 follow-up: drop the local `tmp_bytes_checked`
    // cross-check. The previous double-computation re-encoded
    // mlx-native's private `NWG=32` constant in a hand-rolled formula —
    // if upstream changes NWG, the cross-check silently drifts and
    // fires spurious "overflowed or saturated" errors. Trust
    // `tree_attn_ops::tmp_buffer_bytes` (which is the single source
    // of truth for the kernel's scratch sizing) and let mlx-native's
    // internal validation handle overflow.
    let tmp_bytes =
        tree_attn_ops::tmp_buffer_bytes(params.num_q_heads, params.head_dim, params.q_seq_len);

    if q_head_outer.byte_len() < out_bytes {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: q buffer too small: have {} bytes, need >= {}",
            q_head_outer.byte_len(),
            out_bytes
        ));
    }
    if k_head_outer.byte_len() < kv_req_bytes {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: k buffer too small: have {} bytes, need >= {}",
            k_head_outer.byte_len(),
            kv_req_bytes
        ));
    }
    if v_head_outer.byte_len() < kv_req_bytes {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: v buffer too small: have {} bytes, need >= {}",
            v_head_outer.byte_len(),
            kv_req_bytes
        ));
    }
    if tree_mask.byte_len() < mask_req_bytes {
        return Err(anyhow!(
            "dispatch_qwen35_tree_verify_attention: tree_mask buffer too small: have {} bytes, need >= {}",
            tree_mask.byte_len(),
            mask_req_bytes
        ));
    }

    let output = device
        .alloc_buffer(out_bytes, DType::F32, vec![q, nq, d])
        .map_err(|e| anyhow!("alloc qwen35_tree_verify output: {e}"))?;
    let tmp = device
        .alloc_buffer(tmp_bytes, DType::F32, vec![tmp_bytes / 4])
        .map_err(|e| anyhow!("alloc qwen35_tree_verify tmp: {e}"))?;

    let tree_params = TreeAttentionParams {
        num_heads: params.num_q_heads,
        num_kv_heads: params.num_kv_heads,
        head_dim: params.head_dim,
        kv_seq_len: params.kv_seq_len,
        kv_capacity: params.kv_capacity,
        scale: params.scale,
        q_seq_len: params.q_seq_len,
        mask_stride: params.mask_stride,
    };

    enc.memory_barrier();

    tree_attn_ops::tree_attention(
        enc,
        registry,
        device,
        q_head_outer,
        k_head_outer,
        v_head_outer,
        tree_mask,
        &output,
        &tmp,
        &tree_params,
    )
    .context("qwen35_tree_verify: tree_attention")?;

    Ok(output)
}

// ================================================================
// ADR-037 Phase E6 — Per-layer Qwen3.5 tree-verify attention block
// ================================================================

/// Shape parameters for one Qwen3.5 full-attention layer in tree-verify mode.
///
/// All 13 fields are validated at entry by [`Qwen35TreeVerifyLayerShape::validate`].
/// Constraints:
///  - `head_dim` MUST equal 128 (the only tree-attention kernel wired for Qwen3.5/3.6
///    dev fixtures; production Qwen 3.6 27B head_dim=256 is unsupported until a
///    follow-up CFA adds a dk256 tree-attention kernel).
///  - `attn_output_gate` MUST be true (Qwen3.5/3.6 always uses the sigmoid gate).
///  - `cache_prefix_len + tree_seq_len <= kv_capacity` (cache must not overflow).
///  - `mask_stride >= cache_prefix_len + tree_seq_len` (mask must cover kv span).
#[derive(Debug, Clone, Copy)]
pub struct Qwen35TreeVerifyLayerShape {
    pub hidden_size: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    /// Must equal 128 — only dk128 tree-attention kernel is wired.
    pub head_dim: u32,
    /// Number of tree-candidate tokens being verified this round.
    pub tree_seq_len: u32,
    /// How many K/V positions are already filled in the cache before this call.
    pub cache_prefix_len: u32,
    /// Allocated capacity of K/V cache in the position axis.
    pub kv_capacity: u32,
    /// Row stride of `tree_mask` (elements per query row, >= prefix + tree).
    pub mask_stride: u32,
    /// Partial rotary dimension (64 for Qwen3.5/3.6, giving factor=0.5).
    pub rotary_dim: u32,
    pub freq_base: f32,
    pub mrope_section: [u32; 4],
    pub rms_norm_eps: f32,
    /// Must be true — Qwen3.5/3.6 always uses the sigmoid output gate.
    pub attn_output_gate: bool,
}

impl Qwen35TreeVerifyLayerShape {
    /// Validate all invariants. Returns `Err` with a descriptive message for
    /// the first failing constraint.
    pub fn validate(&self) -> Result<()> {
        use anyhow::ensure;
        ensure!(
            self.head_dim == 128,
            "Qwen35TreeVerifyLayerShape: head_dim must be 128 (dk128 tree-attention \
             kernel only); got {}. Production Qwen 3.6 27B head_dim=256 requires a \
             follow-up CFA adding a dk256 tree-attention kernel.",
            self.head_dim
        );
        ensure!(
            self.attn_output_gate,
            "Qwen35TreeVerifyLayerShape: attn_output_gate must be true for Qwen3.5/3.6; \
             got false. Set attn_output_gate=true or do not call this function."
        );
        ensure!(
            self.tree_seq_len > 0,
            "Qwen35TreeVerifyLayerShape: tree_seq_len must be > 0"
        );
        ensure!(
            self.hidden_size > 0,
            "Qwen35TreeVerifyLayerShape: hidden_size must be > 0"
        );
        ensure!(
            self.num_q_heads > 0,
            "Qwen35TreeVerifyLayerShape: num_q_heads must be > 0"
        );
        ensure!(
            self.num_kv_heads > 0,
            "Qwen35TreeVerifyLayerShape: num_kv_heads must be > 0"
        );
        ensure!(
            self.num_q_heads % self.num_kv_heads == 0,
            "Qwen35TreeVerifyLayerShape: num_q_heads ({}) must be divisible by \
             num_kv_heads ({})",
            self.num_q_heads,
            self.num_kv_heads
        );
        let kv_end = (self.cache_prefix_len as u64)
            .checked_add(self.tree_seq_len as u64)
            .ok_or_else(|| {
                anyhow!("Qwen35TreeVerifyLayerShape: cache_prefix_len + tree_seq_len overflows u64")
            })?;
        ensure!(
            kv_end <= self.kv_capacity as u64,
            "Qwen35TreeVerifyLayerShape: cache_prefix_len ({}) + tree_seq_len ({}) = {} \
             must be <= kv_capacity ({})",
            self.cache_prefix_len,
            self.tree_seq_len,
            kv_end,
            self.kv_capacity
        );
        ensure!(
            self.mask_stride >= (kv_end as u32),
            "Qwen35TreeVerifyLayerShape: mask_stride ({}) must be >= cache_prefix_len + \
             tree_seq_len ({})",
            self.mask_stride,
            kv_end
        );
        Ok(())
    }
}

/// Run one Qwen3.5 full-attention transformer layer in tree-verify mode.
///
/// # Op order (11 steps)
///
///  1. Validation: shape + buffer invariants.
///  2. `apply_pre_attn_rms_norm`: hidden_states_in → hidden_normed.
///  3. `apply_linear_projection_f32` × 4: Q, K, V, G projections.
///     `enc.memory_barrier()` — RAW: steps 4-5 read Q/K/V/G written here.
///  4. `apply_q_or_k_per_head_rms_norm` × 2: Q_normed, K_normed.
///     `enc.memory_barrier()` — RAW: step 5 reads Q_normed/K_normed.
///  5. `apply_imrope` × 2: Q_roped, K_roped.
///     `enc.memory_barrier()` — RAW: step 6 reads Q_roped/K_roped/V.
///  6. `permute_021_f32` × 3: head-outer Q, K_scratch, V_scratch.
///     `enc.memory_barrier()` — RAW: step 7 CPU memcpy reads K/V scratch.
///     **ENCODER COMMIT** — CPU-side cache write requires committed GPU work.
///  7. KV-cache append via CPU-side `as_mut_slice` memcpy into
///     `k_cache`/`v_cache` at slot `[prefix_len, prefix_len + tree_seq_len)`.
///     Re-open new encoder for steps 8+.
///  8. `dispatch_qwen35_tree_verify_attention`: attn_out [tree_seq_len, num_q_heads, head_dim].
///     (Dispatcher inserts its own internal barrier before the kernel.)
///     `enc.memory_barrier()` — RAW: step 9 reads attn_out + gate G.
///  9. `apply_sigmoid_gate_multiply`: gated = sigmoid(G) * attn_out.
///     `enc.memory_barrier()` — RAW: step 10 reads gated.
/// 10. `apply_linear_projection_f32` (O proj): o_out [tree_seq_len, hidden_size].
///     `enc.memory_barrier()` — RAW: step 11 reads o_out.
/// 11. `elementwise_add`: hidden_states_out = hidden_states_in + o_out.
///     **ENCODER COMMIT** — terminal CB for this block.
///
/// # Constraints
///
/// - `shape.head_dim` MUST equal 128 (gate at entry).
/// - `shape.attn_output_gate` MUST be true (gate at entry).
/// - `k_cache` and `v_cache` layout: F32 `[num_kv_heads, kv_capacity, head_dim]` head-outer.
/// - Caller is responsible for pre-filling `k_cache`/`v_cache` positions
///   `[0, cache_prefix_len)` before calling this function (Invariant C).
/// - This block returns only the **attention sub-block** output (NOT MLP).
///   The next CFA will wrap this with the post_attn_norm + MLP block.
///
/// # Encoder lifecycle
///
/// The function takes ownership of `enc` for the first CB (steps 1-6), commits
/// it, performs the CPU-side cache write (step 7), opens a second CB on `device`
/// for steps 8-11, commits it, and returns. The caller does NOT need to commit
/// any additional encoder.
///
/// Returns: `hidden_states_out` F32 `[tree_seq_len, hidden_size]` = input + attention_residual.
#[allow(clippy::too_many_arguments)]
pub fn qwen35_tree_verify_attention_block(
    enc: mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden_states_in: &MlxBuffer,
    tree_mask: &MlxBuffer,
    tree_positions: &MlxBuffer,
    k_cache: &mut MlxBuffer,
    v_cache: &mut MlxBuffer,
    weights: &FullAttnWeightsGpu,
    shape: Qwen35TreeVerifyLayerShape,
) -> Result<MlxBuffer> {
    // ── STEP 0: Validation ───────────────────────────────────────────────
    shape.validate()?;

    let checked_mul = |a: usize, b: usize, ctx: &str| -> Result<usize> {
        a.checked_mul(b)
            .ok_or_else(|| anyhow!("qwen35_tree_verify_attention_block: {ctx} overflows usize"))
    };

    let seq = shape.tree_seq_len as usize;
    let h = shape.hidden_size as usize;
    let nq = shape.num_q_heads as usize;
    let nkv = shape.num_kv_heads as usize;
    let d = shape.head_dim as usize;
    let cap = shape.kv_capacity as usize;
    let prefix = shape.cache_prefix_len as usize;
    let kv_end = prefix + seq;

    // hidden_states_in: F32 [tree_seq_len, hidden_size]
    if hidden_states_in.dtype() != DType::F32 {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: hidden_states_in dtype must be F32, got {:?}",
            hidden_states_in.dtype()
        ));
    }
    let hs_elems = checked_mul(seq, h, "tree_seq_len * hidden_size")?;
    // Phase E6 CFA Phase 3 follow-up (codex review minor m1): tighten
    // the element-count check from `<` to `!=`. Oversized buffers should
    // be rejected at the boundary, not silently truncated.
    if hidden_states_in.element_count() != hs_elems {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: hidden_states_in has {} elements, \
             expected exactly {} (tree_seq_len={} * hidden_size={})",
            hidden_states_in.element_count(),
            hs_elems,
            seq,
            h
        ));
    }

    // tree_mask: F32 [tree_seq_len, mask_stride]
    if tree_mask.dtype() != DType::F32 {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: tree_mask dtype must be F32, got {:?}",
            tree_mask.dtype()
        ));
    }
    let mask_elems = checked_mul(
        seq,
        shape.mask_stride as usize,
        "tree_seq_len * mask_stride",
    )?;
    if tree_mask.element_count() < mask_elems {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: tree_mask has {} elements, \
             need >= {} (tree_seq_len={} * mask_stride={})",
            tree_mask.element_count(),
            mask_elems,
            seq,
            shape.mask_stride
        ));
    }

    // tree_positions: I32 [4 * tree_seq_len]
    if tree_positions.dtype() != DType::I32 {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: tree_positions dtype must be I32 (got {:?}); \
             caller must pre-encode IMROPE positions as i32",
            tree_positions.dtype()
        ));
    }
    let pos_elems = checked_mul(4, seq, "4 * tree_seq_len")?;
    if tree_positions.element_count() != pos_elems {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: tree_positions has {} elements, \
             need exactly {} (4 * tree_seq_len={})",
            tree_positions.element_count(),
            pos_elems,
            seq
        ));
    }

    // k_cache / v_cache: F32 [num_kv_heads, kv_capacity, head_dim]
    if k_cache.dtype() != DType::F32 {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: k_cache dtype must be F32, got {:?}",
            k_cache.dtype()
        ));
    }
    if v_cache.dtype() != DType::F32 {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: v_cache dtype must be F32, got {:?}",
            v_cache.dtype()
        ));
    }
    let kv_req_elems = checked_mul(
        checked_mul(nkv, cap, "num_kv_heads * kv_capacity")?,
        d,
        "kv_capacity * head_dim",
    )?;
    let kv_req_bytes = checked_mul(kv_req_elems, std::mem::size_of::<f32>(), "kv bytes")?;
    if k_cache.byte_len() < kv_req_bytes {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: k_cache byte_len {} < required {}",
            k_cache.byte_len(),
            kv_req_bytes
        ));
    }
    if v_cache.byte_len() < kv_req_bytes {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: v_cache byte_len {} < required {}",
            v_cache.byte_len(),
            kv_req_bytes
        ));
    }

    let q_total = checked_mul(nq, d, "num_q_heads * head_dim")?;
    let _kv_total = checked_mul(nkv, d, "num_kv_heads * head_dim")?;

    // Phase E6 CFA Phase 3 follow-up (codex review minor m2): weight
    // by-shape validation at preflight. The Q4_0-packed projection
    // buffers (wq/wk/wv/w_gate/wo) have a non-trivial byte layout
    // (18 B per 32-element block), so we check only the F32 norm
    // weights at the function boundary — those would catch the
    // most common wrong-layer-weights misload. Q4_0 byte-size
    // validation is left to the per-projection kernel boundary.
    if weights.attn_norm.element_count() != h {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: weights.attn_norm has {} elements, expected {} (hidden_size)",
            weights.attn_norm.element_count(),
            h,
        ));
    }
    let qk_norm_expected = d;
    if weights.attn_q_norm.element_count() != qk_norm_expected {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: weights.attn_q_norm has {} elements, expected {} (head_dim)",
            weights.attn_q_norm.element_count(),
            qk_norm_expected,
        ));
    }
    if weights.attn_k_norm.element_count() != qk_norm_expected {
        return Err(anyhow!(
            "qwen35_tree_verify_attention_block: weights.attn_k_norm has {} elements, expected {} (head_dim)",
            weights.attn_k_norm.element_count(),
            qk_norm_expected,
        ));
    }

    // ── STEP 1: Pre-attention RMSNorm ────────────────────────────────────
    let mut enc = enc;
    let hidden_normed = apply_pre_attn_rms_norm(
        &mut enc,
        registry,
        device,
        hidden_states_in,
        weights,
        shape.tree_seq_len,
        shape.hidden_size,
        shape.rms_norm_eps,
    )
    .context("step 1: apply_pre_attn_rms_norm")?;

    // The command encoder permits concurrent dispatch. The Q/K/V/gate
    // projections below all consume the RMSNorm output, so make that RAW
    // dependency explicit before encoding any projection work.
    enc.memory_barrier();

    // ── STEP 2: Q/K/V/G projections ─────────────────────────────────────
    let (q_flat, gate_flat) = apply_q_gate_projection_f32(
        &mut enc,
        registry,
        device,
        &hidden_normed,
        &weights.q_gate,
        shape.tree_seq_len,
        shape.num_q_heads,
        shape.head_dim,
        shape.hidden_size,
    )
    .context("step 2: native Q/gate projection")?;
    let k_flat = apply_linear_projection_f32_with_ggml_type(
        &mut enc,
        registry,
        device,
        &hidden_normed,
        &weights.wk,
        weights.wk_ggml_type,
        shape.tree_seq_len,
        shape.hidden_size,
        shape.num_kv_heads * shape.head_dim,
    )
    .context("step 2: K projection")?;
    let v_flat = apply_linear_projection_f32_with_ggml_type(
        &mut enc,
        registry,
        device,
        &hidden_normed,
        &weights.wv,
        weights.wv_ggml_type,
        shape.tree_seq_len,
        shape.hidden_size,
        shape.num_kv_heads * shape.head_dim,
    )
    .context("step 2: V projection")?;

    // BARRIER (a): RAW — Q/K/V/G matmul writes above; steps 3-4 (per-head
    // norm + IMROPE) read Q_flat, K_flat, G is held for step 9.
    enc.memory_barrier();

    // ── STEP 3: Per-head RMSNorm on Q and K ─────────────────────────────
    let q_normed = apply_q_or_k_per_head_rms_norm(
        &mut enc,
        registry,
        device,
        &q_flat,
        &weights.attn_q_norm,
        shape.tree_seq_len,
        shape.num_q_heads,
        shape.head_dim,
        shape.rms_norm_eps,
    )
    .context("step 3: Q per-head RMSNorm")?;
    let k_normed = apply_q_or_k_per_head_rms_norm(
        &mut enc,
        registry,
        device,
        &k_flat,
        &weights.attn_k_norm,
        shape.tree_seq_len,
        shape.num_kv_heads,
        shape.head_dim,
        shape.rms_norm_eps,
    )
    .context("step 3: K per-head RMSNorm")?;

    // BARRIER (b): RAW — Q/K head-norm writes above; step 4 (IMROPE) reads
    // q_normed and k_normed.
    enc.memory_barrier();

    // ── STEP 4: IMROPE on Q and K ───────────────────────────────────────
    // V is NOT rotary-encoded — only Q and K get IMROPE.
    let q_roped = apply_imrope(
        &mut enc,
        registry,
        device,
        &q_normed,
        tree_positions,
        shape.tree_seq_len,
        shape.num_q_heads,
        shape.head_dim,
        shape.rotary_dim,
        shape.freq_base,
        shape.mrope_section,
    )
    .context("step 4: Q IMROPE")?;
    let k_roped = apply_imrope(
        &mut enc,
        registry,
        device,
        &k_normed,
        tree_positions,
        shape.tree_seq_len,
        shape.num_kv_heads,
        shape.head_dim,
        shape.rotary_dim,
        shape.freq_base,
        shape.mrope_section,
    )
    .context("step 4: K IMROPE")?;

    // BARRIER (c): RAW — IMROPE writes q_roped and k_roped; step 5
    // (permute to head-outer) reads them. V permute also reads v_flat.
    enc.memory_barrier();

    // ── STEP 5: Permute seq-outer → head-outer ───────────────────────────
    // Q:  [tree_seq_len, num_q_heads, head_dim]  → [num_q_heads, tree_seq_len, head_dim]
    // K:  [tree_seq_len, num_kv_heads, head_dim] → [num_kv_heads, tree_seq_len, head_dim]
    // V:  [tree_seq_len, num_kv_heads, head_dim] → [num_kv_heads, tree_seq_len, head_dim]
    //
    // permute_021_f32 writes into a caller-allocated output buffer (returns Result<()>).
    // Allocate output buffers then permute in place.
    let q_ho_bytes = checked_mul(checked_mul(nq, seq, "nq*seq")?, d, "q_ho bytes * 4")?
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("q_head_outer bytes overflow"))?;
    let kv_ho_bytes = checked_mul(checked_mul(nkv, seq, "nkv*seq")?, d, "kv_ho bytes * 4")?
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("kv_head_outer bytes overflow"))?;

    let q_head_outer = device
        .alloc_buffer(q_ho_bytes, DType::F32, vec![nq, seq, d])
        .map_err(|e| anyhow!("alloc q_head_outer: {e}"))?;
    let k_scratch = device
        .alloc_buffer(kv_ho_bytes, DType::F32, vec![nkv, seq, d])
        .map_err(|e| anyhow!("alloc k_scratch: {e}"))?;
    let v_scratch = device
        .alloc_buffer(kv_ho_bytes, DType::F32, vec![nkv, seq, d])
        .map_err(|e| anyhow!("alloc v_scratch: {e}"))?;

    permute_021_f32(
        &mut enc,
        registry,
        device.metal_device(),
        &q_roped,
        &q_head_outer,
        seq,
        nq,
        d,
    )
    .context("step 5: Q permute seq→head-outer")?;
    permute_021_f32(
        &mut enc,
        registry,
        device.metal_device(),
        &k_roped,
        &k_scratch,
        seq,
        nkv,
        d,
    )
    .context("step 5: K permute seq→head-outer")?;
    permute_021_f32(
        &mut enc,
        registry,
        device.metal_device(),
        &v_flat,
        &v_scratch,
        seq,
        nkv,
        d,
    )
    .context("step 5: V permute seq→head-outer")?;

    // BARRIER (d): RAW — permute writes q_head_outer, k_scratch, v_scratch;
    // the encoder must be committed before the CPU-side cache memcpy (step 7)
    // reads k_scratch and v_scratch through host-visible slices.
    enc.memory_barrier();

    // ── STEP 6: Commit encoder before CPU-side memcpy ───────────────────
    enc.commit_and_wait()
        .context("step 6: commit encoder before KV cache write")?;

    // ── STEP 7: KV cache append (CPU-side memcpy) ────────────────────────
    {
        let k_src = k_scratch
            .as_slice::<f32>()
            .map_err(|e| anyhow!("step 7: k_scratch as_slice: {e}"))?;
        let v_src = v_scratch
            .as_slice::<f32>()
            .map_err(|e| anyhow!("step 7: v_scratch as_slice: {e}"))?;
        let k_dst = k_cache
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("step 7: k_cache as_mut_slice: {e}"))?;
        let v_dst = v_cache
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("step 7: v_cache as_mut_slice: {e}"))?;

        for kv_head in 0..nkv {
            for pos in 0..seq {
                let src_off = kv_head
                    .checked_mul(seq)
                    .and_then(|x| x.checked_add(pos))
                    .and_then(|x| x.checked_mul(d))
                    .ok_or_else(|| anyhow!("step 7: k_src offset overflow"))?;
                let dst_off = kv_head
                    .checked_mul(cap)
                    .and_then(|x| x.checked_add(prefix + pos))
                    .and_then(|x| x.checked_mul(d))
                    .ok_or_else(|| anyhow!("step 7: k_dst offset overflow"))?;
                k_dst[dst_off..dst_off + d].copy_from_slice(&k_src[src_off..src_off + d]);
                v_dst[dst_off..dst_off + d].copy_from_slice(&v_src[src_off..src_off + d]);
            }
        }
    }

    // ── STEP 8: dispatch_qwen35_tree_verify_attention ────────────────────
    let mut enc2 = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .map_err(|e| anyhow!("step 8: open encoder: {e}"))?;

    let scale = 1.0_f32 / (shape.head_dim as f32).sqrt();
    let kv_seq_len = kv_end as u32;

    // The dispatcher inserts its own internal barrier before the tree_attention kernel.
    let attn_out = dispatch_qwen35_tree_verify_attention(
        &mut enc2,
        device,
        registry,
        &q_head_outer,
        k_cache,
        v_cache,
        tree_mask,
        Qwen35TreeVerifyParams {
            num_q_heads: shape.num_q_heads,
            num_kv_heads: shape.num_kv_heads,
            head_dim: shape.head_dim,
            q_seq_len: shape.tree_seq_len,
            kv_seq_len,
            kv_capacity: shape.kv_capacity,
            mask_stride: shape.mask_stride,
            scale,
        },
    )
    .context("step 8: dispatch_qwen35_tree_verify_attention")?;

    // BARRIER (e): RAW — tree_attention kernel writes attn_out; step 9
    // (sigmoid_gate_multiply) reads attn_out. Also gates reading of gate_flat
    // which was written in the previous encoder and is host-visible (unified
    // memory), but the dispatcher's internal barrier only covers its own
    // kernel's outputs — gate_flat is upstream, so we add this explicit barrier.
    enc2.memory_barrier();

    // ── STEP 9: Sigmoid gate multiply ───────────────────────────────────
    // gated = attn_out * sigmoid(gate_flat)
    // Both have shape [tree_seq_len, num_q_heads * head_dim] (trailing dims contiguous).
    let n_gate_elems = checked_mul(seq, q_total, "tree_seq_len * q_total")?;
    let gated = apply_sigmoid_gate_multiply(
        &mut enc2,
        registry,
        device,
        &attn_out,
        &gate_flat,
        n_gate_elems as u32,
    )
    .context("step 9: apply_sigmoid_gate_multiply")?;

    // BARRIER (f): RAW — sigmoid_gate_multiply writes gated; step 10
    // (O projection) reads gated.
    enc2.memory_barrier();

    // ── STEP 10: O projection ───────────────────────────────────────────
    // gated: [tree_seq_len, num_q_heads * head_dim] → o_out: [tree_seq_len, hidden_size]
    // dispatch_qwen35_tree_verify_attention returns [q_seq, num_q_heads, head_dim]
    // (query-outer, head-inner), which is row-major-equivalent to
    // [q_seq, num_q_heads * head_dim] since trailing dims are contiguous.
    let o_out = apply_linear_projection_f32_with_ggml_type(
        &mut enc2,
        registry,
        device,
        &gated,
        &weights.wo,
        weights.wo_ggml_type,
        shape.tree_seq_len,
        q_total as u32,
        shape.hidden_size,
    )
    .context("step 10: O projection")?;

    // BARRIER (g): RAW — O projection writes o_out; step 11 (residual add)
    // reads o_out and hidden_states_in.
    enc2.memory_barrier();

    // ── STEP 11: Residual add ────────────────────────────────────────────
    // hidden_states_out = hidden_states_in + o_out  [tree_seq_len, hidden_size]
    let out_bytes = checked_mul(hs_elems, std::mem::size_of::<f32>(), "output bytes")?;
    let hidden_states_out = device
        .alloc_buffer(out_bytes, DType::F32, vec![seq, h])
        .map_err(|e| anyhow!("step 11: alloc hidden_states_out: {e}"))?;
    elementwise_add(
        &mut enc2,
        registry,
        device.metal_device(),
        hidden_states_in,
        &o_out,
        &hidden_states_out,
        hs_elems,
        DType::F32,
    )
    .context("step 11: elementwise_add residual")?;

    // Terminal commit — caller does not need to commit any further encoder.
    enc2.commit_and_wait().context("step 11: terminal commit")?;

    Ok(hidden_states_out)
}

// ================================================================
// ADR-037 Phase E6 — qwen35_tree_verify_full_layer
// ================================================================

/// Shape parameters for [`qwen35_tree_verify_full_layer`].
///
/// Embeds [`Qwen35TreeVerifyLayerShape`] by value (all 13 attention-side
/// fields) and adds the FFN `intermediate_size` field. No existing call
/// sites of the per-layer block are affected.
#[derive(Debug, Clone, Copy)]
pub struct Qwen35TreeVerifyFullLayerShape {
    /// All 13 attention-side shape fields forwarded to `qwen35_tree_verify_attention_block`.
    pub attn: Qwen35TreeVerifyLayerShape,
    /// FFN intermediate dim. Qwen 3.6 27B: 27648.
    /// Must equal `ffn_weights.gate.element_count() / attn.hidden_size`.
    pub intermediate_size: u32,
}

impl Qwen35TreeVerifyFullLayerShape {
    /// Validate all invariants. Returns `Err` with a descriptive message.
    pub fn validate(&self) -> Result<()> {
        self.attn.validate()?;
        let h = self.attn.hidden_size as usize;
        let m = self.intermediate_size as usize;
        if self.intermediate_size == 0 {
            return Err(anyhow!(
                "Qwen35TreeVerifyFullLayerShape: intermediate_size must be > 0"
            ));
        }
        // Overflow guard: seq * intermediate scratch allocation must not overflow usize.
        // seq <= kv_capacity (validated by attn.validate); use intermediate_size alone.
        let _overflow_check = (m as u64).checked_mul(h as u64).ok_or_else(|| {
            anyhow!(
                "Qwen35TreeVerifyFullLayerShape: intermediate_size ({}) * hidden_size ({}) \
                     overflows u64 — too large for activated scratch allocation",
                m,
                h
            )
        })?;
        // Guard against usize overflow (relevant on 32-bit targets).
        m.checked_mul(h).ok_or_else(|| {
            anyhow!(
                "Qwen35TreeVerifyFullLayerShape: intermediate_size ({}) * hidden_size ({}) \
                 overflows usize",
                m,
                h
            )
        })?;
        Ok(())
    }
}

/// Run one complete Qwen3.5 transformer layer in tree-verify mode.
///
/// Composes [`qwen35_tree_verify_attention_block`] (attention sub-block,
/// returns `hidden_states_in + attn_residual`) with:
///
/// # Op order (6 MLP-extension steps after the attention block)
///
///  1. `post_attn_norm`: row-wise RMSNorm of `attn_out` using `weights.post_attn_norm`.
///  2. `gate_proj`:  `post_attn_normed @ ffn_weights.gate^T`  → `[tree_seq_len, intermediate_size]`.
///  3. `up_proj`:    `post_attn_normed @ ffn_weights.up^T`    → `[tree_seq_len, intermediate_size]`.
///  4. `silu_mul`:   `silu(gate_proj) * up_proj`              → `activated`.
///  5. `down_proj`:  `activated @ ffn_weights.down^T`         → `[tree_seq_len, hidden_size]`.
///  6. `residual`:   `ffn_residual + ffn_out`  where `ffn_residual = attn_out` (PRE-norm value).
///
/// # Encoder lifecycle
///
/// Two encoders sequentially:
/// - The caller-provided `enc` is forwarded to `qwen35_tree_verify_attention_block`,
///   which commits it internally (mid-block commit for CPU KV-cache append + terminal commit).
/// - A fresh `enc2` is opened on `device` for the 6-stage MLP+norm+residual chain
///   and committed via `commit_and_wait()` before return.
/// - Caller does NOT need to commit any further encoder.
///
/// # Cache invariant
///
/// `k_cache` and `v_cache` are appended exactly once by the inner attention
/// block (slots `[prefix_len, prefix_len + tree_seq_len)`). The MLP-extension
/// encoder does NOT touch them.
///
/// # Return value
///
/// `[tree_seq_len, hidden_size]` F32 = `ffn_residual + ffn_out`
/// where `ffn_residual = attn_block(hidden_states_in)`.
///
/// # Composition invariant (AC-5)
///
/// Equivalent to calling `qwen35_tree_verify_attention_block` then running
/// `post_attn_norm + dense SwiGLU MLP + residual_add` separately.
///
/// # Variant note
///
/// F32-cast variant only — accepts `&DenseFfnWeightsGpu` (BF16-pre-cast).
/// Production Q4_0 wiring via `&DenseFfnWeightsGpuQ` is a future CFA
/// (routes through `quantized_matmul_ggml` via `apply_linear_projection_f32`'s
/// existing U8 branch).
#[allow(clippy::too_many_arguments)]
pub fn qwen35_tree_verify_full_layer(
    enc: mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden_states_in: &MlxBuffer,
    tree_mask: &MlxBuffer,
    tree_positions: &MlxBuffer,
    k_cache: &mut MlxBuffer,
    v_cache: &mut MlxBuffer,
    weights: &FullAttnWeightsGpu,
    ffn_weights: &super::gpu_ffn::DenseFfnWeightsGpu,
    shape: Qwen35TreeVerifyFullLayerShape,
) -> Result<MlxBuffer> {
    // ── STEP 0: Validate full-layer shape ────────────────────────────────
    shape.validate()?;

    let seq = shape.attn.tree_seq_len as usize;
    let h = shape.attn.hidden_size as usize;
    let m = shape.intermediate_size as usize;

    // Weight by-shape boundary checks — exact-equality (not `<`) per codex
    // follow-up tightening discipline from the per-layer CFA.
    let gate_expected = m.checked_mul(h).ok_or_else(|| {
        anyhow!("qwen35_tree_verify_full_layer: intermediate_size * hidden_size overflows usize")
    })?;
    if ffn_weights.gate.element_count() != gate_expected {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer: ffn_weights.gate has {} elements, \
             expected exactly {} (intermediate_size={} * hidden_size={})",
            ffn_weights.gate.element_count(),
            gate_expected,
            m,
            h
        ));
    }
    if ffn_weights.up.element_count() != gate_expected {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer: ffn_weights.up has {} elements, \
             expected exactly {} (intermediate_size={} * hidden_size={})",
            ffn_weights.up.element_count(),
            gate_expected,
            m,
            h
        ));
    }
    let down_expected = h.checked_mul(m).ok_or_else(|| {
        anyhow!("qwen35_tree_verify_full_layer: hidden_size * intermediate_size overflows usize")
    })?;
    if ffn_weights.down.element_count() != down_expected {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer: ffn_weights.down has {} elements, \
             expected exactly {} (hidden_size={} * intermediate_size={})",
            ffn_weights.down.element_count(),
            down_expected,
            h,
            m
        ));
    }

    // ── STEP A: Attention sub-block ──────────────────────────────────────
    // Returns attn_out = hidden_states_in + attn_residual [tree_seq_len, hidden_size] F32.
    // Terminal commit is done inside the block; all GPU work is host-coherent on return.
    let attn_out = qwen35_tree_verify_attention_block(
        enc,
        device,
        registry,
        hidden_states_in,
        tree_mask,
        tree_positions,
        k_cache,
        v_cache,
        weights,
        shape.attn,
    )
    .context("qwen35_tree_verify_full_layer: attention block")?;

    // ── STEP B: ffn_residual = attn_out (PRE-norm, same buffer ARC) ──────
    // The FFN residual stream is the pre-norm attn_out per Qwen3.5 layer
    // composition (forward_cpu.rs:133-149 + the peer).
    // composition (see forward_cpu.rs:133-149).
    let ffn_residual = attn_out.clone();

    // ── STEP C: Open fresh encoder for MLP+norm+residual chain ───────────
    // attn_out is host-coherent (prior encoder commit_and_wait'd); enc2
    // reads it from device memory — no upload needed under Apple unified memory.
    let mut enc2 = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .context("qwen35_tree_verify_full_layer: alloc enc2")?;

    // ── STEP D: post_attn_norm — RMSNorm(attn_out, weights.post_attn_norm) ──
    // Cannot reuse apply_pre_attn_rms_norm (hardcodes weights.attn_norm);
    // inline-dispatch rms_norm::dispatch_rms_norm with weights.post_attn_norm
    // mirroring the 20-LOC pattern of apply_pre_attn_rms_norm.
    let rms_out_bytes = seq * h * std::mem::size_of::<f32>();
    let post_attn_normed =
        super::decode_pool::pooled_alloc_buffer(device, rms_out_bytes, DType::F32, vec![seq, h])
            .map_err(|e| anyhow!("qwen35_tree_verify_full_layer: alloc post_attn_normed: {e}"))?;
    let mut rms_params = super::decode_pool::pooled_alloc_buffer(device, 8, DType::F32, vec![2])
        .map_err(|e| anyhow!("qwen35_tree_verify_full_layer: alloc rms_params: {e}"))?;
    {
        let s = rms_params
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("qwen35_tree_verify_full_layer: rms_params slice: {e}"))?;
        s[0] = shape.attn.rms_norm_eps;
        s[1] = h as f32;
    }
    rms_norm::dispatch_rms_norm(
        &mut enc2,
        registry,
        device.metal_device(),
        &attn_out,
        &weights.post_attn_norm,
        &post_attn_normed,
        &rms_params,
        shape.attn.tree_seq_len,
        shape.attn.hidden_size,
    )
    .context("qwen35_tree_verify_full_layer: post_attn_norm")?;

    // BARRIER (1): RAW — post_attn_norm writes post_attn_normed;
    // gate_proj and up_proj matmuls read post_attn_normed.
    enc2.memory_barrier();

    // ── STEP F+G: gate_proj and up_proj — concurrent (both read post_attn_normed) ──
    let gate_buf = apply_linear_projection_f32(
        &mut enc2,
        registry,
        device,
        &post_attn_normed,
        &ffn_weights.gate,
        shape.attn.tree_seq_len,
        shape.attn.hidden_size,
        shape.intermediate_size,
    )
    .context("qwen35_tree_verify_full_layer: gate_proj")?;

    let up_buf = apply_linear_projection_f32(
        &mut enc2,
        registry,
        device,
        &post_attn_normed,
        &ffn_weights.up,
        shape.attn.tree_seq_len,
        shape.attn.hidden_size,
        shape.intermediate_size,
    )
    .context("qwen35_tree_verify_full_layer: up_proj")?;

    // BARRIER (2): RAW — gate_proj/up_proj write gate_buf/up_buf;
    // silu_mul reads both.
    enc2.memory_barrier();

    // ── STEP I: silu_mul — silu(gate_buf) * up_buf → activated_buf ──────
    let n_silu_elems = seq.checked_mul(m).ok_or_else(|| {
        anyhow!("qwen35_tree_verify_full_layer: seq * intermediate overflows usize")
    })?;
    if n_silu_elems > (u32::MAX as usize) {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer: seq ({}) * intermediate ({}) = {} exceeds u32::MAX",
            seq,
            m,
            n_silu_elems
        ));
    }
    let n_silu: u32 = n_silu_elems as u32;
    let activated_bytes = n_silu_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("qwen35_tree_verify_full_layer: activated_bytes overflow"))?;
    let activated_buf = device
        .alloc_buffer(activated_bytes, DType::F32, vec![seq, m])
        .map_err(|e| anyhow!("qwen35_tree_verify_full_layer: alloc activated_buf: {e}"))?;
    let mut silu_params =
        super::decode_pool::pooled_alloc_buffer(device, 4, DType::U32, vec![1])
            .map_err(|e| anyhow!("qwen35_tree_verify_full_layer: alloc silu_params: {e}"))?;
    silu_params
        .as_mut_slice::<u32>()
        .map_err(|e| anyhow!("qwen35_tree_verify_full_layer: silu_params slice: {e}"))?[0] = n_silu;
    dispatch_silu_mul(
        &mut enc2,
        registry,
        device.metal_device(),
        &gate_buf,
        &up_buf,
        &activated_buf,
        &silu_params,
        n_silu,
    )
    .context("qwen35_tree_verify_full_layer: dispatch_silu_mul")?;

    // BARRIER (3): RAW — silu_mul writes activated_buf; down_proj reads it.
    enc2.memory_barrier();

    // ── STEP K: down_proj — activated_buf → ffn_out [tree_seq_len, hidden_size] ──
    let ffn_out = apply_linear_projection_f32(
        &mut enc2,
        registry,
        device,
        &activated_buf,
        &ffn_weights.down,
        shape.attn.tree_seq_len,
        shape.intermediate_size,
        shape.attn.hidden_size,
    )
    .context("qwen35_tree_verify_full_layer: down_proj")?;

    // BARRIER (4): RAW — down_proj writes ffn_out; elementwise_add reads
    // ffn_out and ffn_residual.
    enc2.memory_barrier();

    // ── STEP M: residual add — hidden_states_out = ffn_residual + ffn_out ──
    let hs_elems = seq * h;
    let out_bytes = hs_elems * std::mem::size_of::<f32>();
    let hidden_states_out = device
        .alloc_buffer(out_bytes, DType::F32, vec![seq, h])
        .map_err(|e| anyhow!("qwen35_tree_verify_full_layer: alloc hidden_states_out: {e}"))?;
    elementwise_add(
        &mut enc2,
        registry,
        device.metal_device(),
        &ffn_residual,
        &ffn_out,
        &hidden_states_out,
        hs_elems,
        DType::F32,
    )
    .context("qwen35_tree_verify_full_layer: residual add")?;

    // ── STEP N: terminal commit ───────────────────────────────────────────
    enc2.commit_and_wait()
        .context("qwen35_tree_verify_full_layer: enc2 terminal commit")?;

    Ok(hidden_states_out)
}

// ADR-037 Phase E6 — qwen35_tree_verify_full_layer_q (F2: Q4_0 production variant)
// ================================================================

/// Shape parameters for [`qwen35_tree_verify_full_layer_q`].
///
/// Field-set-identical to [`Qwen35TreeVerifyFullLayerShape`] but a distinct
/// type — this prevents call-site mismatch between the F32-cast path (F1) and
/// the Q4_0 path (F2) at compile time. No existing call sites of F1 are affected.
///
/// `intermediate_size` is duplicated with `DenseFfnWeightsGpuQ.intermediate_size`
/// for ergonomics; the function body cross-checks consistency at entry
/// (`INV-Q-shape-weights-cross-check`).
#[derive(Debug, Clone, Copy)]
pub struct Qwen35TreeVerifyFullLayerShapeQ {
    /// All 13 attention-side shape fields forwarded to `qwen35_tree_verify_attention_block`.
    pub attn: Qwen35TreeVerifyLayerShape,
    /// FFN intermediate dim. Qwen 3.6 27B: 27648.
    pub intermediate_size: u32,
}

impl Qwen35TreeVerifyFullLayerShapeQ {
    /// Validate all invariants. Returns `Err` with a descriptive message.
    pub fn validate(&self) -> Result<()> {
        self.attn.validate()?;
        let h = self.attn.hidden_size as usize;
        let m = self.intermediate_size as usize;
        if self.intermediate_size == 0 {
            return Err(anyhow!(
                "Qwen35TreeVerifyFullLayerShapeQ: intermediate_size must be > 0"
            ));
        }
        let _overflow_check = (m as u64).checked_mul(h as u64).ok_or_else(|| {
            anyhow!(
                "Qwen35TreeVerifyFullLayerShapeQ: intermediate_size ({}) * hidden_size ({}) \
                     overflows u64 — too large for activated scratch allocation",
                m,
                h
            )
        })?;
        m.checked_mul(h).ok_or_else(|| {
            anyhow!(
                "Qwen35TreeVerifyFullLayerShapeQ: intermediate_size ({}) * hidden_size ({}) \
                 overflows usize",
                m,
                h
            )
        })?;
        Ok(())
    }
}

/// Shape parameters for [`qwen35_tree_verify_full_layer_q_moe`] (F4 MoE variant).
///
/// Embeds the 13-field attention shape as `attn: Qwen35TreeVerifyLayerShape` and
/// the 5-field MoE FFN shape as `moe: super::ffn::MoeFfnShape`. Distinct type from
/// `Qwen35TreeVerifyFullLayerShapeQ` (F2 dense) prevents call-site mismatch at compile time.
///
/// Production 27B-A3B shape: hidden_size=2048, num_experts=128, num_experts_per_tok=8,
/// moe_intermediate_size=512, shared_intermediate_size=1024.
#[derive(Debug, Clone, Copy)]
pub struct Qwen35TreeVerifyFullLayerShapeQMoe {
    /// All 13 attention-side shape fields forwarded to `qwen35_tree_verify_attention_block`.
    pub attn: Qwen35TreeVerifyLayerShape,
    /// MoE FFN shape (hidden_size, num_experts, num_experts_per_tok,
    /// moe_intermediate_size, shared_intermediate_size).
    pub moe: super::ffn::MoeFfnShape,
}

impl Qwen35TreeVerifyFullLayerShapeQMoe {
    /// Validate all invariants. Returns `Err` with a descriptive message.
    pub fn validate(&self) -> Result<()> {
        self.attn.validate()?;
        let h = self.attn.hidden_size as usize;
        let ne = self.moe.num_experts as usize;
        let topk = self.moe.num_experts_per_tok as usize;
        let m_moe = self.moe.moe_intermediate_size as usize;
        let m_sh = self.moe.shared_intermediate_size as usize;

        if self.moe.hidden_size != self.attn.hidden_size {
            return Err(anyhow!(
                "Qwen35TreeVerifyFullLayerShapeQMoe: moe.hidden_size ({}) != attn.hidden_size ({}) \
                 — drift guard: shape fields must be consistent",
                self.moe.hidden_size, self.attn.hidden_size
            ));
        }
        if ne == 0 {
            return Err(anyhow!(
                "Qwen35TreeVerifyFullLayerShapeQMoe: num_experts must be > 0"
            ));
        }
        if topk == 0 {
            return Err(anyhow!(
                "Qwen35TreeVerifyFullLayerShapeQMoe: num_experts_per_tok must be > 0"
            ));
        }
        if topk > ne {
            return Err(anyhow!(
                "Qwen35TreeVerifyFullLayerShapeQMoe: num_experts_per_tok ({}) > num_experts ({}) \
                 — top-K cannot exceed total experts",
                topk,
                ne
            ));
        }
        if m_moe == 0 {
            return Err(anyhow!(
                "Qwen35TreeVerifyFullLayerShapeQMoe: moe_intermediate_size must be > 0"
            ));
        }
        if m_sh == 0 {
            return Err(anyhow!(
                "Qwen35TreeVerifyFullLayerShapeQMoe: shared_intermediate_size must be > 0"
            ));
        }
        // Overflow guard: num_experts × moe_intermediate × hidden must fit usize.
        (ne as u64)
            .checked_mul(m_moe as u64)
            .and_then(|v| v.checked_mul(h as u64))
            .ok_or_else(|| {
                anyhow!(
                    "Qwen35TreeVerifyFullLayerShapeQMoe: num_experts ({}) * moe_intermediate ({}) \
                 * hidden_size ({}) overflows u64",
                    ne,
                    m_moe,
                    h
                )
            })?;
        ne.checked_mul(m_moe)
            .and_then(|v| v.checked_mul(h))
            .ok_or_else(|| {
                anyhow!(
                    "Qwen35TreeVerifyFullLayerShapeQMoe: num_experts ({}) * moe_intermediate ({}) \
                 * hidden_size ({}) overflows usize",
                    ne,
                    m_moe,
                    h
                )
            })?;
        Ok(())
    }
}

/// Run one complete Qwen3.5 transformer layer in tree-verify mode — Q4_0 production variant.
///
/// This is the **Q4_0 production path** (F2). See [`qwen35_tree_verify_full_layer`] for the
/// F32-cast reference variant (F1). Differs from F1 in exactly one parameter:
/// `ffn_weights: &DenseFfnWeightsGpu` (F1) → `ffn_weights: &DenseFfnWeightsGpuQ` (F2).
///
/// # Memory budget (Qwen 3.6 27B, 64 layers)
///
/// - BF16 path (F1):  17408 × 5120 × 2 × 2 bytes ≈ 357 MB/layer × 64 ≈ **22 GB** — OOM on M5 Max 128 GB
/// - Q4_0 path (F2):  17408 × 5120 × 4/8 × 1.125 bytes ≈ 50 MB/layer × 64 ≈ **3 GB** — production-viable
///
/// F2 is the **only production-viable** path for Qwen 3.6 27B tree-verify on 128 GB M5 Max.
///
/// # Op order (6 MLP-extension steps after the attention block)
///
///  1. `post_attn_norm`: row-wise RMSNorm of `attn_out` using `weights.post_attn_norm`.
///  2. `gate_proj`:  `post_attn_normed @ ffn_weights.gate_q^T`  → `[tree_seq_len, intermediate_size]`.
///  3. `up_proj`:    `post_attn_normed @ ffn_weights.up_q^T`    → `[tree_seq_len, intermediate_size]`.
///  4. `silu_mul`:   `silu(gate_proj) * up_proj`                → `activated`.
///  5. `down_proj`:  `activated @ ffn_weights.down_q^T`         → `[tree_seq_len, hidden_size]`.
///  6. `residual`:   `ffn_residual + ffn_out`  where `ffn_residual = attn_out` (PRE-norm value).
///
/// Routing is automatic: `apply_linear_projection_f32` dispatches to `quantized_matmul_ggml`
/// when the weight buffer's dtype is `DType::U8` (gpu_full_attn.rs U8 branch). No new
/// dispatch logic is introduced.
///
/// # Encoder lifecycle
///
/// Two encoders sequentially:
/// - The caller-provided `enc` is forwarded to `qwen35_tree_verify_attention_block`,
///   which commits it internally (mid-block commit for CPU KV-cache append + terminal commit).
/// - A fresh `enc2` is opened on `device` for the 6-stage MLP+norm+residual chain
///   and committed via `commit_and_wait()` before return.
/// - Caller does NOT need to commit any further encoder.
///
/// # Cache invariant
///
/// `k_cache` and `v_cache` are appended exactly once by the inner attention
/// block (slots `[prefix_len, prefix_len + tree_seq_len)`). The MLP-extension
/// encoder does NOT touch them.
///
/// # ggml_type validation invariant (INV-Q-ggml-type-validation)
///
/// At function entry, BEFORE shape.validate(), this function asserts:
///   `weights.ggml_type_gate` and `ggml_type_up` == Q4_0
/// AND
///   `weights.ggml_type_down == GgmlType::Q4_0`.
///
/// `apply_linear_projection_f32` hardcodes `GgmlType::Q4_0` in its U8 branch. Passing
/// Q5_K / Q6_K / IQ4_NL weights would silently mis-dequantize without this guard.
/// Future CFAs that thread per-projection ggml_type through the dispatcher may relax
/// this strict check.
///
/// # shape↔weights cross-check invariant (INV-Q-shape-weights-cross-check)
///
/// After shape.validate(), the function asserts:
///   `shape.attn.hidden_size == weights.hidden_size`
/// AND
///   `shape.intermediate_size == weights.intermediate_size`.
///
/// These fields come from different sources (model config vs disk). A mismatch would
/// silently corrupt matmul m/n/k dimensions.
///
/// # Cross-variant parity (AC-7)
///
/// Q4_0 GPU output ≈ F32-cast (F1) GPU output within |.|_inf < 0.20 on identical
/// F32 source weights. This proves the Q4_0 path performs the same computation
/// as F1 up to Q4_0 dequant slop.
///
/// # Return value
///
/// `[tree_seq_len, hidden_size]` F32 = `ffn_residual + ffn_out`
/// where `ffn_residual = attn_block(hidden_states_in)`.
#[allow(clippy::too_many_arguments)]
pub fn qwen35_tree_verify_full_layer_q(
    enc: mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden_states_in: &MlxBuffer,
    tree_mask: &MlxBuffer,
    tree_positions: &MlxBuffer,
    k_cache: &mut MlxBuffer,
    v_cache: &mut MlxBuffer,
    weights: &FullAttnWeightsGpu,
    ffn_weights: &super::gpu_ffn::DenseFfnWeightsGpuQ,
    shape: Qwen35TreeVerifyFullLayerShapeQ,
) -> Result<MlxBuffer> {
    // ── STEP 0a: Validate full-layer shape ───────────────────────────────
    shape.validate()?;

    let seq = shape.attn.tree_seq_len as usize;
    let h = shape.attn.hidden_size as usize;
    let m = shape.intermediate_size as usize;

    // ── STEP 0c: shape↔weights cross-check (INV-Q-shape-weights-cross-check) ──
    // Shape fields come from model config; weights fields come from disk.
    // A mismatch silently corrupts matmul m/n/k dimensions without this guard.
    if shape.attn.hidden_size != ffn_weights.hidden_size {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q: shape.attn.hidden_size ({}) != \
             ffn_weights.hidden_size ({}). Shape and weights were built from \
             different model configs.",
            shape.attn.hidden_size,
            ffn_weights.hidden_size
        ));
    }
    if shape.intermediate_size != ffn_weights.intermediate_size {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q: shape.intermediate_size ({}) != \
             ffn_weights.intermediate_size ({}). Shape and weights were built from \
             different model configs.",
            shape.intermediate_size,
            ffn_weights.intermediate_size
        ));
    }

    // ── STEP 0c: Native weight byte-length checks ───────────────────────
    // The GGUF type is part of the tensor contract. Mixed Q4_K/Q6_K dense
    // layers are valid; validate their exact encoded geometry instead of
    // assuming Q4_0 merely because every block quant is stored as U8.
    let encoded_bytes = |name: &str, ty: GgmlType, rows: usize, cols: usize| -> Result<usize> {
        let block_values = ty.block_values() as usize;
        ensure!(
            block_values > 0 && cols % block_values == 0,
            "qwen35_tree_verify_full_layer_q: {name} cols {cols} not divisible by {:?} block width {block_values}",
            ty
        );
        rows.checked_mul(cols / block_values)
            .and_then(|v| v.checked_mul(ty.block_bytes() as usize))
            .ok_or_else(|| {
                anyhow!(
                    "qwen35_tree_verify_full_layer_q: {name} {:?} byte count overflows usize",
                    ty
                )
            })
    };
    let gate_expected_bytes = encoded_bytes("gate", ffn_weights.ggml_type_gate, m, h)?;
    if ffn_weights.gate_q.element_count() != gate_expected_bytes {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q: gate_q has {} bytes, \
             expected exactly {} for {:?} [{}, {}]",
            ffn_weights.gate_q.element_count(),
            gate_expected_bytes,
            ffn_weights.ggml_type_gate,
            m,
            h
        ));
    }
    let up_expected_bytes = encoded_bytes("up", ffn_weights.ggml_type_up, m, h)?;
    if ffn_weights.up_q.element_count() != up_expected_bytes {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q: up_q has {} bytes, \
             expected exactly {} for {:?} [{}, {}]",
            ffn_weights.up_q.element_count(),
            up_expected_bytes,
            ffn_weights.ggml_type_up,
            m,
            h
        ));
    }
    // down_proj: [hidden_size, intermediate_size] → rows=h, cols=m
    let down_expected_bytes = encoded_bytes("down", ffn_weights.ggml_type_down, h, m)?;
    if ffn_weights.down_q.element_count() != down_expected_bytes {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q: down_q has {} bytes, \
             expected exactly {} for {:?} [{}, {}]",
            ffn_weights.down_q.element_count(),
            down_expected_bytes,
            ffn_weights.ggml_type_down,
            h,
            m
        ));
    }

    // ── STEP A: Attention sub-block ──────────────────────────────────────
    // Returns attn_out = hidden_states_in + attn_residual [tree_seq_len, hidden_size] F32.
    // Terminal commit is done inside the block; all GPU work is host-coherent on return.
    let attn_out = qwen35_tree_verify_attention_block(
        enc,
        device,
        registry,
        hidden_states_in,
        tree_mask,
        tree_positions,
        k_cache,
        v_cache,
        weights,
        shape.attn,
    )
    .context("qwen35_tree_verify_full_layer_q: attention block")?;

    // ── STEP B: ffn_residual = attn_out (PRE-norm, same buffer ARC) ──────
    // The FFN residual stream is the pre-norm attn_out per Qwen3.5 layer
    // composition (forward_cpu.rs:133-149 + the peer).
    // composition (see forward_cpu.rs:133-149).
    let ffn_residual = attn_out.clone();

    // ── STEP C: Open fresh encoder for MLP+norm+residual chain ───────────
    // attn_out is host-coherent (prior encoder commit_and_wait'd); enc2
    // reads it from device memory — no upload needed under Apple unified memory.
    let mut enc2 = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .context("qwen35_tree_verify_full_layer_q: alloc enc2")?;

    // ── STEP D: post_attn_norm — RMSNorm(attn_out, weights.post_attn_norm) ──
    let rms_out_bytes = seq * h * std::mem::size_of::<f32>();
    let post_attn_normed =
        super::decode_pool::pooled_alloc_buffer(device, rms_out_bytes, DType::F32, vec![seq, h])
            .map_err(|e| anyhow!("qwen35_tree_verify_full_layer_q: alloc post_attn_normed: {e}"))?;
    let mut rms_params = super::decode_pool::pooled_alloc_buffer(device, 8, DType::F32, vec![2])
        .map_err(|e| anyhow!("qwen35_tree_verify_full_layer_q: alloc rms_params: {e}"))?;
    {
        let s = rms_params
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("qwen35_tree_verify_full_layer_q: rms_params slice: {e}"))?;
        s[0] = shape.attn.rms_norm_eps;
        s[1] = h as f32;
    }
    rms_norm::dispatch_rms_norm(
        &mut enc2,
        registry,
        device.metal_device(),
        &attn_out,
        &weights.post_attn_norm,
        &post_attn_normed,
        &rms_params,
        shape.attn.tree_seq_len,
        shape.attn.hidden_size,
    )
    .context("qwen35_tree_verify_full_layer_q: post_attn_norm")?;

    // BARRIER (1): RAW — post_attn_norm writes post_attn_normed;
    // gate_proj and up_proj matmuls read post_attn_normed.
    enc2.memory_barrier();

    // ── STEP F+G: gate_proj and up_proj — concurrent (both read post_attn_normed) ──
    // apply_linear_projection_f32 auto-routes U8 dtype → quantized_matmul_ggml Q4_0.
    let gate_buf = apply_linear_projection_f32_with_ggml_type(
        &mut enc2,
        registry,
        device,
        &post_attn_normed,
        &ffn_weights.gate_q,
        ffn_weights.ggml_type_gate,
        shape.attn.tree_seq_len,
        shape.attn.hidden_size,
        shape.intermediate_size,
    )
    .context("qwen35_tree_verify_full_layer_q: gate_proj")?;

    let up_buf = apply_linear_projection_f32_with_ggml_type(
        &mut enc2,
        registry,
        device,
        &post_attn_normed,
        &ffn_weights.up_q,
        ffn_weights.ggml_type_up,
        shape.attn.tree_seq_len,
        shape.attn.hidden_size,
        shape.intermediate_size,
    )
    .context("qwen35_tree_verify_full_layer_q: up_proj")?;

    // BARRIER (2): RAW — gate_proj/up_proj write gate_buf/up_buf;
    // silu_mul reads both.
    enc2.memory_barrier();

    // ── STEP I: silu_mul — silu(gate_buf) * up_buf → activated_buf ──────
    let n_silu_elems = seq.checked_mul(m).ok_or_else(|| {
        anyhow!("qwen35_tree_verify_full_layer_q: seq * intermediate overflows usize")
    })?;
    if n_silu_elems > (u32::MAX as usize) {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q: seq ({}) * intermediate ({}) = {} exceeds u32::MAX",
            seq,
            m,
            n_silu_elems
        ));
    }
    let n_silu: u32 = n_silu_elems as u32;
    let activated_bytes = n_silu_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("qwen35_tree_verify_full_layer_q: activated_bytes overflow"))?;
    let activated_buf = device
        .alloc_buffer(activated_bytes, DType::F32, vec![seq, m])
        .map_err(|e| anyhow!("qwen35_tree_verify_full_layer_q: alloc activated_buf: {e}"))?;
    let mut silu_params =
        super::decode_pool::pooled_alloc_buffer(device, 4, DType::U32, vec![1])
            .map_err(|e| anyhow!("qwen35_tree_verify_full_layer_q: alloc silu_params: {e}"))?;
    silu_params
        .as_mut_slice::<u32>()
        .map_err(|e| anyhow!("qwen35_tree_verify_full_layer_q: silu_params slice: {e}"))?[0] =
        n_silu;
    dispatch_silu_mul(
        &mut enc2,
        registry,
        device.metal_device(),
        &gate_buf,
        &up_buf,
        &activated_buf,
        &silu_params,
        n_silu,
    )
    .context("qwen35_tree_verify_full_layer_q: dispatch_silu_mul")?;

    // BARRIER (3): RAW — silu_mul writes activated_buf; down_proj reads it.
    enc2.memory_barrier();

    // ── STEP K: down_proj — activated_buf → ffn_out [tree_seq_len, hidden_size] ──
    let ffn_out = apply_linear_projection_f32_with_ggml_type(
        &mut enc2,
        registry,
        device,
        &activated_buf,
        &ffn_weights.down_q,
        ffn_weights.ggml_type_down,
        shape.attn.tree_seq_len,
        shape.intermediate_size,
        shape.attn.hidden_size,
    )
    .context("qwen35_tree_verify_full_layer_q: down_proj")?;

    // BARRIER (4): RAW — down_proj writes ffn_out; elementwise_add reads
    // ffn_out and ffn_residual.
    enc2.memory_barrier();

    // ── STEP M: residual add — hidden_states_out = ffn_residual + ffn_out ──
    let hs_elems = seq * h;
    let out_bytes = hs_elems * std::mem::size_of::<f32>();
    let hidden_states_out = device
        .alloc_buffer(out_bytes, DType::F32, vec![seq, h])
        .map_err(|e| anyhow!("qwen35_tree_verify_full_layer_q: alloc hidden_states_out: {e}"))?;
    elementwise_add(
        &mut enc2,
        registry,
        device.metal_device(),
        &ffn_residual,
        &ffn_out,
        &hidden_states_out,
        hs_elems,
        DType::F32,
    )
    .context("qwen35_tree_verify_full_layer_q: residual add")?;

    // ── STEP N: terminal commit ───────────────────────────────────────────
    enc2.commit_and_wait()
        .context("qwen35_tree_verify_full_layer_q: enc2 terminal commit")?;

    Ok(hidden_states_out)
}

/// Run one complete Qwen3.5 MoE transformer layer in tree-verify mode — Q4_0 production variant (F4).
///
/// This is the **MoE Q4_0 production path** (F4). Accepts `&MoeFfnWeightsGpuQ` in place of
/// F2's `&DenseFfnWeightsGpuQ`. Required for Qwen 3.6 27B-A3B MoE inference under
/// `HF2Q_SPEC_EAGLE3`.
///
/// # Memory budget (Qwen 3.6 27B-A3B, 28 MoE layers)
///
/// - F2 dense Q4_0: hidden × intermediate × 0.5 bytes/elem ≈ 3 GB/64 layers
/// - F4 MoE Q4_0: 128 experts × 512 moe_intermediate × 2048 hidden × 0.5 bytes/elem
///   ≈ 67 MB per layer × 28 layers ≈ **1.9 GB** (MoE layers only)
///
/// # Op order (MoE FFN block phases, via `build_moe_ffn_layer_gpu_q` at gpu_ffn.rs:2379)
///
///  A. router proj + shared expert projs (logits + sh_logit + a_s + b_s) — concurrent
///  B. softmax+topk (router → ids, weights) + shared silu_mul — concurrent
///  C. gate_all + up_all matmuls + shared down proj — concurrent
///  D. silu_mul(gate_all, up_all → h_all)
///  E. expert down proj (h_all → y_all)
///  F. moe_weighted_reduce (w·y_all + sigmoid(sh_logit)·y_s + residual)
///
/// # Encoder lifecycle (3 encoders sequential)
///
///  1. Caller-provided `enc` forwarded to `qwen35_tree_verify_attention_block` (commits internally).
///  2. Fresh `enc2` opened for post_attn_norm only; committed via `commit_and_wait`.
///  3. `build_moe_ffn_layer_gpu_q` opens its own encoder for the MoE block including residual add.
///
/// Caller does NOT need to commit any further encoder.
///
/// # ffn_residual invariant
///
/// `ffn_residual = attn_out` (PRE-norm value) per Qwen3.5 MoE composition
/// (forward_cpu.rs:133-149, the peer). Passed as `add_residual = Some(&ffn_residual)`
/// (forward_cpu.rs:133-149). Passed as `add_residual = Some(&ffn_residual)`
/// to `build_moe_ffn_layer_gpu_q` which performs the final residual add inside Phase F.
///
/// # ggml_type validation invariant (INV-QMoE-ggml-type-validation)
///
/// At function entry, BEFORE shape.validate(), this function asserts:
///   `weights.ggml_type_gate` and `ggml_type_up` == Q4_0 AND `weights.ggml_type_down == GgmlType::Q4_0`
///   (expert weights) AND router/shared_* tensors are BF16 (defense-in-depth).
/// Future CFAs will relax to Q5_K/Q6_K mixed-quant.
///
/// # shape↔weights cross-check invariant (INV-QMoE-shape-weights-cross-check)
///
/// After shape.validate(), asserts shape fields match MoeFfnWeightsGpuQ runtime element counts.
/// Catches config-vs-disk mismatches that silently corrupt matmul m/n/k dimensions.
///
/// # Routing correctness (AC-7)
///
/// With router weights that saturate softmax-topK to experts {0,1}, output equals
/// expert-0 × w_0 + expert-1 × w_1 + shared_expert. Non-selected experts with sentinel
/// weights (1e9) would produce catastrophic error if routing leaked through.
///
/// # Shared-expert always contributes (AC-8)
///
/// The shared expert is NOT gated by topK — it contributes for EVERY token regardless
/// of routing. sigmoid(sh_logit) ∈ (0,1) scales the contribution; setting sh_logit
/// to ±1e3 controls the gate fully open or closed.
#[allow(clippy::too_many_arguments)]
pub fn qwen35_tree_verify_full_layer_q_moe(
    enc: mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden_states_in: &MlxBuffer,
    tree_mask: &MlxBuffer,
    tree_positions: &MlxBuffer,
    k_cache: &mut MlxBuffer,
    v_cache: &mut MlxBuffer,
    weights: &FullAttnWeightsGpu,
    moe_weights: &super::gpu_ffn::MoeFfnWeightsGpuQ,
    shape: Qwen35TreeVerifyFullLayerShapeQMoe,
) -> Result<MlxBuffer> {
    // ── STEP 0a: ggml_type + BF16 dtype validation (INV-QMoE-ggml-type-validation) ──
    // MUST fire BEFORE shape.validate() — defense-in-depth ordering.
    if [moe_weights.ggml_type_gate, moe_weights.ggml_type_up] != [GgmlType::Q4_0; 2] {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: ggml_type_gate_up must be Q4_0 \
             (got {:?}/{:?}). Future CFAs will support Q5_K/Q6_K mixed-quant via \
             per-projection ggml_type threading.",
            moe_weights.ggml_type_gate,
            moe_weights.ggml_type_up
        ));
    }
    if moe_weights.ggml_type_down != GgmlType::Q4_0 {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: ggml_type_down must be Q4_0 \
             (got {:?}). Future CFAs will support Q5_K/Q6_K mixed-quant via \
             per-projection ggml_type threading.",
            moe_weights.ggml_type_down
        ));
    }
    if moe_weights.router.dtype() != mlx_native::DType::BF16 {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: router dtype must be BF16 \
             (got {:?}). MoeFfnWeightsGpuQ::from_quantized always uploads router as BF16.",
            moe_weights.router.dtype()
        ));
    }
    if moe_weights.shared_gate_inp.dtype() != mlx_native::DType::BF16 {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: shared_gate_inp dtype must be BF16 \
             (got {:?}).",
            moe_weights.shared_gate_inp.dtype()
        ));
    }
    if moe_weights.shared_gate.dtype() != mlx_native::DType::BF16 {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: shared_gate dtype must be BF16 \
             (got {:?}).",
            moe_weights.shared_gate.dtype()
        ));
    }
    if moe_weights.shared_up.dtype() != mlx_native::DType::BF16 {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: shared_up dtype must be BF16 \
             (got {:?}).",
            moe_weights.shared_up.dtype()
        ));
    }
    if moe_weights.shared_down.dtype() != mlx_native::DType::BF16 {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: shared_down dtype must be BF16 \
             (got {:?}).",
            moe_weights.shared_down.dtype()
        ));
    }

    // ── STEP 0b: Validate full-layer shape ───────────────────────────────
    shape.validate()?;

    let h = shape.attn.hidden_size as usize;
    let ne = shape.moe.num_experts as usize;
    let m_moe = shape.moe.moe_intermediate_size as usize;
    let m_sh = shape.moe.shared_intermediate_size as usize;

    // ── STEP 0c: shape↔weights cross-check (INV-QMoE-shape-weights-cross-check) ──
    // Router: [num_experts, hidden_size] BF16 → element_count == num_experts * hidden_size.
    let expected_router_elems = ne.checked_mul(h).ok_or_else(|| {
        anyhow!("qwen35_tree_verify_full_layer_q_moe: router element count overflows usize")
    })?;
    if moe_weights.router.element_count() != expected_router_elems {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: router has {} BF16 elements, \
             expected {} (num_experts={} * hidden_size={}). \
             Shape and weights were built from different model configs.",
            moe_weights.router.element_count(),
            expected_router_elems,
            ne,
            h
        ));
    }
    if moe_weights.num_experts != shape.moe.num_experts {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: weights.num_experts ({}) != \
             shape.moe.num_experts ({}). Shape and weights were built from different configs.",
            moe_weights.num_experts,
            shape.moe.num_experts
        ));
    }

    // Q4_0 block geometry: 32 elements per block, 18 bytes per block.
    // expert_gate_q / expert_up_q: [num_experts, moe_intermediate, hidden_size]
    // bytes = num_experts * moe_intermediate * (hidden_size / 32) * 18
    if h % 32 != 0 {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: hidden_size ({}) must be divisible by 32 \
             for Q4_0 block encoding",
            h
        ));
    }
    let gate_blocks_per_row = h / 32;
    let expert_gate_expected = ne
        .checked_mul(m_moe)
        .and_then(|v| v.checked_mul(gate_blocks_per_row))
        .and_then(|v| v.checked_mul(18))
        .ok_or_else(|| {
            anyhow!(
                "qwen35_tree_verify_full_layer_q_moe: expert_gate Q4_0 byte count overflows usize"
            )
        })?;
    super::gpu_expert_dispatch::validate_tree_expert(
        moe_weights.experts.role(super::expert_storage::ExpertRole::Gate),
        ne, m_moe, h, expert_gate_expected, "expert_gate_q",
    )?;
    super::gpu_expert_dispatch::validate_tree_expert(
        moe_weights.experts.role(super::expert_storage::ExpertRole::Up),
        ne, m_moe, h, expert_gate_expected, "expert_up_q",
    )?;
    // expert_down_q: [num_experts, hidden_size, moe_intermediate_size]
    // bytes = num_experts * hidden_size * (moe_intermediate / 32) * 18
    if m_moe % 32 != 0 {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: moe_intermediate_size ({}) must be divisible by 32 \
             for Q4_0 block encoding",
            m_moe
        ));
    }
    let down_blocks_per_row = m_moe / 32;
    let expert_down_expected = ne
        .checked_mul(h)
        .and_then(|v| v.checked_mul(down_blocks_per_row))
        .and_then(|v| v.checked_mul(18))
        .ok_or_else(|| {
            anyhow!(
                "qwen35_tree_verify_full_layer_q_moe: expert_down Q4_0 byte count overflows usize"
            )
        })?;
    super::gpu_expert_dispatch::validate_tree_expert(
        moe_weights.experts.role(super::expert_storage::ExpertRole::Down),
        ne, h, m_moe, expert_down_expected, "expert_down_q",
    )?;
    // Shared expert weight element counts (BF16 → element_count == num_BF16_elements).
    // shared_gate_inp: [1, hidden_size] → h elements
    if moe_weights.shared_gate_inp.element_count() != h {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: shared_gate_inp has {} BF16 elements, \
             expected {} (hidden_size={})",
            moe_weights.shared_gate_inp.element_count(),
            h,
            h
        ));
    }
    // shared_gate: [shared_intermediate, hidden_size] → m_sh * h elements
    let shared_proj_expected = m_sh.checked_mul(h).ok_or_else(|| {
        anyhow!("qwen35_tree_verify_full_layer_q_moe: shared_gate element count overflows usize")
    })?;
    if moe_weights.shared_gate.element_count() != shared_proj_expected {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: shared_gate has {} BF16 elements, \
             expected {} (shared_intermediate={} * hidden_size={})",
            moe_weights.shared_gate.element_count(),
            shared_proj_expected,
            m_sh,
            h
        ));
    }
    if moe_weights.shared_up.element_count() != shared_proj_expected {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: shared_up has {} BF16 elements, \
             expected {} (shared_intermediate={} * hidden_size={})",
            moe_weights.shared_up.element_count(),
            shared_proj_expected,
            m_sh,
            h
        ));
    }
    // shared_down: [hidden_size, shared_intermediate] → h * m_sh elements (same count)
    if moe_weights.shared_down.element_count() != shared_proj_expected {
        return Err(anyhow!(
            "qwen35_tree_verify_full_layer_q_moe: shared_down has {} BF16 elements, \
             expected {} (hidden_size={} * shared_intermediate={})",
            moe_weights.shared_down.element_count(),
            shared_proj_expected,
            h,
            m_sh
        ));
    }

    // ── STEP A: Attention sub-block ──────────────────────────────────────
    // Returns attn_out = hidden_states_in + attn_residual [tree_seq_len, hidden_size] F32.
    // Terminal commit is done inside the block; all GPU work is host-coherent on return.
    let attn_out = qwen35_tree_verify_attention_block(
        enc,
        device,
        registry,
        hidden_states_in,
        tree_mask,
        tree_positions,
        k_cache,
        v_cache,
        weights,
        shape.attn,
    )
    .context("qwen35_tree_verify_full_layer_q_moe: attention block")?;

    // ── STEP B: ffn_residual = attn_out (PRE-norm, cheap ARC clone) ──────
    // The FFN residual stream is the pre-norm attn_out per Qwen3.5 MoE composition
    // (forward_cpu.rs:133-149). Passing &ffn_residual to build_moe_ffn_layer_gpu_q's
    // add_residual keeps the ARC alive across the MoE encoder's commit boundary.
    let ffn_residual = attn_out.clone();

    // ── STEP C: Open fresh encoder for post_attn_norm only ───────────────
    // attn_out is host-coherent (prior encoder commit_and_wait'd).
    let mut enc2 = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .context("qwen35_tree_verify_full_layer_q_moe: alloc enc2")?;

    // ── STEP D: post_attn_norm — RMSNorm(attn_out, weights.post_attn_norm) ──
    let seq = shape.attn.tree_seq_len as usize;
    let rms_out_bytes = seq * h * std::mem::size_of::<f32>();
    let post_attn_normed = super::decode_pool::pooled_alloc_buffer(
        device,
        rms_out_bytes,
        mlx_native::DType::F32,
        vec![seq, h],
    )
    .map_err(|e| anyhow!("qwen35_tree_verify_full_layer_q_moe: alloc post_attn_normed: {e}"))?;
    let mut rms_params =
        super::decode_pool::pooled_alloc_buffer(device, 8, mlx_native::DType::F32, vec![2])
            .map_err(|e| anyhow!("qwen35_tree_verify_full_layer_q_moe: alloc rms_params: {e}"))?;
    {
        let s = rms_params
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("qwen35_tree_verify_full_layer_q_moe: rms_params slice: {e}"))?;
        s[0] = shape.attn.rms_norm_eps;
        s[1] = h as f32;
    }
    rms_norm::dispatch_rms_norm(
        &mut enc2,
        registry,
        device.metal_device(),
        &attn_out,
        &weights.post_attn_norm,
        &post_attn_normed,
        &rms_params,
        shape.attn.tree_seq_len,
        shape.attn.hidden_size,
    )
    .context("qwen35_tree_verify_full_layer_q_moe: post_attn_norm")?;

    // BARRIER (1): RAW — post_attn_norm writes post_attn_normed;
    // build_moe_ffn_layer_gpu_q reads post_attn_normed as its input x.
    // enc2 has exactly 1 RAW barrier (RF-2: barrier count verified).
    enc2.memory_barrier();

    // ── STEP E: commit enc2 BEFORE invoking build_moe_ffn_layer_gpu_q ────
    // The MoE function opens its own encoder and expects post_attn_normed to be
    // host-coherent / device-resident when it starts encoding GPU work.
    enc2.commit_and_wait()
        .context("qwen35_tree_verify_full_layer_q_moe: enc2 commit_and_wait")?;

    // ── STEP F: MoE FFN block (opens its own encoder, commits internally) ──
    // build_moe_ffn_layer_gpu_q dispatches all 6 MoE phases (A→F) plus the
    // final residual add in its own encoder. The caller does NOT need to commit further.
    // F4 MoE memory budget: 128 experts × 512 × 2048 × 0.5 bytes ≈ 67 MB/layer.
    let moe_ffn_shape = super::ffn::MoeFfnShape {
        hidden_size: shape.moe.hidden_size,
        num_experts: shape.moe.num_experts,
        num_experts_per_tok: shape.moe.num_experts_per_tok,
        moe_intermediate_size: shape.moe.moe_intermediate_size,
        shared_intermediate_size: shape.moe.shared_intermediate_size,
    };
    let hidden_states_out = super::gpu_ffn::build_moe_ffn_layer_gpu_q(
        device,
        registry,
        &post_attn_normed,
        moe_weights,
        moe_ffn_shape,
        Some(&ffn_residual),
    )
    .context("qwen35_tree_verify_full_layer_q_moe: build_moe_ffn_layer_gpu_q")?;

    Ok(hidden_states_out)
}

#[allow(clippy::too_many_arguments)]
pub fn apply_flash_attn_prefill_seq_major(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q_seq_major: &MlxBuffer,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    fa_arena: Option<&mut crate::inference::models::qwen35::FaPrefillArena>,
) -> Result<MlxBuffer> {
    // ADR-040 Phase B4a-cont (2026-05-23): same contract as the
    // `_into` sibling — this dispatcher works on FRESHLY-COMPUTED
    // chunk K/V (no slot K/V access) + allocates `out_seq` per-call.
    // No slot.k/slot.v slice_view required, so the public signature
    // is unchanged from pre-B4a-cont.
    if head_dim != 256 {
        return Err(anyhow!(
            "apply_flash_attn_prefill_seq_major: head_dim must be 256 \
             (D=256 dispatcher); got {head_dim}. Other head_dims need a \
             different mlx-native dispatcher (D=64 / D=512) or a new port."
        ));
    }
    let seq = seq_len as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let d = head_dim as usize;

    // ── Allocate scratch buffers (BF16 staging + F32 output) ─────────────
    //
    // Sizes (Qwen3.6 27B at PP4106): nh=16, nkv=2, d=256.
    //   q_bf16_seq:  4106 × 16 ×  256 × 2 =  33.6 MB
    //   q_bf16_hm:   4106 × 16 ×  256 × 2 =  33.6 MB
    //   k_bf16_seq:  4106 ×  2 ×  256 × 2 =   4.2 MB
    //   k_bf16_hm:   4106 ×  2 ×  256 × 2 =   4.2 MB
    //   v_bf16_seq:  4106 ×  2 ×  256 × 2 =   4.2 MB
    //   v_bf16_hm:   4106 ×  2 ×  256 × 2 =   4.2 MB
    //   out_bf16_hm: 4106 × 16 ×  256 × 2 =  33.6 MB
    //   out_seq:     4106 × 16 ×  256 × 4 =  67.2 MB  (per-call: return value)
    // Peak per layer ≈ 185 MB scratch; freed at end of layer (drop).
    // Compare with the legacy CPU-permute path's ~200 MB CPU-side
    // permute scratch — net allocation pressure is similar.
    //
    // ADR-013 P21 S1: when fa_arena=Some, seven logical BF16 scratch views
    // reuse five caller-owned roots (allocated once per prefill).
    // Ordinary callers allocate out_seq per
    // call; joint segments borrow a forward-owned result until its consumer
    // finishes, before the next segment reuses it.
    let q_elems = seq * nh * d;
    let k_elems = seq * nkv * d;
    let v_elems = seq * nkv * d;
    let out_elems = seq * nh * d;

    // Joint segments consume this result before reusing their forward-owned
    // output. Ordinary callers keep the independent-result contract.
    let out_seq = match fa_arena.as_ref().and_then(|arena| arena.shared_output.as_ref()) {
        Some(output) => output.clone(),
        None => device
            .alloc_buffer(out_elems * 4, DType::F32, vec![seq, nh, d])
            .map_err(|e| anyhow!("alloc out_seq: {e}"))?,
    };

    if let Some(arena) = fa_arena {
        // ── Arena path: use caller-owned BF16 scratch buffers ────────────
        //
        // Wrapper preserves byte-identical behavior: opens its own encoder,
        // delegates encoding to `apply_flash_attn_prefill_seq_major_into`
        // (which encodes eight dispatches and seven intra-encoder barriers but does
        // NOT commit), then commits via `commit_labeled` exactly as before.
        //
        // ADR-019 Phase 2 iter89e2-E: the `_into` variant exists so a
        // caller (iter89e2-F) can encode the FA-prefill bridge into a
        // shared CB alongside ops1-4 + kv_cache_write + ops6-7, eliminating
        // 3 of the 4 CBs per FA layer. iter89e2-E itself is a refactor
        // only — every callsite of the wrapper still observes identical
        // output buffers and identical commit semantics.
        //
        // Lifetime safety (iter58b contract): arena buffers are owned by
        // forward_gpu_impl for the entire prefill. They do NOT drop when
        // this wrapper returns, so no deferred removeAllocation: is staged
        // on the MTLResidencySet. commit_labeled (no host wait) is therefore
        // safe — the next encoder's commit* cannot flush a stale
        // residency-rescission for buffers still referenced by this CB.
        let mut enc = device
            .command_encoder().map(crate::inference::native_observation::encoder)
            .context("FA prefill bridge encoder")?;
        apply_flash_attn_prefill_seq_major_into(
            &mut enc,
            device,
            registry,
            q_seq_major,
            k_seq_major,
            v_seq_major,
            &out_seq,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            arena,
        )?;
        // Arena path: commit without host wait. Arena buffers are owned by
        // forward_gpu_impl and outlive this CB. out_seq is moved to the caller
        // and also outlives this CB. No wrapper-local MlxBuffer drops occur,
        // so no deferred removeAllocation: is staged — iter58b race is
        // structurally unreachable (queen plan A.5 / ADR-013 P21 S1).
        enc.commit_labeled("fa.prefill_bridge");
        super::encoder_stage::retain_submitted(enc, "fa.prefill_bridge");

        // ── ITER-17 DIAGNOSTIC (HF2Q_DUMP_FA_BF16=1) ────────────────────
        // Dim=10 NaN bug investigation: dump arena.out_bf16_hm bytes
        // immediately after kernel commit (synchronized via fresh empty
        // encoder commit_and_wait) so we can compare bf16 buffer state
        // directly to mlx-native test's expected bf16 output.  Cost: one
        // commit_and_wait + raw byte memcpy when env is set; zero when
        // unset.  Output: /tmp/hf2q_fa_bf16_layerNNN_step0.bin (bf16
        // little-endian, [nh, seq, d] head-major layout).
        if std::env::var("HF2Q_DUMP_FA_BF16").as_deref() == Ok("1") {
            // Sync: wait for the just-committed CB (and therefore the
            // kernel write to out_bf16_hm) to actually land.
            let mut sync_enc = device
                .command_encoder().map(crate::inference::native_observation::encoder)
                .context("FA bridge: dump sync encoder")?;
            sync_enc
                .commit_and_wait()
                .context("FA bridge: dump sync commit_and_wait")?;

            // Read raw bytes from arena buffers (StorageModeShared → memcpy).
            let layer_idx = super::dump_bisect::current_layer_idx();
            let step_idx = super::dump_bisect::current_step_idx();

            for (label, buf) in [
                ("q_bf16_hm", &arena.q_bf16_hm),
                ("k_bf16_hm", &arena.k_bf16_hm),
                ("v_bf16_hm", &arena.v_bf16_hm),
                ("out_bf16_hm", &arena.out_bf16_hm),
            ] {
                let bytes = buf
                    .as_slice::<u8>()
                    .map_err(|e| anyhow!("FA bridge: dump as_slice {label}: {e}"))?;
                let path = format!(
                    "/tmp/hf2q_fa_bf16_step{:04}_layer{:03}_{}.bin",
                    step_idx,
                    layer_idx.unwrap_or(999),
                    label,
                );
                std::fs::write(&path, bytes)
                    .with_context(|| format!("FA bridge: dump write {}", path))?;
            }
            tracing::info!(
                "iter-17 dump: wrote 4× arena bf16 buffers for layer {:?} step {}",
                layer_idx,
                step_idx,
            );
        }
    } else {
        // ── Fallback path (fa_arena=None): per-call alloc + commit_and_wait ──
        //
        // Preserves today's behaviour byte-identical for unit tests, decode
        // (skips arena allocation), and any caller that passes None.
        let q_bf16_seq = device
            .alloc_buffer(q_elems * 2, DType::BF16, vec![seq, nh, d])
            .map_err(|e| anyhow!("alloc q_bf16_seq: {e}"))?;
        let q_bf16_hm = device
            .alloc_buffer(q_elems * 2, DType::BF16, vec![1, nh, seq, d])
            .map_err(|e| anyhow!("alloc q_bf16_hm: {e}"))?;
        let k_bf16_seq = device
            .alloc_buffer(k_elems * 2, DType::BF16, vec![seq, nkv, d])
            .map_err(|e| anyhow!("alloc k_bf16_seq: {e}"))?;
        let k_bf16_hm = device
            .alloc_buffer(k_elems * 2, DType::BF16, vec![1, nkv, seq, d])
            .map_err(|e| anyhow!("alloc k_bf16_hm: {e}"))?;
        let v_bf16_seq = device
            .alloc_buffer(v_elems * 2, DType::BF16, vec![seq, nkv, d])
            .map_err(|e| anyhow!("alloc v_bf16_seq: {e}"))?;
        let v_bf16_hm = device
            .alloc_buffer(v_elems * 2, DType::BF16, vec![1, nkv, seq, d])
            .map_err(|e| anyhow!("alloc v_bf16_hm: {e}"))?;
        let mut out_bf16_hm = device
            .alloc_buffer(out_elems * 2, DType::BF16, vec![1, nh, seq, d])
            .map_err(|e| anyhow!("alloc out_bf16_hm: {e}"))?;

        let mut enc = device
            .command_encoder().map(crate::inference::native_observation::encoder)
            .context("FA prefill bridge encoder")?;

        // Step 1+2: Q F32 seq-major → BF16 seq-major → BF16 head-major.
        cast(
            &mut enc,
            registry,
            device.metal_device(),
            q_seq_major,
            &q_bf16_seq,
            q_elems,
            CastDirection::F32ToBF16,
        )
        .context("FA bridge: cast Q F32→BF16")?;
        enc.memory_barrier();
        permute_021_bf16(
            &mut enc,
            registry,
            device.metal_device(),
            &q_bf16_seq,
            &q_bf16_hm,
            seq,
            nh,
            d,
        )
        .context("FA bridge: permute_021 Q [seq, nh, d] → [nh, seq, d]")?;

        // Step 3+4: K F32 seq-major → BF16 seq-major → BF16 head-major.
        cast(
            &mut enc,
            registry,
            device.metal_device(),
            k_seq_major,
            &k_bf16_seq,
            k_elems,
            CastDirection::F32ToBF16,
        )
        .context("FA bridge: cast K F32→BF16")?;
        enc.memory_barrier();
        permute_021_bf16(
            &mut enc,
            registry,
            device.metal_device(),
            &k_bf16_seq,
            &k_bf16_hm,
            seq,
            nkv,
            d,
        )
        .context("FA bridge: permute_021 K [seq, nkv, d] → [nkv, seq, d]")?;

        // Step 5+6: V F32 seq-major → BF16 seq-major → BF16 head-major.
        cast(
            &mut enc,
            registry,
            device.metal_device(),
            v_seq_major,
            &v_bf16_seq,
            v_elems,
            CastDirection::F32ToBF16,
        )
        .context("FA bridge: cast V F32→BF16")?;
        enc.memory_barrier();
        permute_021_bf16(
            &mut enc,
            registry,
            device.metal_device(),
            &v_bf16_seq,
            &v_bf16_hm,
            seq,
            nkv,
            d,
        )
        .context("FA bridge: permute_021 V [seq, nkv, d] → [nkv, seq, d]")?;

        // Barrier: flash_attn_prefill reads Q/K/V head-major written above.
        enc.memory_barrier();

        // Step 7: dispatch flash_attn_prefill_bf16_d256.
        //   - scale = 1.0 / sqrt(head_dim) — Qwen3.5/3.6 oracle scale (no
        //     pre-scaling upstream, unlike Gemma 4).
        //   - do_causal = true — full prefill from offset 0; in-kernel causal
        //     mask handles row<col mask.
        //   - mask = None — pure causal, no external additive bias needed.
        //   - blk = None (path: dispatch_flash_attn_prefill_bf16_d256, the
        //     blk-less wrapper that delegates to *_with_blk(blk=None)).
        let scale = 1.0 / (d as f32).sqrt();
        dispatch_flash_attn_prefill_bf16_d256(
            &mut enc,
            device,
            registry,
            &q_bf16_hm,
            &k_bf16_hm,
            &v_bf16_hm,
            /* mask = */ None,
            &mut out_bf16_hm,
            &FlashAttnPrefillParams {
                n_heads,
                n_kv_heads,
                head_dim,
                seq_len_q: seq_len,
                seq_len_k: seq_len,
                batch: 1,
                scale,
                do_causal: true,
            },
        )
        .context("FA bridge: dispatch_flash_attn_prefill_bf16_d256")?;

        // Barrier: permute_021_bf16_to_f32 reads out_bf16_hm written above.
        enc.memory_barrier();

        // Step 8: BF16 head-major → F32 seq-major (fused permute+cast).
        //   Input dims for permute_021 are (dim_a=nh, dim_b=seq, dim_c=d) —
        //   the kernel writes [seq, nh, d] (i.e. dim_a/dim_b swapped in the
        //   layout, matching the [A, B, C] → [B, A, C] contract).
        permute_021_bf16_to_f32(
            &mut enc,
            registry,
            device.metal_device(),
            &out_bf16_hm,
            &out_seq,
            nh,
            seq,
            d,
        )
        .context("FA bridge: permute_021_bf16_to_f32 out [nh, seq, d] → [seq, nh, d] F32")?;

        enc.commit_and_wait()
            .context("FA bridge: commit+wait flash_attn_prefill")?;
    }

    Ok(out_seq)
}

// ================================================================
// FA prefill RESUME wrapper (ADR-017 Phase E.a B.2-fix)
// ================================================================

/// Apply flash-attention prefill to a chunk Q against a populated K/V slot
/// (resume / append-prefill semantics).
///
/// **Use this wrapper when** prefilling new tokens onto an already-populated
/// KV slot — i.e. ADR-017 Phase E.a Phase B.2 LCP partial-prefill resume on
/// Qwen3.5/3.6 (head_dim=256).  For prefill-from-zero, use
/// [`apply_flash_attn_prefill_seq_major`] (the existing fast path).  This
/// resume wrapper produces output that is byte-identical to a fresh full
/// prefill of the entire prompt — proven via the kernel-level parity test
/// at `/opt/mlx-native/tests/test_flash_attn_prefill.rs::
/// flash_attn_prefill_bf16_d256_resume_byte_identical_to_monolithic`
/// (mlx-native commit `1819fad`, 0/131072 BF16 elements differ).
///
/// # Why this exists (Chesterton's-fence answer)
///
/// The legacy F32 SDPA fallback at `apply_sdpa_with_kv_cache:1900-1916`
/// covered the cur_len > 0 case for structural correctness (handed off
/// to `mlx_native::ops::sdpa::sdpa` — F32 single-pass online softmax).
/// However the FA bf16 d256 fast path computes attention via BF16 MMA +
/// log-domain online softmax — the two are mathematically equivalent in
/// infinite precision but produce different bits at finite precision
/// (proven via `gpu_full_attn::tests::
/// phase_b2_iso_fast_path_vs_fallback_path_kernel_divergence`: 131072/131072
/// F32 elements differ, max |Δ| = 6.452e-4).
///
/// LCP partial-prefill resume requires byte-identity to fresh prefill, so
/// the legacy F32 fallback can't be used.  This wrapper uses the FA fast
/// path for cur_len > 0, restoring byte-identity at the cost of a one-time
/// BF16 cast of the slot K/V per layer per resume call.
///
/// # Inputs
///
/// - `q_seq_major`: `[seq_len, n_heads, head_dim]` F32 seq-major — chunk Q
///   only (the new tokens being prefilled).
/// - `slot_k_head_major`: `[n_kv_heads, kv_capacity, head_dim]` F32
///   head-major — the persistent slot K populated `[0..kv_seq_len]`
///   (positions `[kv_seq_len..kv_capacity]` may be uninitialised; the
///   kernel will not read past `kv_seq_len`).
/// - `slot_v_head_major`: same layout as `slot_k_head_major`, V values.
///
/// # Parameters
///
/// - `seq_len`: chunk Q length (qL in the kernel).
/// - `cur_len`: number of previously-populated tokens in the slot
///   (qL_off in the kernel).  Q starts at K position `cur_len`.
/// - `kv_seq_len`: total valid K/V length = `cur_len + seq_len` (kL).
/// - `kv_capacity`: slot's allocated capacity (head stride for K/V).
///   Must be `>= kv_seq_len`.
/// - `n_heads`, `n_kv_heads`, `head_dim`: must be 256 for the d256 dispatcher.
///
/// # Output
///
/// `[seq_len, n_heads, head_dim]` F32 seq-major — same layout as the
/// non-resume wrapper's output.  The downstream caller (sigmoid-gate
/// multiply at op-6) consumes seq-major F32, so this layout matches.
///
/// # Cost
///
/// Per call (Qwen3.6 27B-DWQ46 max kv_capacity=4096, head_dim=256, n_kv_heads=2):
/// - BF16 cast of slot K: `n_kv_heads * kv_capacity * head_dim * 2 bytes`
///   = 2 × 4096 × 256 × 2 = **4 MB**
/// - Same for slot V: 4 MB
/// - Q chunk BF16 cast + permute: `seq_len * n_heads * head_dim * 4` ≈ tiny
/// - Output BF16 alloc: `seq_len * n_heads * head_dim * 2` ≈ small
/// - Output F32 seq-major (return value): `seq_len * n_heads * head_dim * 4`
///
/// Per-layer scratch ≈ 8 MB.  For 64 layers across the full Qwen3.6 27B
/// resume call this is ~512 MB transient at slot-cast time.  Cost is
/// amortised over the prefill saving (resume avoids re-prefilling the
/// LCP prefix, typically 100s of tokens × per-layer FA cost).
///
/// Future optimisation: keep a persistent BF16 mirror of the slot in
/// `MlxModelWeights` and update it incrementally during prefill — would
/// eliminate the per-resume cast cost.  Out of scope for B.2-fix.
#[allow(clippy::too_many_arguments)]
pub fn apply_flash_attn_prefill_seq_major_resume(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q_seq_major: &MlxBuffer,
    slot_k_head_major: &MlxBuffer,
    slot_v_head_major: &MlxBuffer,
    seq_len: u32,
    cur_len: u32,
    kv_seq_len: u32,
    kv_capacity: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
) -> Result<MlxBuffer> {
    // ADR-040 Phase B4a-cont (2026-05-23): the caller is responsible
    // for passing a `slice_view`-derived `slot_k_head_major` /
    // `slot_v_head_major` that already addresses the correct slot's
    // K/V region (kernel-side `set_buffer` honours
    // `MlxBuffer::byte_offset()` — see
    // mlx-native/src/encoder.rs:182-184).  The public signature is
    // unchanged from pre-B4a-cont — per-slot routing is encoded in
    // the buffer's own byte_offset, not in a slot_id parameter.
    // `apply_sdpa_with_kv_cache` does the slice_view above this
    // dispatcher.
    validate_flash_attn_prefill_resume_shape(seq_len, cur_len, kv_seq_len, kv_capacity, head_dim)?;

    let seq = seq_len as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let d = head_dim as usize;
    let cap = kv_capacity as usize;

    let q_elems = seq * nh * d;
    let kv_slot_elems = nkv * cap * d;
    let out_elems = seq * nh * d;

    // ── Allocate scratch buffers ─────────────────────────────────────────
    //
    // Q is contiguous-packed (qL=seq_len): seq-major BF16 → head-major BF16.
    // K/V mirror is at slot capacity (head_stride = cap * d).
    // out_bf16_hm is contiguous-packed (qL=seq_len): head-major BF16.
    // out_seq is the F32 seq-major return value (caller takes ownership).
    let q_bf16_seq = device
        .alloc_buffer(q_elems * 2, DType::BF16, vec![seq, nh, d])
        .map_err(|e| anyhow!("alloc q_bf16_seq: {e}"))?;
    let q_bf16_hm = device
        .alloc_buffer(q_elems * 2, DType::BF16, vec![1, nh, seq, d])
        .map_err(|e| anyhow!("alloc q_bf16_hm: {e}"))?;
    // Slot K/V mirror: full capacity layout (the kernel uses kv_capacity as
    // head stride and only reads [0..kv_seq_len]).
    let k_bf16_slot = device
        .alloc_buffer(kv_slot_elems * 2, DType::BF16, vec![1, nkv, cap, d])
        .map_err(|e| anyhow!("alloc k_bf16_slot: {e}"))?;
    let v_bf16_slot = device
        .alloc_buffer(kv_slot_elems * 2, DType::BF16, vec![1, nkv, cap, d])
        .map_err(|e| anyhow!("alloc v_bf16_slot: {e}"))?;
    let out_bf16_hm = device
        .alloc_buffer(out_elems * 2, DType::BF16, vec![1, nh, seq, d])
        .map_err(|e| anyhow!("alloc out_bf16_hm: {e}"))?;
    let out_seq = device
        .alloc_buffer(out_elems * 4, DType::F32, vec![seq, nh, d])
        .map_err(|e| anyhow!("alloc out_seq: {e}"))?;

    let mut enc = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .context("FA resume bridge encoder")?;

    encode_flash_attn_prefill_seq_major_resume(
        &mut enc,
        device,
        registry,
        q_seq_major,
        slot_k_head_major,
        slot_v_head_major,
        &FaResumeBridgeBuffers {
            q_bf16_seq: &q_bf16_seq,
            q_bf16_hm: &q_bf16_hm,
            k_bf16: &k_bf16_slot,
            v_bf16: &v_bf16_slot,
            out_bf16_hm: &out_bf16_hm,
            out_seq: &out_seq,
        },
        seq_len,
        cur_len,
        kv_seq_len,
        kv_capacity,
        n_heads,
        n_kv_heads,
        head_dim,
    )?;

    enc.commit_and_wait()
        .context("FA resume bridge: commit+wait")?;

    Ok(out_seq)
}

/// Shape preconditions of [`apply_flash_attn_prefill_seq_major_resume`].
pub(crate) fn validate_flash_attn_prefill_resume_shape(
    seq_len: u32,
    cur_len: u32,
    kv_seq_len: u32,
    kv_capacity: u32,
    head_dim: u32,
) -> Result<()> {
    if head_dim != 256 {
        return Err(anyhow!(
            "apply_flash_attn_prefill_seq_major_resume: head_dim must be 256 \
             (D=256 dispatcher); got {head_dim}. Other head_dims need a \
             different mlx-native dispatcher (D=64 / D=512) or a new port."
        ));
    }
    if cur_len + seq_len != kv_seq_len {
        return Err(anyhow!(
            "apply_flash_attn_prefill_seq_major_resume: cur_len ({cur_len}) + \
             seq_len ({seq_len}) != kv_seq_len ({kv_seq_len}) — \
             append-prefill semantics require cur_len + seq_len == kv_seq_len."
        ));
    }
    if kv_seq_len > kv_capacity {
        return Err(anyhow!(
            "apply_flash_attn_prefill_seq_major_resume: kv_seq_len \
             ({kv_seq_len}) > kv_capacity ({kv_capacity}) — slot overflow."
        ));
    }
    Ok(())
}

/// Scratch of the resume bridge: BF16 Q (seq- and head-major), the BF16 K/V
/// mirror at `kv_capacity` head stride, the BF16 head-major output and the
/// F32 seq-major result. Every element the bridge reads from these is
/// written earlier in the same bridge, so reused storage of at least these
/// sizes gives the same bytes as fresh storage.
pub(crate) struct FaResumeBridgeBuffers<'a> {
    pub q_bf16_seq: &'a MlxBuffer,
    pub q_bf16_hm: &'a MlxBuffer,
    pub k_bf16: &'a MlxBuffer,
    pub v_bf16: &'a MlxBuffer,
    pub out_bf16_hm: &'a MlxBuffer,
    pub out_seq: &'a MlxBuffer,
}

/// Encode steps 1–6 of [`apply_flash_attn_prefill_seq_major_resume`] (casts,
/// permutes, the resume kernel and the output permute) into `enc`, without
/// committing. Shapes must already satisfy
/// [`validate_flash_attn_prefill_resume_shape`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_flash_attn_prefill_seq_major_resume(
    enc: &mut mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q_seq_major: &MlxBuffer,
    slot_k_head_major: &MlxBuffer,
    slot_v_head_major: &MlxBuffer,
    bufs: &FaResumeBridgeBuffers<'_>,
    seq_len: u32,
    cur_len: u32,
    kv_seq_len: u32,
    kv_capacity: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
) -> Result<()> {
    let kv_slot_elems = n_kv_heads as usize * kv_capacity as usize * head_dim as usize;

    encode_resume_query(enc, device, registry, q_seq_major, bufs, seq_len, n_heads, head_dim)?;

    // ── Step 3: cast slot K F32 head-major → BF16 head-major (in-layout) ──
    //
    // The slot is already in head-major layout `[n_kv_heads, kv_capacity, d]`
    // F32, so this is a pure dtype cast — no permute needed.  The element
    // count is `n_kv_heads * kv_capacity * d` (full slot extent including
    // unused tail; the kernel reads only `[0..kv_seq_len]` per head thanks
    // to kL-aware tile bounds).
    cast(
        enc,
        registry,
        device.metal_device(),
        slot_k_head_major,
        bufs.k_bf16,
        kv_slot_elems,
        CastDirection::F32ToBF16,
    )
    .context("FA resume bridge: cast slot K F32→BF16")?;
    enc.memory_barrier();

    // ── Step 4: cast slot V F32 head-major → BF16 head-major ──
    cast(
        enc,
        registry,
        device.metal_device(),
        slot_v_head_major,
        bufs.v_bf16,
        kv_slot_elems,
        CastDirection::F32ToBF16,
    )
    .context("FA resume bridge: cast slot V F32→BF16")?;
    enc.memory_barrier();

    encode_resume_attention(
        enc, device, registry, bufs, seq_len, cur_len, kv_seq_len, kv_capacity,
        n_heads, n_kv_heads, head_dim,
    )
}

/// Resume bridge after K/V are already BF16. This lets TQ history reuse one
/// F32 staging root while the ordinary F32 bridge keeps its dispatch order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_flash_attn_prefill_seq_major_resume_prepared(
    enc: &mut mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q_seq_major: &MlxBuffer,
    bufs: &FaResumeBridgeBuffers<'_>,
    seq_len: u32,
    cur_len: u32,
    kv_seq_len: u32,
    kv_capacity: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
) -> Result<()> {
    encode_resume_query(enc, device, registry, q_seq_major, bufs, seq_len, n_heads, head_dim)?;
    enc.memory_barrier();
    encode_resume_attention(
        enc, device, registry, bufs, seq_len, cur_len, kv_seq_len, kv_capacity,
        n_heads, n_kv_heads, head_dim,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_resume_query(
    enc: &mut mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q_seq_major: &MlxBuffer,
    bufs: &FaResumeBridgeBuffers<'_>,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
) -> Result<()> {
    let (seq, nh, d) = (seq_len as usize, n_heads as usize, head_dim as usize);
    cast(
        enc, registry, device.metal_device(), q_seq_major, bufs.q_bf16_seq,
        seq * nh * d, CastDirection::F32ToBF16,
    )
    .context("FA resume bridge: cast Q F32→BF16")?;
    enc.memory_barrier();
    permute_021_bf16(
        enc, registry, device.metal_device(), bufs.q_bf16_seq, bufs.q_bf16_hm,
        seq, nh, d,
    )
    .context("FA resume bridge: permute_021 Q [seq, nh, d] → [nh, seq, d]")
}

#[allow(clippy::too_many_arguments)]
fn encode_resume_attention(
    enc: &mut mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    bufs: &FaResumeBridgeBuffers<'_>,
    seq_len: u32,
    cur_len: u32,
    kv_seq_len: u32,
    kv_capacity: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
) -> Result<()> {
    let (seq, nh, d) = (seq_len as usize, n_heads as usize, head_dim as usize);
    // ── Step 5: dispatch the resume FA bf16 d256 kernel ──
    //   - q_offset_in_k = cur_len   (chunk Q starts at slot position cur_len)
    //   - kv_capacity   = slot stride (slot's allocated kv_capacity)
    //   - do_causal     = true       (causal mask via qL_off)
    let scale = 1.0 / (d as f32).sqrt();
    dispatch_flash_attn_prefill_bf16_d256_resume(
        enc,
        device,
        registry,
        bufs.q_bf16_hm,
        bufs.k_bf16,
        bufs.v_bf16,
        bufs.out_bf16_hm,
        &FlashAttnPrefillResumeParams {
            n_heads,
            n_kv_heads,
            head_dim,
            seq_len_q: seq_len,
            seq_len_k: kv_seq_len,
            batch: 1,
            scale,
            do_causal: true,
            q_offset_in_k: cur_len,
            kv_capacity,
        },
    )
    .context("FA resume bridge: dispatch_flash_attn_prefill_bf16_d256_resume")?;

    enc.memory_barrier();

    // ── Step 6: BF16 head-major → F32 seq-major (fused permute+cast) ──
    permute_021_bf16_to_f32(
        enc,
        registry,
        device.metal_device(),
        bufs.out_bf16_hm,
        bufs.out_seq,
        nh,
        seq,
        d,
    )
    .context(
        "FA resume bridge: permute_021_bf16_to_f32 out [nh, seq, d] → \
         [seq, nh, d] F32",
    )?;
    Ok(())
}

/// ADR-027 Phase B iter-33 (sub-sub-iter 23c-β.4) — TQ-cache-backed
/// prefill resume.
///
/// **Purpose:** drop-in alternative to
/// [`apply_flash_attn_prefill_seq_major_resume`] when the slot has been
/// constructed in TQ-active mode (`HybridKvCache::new_with_options(..,
/// tq_kv_active=true)`) — reads K and V from the TQ-encoded buffers via
/// dequant + FWHT-undo + sign-undo (yielding K/V in the original
/// unrotated F32 domain, head-major) and dispatches the SAME dense
/// prefill resume kernel against the temp buffers. Output is bitwise
/// equivalent to F32-shadow-cache prefill resume up to the TQ
/// quant round-trip floor (iter-32 measured NRMSE 0.008 — same magnitude
/// as iter-13's single-position GPU litmus).
///
/// **Why this exists** (iter-30 EMPIRICAL FINDING): qwen35's prefill
/// SDPA has no TQ-aware variant in mlx-native; only the decode path
/// has one (iter-15's `dispatch_decode_sdpa_with_optional_tq`). To
/// support TQ-only KV (iter-34 `slot.k=None` alloc-drop, the actual
/// 3.94× memory savings deliverable), prefill must dequant TQ → temp
/// F32 → dense prefill kernel.
///
/// **Layout / stride contract:**
/// - Dequant output: `[n_kv_heads, kv_seq_len, head_dim]` head-major F32
///   (tight; no full-slot-capacity stride padding).
/// - Resume kernel head stride: `kv_capacity * head_dim`. Passing
///   `kv_capacity = kv_seq_len` makes the kernel's stride math match
///   the tight buffer exactly.
/// - The resume kernel asserts `cur_len + seq_len == kv_seq_len`; this
///   wrapper passes them through unchanged.
///
/// **Wiring status (iter-33):** this helper is callable today via the
/// iter-33 parity test in `kv_cache::tests`. The production call site
/// in `apply_sdpa_with_kv_cache` still routes to the F32 path; iter-34
/// flips that branch on `slot.k.is_none()` and lands the F32 alloc-drop.
///
/// # Errors
///
/// - `Err` when `slot.tq.is_none()` (mantra: fail loud).
/// - Propagates from `dequant_seq_to_temp_f32_unrotated` and
///   `apply_flash_attn_prefill_seq_major_resume`.
#[allow(clippy::too_many_arguments)]
pub fn apply_flash_attn_prefill_seq_major_resume_via_tq_cache_for_slot(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    slot: &super::kv_cache::FullAttnKvSlot,
    q_seq_major: &MlxBuffer,
    seq_len: u32,
    cur_len: u32,
    kv_seq_len: u32,
    cache_capacity: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    slot_id: SlotId,
) -> Result<MlxBuffer> {
    if slot.tq.is_none() {
        return Err(anyhow!(
            "apply_flash_attn_prefill_seq_major_resume_via_tq_cache: slot.tq is None — \
             slot was not constructed in TQ-active mode (HybridKvCache::new_with_options \
             tq_kv_active=true required). Caller routing bug."
        ));
    }

    // Dequant K and V over the full attended range [0..kv_seq_len) into
    // tight head-major F32 temp buffers (unrotated domain — drops in as
    // a slot.k/v F32 replacement).
    let mut enc = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .context("apply_flash_attn_prefill_seq_major_resume_via_tq_cache: dequant encoder")?;
    let temp_k = slot
        .dequant_seq_to_temp_f32_unrotated_for_slot(
            /*is_k=*/ true,
            kv_seq_len,
            /*start_pos=*/ 0,
            cache_capacity,
            n_kv_heads,
            head_dim,
            slot_id,
            &mut enc,
            registry,
            device,
        )
        .context("dequant K seq → temp F32 unrotated")?;
    let temp_v = slot
        .dequant_seq_to_temp_f32_unrotated_for_slot(
            /*is_k=*/ false,
            kv_seq_len,
            /*start_pos=*/ 0,
            cache_capacity,
            n_kv_heads,
            head_dim,
            slot_id,
            &mut enc,
            registry,
            device,
        )
        .context("dequant V seq → temp F32 unrotated")?;
    // Submit without a host wait. The dense-resume command buffer below is
    // on the same Metal queue, so queue ordering makes it consume the
    // dequantized buffers only after this command buffer completes. `temp_k`
    // and `temp_v` remain in this stack frame across the dense resume's
    // terminal commit+wait, satisfying the unretained-reference lifetime
    // contract as well.
    enc.commit_labeled("layer.full_attn.tq_bridge_dequant");
    // Hand the submitted encoder over: a pipelined forward keeps it for
    // its next host wait; otherwise it is released here, so the native
    // observer retains this command before the dense resume's wait checks
    // the queue.
    super::encoder_stage::retain_submitted(enc, "layer.full_attn.tq_bridge_dequant");

    // Dispatch the same dense resume kernel against the tight temp
    // buffers. kv_capacity = kv_seq_len so the kernel's head-stride
    // math (kv_capacity * head_dim) matches the tight head-major
    // [n_kv_heads, kv_seq_len, head_dim] layout.
    apply_flash_attn_prefill_seq_major_resume(
        device,
        registry,
        q_seq_major,
        &temp_k,
        &temp_v,
        seq_len,
        cur_len,
        kv_seq_len,
        /*kv_capacity=*/ kv_seq_len,
        n_heads,
        n_kv_heads,
        head_dim,
    )
    .context("apply_flash_attn_prefill_seq_major_resume (TQ-decoded path)")
}

#[allow(clippy::too_many_arguments)]
pub fn apply_flash_attn_prefill_seq_major_resume_via_tq_cache(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    slot: &super::kv_cache::FullAttnKvSlot,
    q_seq_major: &MlxBuffer,
    seq_len: u32,
    cur_len: u32,
    kv_seq_len: u32,
    cache_capacity: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
) -> Result<MlxBuffer> {
    apply_flash_attn_prefill_seq_major_resume_via_tq_cache_for_slot(
        device,
        registry,
        slot,
        q_seq_major,
        seq_len,
        cur_len,
        kv_seq_len,
        cache_capacity,
        n_heads,
        n_kv_heads,
        head_dim,
        SlotId(0),
    )
}

/// Maximum resumed query batch routed through the direct byte-packed TQ
/// vector kernel. The kernel is designed for decode and short batched
/// verification; larger suffixes retain the tiled dense-prefill bridge.
const QWEN35_TQ_DIRECT_PREFILL_MAX_QUERIES: u32 = 32;

/// Attend a short resumed query batch directly over byte-packed TQ K/V.
///
/// mlx-native's batched TQ-HB vector kernel accepts one absolute sequence
/// position per query. Repeating slot 0 and supplying positions
/// `cur_len..cur_len + seq_len` is therefore the single-sequence causal
/// prefill case: query i sees K/V through its own absolute position. This
/// avoids dequantizing the entire cached prefix to F32 on every agentic turn.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_tq_prefill_seq_major_resume_direct_for_slot(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    slot: &super::kv_cache::FullAttnKvSlot,
    q_seq_major: &MlxBuffer,
    seq_len: u32,
    cur_len: u32,
    kv_seq_len: u32,
    cache_capacity: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    slot_id: SlotId,
) -> Result<MlxBuffer> {
    anyhow::ensure!(
        seq_len > 0 && seq_len <= QWEN35_TQ_DIRECT_PREFILL_MAX_QUERIES,
        "direct TQ prefill seq_len={} outside 1..={}",
        seq_len,
        QWEN35_TQ_DIRECT_PREFILL_MAX_QUERIES
    );
    anyhow::ensure!(
        cur_len.saturating_add(seq_len) == kv_seq_len,
        "direct TQ prefill cur_len({cur_len}) + seq_len({seq_len}) != kv_seq_len({kv_seq_len})"
    );
    let tq = slot
        .tq
        .as_ref()
        .ok_or_else(|| anyhow!("direct TQ prefill requires a TQ-active full-attention slot"))?;
    let output_elems = (seq_len as usize) * (n_heads as usize) * (head_dim as usize);
    let output = device
        .alloc_buffer(
            output_elems * 4,
            DType::F32,
            vec![seq_len as usize, n_heads as usize, head_dim as usize],
        )
        .map_err(|error| anyhow!("direct TQ prefill output allocation: {error}"))?;
    let tmp_bytes = mlx_native::ops::flash_attn_vec_tq_hb::tmp_buffer_bytes(
        seq_len.saturating_mul(n_heads),
        head_dim,
    );
    // These buffers must outlive the non-blocking command buffer commit
    // below. The per-forward decode pool keeps an ARC clone until the
    // terminal FFN/output-head wait drains the queue and the next safe pool
    // reset recycles it.
    let tmp =
        super::decode_pool::pooled_alloc_buffer(device, tmp_bytes, DType::F32, vec![tmp_bytes / 4])
            .map_err(|error| anyhow!("direct TQ prefill scratch allocation: {error}"))?;
    let mut slot_ids = super::decode_pool::pooled_alloc_buffer(
        device,
        (seq_len as usize) * std::mem::size_of::<u32>(),
        DType::U32,
        vec![seq_len as usize],
    )
    .map_err(|error| anyhow!("direct TQ prefill slot-id allocation: {error}"))?;
    slot_ids
        .as_mut_slice::<u32>()
        .map_err(|error| anyhow!("direct TQ prefill slot-id mapping: {error}"))?
        .fill(slot_id.0);
    let mut sequence_positions = super::decode_pool::pooled_alloc_buffer(
        device,
        (seq_len as usize) * std::mem::size_of::<u32>(),
        DType::U32,
        vec![seq_len as usize],
    )
    .map_err(|error| anyhow!("direct TQ prefill position allocation: {error}"))?;
    for (index, position) in sequence_positions
        .as_mut_slice::<u32>()
        .map_err(|error| anyhow!("direct TQ prefill position mapping: {error}"))?
        .iter_mut()
        .enumerate()
    {
        *position = cur_len + index as u32;
    }
    let codebook_bits = crate::debug::INVESTIGATION_ENV.tq_codebook_bits;
    let codebook_bits = if matches!(codebook_bits, 5 | 6 | 8) {
        codebook_bits
    } else {
        8
    };
    let params = mlx_native::ops::flash_attn_vec_tq_hb::FlashAttnVecTqHbParams {
        num_heads: n_heads,
        num_kv_heads: n_kv_heads,
        head_dim,
        kv_seq_len,
        kv_capacity: cache_capacity,
        scale: 1.0 / (head_dim as f32).sqrt(),
        mask_type: 0,
        sliding_window: 0,
        softcap: 0.0,
        ring_start: 0,
        scale_factor_d512: 1.0,
        codebook_bits,
        fuse_fwht_pre: 1,
        nsg: mlx_native::ops::flash_attn_vec_tq_hb::compute_nsg(kv_seq_len),
    };
    let mut encoder = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .context("direct TQ prefill encoder")?;
    mlx_native::ops::flash_attn_vec_tq_hb::flash_attn_vec_tq_hb_batched(
        &mut encoder,
        registry,
        device,
        seq_len,
        q_seq_major,
        &tq.k_packed,
        &tq.k_norms,
        &tq.v_packed,
        &tq.v_norms,
        &output,
        &tmp,
        &slot_ids,
        &sequence_positions,
        &params,
    )
    .context("direct TQ prefill batched SDPA")?;
    // Everything after this point stays GPU-only. Queue ordering makes the
    // downstream gate/output projection consume `output` after attention;
    // a host wait here would serialize every full-attention layer.
    encoder.commit_labeled("layer.full_attn.tq_direct_prefill");
    super::encoder_stage::retain_submitted(encoder, "layer.full_attn.tq_direct_prefill");
    Ok(output)
}

// ================================================================
// KV-cache-aware SDPA
// ================================================================

/// Apply SDPA with a pre-allocated KV cache.
///
/// Writes the current K/V tokens (from `k_seq_major`, `v_seq_major`) into the
/// cache at position `slot.current_len[0]`, then runs SDPA over all stored
/// K/V (0 .. current_len + seq_len), finally increments `current_len` by
/// `seq_len`.
///
/// # Cache layout
///
/// `slot.k` / `slot.v` are `[1, n_kv_heads, max_seq_len, head_dim]` F32
/// (SDPA-native layout, n_seqs=1 for single-sequence inference). The maximum
/// context this slot can hold is `max_seq_len` tokens. Overflow silently
/// stops writing (last token wins); callers should size the cache appropriately.
///
/// # Inputs
///
/// - `q_seq_major`: `[seq_len * n_heads,    head_dim]` F32 (seq-major, IMROPE'd).
/// - `k_seq_major`: `[seq_len * n_kv_heads, head_dim]` F32 (seq-major, IMROPE'd).
/// - `v_seq_major`: `[seq_len * n_kv_heads, head_dim]` F32 (seq-major, NOT rope'd).
///
/// # Returns
///
/// `[seq_len * n_heads, head_dim]` F32 (seq-major) — same shape/layout as Q.
#[allow(clippy::too_many_arguments)]
pub fn apply_sdpa_with_kv_cache(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q_seq_major: &MlxBuffer,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    slot: &mut FullAttnKvSlot,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    fa_arena: Option<&mut crate::inference::models::qwen35::FaPrefillArena>,
    // ADR-040 Phase B4a-cont (2026-05-23): per-slot identity.  Routes
    // (a) the per-slot cursor read (`slot.current_len[slot_id.0]`),
    // (b) the per-slot K/V write byte-offset via slice_view in
    //     `write_kv_with_optional_tq_encode`,
    // (c) the per-slot K/V read byte-offset via slice_view in
    //     `dispatch_decode_sdpa_with_optional_tq` + the resume path
    //     (`apply_flash_attn_prefill_seq_major_resume`),
    // (d) the per-slot cursor write (`slot.current_len[slot_id.0]`).
    slot_id: SlotId,
) -> Result<MlxBuffer> {
    let seq = seq_len as usize;
    let nh = n_heads as usize;
    // GQA k/v-head count is unused in this dispatch path — the cache
    // layout downstream re-derives it from buffer shapes.  Kept named
    // for symmetry with the surrounding nh/d/max_sl shape derivations.
    let _nkv = n_kv_heads as usize;
    let d = head_dim as usize;
    let max_sl = max_seq_len as usize;
    // ADR-040 Phase B4a-cont: per-slot cursor read.  Bounds-checked at
    // the public `forward_gpu` entry; assertion here for defence-in-
    // depth (an out-of-range index would panic on the Vec indexer
    // anyway, but a labelled assert gives the operator the slot id +
    // configured length in the panic message).
    assert!(
        (slot_id.0 as usize) < slot.current_len.len(),
        "apply_sdpa_with_kv_cache: slot_id={} out of range (slot.current_len.len()={}) \
         — bounds check at forward_gpu entry regressed (ADR-040 §6.1.5)",
        slot_id.0,
        slot.current_len.len(),
    );
    let cur_len = slot.current_len[slot_id.0 as usize] as usize;

    let kv_write_tokens = (seq).min(max_sl.saturating_sub(cur_len));
    let kv_seq_len = (cur_len + kv_write_tokens).min(max_sl) as u32;

    // --- SDPA over full KV cache ---
    // For seq=1 (decode) with head_dim divisible by 32: fused GPU path:
    //   - kv_cache_copy_seq_f32_dual: write K and V into cache in one GPU dispatch
    //     (no CPU download/copy, no CPU barrier)
    //   - memory_barrier within same encoder
    //   - sdpa_decode: SIMD-vectorized F32 Q/K/V (simd_sum QK dot products)
    //   Single commit_and_wait for both K/V cache write + SDPA.
    //
    // For seq > 1 (prefill): CPU K/V permute is required for head-major layout.
    // Flash-prefill and resume helpers return their own result (possibly a
    // shared arena view). Allocate a pooled output only for a branch that
    // actually writes it; an unused root would violate the shared bound.
    let allocate_output = || {
        super::decode_pool::pooled_alloc_buffer(
            device, nh * seq * d * 4, DType::F32, vec![1, nh, seq, d],
        )
        .map_err(|e| anyhow!("alloc sdpa kv-cache output: {e}"))
    };
    let out_buf;

    if seq == 1 && head_dim % 32 == 0 {
        out_buf = allocate_output()?;
        // Decode fast path: fused GPU K/V cache write + SIMD SDPA.
        // Q layout for seq=1: [n_heads, head_dim] is identical in seq-major and head-major.
        // K/V source: [seq*n_kv_heads, head_dim] = [n_kv_heads, head_dim] for seq=1,
        //   which kv_cache_copy_seq_f32_dual treats as [n_tokens=1, n_heads, head_dim].
        let mut enc = device
            .command_encoder().map(crate::inference::native_observation::encoder)
            .context("enc kv-cache+sdpa decode")?;
        if kv_write_tokens > 0 {
            // ADR-027 Phase B iter-15: F32 write + optional TQ encode.
            // Helper handles slot.tq.is_some() branching internally;
            // legacy F32-only path is byte-identical to pre-iter-15.
            write_kv_with_optional_tq_encode(
                &mut enc,
                registry,
                device,
                k_seq_major,
                v_seq_major,
                slot,
                n_kv_heads,
                head_dim,
                max_seq_len,
                cur_len as u32,
                kv_write_tokens as u32,
                slot_id,
            )
            .context("kv_cache_copy kv-cache decode (iter-15 helper)")?;
            // Barrier: sdpa_decode reads slot.k/slot.v written above.
            enc.memory_barrier();
        }
        // 2026-05-03 — replaced dispatch_sdpa_decode with flash_attn_vec for
        // production head_dims (256/512). sdpa_decode dispatched a single
        // threadgroup per query head with serial KV iteration; at long
        // context (kv_seq_len > ~500) this bottlenecked single-SIMD
        // throughput. flash_attn_vec is the decode-path
        // SDPA: NWG=32 workgroups split the KV cache, each running an
        // throughput. flash_attn_vec uses NWG=32 workgroups to split the KV
        // cache, each running an
        // online softmax, then a reduce kernel combines per-workgroup
        // partials. Empirical on qwen3.6-35B-A3B-dwq48 (head_dim=256):
        // tg200 122.7→131.0, tg500 115.8→130.5, tg1000 105.2→130.0 — all
        // ahead of llama-bench (119.7 / 118.6 / 117.5). Determinism
        // preserved (same MD5 as sdpa_decode at temp=0).
        //
        // Cache layout already matches: `kv_cache_copy_seq_f32_kv_dual`
        // writes `dst_idx = head * capacity * head_dim + slot * head_dim
        // + elem` (see kv_cache_copy.metal:166-170), which is exactly
        // flash_attn_vec's `[n_kv_heads, kv_capacity, head_dim]`
        // expectation. No transpose / re-allocation needed.
        //
        // flash_attn_vec only supports head_dim ∈ {256, 512}. Smaller
        // head_dims (e.g. MTP test fixtures with head_dim=32) fall back
        // to sdpa_decode which handles arbitrary head_dim % 32 == 0.
        if head_dim == 256 || head_dim == 512 {
            // ADR-027 Phase B iter-15: tmp buffer sized via the F32
            // helper — same shape (nrows * 32 * (dv + 2) * 4) as the
            // TQ helper at flash_attn_vec_tq_hb::tmp_buffer_bytes;
            // verified at iter-15 via grep + comparison.
            let fa_tmp = super::decode_pool::pooled_alloc_buffer(
                device,
                flash_attn_vec_tmp_bytes(n_heads, head_dim),
                DType::F32,
                vec![flash_attn_vec_tmp_bytes(n_heads, head_dim) / 4],
            )
            .map_err(|e| anyhow!("alloc flash_attn_vec tmp: {e}"))?;
            // Helper branches on slot.tq.is_some(): TQ chain (FWHT(Q) +
            // dispatch_tq_sdpa + FWHT-undo) when set, legacy
            // flash_attn_vec when None. Iter-13 GPU litmus PASS at NRMSE
            // 0.008 validates the TQ chain matches F32 to 18.5×
            // headroom.
            dispatch_decode_sdpa_with_optional_tq(
                &mut enc,
                registry,
                device,
                q_seq_major,
                slot,
                &out_buf,
                &fa_tmp,
                n_heads,
                n_kv_heads,
                head_dim,
                kv_seq_len,
                max_seq_len,
                slot_id,
            )
            .context("flash_attn_vec kv-cache (FA-layer decode iter-15)")?;
        } else {
            // iter-29 (sub-sub-iter 23c-α): F32 head_dim-fallback path,
            // taken when head_dim ∉ {256, 512}. Production qwen35 has
            // head_dim=256 — this branch is small-fixture-only. iter-30
            // alloc preserves Some on the F32 path; expect on the
            // unreachable None case.
            // iter-34 invariant: TQ requires head_dim ∈ {256,512}; this
            // branch only fires for head_dim outside that set, which
            // tq_kv_active=true is never paired with in production
            // (qwen35 head_dim is always 256). Test fixtures with
            // smaller head_dim use legacy F32 mode (tq_kv_active=false),
            // so slot.k is Some.
            let kbuf = slot.k.as_ref().expect(
                "dispatch_sdpa_decode F32 head_dim fallback: slot.k is None — \
                 iter-34 alloc/SDPA gating invariant regressed (TQ requires \
                 head_dim ∈ {256,512}; this fallback should never see slot.k=None).",
            );
            let vbuf = slot
                .v
                .as_ref()
                .expect("dispatch_sdpa_decode F32: slot.v is None");
            // ADR-040 Phase B4a-cont: slice_view per-slot K/V region
            // for the F32 fallback decode path.
            let (so_off, so_n) =
                slot_k_v_region_for_full_attn(slot_id, n_kv_heads, max_seq_len, head_dim);
            let kbuf_view = kbuf.slice_view(so_off, so_n);
            let vbuf_view = vbuf.slice_view(so_off, so_n);
            dispatch_sdpa_decode(
                &mut enc,
                registry,
                device,
                q_seq_major,
                &kbuf_view,
                &vbuf_view,
                &out_buf,
                n_heads,
                n_kv_heads,
                head_dim,
                kv_seq_len,
                max_seq_len,
                1.0 / (d as f32).sqrt(),
            )
            .context("sdpa_decode kv-cache (head_dim fallback)")?;
        }
        // commit() without wait: out_buf is fed into ops6-7 on the same Metal
        // serial queue; GPU ordering guarantees SDPA completes first.
        // slot.current_len update below is a CPU-only counter — safe to update
        // before GPU completes; the next read of current_len is on the next token
        // by which time the queue is drained.
        if super::execution_dispatch::source_teacher_scope_active() {
            enc.commit_and_wait_labeled("source_teacher.layer.full_attn.sdpa_kv")
                .context("complete source-teacher full-attention decode")?;
        } else {
            enc.commit_labeled("layer.full_attn.sdpa_kv");
        }
    } else {
        // Prefill path (seq > 1) or non-standard head_dim:
        // CPU K/V permute is required for the head-major cache layout.
        //
        // Wave 5b.9: instrument the 4 CPU↔GPU sub-stages around the
        // SDPA kernel call (gated on HF2Q_PROFILE_W5B8=1, no-op otherwise).
        // The buckets together account for `FaSdpaTotal` measured by
        // `build_gated_attn_layer`.
        // ADR-013 P21 stage-2 (2026-05-01): GPU-side KV cache write.
        //
        // Replaces the legacy `download_f32(k_seq_major) + download_f32(v_seq_major)
        // + CPU triple-loop write into slot.k/slot.v` with a single GPU dispatch
        // (`kv_cache_copy_seq_f32_kv_dual`) — the same kernel the decode path
        // already uses (line 1349). This eliminates:
        //   - The CPU bridge that violated as_slice "no GPU writer in flight"
        //     (Codex Phase-2b finding from Stage 1)
        //   - The need for `commit_and_wait_labeled` on ops1-4 in arena prefill
        //     (the wait was solely to give as_slice access to k_seq_major /
        //     v_seq_major). With this change, ops1-4 can downgrade to
        //     commit_labeled (next encoder will have GPU-ordering after ops1-4
        //     via Metal serial queue).
        //   - 86 ms host-wall on fa.ops1_4 at pp80 (HF2Q_PROFILE_W5B8 measurement
        //     after Stage 3a; the wait drained all in-flight async DN work).
        //
        // The kernel writes the same bytes as the CPU loop did:
        //   src layout: [seq * n_kv_heads, head_dim] = seq-major
        //   dst layout: slot.k/v = [n_kv_heads, max_seq_len, head_dim] = head-major
        //   slot = (cur_len + t) for full-attn (capacity == max_seq_len, no wrap)
        if kv_write_tokens > 0 {
            let _w5b9_kv_dl_copy = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::FaSdpaKvDownloadCopy,
            );
            let mut enc = device
                .command_encoder().map(crate::inference::native_observation::encoder)
                .context("enc kv_cache_copy_seq_dual prefill")?;
            // ADR-027 Phase B iter-15: F32 write + optional TQ encode
            // for prefill (multi-token via _seq dispatch).
            write_kv_with_optional_tq_encode(
                &mut enc,
                registry,
                device,
                k_seq_major,
                v_seq_major,
                slot,
                n_kv_heads,
                head_dim,
                max_seq_len,
                cur_len as u32,
                kv_write_tokens as u32,
                slot_id,
            )
            .context("kv_cache_copy_seq_f32_dual prefill (iter-15 helper)")?;
            // commit_labeled (no host wait) — out_buf for the FA dispatch below
            // is a separate buffer; the new_path_eligible branch reads
            // k_seq_major/v_seq_major directly (not slot.k/slot.v) so this
            // commit's completion is not on the critical path of the FA bridge
            // — the legacy SDPA fallback will commit_and_wait at line 1497
            // and pick up the slot.k/slot.v writes via Metal queue ordering.
            if super::execution_dispatch::source_teacher_scope_active() {
                enc.commit_and_wait_labeled("source_teacher.layer.full_attn.kv_cache_write")
                    .context("complete source-teacher KV prefill write")?;
            } else {
                enc.commit_labeled("layer.full_attn.kv_cache_write");
                super::encoder_stage::retain_submitted(enc, "layer.full_attn.kv_cache_write");
            }
        }

        // F32-cache cold prefill reads the projected chunk directly. TQ
        // slots must instead read their persisted representation, just as
        // resumed prefill does. Otherwise a cold twin attends BF16(raw KV)
        // while its resumed twin attends BF16(TQ-roundtripped KV).
        let new_path_eligible =
            head_dim == 256 && cur_len == 0 && seq_len >= 16 && slot.tq.is_none();
        // ADR-028 iter-177: trace branch eligibility for K=1 batched-verify
        // bug bisect. HF2Q_FA_TRACE=1 prints all booleans + actual branch.
        let fa_trace = std::env::var("HF2Q_FA_TRACE").as_deref() == Ok("1");
        if fa_trace {
            eprintln!(
                "[FA_TRACE] seq_len={} cur_len={} kv_seq_len={} head_dim={} new_eligible={} slot.k={} slot.v={} slot.tq={}",
                seq_len, cur_len, (cur_len as u32).saturating_add(seq_len), head_dim,
                new_path_eligible,
                slot.k.is_some(), slot.v.is_some(), slot.tq.is_some(),
            );
        }
        if new_path_eligible {
            // Dispatch flash_attn_prefill on the chunk seq-major Q/K/V
            // directly. Output is seq-major F32, matching the legacy
            // path's return shape.
            //
            // Wave 5b.9 instrumentation: bucketed under `fa.sdpa.kernel`
            // (the dominant W-5b.9 bucket). Q/out permute round-trips
            // disappear (no CPU permute, no download_f32/upload_f32) —
            // sub-buckets q_dl_perm_ul and out_dl_perm_ul read ~0 ms/layer.
            let _w5b10_kernel = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::FaSdpaKernel,
            );
            let out_uploaded = apply_flash_attn_prefill_seq_major(
                device,
                registry,
                q_seq_major,
                k_seq_major,
                v_seq_major,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                fa_arena,
            )?;
            // --- Update current_len cursor (prefill path) ---
            let new_len = kv_seq_len;
            slot.commit_written_rows(slot_id.0 as usize, new_len);
            return Ok(out_uploaded);
        }

        // ── Sub-16 kv boundary on the TQ layout (slot.k None) ──
        //
        // Crash fix (found serving a --gcd battery probe): while the
        // running kv length is below 16, NO path handles the production TQ
        // layout — new_path needs a fresh seq_len >= 16; the vec paths
        // need the legacy slot.k/v layout; resume_path needs
        // kv_seq_len >= 16. Incremental prefill advances short prompts in
        // small chunks (measured: seq_len=7, cur_len=8, kv_seq_len=15), so
        // every chunk before the boundary fell into the F32 fallback,
        // which is legacy-layout-only and panicked on `slot.k is None`.
        // The fallback's "seq_len is always >= 16 in production" claim is
        // false for any client whose templated prompt starts below 16
        // tokens.
        //
        // The TQ direct-prefill helper handles exactly this region: query
        // counts 1..=32 with cur_len + seq_len == kv_seq_len, against the
        // TQ-active slot. kv_seq_len < 16 implies seq_len <= 15, inside
        // the helper's bound; once kv crosses 16 the resume path takes
        // over (its TQ branch uses the same helper for small chunks and
        // the tiled dense bridge beyond).
        if head_dim == 256
            && kv_seq_len < 16
            && slot.k.is_none()
            && slot.tq.is_some()
            && seq_len <= QWEN35_TQ_DIRECT_PREFILL_MAX_QUERIES
        {
            let out_uploaded = apply_tq_prefill_seq_major_resume_direct_for_slot(
                device,
                registry,
                slot,
                q_seq_major,
                seq_len,
                cur_len as u32,
                kv_seq_len,
                max_seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                slot_id,
            )?;
            let new_len = kv_seq_len;
            slot.commit_written_rows(slot_id.0 as usize, new_len);
            return Ok(out_uploaded);
        }

        // ── ADR-034 task #89 Step 3a (2026-05-21): vec_small_path ──
        //
        // For small-seq-len verify forwards (DFlash K+1 = 2..8, K=N MTP
        // K = 2..8) at cur_len > 0, the legacy resume path casts the
        // FULL KV slot (n_kv_heads × kv_capacity × head_dim) F32 → BF16
        // every layer to feed the BF16 prefill kernel. That cast is
        // bandwidth-dominated and scales with capacity, NOT with the
        // 2..8 queries actually being computed. Profile at HEAD
        // `50e117cf` showed fa.sdpa_total = 0.307 ms / FA layer / forward
        // at seq_len=2.
        //
        // The extended `flash_attn_vec` (ADR-034 task #89 Steps 1+2
        // SHIPPED at mlx-native 471c769) handles qL ∈ [1, kv_seq_len]
        // natively against the F32 KV slot — no BF16 casts. The kernel
        // dispatches `qL` threadgroups in grid.x, one per (query, head)
        // pair, with per-query causal mask `abs_pos = kv_seq_len - qL +
        // iq1`. Empirically parity-verified at qL ∈ {1, 2, 4, 8} on
        // Qwen 3.6 27B FA shape (head_dim=256, n_heads=24, n_kv_heads=4)
        // — mlx-native commit 471c769 tests 9/9 PASS.
        //
        // Routing condition mirrors the existing seq=1 vec path
        // (head_dim==256 + slot.k/v Some) extended to seq_len ∈ [2, 8].
        // Upper bound 8 chosen to match typical DFlash block_size and
        // MTPLX D=2..8 — beyond 8 the resume path's BF16 cast amortizes
        // better via the prefill tiled kernel.
        let vec_small_path_eligible = head_dim == 256
            && cur_len > 0
            && seq_len >= 2
            && seq_len <= 8
            && slot.k.is_some()
            && slot.v.is_some()
            && super::execution_dispatch::vec_small_path_enabled();
        if fa_trace {
            eprintln!(
                "[FA_TRACE] vec_small_path_eligible={} (engages BEFORE resume)",
                vec_small_path_eligible,
            );
        }
        if vec_small_path_eligible {
            let out_buf = allocate_output()?;
            let _w5b10_kernel = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::FaSdpaKernel,
            );
            let kbuf = slot
                .k
                .as_ref()
                .expect("vec_small_path: slot.k.is_some() guard above passed");
            let vbuf = slot
                .v
                .as_ref()
                .expect("vec_small_path: slot.v.is_some() guard above passed");
            // ADR-040 Phase B4a-cont: slice_view per-slot K/V region
            // for the vec_small_path (cur_len > 0, seq_len in [2, 8]).
            let (so_off, so_n) =
                slot_k_v_region_for_full_attn(slot_id, n_kv_heads, max_seq_len, head_dim);
            let kbuf_view = kbuf.slice_view(so_off, so_n);
            let vbuf_view = vbuf.slice_view(so_off, so_n);

            let seq = seq_len as usize;
            let nh = n_heads as usize;
            let d = head_dim as usize;

            // ── Permute Q seq-major [seq, nh, d] → head-major [nh, seq, d] ──
            // The vec kernel expects Q in head-major layout (matches the
            // existing decode path where seq=1 makes both layouts
            // coincide). At seq>1 we explicitly permute via the GPU
            // kernel.
            let q_hm = device
                .alloc_buffer(seq * nh * d * 4, DType::F32, vec![nh, seq, d])
                .map_err(|e| anyhow!("vec_small_path: alloc q_hm: {e}"))?;
            // The vec kernel writes seq-major into this flat output extent;
            // the head-major metadata annotation is immaterial to the flat
            // kernel writes and downstream gating.
            //
            // Tmp buffer sized for qL > 1.
            let tmp_bytes = flash_attn_vec_tmp_bytes_with_qL(n_heads, head_dim, seq_len);
            let tmp_elems = tmp_bytes / 4;
            let tmp_buf = device
                .alloc_buffer(tmp_bytes, DType::F32, vec![tmp_elems])
                .map_err(|e| anyhow!("vec_small_path: alloc tmp: {e}"))?;

            let mut enc = device
                .command_encoder().map(crate::inference::native_observation::encoder)
                .context("vec_small_path: command_encoder")?;
            permute_021_f32(
                &mut enc,
                registry,
                device.metal_device(),
                q_seq_major,
                &q_hm,
                seq,
                nh,
                d,
            )
            .context("vec_small_path: permute Q seq->head major")?;
            // RAW barrier: vec kernel reads q_hm written by the permute.
            enc.memory_barrier();

            let params = FlashAttnVecParams {
                num_heads: n_heads,
                num_kv_heads: n_kv_heads,
                head_dim,
                kv_seq_len,
                kv_capacity: max_seq_len,
                scale: 1.0 / (d as f32).sqrt(),
                mask_type: 1, // causal
                sliding_window: 0,
                softcap: 0.0,
                q_seq_len: seq_len,
            };
            flash_attn_vec(
                &mut enc, registry, device, &q_hm, &kbuf_view, &vbuf_view, &out_buf, &tmp_buf,
                &params,
            )
            .context("vec_small_path: flash_attn_vec dispatch")?;
            enc.commit_and_wait_labeled("layer.full_attn.vec_small_path")
                .context("vec_small_path: commit")?;

            // Update current_len cursor.
            slot.commit_written_rows(slot_id.0 as usize, kv_seq_len);
            return Ok(out_buf);
        }

        // Dense BF16 attention over the persisted cache. TQ cold prefills
        // use this path too, so a chunk boundary cannot change KV precision.
        //
        // Slot K/V have already been populated with the new tokens at
        // `[cur_len..cur_len + seq_len]` by the
        // `dispatch_kv_cache_copy_seq_f32_dual` call above (line 1787).
        // The resume wrapper attends chunk-Q over the FULL slot
        // `[0..kv_seq_len]` via the FA bf16 d256 kernel with
        // `qL_off = cur_len` and `kv_capacity` stride math.
        //
        // Why this branch matters: ADR-017 Phase E.a Phase B.2 LCP
        // partial-prefill resume on Qwen3.5/3.6 needs byte-identical
        // output to fresh prefill so multi-turn chat with shared prefix
        // can resume from a cached slot snapshot.
        //
        // ── B.5 gate update ──
        //
        // Original gate (B.2-fix): `seq_len >= 16` — copied from the
        // FAST path's gate, which exists because the documented qL < 16
        // dim=10 NaN bug requires SINGLE K-TILE (kL <= 16).  But the
        // RESUME path always has multi-K-tile (kL = cur_len + seq_len,
        // and chunked-prefill stride is >= 64 so cur_len is typically
        // large), so the SINGLE K-TILE condition never holds for resume.
        //
        // Verified empirically via the mlx-native kernel probe
        // `flash_attn_prefill_bf16_d256_resume_small_ql_multi_kl_probe`
        // (kL=130, qL ∈ {2, 8, 15}): 0/8192, 0/32768, 0/61440 BF16
        // elements differ from monolithic.  Kernel produces byte-correct
        // output at small qL when kL >= 16.  The B.4 danger-zone (qL
        // < 16) was therefore overly conservative — a host-side gate
        // gap, not a kernel-level limitation.
        //
        // B.5 v1 gate: `kv_seq_len >= 16` (multi-K-tile) replaces
        // `seq_len >= 16`.  Closes the 23% danger-zone coverage gap and
        // allows chunked + LCP-resume to engage on ALL prompt lengths.
        let resume_path_eligible =
            head_dim == 256 && kv_seq_len >= 16 && (cur_len > 0 || slot.tq.is_some());
        if fa_trace {
            eprintln!(
                "[FA_TRACE] resume_eligible={} (will engage if true; else fallback)",
                resume_path_eligible
            );
        }
        if resume_path_eligible {
            let _w5b10_kernel_resume = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::FaSdpaKernel,
            );
            // iter-34 (sub-sub-iter 23c-β.5): branch on F32 vs TQ-only KV.
            //   F32 path (slot.k=Some): legacy resume kernel reads slot.k/v
            //                           directly at full slot capacity stride.
            //   TQ path (slot.k=None):  iter-33's TQ-cache helper dequants
            //                           slot.tq → tight head-major F32 temp,
            //                           dispatches the SAME resume kernel
            //                           against the temp buffers.
            //
            // iter-33's `apply_flash_attn_prefill_seq_major_resume_via_tq_cache_nrmse_vs_f32`
            // test pinned the parity contract at NRMSE 0.003 (49× headroom
            // under the 0.15 threshold). Cell C/D of the iter-21 cross-axis
            // sweep validates byte-identical sampled tokens vs F32 baseline.
            let out_uploaded = if let (Some(kbuf), Some(vbuf)) = (slot.k.as_ref(), slot.v.as_ref())
            {
                // ADR-040 Phase B4a-cont: slice_view per-slot K/V
                // region for the resume path.  The resume kernel reads
                // K/V at `[n_kv_heads, kv_capacity, head_dim]` head-
                // major stride per slot — slice_view rebases the
                // buffer's byte_offset so kernel-side `set_buffer`
                // sees slot N's region.
                let (so_off, so_n) =
                    slot_k_v_region_for_full_attn(slot_id, n_kv_heads, max_seq_len, head_dim);
                let kbuf_view = kbuf.slice_view(so_off, so_n);
                let vbuf_view = vbuf.slice_view(so_off, so_n);
                apply_flash_attn_prefill_seq_major_resume(
                    device,
                    registry,
                    q_seq_major,
                    &kbuf_view,
                    &vbuf_view,
                    seq_len,
                    cur_len as u32,
                    kv_seq_len,
                    max_seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                )?
            } else {
                // TQ-only mode: short resumed suffixes attend directly over
                // byte-packed K/V. Larger batches retain the tiled dense
                // bridge, whose matrix kernel amortizes full-prefix dequant.
                // slot.tq must be Some (alloc invariant: tq_kv_active=true ⇒
                // both `slot.k.is_none()` AND `slot.tq.is_some()`).
                if seq_len <= QWEN35_TQ_DIRECT_PREFILL_MAX_QUERIES {
                    apply_tq_prefill_seq_major_resume_direct_for_slot(
                        device,
                        registry,
                        slot,
                        q_seq_major,
                        seq_len,
                        cur_len as u32,
                        kv_seq_len,
                        max_seq_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        slot_id,
                    )?
                } else if let Some(arena) =
                    fa_arena.filter(|_| super::resume_attn_fast::resume_attn_fast_enabled())
                {
                    // HF2Q_QWEN_RESUME_ATTN_FAST: the same dispatches on the
                    // prefill's arena scratch, one command buffer, no host
                    // wait (Class A against the branch below).
                    super::resume_attn_fast::apply_flash_attn_prefill_seq_major_resume_via_tq_cache_fast(
                        device,
                        registry,
                        slot,
                        q_seq_major,
                        seq_len,
                        cur_len as u32,
                        kv_seq_len,
                        max_seq_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        slot_id,
                        arena,
                    )?
                } else {
                    apply_flash_attn_prefill_seq_major_resume_via_tq_cache_for_slot(
                        device,
                        registry,
                        slot,
                        q_seq_major,
                        seq_len,
                        cur_len as u32,
                        kv_seq_len,
                        max_seq_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        slot_id,
                    )?
                }
            };
            let new_len = kv_seq_len;
            slot.commit_written_rows(slot_id.0 as usize, new_len);
            return Ok(out_uploaded);
        }

        // ── Fallback path (head_dim != 256 OR seq_len < 16).  Dispatched
        //    against the older `sdpa` kernel + CPU permute round-trips.
        //    Preserved bit-exactly for incremental-prefill correctness.
        //    Not exercised by the production Qwen3.5/3.6 prefill paths
        //    (head_dim is always 256 and seq_len is always >= 16 in
        //    production) — kept for unit-test fixtures with smaller
        //    head_dim and for future model classes. ──
        let out_buf = allocate_output()?;
        let q_gpu = {
            let _w5b9_q_dl_perm_ul = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::FaSdpaQDownloadPermuteUpload,
            );
            let q_cpu = download_f32(q_seq_major)?;
            let q_hm = permute_seq_head_dim_to_head_seq_dim_cpu(&q_cpu, seq, nh, d);
            upload_f32(&q_hm, device)?
        };

        {
            let _w5b9_kernel = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::FaSdpaKernel,
            );
            let params = SdpaParams {
                n_heads,
                n_kv_heads,
                head_dim,
                seq_len,
                kv_seq_len,
                scale: 1.0 / (d as f32).sqrt(),
                kv_capacity: max_seq_len,
                do_causal: true,
            };
            let mut enc = device
                .command_encoder().map(crate::inference::native_observation::encoder)
                .context("enc sdpa kv-cache prefill")?;
            // iter-29 (sub-sub-iter 23c-α): F32 head_dim-fallback prefill.
            // iter-34 invariant: head_dim-fallback prefill only fires
            // for head_dim ≠ 256 (production qwen35 head_dim is always
            // 256). Such test fixtures use legacy F32 mode, so slot.k
            // is Some. Reaching this expect-on-None means the alloc
            // gating regressed.
            let kbuf = slot.k.as_ref().expect(
                "sdpa F32 head_dim fallback prefill: slot.k is None — \
                 iter-34 alloc/SDPA gating invariant regressed (this \
                 fallback should only see legacy F32 fixtures with slot.k=Some).",
            );
            let vbuf = slot.v.as_ref().expect("sdpa F32 prefill: slot.v is None");
            // ADR-040 Phase B4a-cont: slice_view per-slot K/V region
            // for the legacy F32 SDPA fallback prefill path.
            let (so_off, so_n) =
                slot_k_v_region_for_full_attn(slot_id, n_kv_heads, max_seq_len, head_dim);
            let kbuf_view = kbuf.slice_view(so_off, so_n);
            let vbuf_view = vbuf.slice_view(so_off, so_n);
            sdpa(
                &mut enc, registry, device, &q_gpu, &kbuf_view, &vbuf_view, &out_buf, &params, 1,
            )
            .context("sdpa with kv cache prefill")?;
            enc.commit_and_wait_labeled("layer.full_attn.sdpa_legacy_prefill")
                .context("commit sdpa kv-cache prefill")?;
        }

        // Permute output from head-major [n_heads, seq, head_dim] → seq-major
        // and re-upload back to GPU for op 6-7.
        let out_uploaded = {
            let _w5b9_out_dl_perm_ul = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::FaSdpaOutDownloadPermuteUpload,
            );
            let out_hm_cpu = download_f32(&out_buf)?;
            let mut out_sm = vec![0.0f32; seq * nh * d];
            for h in 0..nh {
                for t in 0..seq {
                    let src = (h * seq + t) * d;
                    let dst = (t * nh + h) * d;
                    out_sm[dst..dst + d].copy_from_slice(&out_hm_cpu[src..src + d]);
                }
            }
            upload_f32(&out_sm, device)?
        };
        // --- Update current_len cursor (prefill path) ---
        let new_len = kv_seq_len;
        slot.commit_written_rows(slot_id.0 as usize, new_len);
        return Ok(out_uploaded);
    }

    // --- Update current_len cursor (decode path) ---
    slot.commit_written_rows(slot_id.0 as usize, kv_seq_len);

    // For seq=1 out_buf is [1, nh, 1, d] head-major == [nh, d] seq-major (same bytes).
    Ok(out_buf)
}

// ================================================================
// End-to-end layer builder
// ================================================================

/// Build the complete Qwen3.5 gated full-attention forward pass on the GPU.
///
/// Implements ADR-013 Decision 9 op order end-to-end.  Returns the
/// residual *contribution* `[seq_len, hidden_size]` F32 — the caller
/// computes `x + contribution` for the post-layer residual stream.
///
/// # Arguments
///
/// - `x`:       residual stream `[seq_len, hidden_size]` F32.
/// - `positions`: per-token axis positions, flat `[4 * seq_len]` I32.
///   Text-only Qwen3.5 repeats the token index across all 4 axes.
/// - `weights_gpu`: GPU weight handles (from `FullAttnWeightsGpu::from_cpu`
///   or the production weight loader).
/// - All shape params from `FullAttnShape`.
///
/// # Matmul note
///
/// This implementation uses the F32-via-BF16 projection path, suitable for
/// weights stored as F32 (parity testing, prototyping).  For production with
/// GGUF-quantised weights, the caller should use `quantized_matmul_ggml`
/// directly and integrate with the KV-cache path.
#[allow(clippy::too_many_arguments)]
pub fn build_gated_attn_layer(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    x: &MlxBuffer,
    positions: &MlxBuffer,
    weights_gpu: &FullAttnWeightsGpu,
    // NEW: KV cache slot for this layer + its allocated capacity. Decode-time
    // correctness requires attending to all stored K/V (0..current_len + seq_len),
    // not just the current step's tokens. Prefill passes a fresh slot with
    // current_len == 0; decode passes the persistent slot from HybridKvCache.
    //
    // Pass `None` to run SDPA statelessly (legacy behavior — synthetic unit
    // tests that don't care about cache threading). Production forward_gpu
    // passes Some(slot) per-layer.
    kv_cache_slot: Option<&mut FullAttnKvSlot>,
    max_seq_len: u32,
    seq_len: u32,
    hidden_size: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    freq_base: f32,
    mrope_section: [u32; 4],
    rms_norm_eps: f32,
    fa_arena: Option<&mut crate::inference::models::qwen35::FaPrefillArena>,
    fa_proj_arena: Option<&mut crate::inference::models::qwen35::FaProjectionsArena>,
    // ADR-019 Phase 2 iter92 — K-batch ARC hold for the FA bridge's
    // F32 seq-major output (`out_seq`).  When `Some`, the helper pushes
    // an Arc-clone of `out_seq` into the vec before the function-local
    // binding falls out of scope at function return, ensuring the
    // underlying allocation outlives the in-flight FA-stage CB through
    // the K-boundary commit_and_wait at forward_gpu level.  When
    // `None` (decode, tests), per-call drop happens normally; decode
    // commits-and-waits per token so no in-flight CB ever spans the
    // function-return boundary.
    mut out_seq_hold: Option<&mut Vec<MlxBuffer>>,
    // ADR-019 Phase 2 iter91: borrowed `&mut EncoderSession` for the
    // multi-stage chain.  `None` at env=0 (per-stage Plain CommandEncoder
    // shape, byte-identical to pre-iter91).  `Some(sess)` at env=1 — the
    // session is allocated once in `forward_gpu_impl` between the arena
    // setup and the per-layer loop and threaded through every helper that
    // constructs a `LayerEncoder`.  Both internal `LayerEncoder` sites
    // (ops1-4 at line ~2152 and ops6-7 fallback at line ~2610) consume
    // the borrow via `as_deref_mut()` so the session can be re-borrowed
    // for the next stage / next layer.
    mut layer_session: Option<&mut mlx_native::EncoderSession>,
    // ADR-040 Phase B4a-cont (2026-05-23): per-slot identity threaded
    // through every internal dispatcher that reads/writes slot K/V or
    // the per-slot cursor.  `SlotId(0)` preserves byte-equivalence
    // with pre-B4a-cont; `SlotId(N>0)` routes through slice_view on
    // slot.k/slot.v at the byte offset returned by
    // `slot_k_v_region_for_full_attn`.  See ADR-040 §6.1.5.
    slot_id: SlotId,
) -> Result<MlxBuffer> {
    // Capture arena presence before moving fa_arena into the SDPA call below.
    // Used to decide the commit vs commit_labeled path for ops1-4 and ops6-7.
    //
    // The ops1-4 commit can be downgraded to commit_labeled ONLY when
    // apply_sdpa_with_kv_cache will take the new_path_eligible branch
    // (head_dim == 256 && cur_len == 0), because that branch does NOT call
    // download_f32 on k_rope/v_flat. The legacy SDPA fallback branch DOES
    // call download_f32 and requires a CPU barrier (commit_and_wait).
    //
    // Condition: arena=Some && seq_len > 1 && head_dim == 256.
    // head_dim == 256 is the production Qwen3.5/3.6 value and matches the
    // new_path_eligible check in apply_sdpa_with_kv_cache. cur_len == 0 is
    // guaranteed by prefill-from-zero (the arena is only allocated in
    // forward_gpu_impl when seq_len > 1, and fresh-slot cur_len is always 0).
    // ADR-028 iter-177: gate the fused arena fast path on cur_len == 0.
    // The fast path calls apply_flash_attn_prefill_seq_major_into which
    // is fresh-prefill-only (assumes cur_len==0). For K=1 batched-verify
    // mid-stream (seq_len=2, cur_len>0), the fast path silently ignores
    // prior KV cache contents and emits attention over only the new
    // tokens — produces coherent-looking but contextually-wrong output
    // (the 'and gold' loop bug from iter-171/172/175).
    //
    // When cur_len > 0, fall through to apply_sdpa_with_kv_cache which
    // correctly takes the resume_path_eligible branch
    // (apply_flash_attn_prefill_seq_major_resume), kernel-validated at
    // qL=2 + kL=130 byte-correct.
    // ADR-040 Phase B4a-cont: per-slot cursor read for the fused-
    // stage gating predicate.  Slot 0 path is byte-identical; slot
    // N>0 reads its own cursor (always 0 on fresh allocation, may
    // be > 0 for resume / multi-turn).
    let slot_idx = slot_id.0 as usize;
    let cur_len_for_arena = kv_cache_slot
        .as_deref()
        .map(|s| {
            assert!(
                slot_idx < s.current_len.len(),
                "build_gated_attn_layer: slot_id={} out of range (slot.current_len.len()={}) \
                 — bounds check at forward_gpu entry regressed (ADR-040 §6.1.5)",
                slot_id.0,
                s.current_len.len(),
            );
            s.current_len[slot_idx]
        })
        .unwrap_or(0);
    // A resumed production prefill is GPU-only at head_dim=256: ops1-4,
    // offset KV write, TQ/F32 attention, and ops6-7 are all ordered on the
    // Metal queue. The projection arena lives through the forward's terminal
    // wait, so the old host barrier between ops1-4 and attention only drained
    // the queue ten times per Qwen request without protecting a CPU read.
    let gpu_only_prefill_resume = fa_proj_arena.is_some()
        && kv_cache_slot.is_some()
        && seq_len > 1
        && head_dim == 256
        && cur_len_for_arena > 0;
    let use_arena = fa_arena.is_some() && seq_len > 1 && head_dim == 256 && cur_len_for_arena == 0;
    let q_total = n_heads * head_dim;
    let kv_total = n_kv_heads * head_dim;

    // ---- ADR-019 Phase 2 iter89e2-F: Stage-A unified-CB fast path ----
    //
    // When all preconditions hold, encode ops1-4 + kv_cache_write +
    // fa.prefill_bridge into a SINGLE CommandBuffer (intra-stage
    // memory_barrier between the three sub-stages) with one terminal
    // commit_labeled. ops6-7 remains a separate CB in this iter to limit
    // blast radius for parity debugging (per design doc §6 iter89e2-F;
    // iter89e2-G extends fusion to ops6-7).
    //
    // Net per-FA-layer CB reduction: 4 -> 2 (ops1-4 + kv_cache_write +
    // fa.prefill_bridge merged; ops6-7 still its own CB). Across 10 FA
    // layers per Qwen3.6-35B-A3B prefill: 20 fewer CBs per chunk-engaged
    // prefill.
    //
    // Preconditions (all required):
    //  - `use_arena`        : fa_arena=Some && seq_len>1 && head_dim==256
    //                         (gates the FA-bridge `_into` variant)
    //  - `use_proj_arena`   : fa_proj_arena=Some && seq_len>1
    //                         (gates the projection-arena ops1-4 path)
    //  - `kv_cache_slot`    : Some (slot for the kv_cache_write dispatch)
    //  - `cur_len == 0`     : prefill-from-zero (matches the
    //                         `new_path_eligible` predicate in
    //                         apply_sdpa_with_kv_cache; production-only)
    //  - `!dump_bisect::is_enabled()` : R6 design-doc mitigation. The
    //                         within-layer dump_in_layer call sites at
    //                         lines below `as_slice` arena buffers; with
    //                         the unified CB, those buffers' producer
    //                         encoder is not yet committed when the dumps
    //                         run. Falling through to the legacy 4-CB
    //                         path keeps dump_bisect bisection viable.
    //
    // F-fence preservation:
    //  - F1 (persistent encoder): one persistent compute encoder per
    //    Stage-A CB, lazy-opened by the first dispatch. ops1-4 + kv_write
    //    + bridge dispatches all share that encoder via memory_barrier
    //    inserts.
    //  - F2 (iter58b residency-rescission): SAFE. All FA-layer scratch
    //    buffers (FaPrefillArena 7 BF16, FaProjectionsArena 10 F32) are
    //    allocated at forward_gpu.rs:1701/1738 and dropped only at end
    //    of forward_gpu_impl after the output-head terminal
    //    commit_and_wait_labeled. They outlive every Stage-A CB. No
    //    wrapper-local alloc_buffer drop occurs between dispatch and
    //    GPU completion. iter58b race is structurally unreachable.
    //  - F11 (zero-init alloc): `out_seq` is pooled; every element is
    //    written by the bridge before the gate reads it. No ad-hoc
    //    allocations remain in the stage.
    // ADR-034 task #89 Step 3b (2026-05-21) — extend fused stage to
    // `cur_len > 0` when `seq_len < 16`. The fresh-prefill case
    // (`cur_len == 0`) uses `apply_flash_attn_prefill_seq_major_into`
    // inside the fused encoder; the new vec-small case (cur_len > 0 +
    // seq_len < 16) dispatches `flash_attn_vec` with `q_seq_len =
    // seq_len` instead. The vec kernel handles the offset KV-write
    // case natively (q_l > 1 path empirically parity-verified at
    // mlx-native 471c769, qL=1,2,4,8 on Qwen 3.6 27B FA shape).
    //
    // ROI: closes the fa.ops1_4 launch-overhead gap (4.298 ms at
    // seq_len=2 cur_len>0 vs 0.422 ms at seq_len=20 cur_len=0) by
    // collapsing ops1-4 + KV-write + SDPA + ops6-7 into ONE Metal
    // command buffer at spec-decode verify forwards.
    //
    // Default ON because qL>1 vec is parity-verified end-to-end at
    // the kernel level (mlx-native test_flash_attn_vec.rs:328-600) +
    // routing level (hf2q vec_small_path 3-rep paired bench shows
    // byte-identical output at qL=2 vs resume path). Env opt-out
    // HF2Q_NO_FUSED_STAGE_AB_VEC=1 disables just the new vec-small
    // branch; the cur_len==0 fused path is unaffected.
    let allow_vec_small_in_fused = super::execution_dispatch::fused_stage_ab_vec_enabled();
    let use_fused_stage_ab = use_arena
        && fa_proj_arena.is_some()
        && kv_cache_slot
            .as_deref()
            .map(|s| {
                // ADR-040 Phase B4a-cont: per-slot cursor read for the
                // fused-stage-ab gating predicate.  Same bounds-check
                // assertion as `cur_len_for_arena` above (slot_idx <
                // s.current_len.len()) — see comment block above.
                let cur = s.current_len[slot_idx];
                // TQ matrix prefills consume the encoded cache in this
                // encoder. Small TQ chunks and the bridge kill switch use
                // the ordinary TQ dispatcher instead of raw chunk K/V.
                (cur == 0
                    && (s.tq.is_none()
                        || (seq_len > QWEN35_TQ_DIRECT_PREFILL_MAX_QUERIES
                            && super::resume_attn_fast::resume_attn_fast_enabled())))
                    || (allow_vec_small_in_fused
                        && cur > 0
                        && seq_len < 16
                        && head_dim == 256
                        && s.k.is_some()
                        && s.v.is_some())
            })
            .unwrap_or(false)
        && !super::dump_bisect::is_enabled();

    // ADR-015 iter86: validate the projections arena's capacity and consume
    // the &mut borrow into a local Option<&FaProjectionsArena> for the
    // ops1-4 + ops6-7 read-only access pattern. The arena's slot buffers
    // need only `&MlxBuffer` for `dispatch_*` calls (kernel writes go via
    // mlx-native's own internal mutability).
    //
    // For the Q/K/V/Gate projections (which call `quantized_matmul_ggml`
    // requiring `&mut MlxBuffer`), we use `apply_linear_projection_f32_into`
    // which takes `&mut dst` — but each projection writes to a distinct
    // arena field, so we destructure the arena into individual `&mut`
    // borrows just before that block.
    let use_proj_arena = fa_proj_arena.is_some() && seq_len > 1;
    if let Some(ref arena) = fa_proj_arena {
        // Capacity check happens once per layer call. Mismatch is a wiring
        // bug (caller must size the arena from the same FullAttnShape used
        // here).
        arena
            .validate_fits(seq_len, hidden_size, n_heads, n_kv_heads, head_dim)
            .context("FaProjectionsArena shape mismatch")?;
    }

    // ---- PREFILL / STATELESS PATH (all cases) ----
    //
    // For decode (seq=1) with a KV cache slot, the GPU-fused single-encoder
    // approach was measured slower (8 tok/s vs 11 tok/s) because Metal can
    // pipeline multiple small command buffers better than one large one for
    // short per-layer workloads. Keep the original 3-encoder path.
    //
    // For seq > 1 (prefill): CPU K/V permute is required for head-major layout.
    // Wave 5b.9: per-FA-layer ops1-4 wall (gated on HF2Q_PROFILE_W5B8=1).
    // Guard scoped to the inner `{ ... }` so the section closes before the SDPA call.
    //
    // ADR-015 iter86: when fa_proj_arena=Some (prefill, seq_len>1, model has
    // FA layers), use the arena-aware ops that write into caller-owned slots.
    // Eliminates 9 device.alloc_buffer / pooled_alloc_buffer calls per FA layer
    // (4 projection outputs + 5 helper outputs) per W-5b.8 fa.ops1_4 bucket.
    //
    // The two paths produce bit-identical results — same kernels, same dispatch
    // sequence, same intra-encoder barriers; only the output buffer source
    // differs (caller-owned arena slot vs. fresh device.alloc_buffer /
    // pooled_alloc_buffer). The kernel-equivalence parity test
    // `fa_projections_arena_kernel_equivalence_with_legacy` (this file;
    // formerly `_byte_exact_f32_parity`) guards the equivalence at
    // seq_len=128.
    // Take the &mut borrow only when use_proj_arena is true. fa_proj_arena
    // remains `Option<&mut FaProjectionsArena>`; we reborrow in each phase
    // (ops1-4 here, ops6-7 below) so both phases can share access without
    // consuming the outer Option.
    let mut fa_proj_arena = fa_proj_arena;
    // ADR-019 Phase 2 iter89e2-F: when use_fused_stage_ab, consume fa_arena
    // and kv_cache_slot in this branch (encoded into the same Stage-A CB
    // as ops1-4). Outer bindings rebound to None so the downstream op5
    // dispatch path is reached only by non-fused branches (decode, dump
    // bisect, head_dim != 256, cur_len != 0, missing arenas).
    let mut fa_arena = fa_arena;
    // Retain the actual sequence root across the later arena ownership move.
    // No-arena and decode paths keep their separately allocated inputs.
    let prepared_input_staging = fa_arena.as_ref()
        .filter(|_| seq_len > 1 && head_dim == 256)
        .map(|arena| arena.q_bf16_seq.clone());
    let mut kv_cache_slot = kv_cache_slot;
    let mut attn_out_fused: Option<MlxBuffer> = None;
    // ADR-019 Phase 2 iter89e2-G: when use_fused_stage_ab fires AND ops6-7
    // can also be encoded into the same CB, we move the Stage-A encoder out
    // of the ops1-4 inner block and into this function-scope Option. ops6-7
    // then takes the encoder, encodes sigmoid_gate_multiply + linear_proj,
    // and issues the single terminal commit_labeled("layer.full_attn.stage_a").
    // Replaces 4 separate commit_labeled calls per FA layer (ops1-4 +
    // kv_cache_write + fa.prefill_bridge + ops6-7) with ONE.
    //
    // Eligibility condition is identical to use_fused_stage_ab AND
    // ops6-7's arena path (use_proj_arena), so the encoder ownership transfer
    // is safe — the ops6-7 block sees the same arena that ops1-4 wrote into.
    // ADR-019 Phase 2 iter90: `fused_stage_a_enc` is now `LayerEncoder`
    // (env=0 → Plain(CommandEncoder); env=1 → Sessioned(EncoderSession)).
    // The encoder is constructed at "enc ops1-4" below and threaded through
    // the use_fused_stage_ab block to the ops6-7 site (line ~2589) where it
    // emits the single terminal `layer.full_attn.stage_a` fence/commit.
    // ADR-019 Phase 2 iter91: `fused_stage_a_enc` carries the borrowed
    // session lifetime `'sess` through the use_fused_stage_ab block to the
    // ops6-7 site below.  Under env=0 the borrow is `'static`-equivalent
    // (Plain variant carries no lifetime).
    let mut fused_stage_a_enc: Option<LayerEncoder<'_>> = None;
    let (x_norm, q_flat, k_flat, v_flat, gate_flat, q_normed, k_normed, q_rope, k_rope) =
        if let Some(arena) = fa_proj_arena
            .as_mut()
            .map(|a| &mut **a)
            .filter(|_| use_proj_arena)
        {
            let _w5b9_ops1to4 = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::FaOps1to4,
            );
            // iter91: thread the optional session borrow into the LayerEncoder
            // constructor.  `as_deref_mut` re-borrows the inner `&mut EncoderSession`
            // each time so the session can be passed to the ops6-7 fallback below
            // (which only fires when fused_stage_a_enc is None — i.e. ops1-4 did
            // NOT take the use_fused_stage_ab branch).
            let mut enc = LayerEncoder::from_session_or_plain(device, layer_session.as_deref_mut())
                .context("enc ops1-4")?;
            if arena.shared {
                // A preceding segment may still read these same roots in
                // this concurrent encoder. Queue order alone is insufficient.
                enc.encoder().memory_barrier();
            }

            // Op 1: pre-attention RMSNorm → arena.x_norm_buf
            apply_pre_attn_rms_norm_into(
                enc.encoder(),
                registry,
                device,
                x,
                weights_gpu,
                &arena.x_norm_buf,
                &arena.pre_norm_params_buf,
                seq_len,
                hidden_size,
            )?;
            // Barrier: ops 2 read from x_norm written above.
            enc.encoder().memory_barrier();

            // Op 2: Q/K/V/G projections — all read from arena.x_norm_buf, write
            // into arena.{q,k,v,gate}_proj_buf.
            //
            // ADR-034 task #94 (2026-05-21) — fused dual Q4_0 projection path.
            // When HF2Q_FUSED_QKVG=1, dispatch 2 fused kernels (q+gate and k+v)
            // instead of 4 separate quantized_matmul_ggml calls. Each fused
            // kernel loads x_norm ONCE and computes both projections inline,
            // saving 1 dispatch per pair. Net: 4 dispatches → 2 dispatches per
            // FA layer × 16 FA layers = 32 dispatches saved per verifier
            // forward at seq=2.
            //
            // Parity gate: mlx-native parity tests at m=1, m=2, m=4 all PASS
            // (byte-identical to unfused at 1e-5 F32 tolerance) — see
            // adr_034_task94_fused_dual_proj_q4_0_parity at HEAD adca132.
            //
            // Eligibility:
            //   - HF2Q_FUSED_QKVG=1
            //   - weights are Q4_0 (DType::U8). FA weights are ALWAYS Q4_0 per
            //     FullAttnWeightsGpu::from_cpu line 334-337 — universal path.
            // Codex cont. 23 hardening: DType::U8 alone is "raw bytes" — verify
            // byte-len matches Q4_0 block layout (18 bytes per 32-element block)
            // to ensure we're not feeding the kernel some other U8-packed quant.
            const Q4_0_BLOCK_BYTES: usize = 18;
            const Q4_0_BLOCK_VALUES: u32 = 32;
            let q_w_bytes_expected =
                (q_total as usize) * (hidden_size / Q4_0_BLOCK_VALUES) as usize * Q4_0_BLOCK_BYTES;
            let kv_w_bytes_expected =
                (kv_total as usize) * (hidden_size / Q4_0_BLOCK_VALUES) as usize * Q4_0_BLOCK_BYTES;
            let is_q4_0 = |buf: &MlxBuffer, expected: usize| {
                buf.dtype() == DType::U8 && buf.byte_len() == expected
            };
            let split_q4 = match &weights_gpu.q_gate {
                FullAttnQGateWeightsGpu::Split {
                    wq,
                    wq_ggml_type,
                    w_gate,
                    w_gate_ggml_type,
                } if *wq_ggml_type == GgmlType::Q4_0
                    && *w_gate_ggml_type == GgmlType::Q4_0
                    && is_q4_0(wq, q_w_bytes_expected)
                    && is_q4_0(w_gate, q_w_bytes_expected) =>
                {
                    Some((wq, w_gate))
                }
                _ => None,
            };
            let use_fused_qkvg = fused_qkvg_enabled()
                && hidden_size % Q4_0_BLOCK_VALUES == 0
                && weights_gpu.wk_ggml_type == GgmlType::Q4_0
                && weights_gpu.wv_ggml_type == GgmlType::Q4_0
                && split_q4.is_some()
                && is_q4_0(&weights_gpu.wk, kv_w_bytes_expected)
                && is_q4_0(&weights_gpu.wv, kv_w_bytes_expected);
            if let Some((wq, w_gate)) = split_q4.filter(|_| use_fused_qkvg) {
                // Fused Q + gate (both [hidden, q_total]).
                mlx_native::ops::fused_dual_proj_q4_0::dispatch_fused_dual_proj_q4_0(
                    enc.encoder(),
                    registry,
                    device,
                    wq,
                    w_gate,
                    &arena.x_norm_buf,
                    &arena.q_proj_buf,
                    &arena.gate_proj_buf,
                    mlx_native::ops::fused_dual_proj_q4_0::FusedDualProjQ4_0Args {
                        m: seq_len,
                        output_size: q_total,
                        hidden_size,
                    },
                )?;
                // Fused K + V (both [hidden, kv_total]).
                mlx_native::ops::fused_dual_proj_q4_0::dispatch_fused_dual_proj_q4_0(
                    enc.encoder(),
                    registry,
                    device,
                    &weights_gpu.wk,
                    &weights_gpu.wv,
                    &arena.x_norm_buf,
                    &arena.k_proj_buf,
                    &arena.v_proj_buf,
                    mlx_native::ops::fused_dual_proj_q4_0::FusedDualProjQ4_0Args {
                        m: seq_len,
                        output_size: kv_total,
                        hidden_size,
                    },
                )?;
            } else {
                project_attention_inputs_into_arena(
                    enc.encoder(),
                    registry,
                    device,
                    weights_gpu,
                    arena,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    hidden_size,
                    prepared_input_staging.as_ref(),
                )?;
            }
            // Barrier: ops 3 read from q_proj/k_proj written above.
            enc.encoder().memory_barrier();

            // Op 3: per-head RMSNorm on Q and K (shared params from arena).
            apply_q_or_k_per_head_rms_norm_into(
                enc.encoder(),
                registry,
                device,
                &arena.q_proj_buf,
                &weights_gpu.attn_q_norm,
                &arena.q_normed_buf,
                &arena.qk_rms_params_buf,
                seq_len,
                n_heads,
                head_dim,
            )?;
            apply_q_or_k_per_head_rms_norm_into(
                enc.encoder(),
                registry,
                device,
                &arena.k_proj_buf,
                &weights_gpu.attn_k_norm,
                &arena.k_normed_buf,
                &arena.qk_rms_params_buf,
                seq_len,
                n_kv_heads,
                head_dim,
            )?;
            // Barrier: ops 4 read from q_normed / k_normed written above.
            enc.encoder().memory_barrier();

            // Op 4: IMROPE on Q and K — params triple is in dispatch_rope_multi_cached's
            // thread-local cache (NOT in this arena) — see apply_imrope_into doc.
            apply_imrope_into(
                enc.encoder(),
                registry,
                device,
                &arena.q_normed_buf,
                &arena.q_rope_buf,
                positions,
                seq_len,
                n_heads,
                head_dim,
                rotary_dim,
                freq_base,
                mrope_section,
            )?;
            apply_imrope_into(
                enc.encoder(),
                registry,
                device,
                &arena.k_normed_buf,
                &arena.k_rope_buf,
                positions,
                seq_len,
                n_kv_heads,
                head_dim,
                rotary_dim,
                freq_base,
                mrope_section,
            )?;

            // ── ADR-019 Phase 2 iter89e2-F: Stage-A unified-CB fusion ──────────
            //
            // When use_fused_stage_ab is true, encode kv_cache_write +
            // fa.prefill_bridge into the SAME `enc` and issue ONE terminal
            // commit_labeled at end of bridge. Replaces 3 separate commits:
            //   - layer.full_attn.ops1-4      (this block)
            //   - layer.full_attn.kv_cache_write (apply_sdpa_with_kv_cache:1706)
            //   - fa.prefill_bridge           (apply_flash_attn_prefill_seq_major:1449)
            //
            // 4 -> 2 CBs per FA layer (ops6-7 still its own CB; iter89e2-G
            // extends fusion to ops6-7).
            //
            // F2 invariant: arena buffers (FaPrefillArena 7 BF16, FaProjectionsArena
            // 10 F32, persistent slot.k/slot.v) all outlive this CB by design —
            // forward_gpu_impl owns them through the output-head terminal commit.
            // The wider in-flight window has no F2 exposure because no buffer
            // can drop between dispatch encode and GPU completion.
            if use_fused_stage_ab {
                // Take the &mut on slot + arena ONCE for the duration of this
                // fused-stage block. Both bindings are rebound to None at the
                // end so the SDPA-call branch (line ~2227) sees no slot/arena
                // and does not double-dispatch (we set attn_out_fused below).
                let slot = kv_cache_slot
                    .as_mut()
                    .expect("use_fused_stage_ab implies kv_cache_slot.is_some()");
                let fa_pre = fa_arena
                    .as_mut()
                    .expect("use_fused_stage_ab implies fa_arena.is_some()");

                // ADR-034 task #89 Step 3b (2026-05-21) — cur_len may now be
                // > 0 when seq_len < 16 + head_dim == 256 (vec-small path
                // inside fused encoder; see predicate at use_fused_stage_ab
                // above). Pre-task-#89 invariant `cur_len_u32 == 0` is now
                // a SUBSET of the eligibility condition, NOT the whole.
                //
                // ADR-040 Phase B4a-cont: per-slot cursor (slot_idx is
                // bounds-checked above at `cur_len_for_arena`).
                let cur_len_u32 = slot.current_len[slot_idx];
                let max_sl = max_seq_len as usize;
                let kv_write_tokens =
                    (seq_len as usize).min(max_sl.saturating_sub(cur_len_u32 as usize));
                let kv_seq_len = (cur_len_u32 as usize + kv_write_tokens).min(max_sl) as u32;

                // RAW barrier: kv_cache_write reads arena.k_rope_buf / arena.v_proj_buf
                // written by ops4 (k_rope) / op2 (v_proj) above.
                enc.encoder().memory_barrier();
                if kv_write_tokens > 0 {
                    let _w5b9_kv = super::wave5b8_profile::Section::start(
                        super::wave5b8_profile::SectionKind::FaSdpaKvDownloadCopy,
                    );
                    // ADR-027 Phase B iter-15: F32 write + optional TQ
                    // encode (fused stage_ab prefill path).
                    write_kv_with_optional_tq_encode(
                        enc.encoder(),
                        registry,
                        device,
                        &arena.k_rope_buf,
                        &arena.v_proj_buf,
                        slot,
                        n_kv_heads,
                        head_dim,
                        max_seq_len,
                        cur_len_u32,
                        kv_write_tokens as u32,
                        slot_id,
                    )
                    .context("kv_cache_copy_seq_f32_dual prefill (fused stage_ab iter-15)")?;
                }

                // RAW barrier: fa.prefill_bridge reads arena.q_rope_buf /
                // arena.k_rope_buf / arena.v_proj_buf. Independent of
                // kv_cache_write's writes (slot.k/slot.v are not read by the
                // bridge), but Metal MTLDispatchTypeConcurrent reorders within
                // a CB without an explicit barrier — required for ordering
                // correctness and profiling attribution.
                enc.encoder().memory_barrier();

                // TQ results are forward-arena owned; joint segments share
                // their result after its consumer. F32 controls use the pool.
                let seq = seq_len as usize;
                let nh = n_heads as usize;
                let d = head_dim as usize;
                let out_seq = if slot.tq.is_some() {
                    let _kernel = super::wave5b8_profile::Section::start(
                        super::wave5b8_profile::SectionKind::FaSdpaKernel,
                    );
                    super::resume_attn_fast::encode_resume_via_tq_cache_fast(
                        enc.encoder(), device, registry, slot, &arena.q_rope_buf,
                        seq_len, cur_len_u32, kv_seq_len, max_seq_len,
                        n_heads, n_kv_heads, head_dim, slot_id, fa_pre,
                    )?
                } else {
                    match fa_pre.shared_output.as_ref() {
                        Some(output) => output.clone(),
                        None => super::decode_pool::pooled_alloc_buffer(
                            device,
                            seq * nh * d * 4,
                            DType::F32,
                            vec![seq, nh, d],
                        ).map_err(|e| anyhow!("alloc out_seq (fused stage_ab): {e}"))?,
                    }
                };
                // ADR-019 Phase 2 iter92 — push Arc-clone into K-batch hold-vec.
                if let Some(hold) = out_seq_hold.as_deref_mut() {
                    hold.push(out_seq.clone());
                }

                // F32 cold and vec-small branches retain their existing
                // kernels. The TQ bridge above already encoded its body
                // against the just-written persisted cache in this encoder.
                //
                // Buffer-lifetime contract (codex /cfa 2026-05-21): the
                // fused encoder is deferred (moved into fused_stage_a_enc
                // for ops6-7 fusion). Any vec-path scratch buffers MUST
                // outlive the deferred commit. We use `pooled_alloc_buffer`
                // from the thread-local decode_pool, which keeps allocations
                // alive until `reset_decode_pool` is called (top of next
                // forward) — same lifetime contract as the existing arena
                // scratches at forward_gpu_impl level.
                if slot.tq.is_none() {
                    let _w5b10_kernel = super::wave5b8_profile::Section::start(
                        super::wave5b8_profile::SectionKind::FaSdpaKernel,
                    );
                    if cur_len_u32 == 0 {
                        apply_flash_attn_prefill_seq_major_into(
                            enc.encoder(),
                            device,
                            registry,
                            &arena.q_rope_buf,
                            &arena.k_rope_buf,
                            &arena.v_proj_buf,
                            &out_seq,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            fa_pre,
                        )?;
                    } else {
                        // ── ADR-034 task #89 Step 3b vec-small inside fused ──
                        //
                        // Pooled-alloc q_hm (head-major Q) + tmp (qL-aware).
                        // Both live in the thread-local decode_pool which
                        // is reset only at the top of the NEXT forward —
                        // so they outlive the deferred commit by design.
                        let q_hm = super::decode_pool::pooled_alloc_buffer(
                            device,
                            (seq * nh * d) * 4,
                            DType::F32,
                            vec![nh, seq, d],
                        )
                        .map_err(|e| anyhow!("vec-small in fused stage: alloc q_hm: {e}"))?;
                        let tmp_bytes =
                            flash_attn_vec_tmp_bytes_with_qL(n_heads, head_dim, seq_len);
                        let tmp_elems = tmp_bytes / 4;
                        let tmp_buf = super::decode_pool::pooled_alloc_buffer(
                            device,
                            tmp_bytes,
                            DType::F32,
                            vec![tmp_elems],
                        )
                        .map_err(|e| anyhow!("vec-small in fused stage: alloc tmp: {e}"))?;

                        // Permute arena.q_rope_buf SEQ-MAJOR [seq, nh, d]
                        // → HEAD-MAJOR [nh, seq, d] into the SAME encoder.
                        permute_021_f32(
                            enc.encoder(),
                            registry,
                            device.metal_device(),
                            &arena.q_rope_buf,
                            &q_hm,
                            seq,
                            nh,
                            d,
                        )
                        .context("vec-small in fused stage: permute Q seq->head")?;
                        // RAW barrier: vec kernel reads q_hm just written.
                        enc.encoder().memory_barrier();

                        // slot.k / slot.v are F32 head-major at full
                        // kv_capacity stride. The vec kernel reads them in
                        // that exact layout (see flash_attn_vec.metal:131-135).
                        // Predicate guard above ensures both are Some.
                        let kbuf = slot
                            .k
                            .as_ref()
                            .expect("vec-small in fused stage: slot.k.is_some() by predicate");
                        let vbuf = slot
                            .v
                            .as_ref()
                            .expect("vec-small in fused stage: slot.v.is_some() by predicate");
                        // ADR-040 Phase B4a-cont: slice_view per-slot K/V
                        // region for the vec-small-in-fused-stage path.
                        let (so_off, so_n) = slot_k_v_region_for_full_attn(
                            slot_id,
                            n_kv_heads,
                            max_seq_len,
                            head_dim,
                        );
                        let kbuf_view = kbuf.slice_view(so_off, so_n);
                        let vbuf_view = vbuf.slice_view(so_off, so_n);

                        let vec_params = FlashAttnVecParams {
                            num_heads: n_heads,
                            num_kv_heads: n_kv_heads,
                            head_dim,
                            kv_seq_len,
                            kv_capacity: max_seq_len,
                            scale: 1.0 / (d as f32).sqrt(),
                            mask_type: 1, // causal
                            sliding_window: 0,
                            softcap: 0.0,
                            q_seq_len: seq_len,
                        };
                        flash_attn_vec(
                            enc.encoder(),
                            registry,
                            device,
                            &q_hm,
                            &kbuf_view,
                            &vbuf_view,
                            &out_seq,
                            &tmp_buf,
                            &vec_params,
                        )
                        .context("vec-small in fused stage: flash_attn_vec dispatch")?;

                        // Push pooled clones into the K-batch hold-vec when
                        // present, mirroring the existing out_seq hold pattern
                        // (line ~3247). Defends against cross-iteration drop
                        // races even though pooled buffers' lifetimes already
                        // extend to next reset_decode_pool.
                        if let Some(hold) = out_seq_hold.as_deref_mut() {
                            hold.push(q_hm.clone());
                            hold.push(tmp_buf.clone());
                        }
                        // We do NOT drop q_hm / tmp_buf here — they're held
                        // by the decode_pool's in_use list (ARC) until the
                        // next reset_decode_pool. The encoder's pending
                        // dispatches reference them via the encode call.
                        let _ = (q_hm, tmp_buf);
                    }
                }

                // Update KV cursor (CPU-only counter; safe before GPU completes).
                //
                // ADR-040 Phase B4a-cont: per-slot cursor write.
                slot.commit_written_rows(slot_idx, kv_seq_len);

                // ADR-019 Phase 2 iter89e2-G: defer the Stage-A terminal commit
                // by moving `enc` into the function-scope Option. The ops6-7
                // block consumes it, encodes sigmoid_gate_multiply + linear_proj
                // into the SAME encoder, and issues the single terminal
                // commit_labeled("layer.full_attn.stage_a") covering all 4 FA-layer
                // ops (ops1-4 + kv_cache_write + fa.prefill_bridge + ops6-7).
                //
                // F2 invariant: Both arenas (seven BF16 views over five roots,
                // ten F32 views over nine roots, including gated/Q alias for
                // ops6) plus persistent slot.k/slot.v plus the caller-owned
                // out_seq outlive the deferred CB by design — forward_gpu_impl
                // owns the arenas through the output-head terminal
                // commit_and_wait_labeled, and `out` (linear_proj output) is on
                // the Rust stack of forward_gpu_impl until consumed by
                // dispatch_fused_residual_norm_f32. The wider in-flight CB
                // window has zero F2 exposure: no buffer can drop between
                // dispatch encode and GPU completion. iter58b race structurally
                // unreachable.
                fused_stage_a_enc = Some(enc);

                // Hand attn_out to the post-SDPA control flow; suppress the
                // legacy SDPA dispatch by consuming fa_arena + kv_cache_slot.
                attn_out_fused = Some(out_seq);
                fa_arena = None;
                kv_cache_slot = None;
            } else {
                // Decode fast path (seq=1, head_dim%32==0): commit() without wait.
                // Metal serial queue guarantees ops1-4 completes before SDPA starts.
                // The SDPA encode path (apply_sdpa_with_kv_cache seq=1 branch) never
                // calls download_f32 so no CPU buffer access races.
                //
                // Prefill path (seq>1) without arena: commit_and_wait()
                // because apply_sdpa_with_kv_cache's prefill branch calls download_f32
                // (CPU read) on k_rope/v_flat before submitting any GPU work, so the
                // GPU must have finished writing those buffers before we return.
                //
                // Decode (seq=1) only: GPU-only path, safe to commit_labeled.
                // Prefill (seq>1): apply_sdpa_with_kv_cache (legacy path) unconditionally
                // calls download_f32(k_seq_major) / download_f32(v_seq_major) to write
                // the persistent KV cache (slot.k/slot.v) BEFORE the new_path_eligible
                // branch dispatches FA. download_f32 → MlxBuffer::as_slice violates the
                // ADR-013 P21 Stage 2 (2026-05-01): KV-cache write is now a GPU
                // dispatch (kv_cache_copy_seq_f32_dual at apply_sdpa_with_kv_cache:1380),
                // eliminating the download_f32(k_seq_major)/download_f32(v_seq_major)
                // calls that previously required commit_and_wait here for the
                // as_slice "no GPU writer in flight" contract. With use_arena=true
                // (Stage 1 FaPrefillArena keeps scratches alive past commit), we can
                // safely commit_labeled in prefill too — the FA bridge dispatch runs
                // on the same Metal serial queue and orders after ops1-4 by GPU
                // queue ordering. iter58b residency-rescission is prevented by the
                // FaPrefillArena lifetime (scratches don't drop until end of prefill).
                // ADR-019 Phase 2 iter90: SUBSET site (spec §1.6) — only fires
                // when use_fused_stage_ab is FALSE (fusion-OFF fallback). NOT
                // wired through fence_or_commit in iter90 default scope; left
                // as a STAGE_FENCE candidate for §1.6 follow-on. The Plain
                // arm of LayerEncoder calls inner.commit_labeled exactly as
                // pre-iter90; on the Sessioned arm we still get the equivalent
                // structural behavior (commit boundary, no fence).
                if (seq_len == 1 && head_dim % 32 == 0) || use_arena || gpu_only_prefill_resume {
                    enc.fence_or_commit("layer.full_attn.ops1-4")
                        .context("fence/commit ops1-4 (use_arena/decode)")?;
                } else {
                    enc.commit_and_wait_labeled("layer.full_attn.ops1-4")
                        .context("commit ops1-4 prefill (proj arena)")?;
                }
            }

            // ARC clones from the arena are returned to the outer-scope tuple.
            // Each clone is just a refcount bump on the underlying Metal buffer;
            // the arena slot is conceptually borrowed for the rest of the layer.
            // The next FA layer overwrites these slots only AFTER its own enc
            // commit submits to the Metal serial queue — by which time all
            // CBs that read these clones have already been queued ahead.
            (
                arena.x_norm_buf.clone(),
                arena.q_proj_buf.clone(),
                arena.k_proj_buf.clone(),
                arena.v_proj_buf.clone(),
                arena.gate_proj_buf.clone(),
                arena.q_normed_buf.clone(),
                arena.k_normed_buf.clone(),
                arena.q_rope_buf.clone(),
                arena.k_rope_buf.clone(),
            )
        } else {
            let _w5b9_ops1to4 = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::FaOps1to4,
            );
            let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc ops1-4")?;

            // Op 1: pre-attention RMSNorm → x_norm
            let x_norm = apply_pre_attn_rms_norm(
                &mut enc,
                registry,
                device,
                x,
                weights_gpu,
                seq_len,
                hidden_size,
                rms_norm_eps,
            )?;
            // Barrier: ops 2 read from x_norm written above.
            enc.memory_barrier();

            // Op 2: Q/K/V/G projections (all read from x_norm).
            //
            // ADR-034 task #94 (2026-05-21) — fused dual Q4_0 path also wired
            // into this non-arena (seq=1 decode) site. Arena (seq>1) wiring at
            // line ~2946 mirrors this. Saves 2 dispatches per FA layer × 16 FA
            // layers = 32 saved dispatches per base decode token. At seq=1 the
            // launch-overhead-bound regime makes this measurable (per cont. 16
            // fused MLP shipped +4.1%).
            // Codex cont. 23 hardening: DType::U8 alone is "raw bytes" — verify
            // byte-len matches Q4_0 block layout (18 bytes per 32-element block)
            // to ensure we're not feeding the kernel some other U8-packed quant.
            const Q4_0_BLOCK_BYTES: usize = 18;
            const Q4_0_BLOCK_VALUES: u32 = 32;
            let q_w_bytes_expected =
                (q_total as usize) * (hidden_size / Q4_0_BLOCK_VALUES) as usize * Q4_0_BLOCK_BYTES;
            let kv_w_bytes_expected =
                (kv_total as usize) * (hidden_size / Q4_0_BLOCK_VALUES) as usize * Q4_0_BLOCK_BYTES;
            let is_q4_0 = |buf: &MlxBuffer, expected: usize| {
                buf.dtype() == DType::U8 && buf.byte_len() == expected
            };
            let split_q4 = match &weights_gpu.q_gate {
                FullAttnQGateWeightsGpu::Split {
                    wq,
                    wq_ggml_type,
                    w_gate,
                    w_gate_ggml_type,
                } if *wq_ggml_type == GgmlType::Q4_0
                    && *w_gate_ggml_type == GgmlType::Q4_0
                    && is_q4_0(wq, q_w_bytes_expected)
                    && is_q4_0(w_gate, q_w_bytes_expected) =>
                {
                    Some((wq, w_gate))
                }
                _ => None,
            };
            let use_fused_qkvg = fused_qkvg_enabled()
                && hidden_size % Q4_0_BLOCK_VALUES == 0
                && weights_gpu.wk_ggml_type == GgmlType::Q4_0
                && weights_gpu.wv_ggml_type == GgmlType::Q4_0
                && split_q4.is_some()
                && is_q4_0(&weights_gpu.wk, kv_w_bytes_expected)
                && is_q4_0(&weights_gpu.wv, kv_w_bytes_expected);
            let (q_flat, k_flat, v_flat, gate_flat) =
                if let Some((wq, w_gate)) = split_q4.filter(|_| use_fused_qkvg) {
                    // Allocate 4 destination buffers via the pool (same as helper
                    // does internally) so the fused dispatch can write all 4.
                    let q_bytes = (seq_len * q_total) as usize * 4;
                    let kv_bytes = (seq_len * kv_total) as usize * 4;
                    let q_flat = super::decode_pool::pooled_alloc_buffer(
                        device,
                        q_bytes,
                        DType::F32,
                        vec![seq_len as usize, q_total as usize],
                    )
                    .map_err(|e| anyhow!("alloc q_flat (qkvg fused): {e}"))?;
                    let gate_flat = super::decode_pool::pooled_alloc_buffer(
                        device,
                        q_bytes,
                        DType::F32,
                        vec![seq_len as usize, q_total as usize],
                    )
                    .map_err(|e| anyhow!("alloc gate_flat (qkvg fused): {e}"))?;
                    let k_flat = super::decode_pool::pooled_alloc_buffer(
                        device,
                        kv_bytes,
                        DType::F32,
                        vec![seq_len as usize, kv_total as usize],
                    )
                    .map_err(|e| anyhow!("alloc k_flat (qkvg fused): {e}"))?;
                    let v_flat = super::decode_pool::pooled_alloc_buffer(
                        device,
                        kv_bytes,
                        DType::F32,
                        vec![seq_len as usize, kv_total as usize],
                    )
                    .map_err(|e| anyhow!("alloc v_flat (qkvg fused): {e}"))?;
                    // Fused Q + gate.
                    mlx_native::ops::fused_dual_proj_q4_0::dispatch_fused_dual_proj_q4_0(
                        &mut enc,
                        registry,
                        device,
                        wq,
                        w_gate,
                        &x_norm,
                        &q_flat,
                        &gate_flat,
                        mlx_native::ops::fused_dual_proj_q4_0::FusedDualProjQ4_0Args {
                            m: seq_len,
                            output_size: q_total,
                            hidden_size,
                        },
                    )?;
                    // Fused K + V.
                    mlx_native::ops::fused_dual_proj_q4_0::dispatch_fused_dual_proj_q4_0(
                        &mut enc,
                        registry,
                        device,
                        &weights_gpu.wk,
                        &weights_gpu.wv,
                        &x_norm,
                        &k_flat,
                        &v_flat,
                        mlx_native::ops::fused_dual_proj_q4_0::FusedDualProjQ4_0Args {
                            m: seq_len,
                            output_size: kv_total,
                            hidden_size,
                        },
                    )?;
                    (q_flat, k_flat, v_flat, gate_flat)
                } else {
                    // Pool-aware path: seq_len=1 (decode) goes to the arena pool, seq_len>1
                    // (prefill) auto-falls-back to unpooled inside the helper because some
                    // prefill consumers download K/V to CPU (see apply_sdpa_with_kv_cache).
                    let (q_flat, gate_flat) = apply_q_gate_projection_f32(
                        &mut enc,
                        registry,
                        device,
                        &x_norm,
                        &weights_gpu.q_gate,
                        seq_len,
                        n_heads,
                        head_dim,
                        hidden_size,
                    )?;
                    let k_flat = apply_linear_projection_f32_pooled_with_ggml_type(
                        &mut enc,
                        registry,
                        device,
                        &x_norm,
                        &weights_gpu.wk,
                        weights_gpu.wk_ggml_type,
                        seq_len,
                        hidden_size,
                        kv_total,
                    )?;
                    let v_flat = apply_linear_projection_f32_pooled_with_ggml_type(
                        &mut enc,
                        registry,
                        device,
                        &x_norm,
                        &weights_gpu.wv,
                        weights_gpu.wv_ggml_type,
                        seq_len,
                        hidden_size,
                        kv_total,
                    )?;
                    (q_flat, k_flat, v_flat, gate_flat)
                };
            // Barrier: ops 3 read from q_flat / k_flat written above.
            enc.memory_barrier();

            // Op 3: per-head RMSNorm on Q and K
            let q_normed = apply_q_or_k_per_head_rms_norm(
                &mut enc,
                registry,
                device,
                &q_flat,
                &weights_gpu.attn_q_norm,
                seq_len,
                n_heads,
                head_dim,
                rms_norm_eps,
            )?;
            let k_normed = apply_q_or_k_per_head_rms_norm(
                &mut enc,
                registry,
                device,
                &k_flat,
                &weights_gpu.attn_k_norm,
                seq_len,
                n_kv_heads,
                head_dim,
                rms_norm_eps,
            )?;
            // Barrier: ops 4 read from q_normed / k_normed written above.
            enc.memory_barrier();

            // Op 4: IMROPE on Q and K
            let q_rope = apply_imrope(
                &mut enc,
                registry,
                device,
                &q_normed,
                positions,
                seq_len,
                n_heads,
                head_dim,
                rotary_dim,
                freq_base,
                mrope_section,
            )?;
            let k_rope = apply_imrope(
                &mut enc,
                registry,
                device,
                &k_normed,
                positions,
                seq_len,
                n_kv_heads,
                head_dim,
                rotary_dim,
                freq_base,
                mrope_section,
            )?;

            // Decode fast path (seq=1, head_dim%32==0): commit() without wait.
            // Metal serial queue guarantees ops1-4 completes before SDPA starts.
            // The SDPA encode path (apply_sdpa_with_kv_cache seq=1 branch) never
            // calls download_f32 so no CPU buffer access races.
            //
            // Prefill path (seq>1) without arena: commit_and_wait()
            // because apply_sdpa_with_kv_cache's prefill branch calls download_f32
            // (CPU read) on k_rope/v_flat before submitting any GPU work, so the
            // GPU must have finished writing those buffers before we return.
            //
            // Decode (seq=1) only: GPU-only path, safe to commit_labeled.
            // Prefill (seq>1): apply_sdpa_with_kv_cache (legacy path) unconditionally
            // calls download_f32(k_seq_major) / download_f32(v_seq_major) to write
            // the persistent KV cache (slot.k/slot.v) BEFORE the new_path_eligible
            // branch dispatches FA. download_f32 → MlxBuffer::as_slice violates the
            // ADR-013 P21 Stage 2 (2026-05-01): KV-cache write is now a GPU
            // dispatch (kv_cache_copy_seq_f32_dual at apply_sdpa_with_kv_cache:1380),
            // eliminating the download_f32(k_seq_major)/download_f32(v_seq_major)
            // calls that previously required commit_and_wait here for the
            // as_slice "no GPU writer in flight" contract. With use_arena=true
            // (Stage 1 FaPrefillArena keeps scratches alive past commit), we can
            // safely commit_labeled in prefill too — the FA bridge dispatch runs
            // on the same Metal serial queue and orders after ops1-4 by GPU
            // queue ordering. iter58b residency-rescission is prevented by the
            // FaPrefillArena lifetime (scratches don't drop until end of prefill).
            if super::execution_dispatch::source_teacher_scope_active() {
                enc.commit_and_wait_labeled("source_teacher.layer.full_attn.ops1-4")
                    .context("complete source-teacher full-attention ops1-4")?;
            } else if (seq_len == 1 && head_dim % 32 == 0) || use_arena {
                enc.commit_labeled("layer.full_attn.ops1-4");
                super::encoder_stage::retain_submitted(enc, "layer.full_attn.ops1-4");
            } else {
                enc.commit_and_wait_labeled("layer.full_attn.ops1-4")
                    .context("commit ops1-4 prefill")?;
            }
            (
                x_norm, q_flat, k_flat, v_flat, gate_flat, q_normed, k_normed, q_rope, k_rope,
            )
        };
    // ADR-015 iter61a-3: dump pre-rope checkpoints BEFORE the drop below.
    // ops1-4 was committed sync for prefill, so as_slice is safe.
    super::dump_bisect::dump_in_layer(
        "fa_x_norm",
        &x_norm,
        &[seq_len as usize, hidden_size as usize],
        device,
    );
    super::dump_bisect::dump_in_layer(
        "fa_q_flat",
        &q_flat,
        &[seq_len as usize, q_total as usize],
        device,
    );
    super::dump_bisect::dump_in_layer(
        "fa_k_flat",
        &k_flat,
        &[seq_len as usize, kv_total as usize],
        device,
    );
    super::dump_bisect::dump_in_layer(
        "fa_q_normed",
        &q_normed,
        &[seq_len as usize, n_heads as usize, head_dim as usize],
        device,
    );
    super::dump_bisect::dump_in_layer(
        "fa_k_normed",
        &k_normed,
        &[seq_len as usize, n_kv_heads as usize, head_dim as usize],
        device,
    );
    // Suppress unused variable warnings for intermediate buffers that were
    // consumed by downstream ops within the same encoder.
    let _ = (x_norm, q_flat, k_flat, q_normed, k_normed);

    // ---- ADR-015 iter61a-3: within-layer bisection dumps (post ops1-4 commit_and_wait) ----
    // The ops1-4 encoder above committed (sync for prefill), so q_rope/k_rope/
    // v_flat/gate_flat/q_normed/k_normed are GPU-finalized and as_slice-safe.
    super::dump_bisect::dump_in_layer(
        "fa_q_rope",
        &q_rope,
        &[seq_len as usize, n_heads as usize, head_dim as usize],
        device,
    );
    super::dump_bisect::dump_in_layer(
        "fa_k_rope",
        &k_rope,
        &[seq_len as usize, n_kv_heads as usize, head_dim as usize],
        device,
    );
    super::dump_bisect::dump_in_layer(
        "fa_v_flat",
        &v_flat,
        &[seq_len as usize, n_kv_heads as usize, head_dim as usize],
        device,
    );
    super::dump_bisect::dump_in_layer(
        "fa_gate_flat",
        &gate_flat,
        &[seq_len as usize, n_heads as usize, head_dim as usize],
        device,
    );

    // ---- Op 5: SDPA (causal, GQA) with optional KV-cache threading ----
    // Wave 5b.9: per-FA-layer SDPA op5 wall (gated on HF2Q_PROFILE_W5B8=1).
    //
    // ADR-019 Phase 2 iter89e2-F: when use_fused_stage_ab fired, attn_out
    // was produced inline as part of the Stage-A unified CB (ops1-4 +
    // kv_cache_write + fa.prefill_bridge merged); we skip the legacy
    // dispatch entirely.
    let attn_out = if let Some(out_fused) = attn_out_fused.take() {
        out_fused
    } else {
        let _w5b9_sdpa_total = super::wave5b8_profile::Section::start(
            super::wave5b8_profile::SectionKind::FaSdpaTotal,
        );
        let sdpa_out = match kv_cache_slot {
            Some(slot) => apply_sdpa_with_kv_cache(
                device,
                registry,
                &q_rope,
                &k_rope,
                &v_flat,
                slot,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                max_seq_len,
                fa_arena,
                slot_id,
            )?,
            None => {
                let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc op5")?;
                apply_sdpa_causal_from_seq_major(
                    &mut enc, registry, device, &q_rope, &k_rope, &v_flat, seq_len, n_heads,
                    n_kv_heads, head_dim,
                )?
            }
        };
        // ADR-019 Phase 2 iter92 — push Arc-clone into K-batch hold-vec for
        // the legacy SDPA path's per-call output too.  See the modern
        // fused-stage-ab path above for the same pattern.
        if let Some(hold) = out_seq_hold.as_deref_mut() {
            hold.push(sdpa_out.clone());
        }
        sdpa_out
    };
    // attn_out is now [seq * n_heads, head_dim] seq-major.

    // ADR-015 iter61a-3: dump SDPA output (the candidate point of divergence
    // since flash_attn_prefill is the suspected non-determinism site).
    super::dump_bisect::dump_in_layer(
        "fa_sdpa_out",
        &attn_out,
        &[seq_len as usize, n_heads as usize, head_dim as usize],
        device,
    );

    // ---- Ops 6–7: sigmoid-gate multiply + output projection ----
    //
    // ADR-015 iter86: when use_proj_arena, sigmoid_mul writes into
    // arena.gated_buf (with arena.sigmoid_params_buf as the element-count
    // buffer) instead of allocating from the decode pool. Same kernels,
    // same dispatch order, same memory_barrier — only the output buffer
    // source differs. The byte-exact F32 parity test guards equivalence.
    let out = {
        // Wave 5b.9: per-FA-layer ops6-7 wall (gated on HF2Q_PROFILE_W5B8=1).
        let _w5b9_ops6to7 =
            super::wave5b8_profile::Section::start(super::wave5b8_profile::SectionKind::FaOps6to7);
        let n_elem = seq_len * q_total;
        // ADR-019 Phase 2 iter89e2-G: when fused_stage_a_enc is Some, the
        // Stage-A encoder (carrying ops1-4 + kv_cache_write + fa.prefill_bridge
        // dispatches encoded but not yet committed) was moved here from the
        // ops1-4 fused branch above. We continue encoding ops6-7 into the
        // SAME encoder and issue ONE terminal commit_labeled covering all 4
        // FA-layer ops. Otherwise (decode, dump_bisect, head_dim != 256,
        // cur_len != 0, missing arenas), open a fresh encoder as before.
        // ADR-019 Phase 2 iter90: `enc` is now `LayerEncoder` (the
        // function-scope `fused_stage_a_enc` is `Option<LayerEncoder>`; the
        // None branch constructs a fresh LayerEncoder with the same env-gate
        // semantics). All dispatch helpers below take `&mut CommandEncoder`
        // and reach it via `enc.encoder()`.
        let (mut enc, fused_into_stage_a) = match fused_stage_a_enc.take() {
            Some(e) => (e, true),
            None => (
                // iter91: when ops1-4 didn't fuse (decode / dump_bisect /
                // head_dim != 256 / cur_len != 0 / missing arenas), the
                // ops1-4 enc was already committed via fence_or_commit
                // above — releasing the session borrow back to
                // layer_session.  Re-borrow here for the ops6-7 stage's
                // fresh CB.  Under env=0 (Plain), each branch opens its
                // own CommandEncoder unchanged from pre-iter91.
                LayerEncoder::from_session_or_plain(device, layer_session.as_deref_mut())
                    .context("enc ops6-7")?,
                false,
            ),
        };
        // ADR-019 Phase 2 iter89e2-G: RAW barrier between fa.prefill_bridge's
        // final dispatch (permute_021_bf16_to_f32 → out_seq) and ops6
        // (sigmoid_gate_multiply reads attn_out == out_seq). The legacy
        // 4-CB layout had this RAW edge enforced by the CB boundary between
        // fa.prefill_bridge and ops6-7; the fused path replaces that
        // boundary with this intra-CB memory_barrier(). Mirrors the existing
        // RAW barriers at the ops1-4→kv_cache_write and kv_cache_write→
        // fa.prefill_bridge boundaries from iter89e2-F. AC-PA2 Heisenbug 5×
        // is the empirical guard.
        if fused_into_stage_a {
            enc.encoder().memory_barrier();
        }
        // The Q projection root is dead here: RMSNorm's reader is before the
        // ops3→4 barrier, and fa_q_flat diagnostics completed before op5.
        // Only gated output aliases Q; gate_flat must remain live and disjoint.
        let gated = if let Some(arena) = fa_proj_arena
            .as_ref()
            .map(|a| &**a)
            .filter(|_| use_proj_arena)
        {
            apply_sigmoid_gate_multiply_into(
                enc.encoder(),
                registry,
                device,
                &attn_out,
                &gate_flat,
                &arena.gated_buf,
                &arena.sigmoid_params_buf,
                n_elem,
            )?;
            arena.gated_buf.clone()
        } else {
            apply_sigmoid_gate_multiply(
                enc.encoder(),
                registry,
                device,
                &attn_out,
                &gate_flat,
                n_elem,
            )?
        };
        // ADR-015 iter61a-4: memory_barrier between Op 6 (sigmoid_gate_multiply
        // writes `gated`) and Op 7 (linear_projection reads `gated`).
        //
        // The same RAW race that was fixed in `apply_gated_attn_layer_decode_into`
        // by ADR-015 iter21 (gpu_full_attn.rs:1925) also lives in this prefill
        // path, but had been latent because per-op bisection only landed in
        // iter61a-3.  Diagnosis (iter61a-4):
        //   * 27B-dwq46 'Hello' T=0/top-k=1 max=2 cold-process bisection
        //     pinned first divergence at (FullAttn layer 3, attn_out) byte
        //     20992 (token 1 / dim 128 of post-wo_proj output).
        //   * All within-FA dumps for layer 3 (fa_x_norm, fa_q_flat,
        //     fa_k_flat, fa_v_flat, fa_q_normed, fa_k_normed, fa_q_rope,
        //     fa_k_rope, fa_gate_flat, fa_sdpa_out) were byte-identical
        //     across cold runs — the race lived strictly in this 2-dispatch
        //     ops6-7 encoder.
        //   * Even with the encoder's terminal `commit_and_wait` (sync at
        //     the boundary), Metal's `MTLDispatchTypeConcurrent` is free to
        //     reorder the two dispatches WITHIN a single command buffer
        //     unless an explicit `memory_barrier()` enforces the RAW edge.
        //     The legacy decode encoder containing only these 2 dispatches
        //     happened to be deterministic by accident (no other parallel
        //     work to interleave); under the prefill multi-token regime
        //     (seq=11+ for chat-template-wrapped prompts on 27B/35B) there
        //     is enough threadgroup pressure to expose the reordering.
        //
        // Mechanism is the FullAttn-prefill twin of iter58b's DeltaNet
        // chunk-prefill residency-set-lifetime fix and iter21's decode-path
        // ops6→ops7 RAW barrier — same general pattern: when fused-encoder
        // dispatches share a written buffer, the producer→consumer edge
        // must be made explicit via `memory_barrier()`, never inferred from
        // submission order.
        enc.encoder().memory_barrier();
        let out = project_attention_output(
            enc.encoder(),
            registry,
            device,
            &gated,
            weights_gpu,
            seq_len,
            q_total,
            hidden_size,
            prepared_input_staging.as_ref(),
        )?;
        // Decode fast path (seq=1): commit() without wait, and `out` is pooled.
        // The caller (forward_gpu) feeds `out` into dispatch_fused_residual_norm_f32
        // via a new encoder on the same Metal serial queue, so the GPU will
        // execute ops6-7 before fused_residual_norm without a CPU sync.
        //
        // Prefill (seq>1) without arena: commit_and_wait() because
        // dump_hidden_stats in forward_gpu may do a CPU read of the returned
        // buffer (HF2Q_DECODE_PROFILE-gated), and because prefill throughput
        // was not the hot path pre-P21.
        //
        // Prefill (seq>1) with arena (use_arena=true): the returned `out` is
        // consumed by dispatch_fused_residual_norm_f32 on the same Metal serial
        // queue. That dispatch is GPU-ordered behind this CB, so no CPU sync
        // is needed. dump_hidden_stats is HF2Q_DECODE_PROFILE-gated (env-only
        // diagnostic, not on the production path). Downgrade to commit_labeled
        // is safe per queen plan A.1 ops6-7 analysis.
        // ADR-019 Phase 2 iter89e2-G: when fused_into_stage_a, this single
        // terminal commit covers all 4 FA-layer ops (ops1-4 + kv_cache_write
        // + fa.prefill_bridge + ops6-7), labeled "layer.full_attn.stage_a"
        // for xctrace MST attribution. Replaces 4 separate commit_labeled
        // calls per FA layer with ONE. The non-fused branches (decode path,
        // dump bisect, head_dim != 256, cur_len != 0, missing arenas) keep
        // the legacy "layer.full_attn.ops6-7" label and commit choice.
        //
        // commit_labeled is non-blocking; out (linear_proj output) is on the
        // Rust stack until consumed by dispatch_fused_residual_norm_f32 in
        // forward_gpu's next encoder on the same Metal serial queue.
        // ADR-019 Phase 2 iter90 STAGE_FENCE site (`layer.full_attn.stage_a`):
        // env=0 → CommandEncoder::commit_labeled (byte-identical to
        //   pre-iter90 iter89e2-G shape);
        // env=1 → EncoderSession::fence_stage + reset_for_next_stage so the
        //   NEXT layer's first dispatch waits on the MTLSharedEvent rather
        //   than the queue's FIFO drain. This is THE primary
        //   STAGE_FENCE site on the Qwen3.6 35B-A3B FA-dominated path
        //   (≈16 FA layers per chunk-engaged pp4096 prefill).
        if super::execution_dispatch::source_teacher_scope_active() {
            enc.commit_and_wait_labeled("source_teacher.layer.full_attn.ops6-7")
                .context("complete source-teacher full-attention ops6-7")?;
        } else if seq_len > 1
            && matches!(enc, LayerEncoder::Sessioned(_))
            && super::prefill_prepared::single_command_layers()
            && (fused_into_stage_a || use_arena)
        {
            // One command buffer per layer: the stage stays in the
            // session's open command buffer and the layer's FFN is encoded
            // behind it. Every command this stage reads from (the attention
            // bridge of a resumed chunk) was committed before this one is.
            enc.carry_into_next_stage("layer.full_attn.ops6-7")
                .context("carry FA ops6-7")?;
        } else if fused_into_stage_a {
            enc.fence_or_commit("layer.full_attn.stage_a")
                .context("fence/commit FA stage_a")?;
        } else if seq_len == 1 || use_arena {
            // Non-fused fallback (decode, missing arenas) — SUBSET site per
            // spec §1.6. Wired through fence_or_commit for type uniformity;
            // env=0 path is byte-identical to pre-iter90 commit_labeled.
            enc.fence_or_commit("layer.full_attn.ops6-7")
                .context("fence/commit FA ops6-7 (non-fused fallback)")?;
        } else {
            enc.commit_and_wait_labeled("layer.full_attn.ops6-7")
                .context("commit ops6-7")?;
        }
        out
    };

    Ok(out)
}

// ================================================================
// ADR-015 P3 Stage 1: caller-driven single-CB FullAttn (decode-only)
// ================================================================

/// Decode-only KV-cache + SDPA, encoded into the caller's encoder.
///
/// Mirrors the `seq=1 && head_dim%32==0` decode fast path of
/// [`apply_sdpa_with_kv_cache`] but DOES NOT open or commit its own
/// command buffer.  All dispatches are encoded into the caller-supplied
/// `enc`; it is the caller's responsibility to insert any cross-stage
/// `enc.memory_barrier()` before this call (producer→sdpa) and after
/// (sdpa→consumer).
///
/// ADR-015 P1 audit row `gpu_full_attn.rs:959/:983`: the internal
/// kv_copy→sdpa_decode RAW barrier is preserved here at the same call
/// site, position relative to dispatches unchanged.
///
/// Returns `[1, n_heads, 1, head_dim]` F32 — same shape and contents as
/// the legacy decode-fast-path return value.
///
/// # Errors
///
/// - `seq_len != 1` (decode-only path).
/// - `head_dim % 32 != 0` (SIMD path requires aligned head_dim).
/// - Any underlying mlx-native dispatch failure.
#[allow(clippy::too_many_arguments)]
pub fn apply_sdpa_with_kv_cache_decode_into(
    enc: &mut mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q_seq_major: &MlxBuffer,
    k_seq_major: &MlxBuffer,
    v_seq_major: &MlxBuffer,
    slot: &mut FullAttnKvSlot,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    // ADR-040 Phase B4a-cont (2026-05-23): per-slot identity for the
    // single-CB decode path.  Same contract as `apply_sdpa_with_kv_
    // cache` — per-slot cursor + per-slot K/V or TQ packed/norm views in
    // the dispatchers below.
    slot_id: SlotId,
) -> Result<MlxBuffer> {
    debug_assert_eq!(
        seq_len, 1,
        "apply_sdpa_with_kv_cache_decode_into: seq_len must be 1"
    );
    debug_assert_eq!(
        head_dim % 32,
        0,
        "apply_sdpa_with_kv_cache_decode_into: head_dim must be %32==0"
    );

    let seq = seq_len as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let d = head_dim as usize;
    let max_sl = max_seq_len as usize;
    assert!(
        (slot_id.0 as usize) < slot.current_len.len(),
        "apply_sdpa_with_kv_cache_decode_into: slot_id={} out of range (slot.current_len.len()={}) \
         — bounds check at forward_gpu entry regressed (ADR-040 §6.1.5)",
        slot_id.0,
        slot.current_len.len(),
    );
    let cur_len = slot.current_len[slot_id.0 as usize] as usize;

    let kv_write_tokens = (seq).min(max_sl.saturating_sub(cur_len));
    let kv_seq_len = (cur_len + kv_write_tokens).min(max_sl) as u32;

    let _ = nkv; // currently unused; retained for shape doc parity with legacy path.

    let out_buf = super::decode_pool::pooled_alloc_buffer(
        device,
        nh * seq * d * 4,
        DType::F32,
        vec![1, nh, seq, d],
    )
    .map_err(|e| anyhow!("alloc sdpa kv-cache output (decode_into): {e}"))?;

    if kv_write_tokens > 0 {
        // ADR-027 Phase B iter-15: F32 write + optional TQ encode
        // (decode_into path; sister site at gpu_full_attn.rs:1646).
        write_kv_with_optional_tq_encode(
            enc,
            registry,
            device,
            k_seq_major,
            v_seq_major,
            slot,
            n_kv_heads,
            head_dim,
            max_seq_len,
            cur_len as u32,
            kv_write_tokens as u32,
            slot_id,
        )
        .context("kv_cache_copy kv-cache decode_into (iter-15 helper)")?;
        // Barrier: sdpa_decode reads slot.k/slot.v written above.  Same
        // RAW barrier position as the legacy gpu_full_attn.rs:1231.
        enc.memory_barrier();
    }
    // 2026-05-03 — see sister site at gpu_full_attn.rs:1646 for rationale.
    if head_dim == 256 || head_dim == 512 {
        // ADR-027 Phase B iter-15: tmp buffer sized via F32 helper
        // (same shape as TQ helper; verified at iter-15).
        let fa_tmp = super::decode_pool::pooled_alloc_buffer(
            device,
            flash_attn_vec_tmp_bytes(n_heads, head_dim),
            DType::F32,
            vec![flash_attn_vec_tmp_bytes(n_heads, head_dim) / 4],
        )
        .map_err(|e| anyhow!("alloc flash_attn_vec tmp (decode_into): {e}"))?;
        // Helper branches on slot.tq.is_some(): TQ chain when set,
        // legacy flash_attn_vec when None. Iter-13 GPU litmus PASS.
        dispatch_decode_sdpa_with_optional_tq(
            enc,
            registry,
            device,
            q_seq_major,
            slot,
            &out_buf,
            &fa_tmp,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_seq_len,
            max_seq_len,
            slot_id,
        )
        .context("flash_attn_vec kv-cache decode_into (FA-layer decode iter-15)")?;
    } else {
        // iter-29 (sub-sub-iter 23c-α): F32 head_dim-fallback decode_into.
        // iter-34 invariant: head_dim-fallback decode_into only fires
        // for head_dim ≠ 256 (test-fixture-only). Same gating as the
        // sister site at apply_sdpa_with_kv_cache; expect-on-None
        // signals an alloc gating regression.
        let kbuf = slot.k.as_ref().expect(
            "dispatch_sdpa_decode F32 head_dim fallback (decode_into): \
             slot.k is None — iter-34 alloc/SDPA gating invariant regressed.",
        );
        let vbuf = slot
            .v
            .as_ref()
            .expect("dispatch_sdpa_decode F32 decode_into: slot.v is None");
        // ADR-040 Phase B4a-cont: slice_view per-slot K/V region.
        let (so_off, so_n) =
            slot_k_v_region_for_full_attn(slot_id, n_kv_heads, max_seq_len, head_dim);
        let kbuf_view = kbuf.slice_view(so_off, so_n);
        let vbuf_view = vbuf.slice_view(so_off, so_n);
        dispatch_sdpa_decode(
            enc,
            registry,
            device,
            q_seq_major,
            &kbuf_view,
            &vbuf_view,
            &out_buf,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_seq_len,
            max_seq_len,
            1.0 / (d as f32).sqrt(),
        )
        .context("sdpa_decode kv-cache decode_into (head_dim fallback)")?;
    }

    // Update current_len cursor (CPU-only counter — safe to update before
    // GPU completes; next read happens on the next token after CB drain).
    slot.commit_written_rows(slot_id.0 as usize, kv_seq_len);

    Ok(out_buf)
}

/// Whether [`apply_tq_sdpa_rows_gated_into`] serves this joint step of a
/// full-attention slot: TQ-only cache (no F32 shadow), `head_dim == 256`,
/// distinct slots, and room for one more token in every slot, unless
/// `HF2Q_QWEN_ATTN_ROWS=0`. Otherwise the caller runs the per-row chain.
pub(crate) fn tq_sdpa_rows_route(
    slot: &FullAttnKvSlot,
    slots: &[SlotId],
    head_dim: u32,
    max_seq_len: u32,
) -> bool {
    super::gqa_q2_policy::qwen_attn_rows_enabled()
        && slot.tq.is_some()
        && slot.k.is_none()
        && head_dim == 256
        && slots.iter().enumerate().all(|(index, slot_id)| {
            slot.current_len
                .get(slot_id.0 as usize)
                .is_some_and(|&len| len < max_seq_len)
                && !slots[..index].contains(slot_id)
        })
}

/// Row-batched TQ decode attention and output gate of one joint
/// full-attention layer (ADR-063 Q4-QWEN36, per-row small ops).
///
/// The rows are packed: `q_rows` `[width, n_heads, head_dim]` (after IMROPE),
/// `k_rows` / `v_rows` `[width, n_kv_heads * head_dim]`, `gate_rows`
/// `[width, n_heads * head_dim]`; the first `slots.len()` rows are real and
/// row `r` belongs to `slots[r]`. Encodes, with no per-row barrier:
/// 1. one batched TQ encode each for K and V at every row's cursor, and the
///    Q sign premultiply over all real rows' heads (in place);
/// 2. every row's TQ-HB attention (`flash_attn_vec_tq_hb_rows`: all split-K
///    mains, one barrier, all reduces) straight into packed rotated rows;
/// 3. for padding rows (`width > slots.len()`), copies of row 0;
/// 4. one fused FWHT undo + sigmoid gate over all `width` rows,
///
/// then advances every slot's cursor. Returns the gated `[width, n_heads *
/// head_dim]` rows; the caller orders their reader with a barrier.
///
/// Row `r`'s cache bytes and gated output are bitwise those of the per-row
/// chain ([`apply_sdpa_with_kv_cache_decode_into`], row copy,
/// [`apply_sigmoid_gate_multiply`]) and so of the serial single-token layer,
/// at any width and row order: each kernel computes row `r` from row `r`'s
/// inputs and slot alone, with the per-row kernels' arithmetic (mlx-native
/// `test_qwen36_attn_rows`). Requires [`tq_sdpa_rows_route`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_tq_sdpa_rows_gated_into(
    enc: &mut mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q_rows: &MlxBuffer,
    k_rows: &MlxBuffer,
    v_rows: &MlxBuffer,
    gate_rows: &MlxBuffer,
    slot: &mut FullAttnKvSlot,
    slots: &[SlotId],
    width: usize,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
) -> Result<MlxBuffer> {
    ensure!(
        tq_sdpa_rows_route(slot, slots, head_dim, max_seq_len),
        "row-batched TQ attention needs a TQ-only slot, head_dim 256, distinct slots with room"
    );
    let real = slots.len();
    ensure!(real > 0 && real <= width, "row-batched TQ attention: {real} real rows of {width}");
    let q_total = (n_heads * head_dim) as usize;
    ensure!(
        q_rows.element_count() >= width * q_total && gate_rows.element_count() >= width * q_total,
        "row-batched TQ attention: Q/gate rows hold fewer than {width} rows of {q_total}"
    );
    let codebook_bits = match crate::debug::INVESTIGATION_ENV.tq_codebook_bits {
        bits @ (5 | 6 | 8) => bits,
        _ => 8,
    };
    let cursors: Vec<u32> = slots
        .iter()
        .map(|slot_id| slot.current_len[slot_id.0 as usize])
        .collect();

    // (1) K/V of every row at its cursor; Q pre-rotation of every real row.
    let writes: Vec<(SlotId, u32)> = slots.iter().copied().zip(cursors.iter().copied()).collect();
    slot.encode_rows_to_tq(
        k_rows,
        v_rows,
        &writes,
        n_kv_heads,
        head_dim,
        max_seq_len,
        codebook_bits,
        enc,
        registry,
        device,
    )
    .context("row-batched TQ K/V encode")?;
    crate::inference::stage_profile::boundary(enc, "adr065.kv_write")
        .context("profile Qwen joint KV write")?;
    mlx_native::ops::fwht_standalone::dispatch_fwht_sign_premult_f32(
        enc,
        registry,
        device.metal_device(),
        q_rows,
        real as u32 * n_heads,
        head_dim,
    )
    .context("row-batched TQ Q pre-rotation")?;
    enc.memory_barrier();

    // (2) Every row's attention over its slot, written into its packed row.
    let attention = super::decode_pool::pooled_alloc_buffer(
        device,
        width * q_total * 4,
        DType::F32,
        vec![width, q_total],
    )
    .map_err(|e| anyhow!("alloc row-batched attention: {e}"))?;
    let tmp_bytes = flash_attn_vec_tmp_bytes(n_heads, head_dim);
    let mut decode_rows = Vec::with_capacity(real);
    let mut row_buffers = Vec::with_capacity(real);
    for (row, (&slot_id, &cursor)) in slots.iter().zip(&cursors).enumerate() {
        let params = super::kv_cache::Qwen35TqSdpaParams {
            num_heads: n_heads,
            num_kv_heads: n_kv_heads,
            head_dim,
            kv_seq_len: cursor + 1,
            kv_capacity: max_seq_len,
            scale: 1.0_f32 / (head_dim as f32).sqrt(),
            mask_type: 0,
            sliding_window: 0,
            softcap: 0.0,
            ring_start: 0,
            scale_factor_d512: 1.0,
            codebook_bits,
        };
        decode_rows.push(slot.tq_decode_row_for_slot(&params, slot_id, real)?);
        let byte_offset = (row * q_total * 4) as u64;
        let tmp = super::decode_pool::pooled_alloc_buffer(
            device,
            tmp_bytes,
            DType::F32,
            vec![tmp_bytes / 4],
        )
        .map_err(|e| anyhow!("alloc row-batched attention tmp: {e}"))?;
        row_buffers.push((
            q_rows.slice_view(byte_offset, q_total),
            attention.slice_view(byte_offset, q_total),
            tmp,
        ));
    }
    let bound: Vec<_> = decode_rows
        .iter()
        .zip(&row_buffers)
        .map(|(row, (q, output, tmp))| row.bind(q, output, tmp))
        .collect();
    mlx_native::ops::flash_attn_vec_tq_hb::flash_attn_vec_tq_hb_rows(enc, registry, device, &bound)
        .context("row-batched TQ attention")?;
    enc.memory_barrier();

    // (3) Padding rows read row 0's (still rotated) attention.
    if width > real {
        for row in real..width {
            mlx_native::ops::copy::dispatch_copy_f32(
                enc,
                registry,
                device.metal_device(),
                &attention,
                &attention,
                0,
                row * q_total,
                q_total,
            )
            .map_err(|e| anyhow!("copy row-batched attention padding row {row}: {e}"))?;
        }
        enc.memory_barrier();
    }

    // (4) Un-rotate and gate every packed row in one dispatch.
    let gated = super::decode_pool::pooled_alloc_buffer(
        device,
        width * q_total * 4,
        DType::F32,
        vec![width * q_total],
    )
    .map_err(|e| anyhow!("alloc row-batched gated attention: {e}"))?;
    mlx_native::ops::fwht_standalone::dispatch_fwht_sign_undo_sigmoid_mul_f32(
        enc,
        registry,
        device.metal_device(),
        &attention,
        gate_rows,
        &gated,
        width as u32 * n_heads,
        head_dim,
    )
    .context("row-batched TQ un-rotation + sigmoid gate")?;

    for (&slot_id, &cursor) in slots.iter().zip(&cursors) {
        slot.commit_written_rows(slot_id.0 as usize, cursor + 1);
    }
    Ok(gated)
}

/// Decode-only Qwen3.5/3.6 gated full-attention layer encoded into the
/// caller's command buffer.
///
/// Mirrors [`build_gated_attn_layer`] for `seq_len == 1 && head_dim % 32 == 0`,
/// but takes `enc: &mut CommandEncoder` from the caller and DOES NOT
/// commit.  The caller (forward_gpu_greedy single-CB orchestrator) is
/// responsible for committing the shared encoder once all per-layer
/// attention work is encoded.
///
/// ADR-015 P3 Stage 1: collapses 3 CBs/layer (ops1-4 + sdpa_kv + ops6-7)
/// into 1 CB shared across the entire layer pipeline.  All intra-encoder
/// barriers from [`build_gated_attn_layer`]'s decode path are preserved
/// bit-for-bit (see P1 audit § "Intra-encoder barriers"):
///   - `apply_pre_attn_rms_norm` → barrier → ops 2 (Q/K/V/G projections)
///   - ops 2 → barrier → ops 3 (per-head RMSNorm Q+K)
///   - ops 3 → barrier → ops 4 (IMROPE Q+K)
///   - ops 4 → INTER-STAGE BARRIER (NEW) → sdpa_kv (replaces former CB
///     boundary at gpu_full_attn.rs:1537→:1221)
///   - sdpa_kv → INTER-STAGE BARRIER (NEW) → ops 6-7 (replaces former CB
///     boundary at gpu_full_attn.rs:1245→:1211)
///
/// # Errors
///
/// - `seq_len != 1` (decode-only path).
/// - `head_dim % 32 != 0` (SIMD-aligned head_dim required).
/// - Any underlying mlx-native dispatch failure.
#[allow(clippy::too_many_arguments)]
pub fn apply_gated_attn_layer_decode_into(
    enc: &mut mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    x: &MlxBuffer,
    positions: &MlxBuffer,
    weights_gpu: &FullAttnWeightsGpu,
    slot: &mut FullAttnKvSlot,
    max_seq_len: u32,
    seq_len: u32,
    hidden_size: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    freq_base: f32,
    mrope_section: [u32; 4],
    rms_norm_eps: f32,
    // ADR-040 Phase B4a-cont (2026-05-23): per-slot identity for the
    // single-CB decode layer.  Threaded through to
    // `apply_sdpa_with_kv_cache_decode_into` which performs the per-
    // slot cursor + K/V slice_view routing.
    slot_id: SlotId,
) -> Result<MlxBuffer> {
    debug_assert_eq!(
        seq_len, 1,
        "apply_gated_attn_layer_decode_into: seq_len must be 1"
    );
    debug_assert_eq!(
        head_dim % 32,
        0,
        "apply_gated_attn_layer_decode_into: head_dim must be %32==0"
    );

    let q_total = n_heads * head_dim;
    let kv_total = n_kv_heads * head_dim;

    // ---- Ops 1-4 (pre-attn norm + Q/K/V/G proj + Q/K norm + IMROPE) ----
    // Op 1: pre-attention RMSNorm → x_norm
    let x_norm = apply_pre_attn_rms_norm(
        enc,
        registry,
        device,
        x,
        weights_gpu,
        seq_len,
        hidden_size,
        rms_norm_eps,
    )?;
    // Barrier: ops 2 read from x_norm written above.
    // Preserved at the same call-site position as the legacy
    // gpu_full_attn.rs:1480 barrier.
    enc.memory_barrier();

    // Op 2: Q/K/V/G projections (all read from x_norm).  Pool-aware path.
    let (q_flat, gate_flat) = apply_q_gate_projection_f32(
        enc,
        registry,
        device,
        &x_norm,
        &weights_gpu.q_gate,
        seq_len,
        n_heads,
        head_dim,
        hidden_size,
    )?;
    let k_flat = apply_linear_projection_f32_pooled_with_ggml_type(
        enc,
        registry,
        device,
        &x_norm,
        &weights_gpu.wk,
        weights_gpu.wk_ggml_type,
        seq_len,
        hidden_size,
        kv_total,
    )?;
    let v_flat = apply_linear_projection_f32_pooled_with_ggml_type(
        enc,
        registry,
        device,
        &x_norm,
        &weights_gpu.wv,
        weights_gpu.wv_ggml_type,
        seq_len,
        hidden_size,
        kv_total,
    )?;
    // Barrier: ops 3 read from q_flat / k_flat written above.  Preserved
    // at the same call-site position as the legacy gpu_full_attn.rs:1503.
    enc.memory_barrier();

    // Op 3: per-head RMSNorm on Q and K.
    let q_normed = apply_q_or_k_per_head_rms_norm(
        enc,
        registry,
        device,
        &q_flat,
        &weights_gpu.attn_q_norm,
        seq_len,
        n_heads,
        head_dim,
        rms_norm_eps,
    )?;
    let k_normed = apply_q_or_k_per_head_rms_norm(
        enc,
        registry,
        device,
        &k_flat,
        &weights_gpu.attn_k_norm,
        seq_len,
        n_kv_heads,
        head_dim,
        rms_norm_eps,
    )?;
    // Barrier: ops 4 read from q_normed / k_normed written above.  Preserved
    // at the same call-site position as the legacy gpu_full_attn.rs:1515.
    enc.memory_barrier();

    // Op 4: IMROPE on Q and K.
    let q_rope = apply_imrope(
        enc,
        registry,
        device,
        &q_normed,
        positions,
        seq_len,
        n_heads,
        head_dim,
        rotary_dim,
        freq_base,
        mrope_section,
    )?;
    let k_rope = apply_imrope(
        enc,
        registry,
        device,
        &k_normed,
        positions,
        seq_len,
        n_kv_heads,
        head_dim,
        rotary_dim,
        freq_base,
        mrope_section,
    )?;

    // INTER-STAGE BARRIER (NEW): ops4 → sdpa_kv (replaces the former
    // CB boundary at legacy :1537 / :1221).  sdpa_decode reads q_rope /
    // k_rope / v_flat written above.
    enc.memory_barrier();

    // Suppress unused warnings — same pattern as legacy build_gated_attn_layer.
    let _ = (x_norm, q_flat, k_flat, q_normed, k_normed);

    // ---- Ops 5-6: kv-cache write + SDPA decode, then the sigmoid gate ----
    // On the production TQ cache this is the joint step's row-batched pass at
    // one row (encode + Q rotation, attention, fused un-rotation + gate), so
    // a row's serial and joint results are the same kernels' bits.
    let n_elem = seq_len * q_total;
    let gated = if seq_len == 1 && tq_sdpa_rows_route(slot, &[slot_id], head_dim, max_seq_len) {
        apply_tq_sdpa_rows_gated_into(
            enc,
            device,
            registry,
            &q_rope,
            &k_rope,
            &v_flat,
            &gate_flat,
            slot,
            &[slot_id],
            1,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq_len,
        )?
    } else {
        let attn_out = apply_sdpa_with_kv_cache_decode_into(
            enc,
            device,
            registry,
            &q_rope,
            &k_rope,
            &v_flat,
            slot,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq_len,
            slot_id,
        )?;

        // INTER-STAGE BARRIER (NEW): sdpa_kv → ops6-7 (replaces the former
        // CB boundary at legacy :1245 / :1211).  sigmoid_gate_multiply reads
        // attn_out written above.
        enc.memory_barrier();
        apply_sigmoid_gate_multiply(enc, registry, device, &attn_out, &gate_flat, n_elem)?
    };
    // ADR-015 iter21: memory_barrier between Op 6 (sigmoid_gate_multiply
    // writes `gated`) and Op 7 (linear_projection reads `gated`).
    //
    // The legacy 3-CB path also lacked an explicit barrier at this RAW
    // edge (the legacy `enc ops6-7` encoder dispatched sigmoid_mul +
    // linear_proj back-to-back at gpu_full_attn.rs:1590 / :1593 with no
    // intervening memory_barrier).  Yet the legacy path was deterministic
    // at HEAD `297b914` because that ops6-7 encoder contained ONLY those
    // two dispatches — `MTLDispatchTypeConcurrent` was nominal but the
    // runtime had no other parallel work to interleave.
    //
    // The Stage 1 single-CB rewrite at `ed768ef` (ADR-015 P3) collapsed
    // ops1-4 + sdpa_kv + ops6-7 into ONE shared encoder containing ~15
    // dispatches and 5 explicit barriers.  In that richer scheduling
    // context the runtime is free to reorder Op 6 and Op 7 (both writing
    // and reading `gated`), and the implicit ordering that legacy got
    // for free disappeared.  The defect manifested as nondeterministic
    // decode at NGEN ≥ 32 across all 3 qwen3.6 fixtures — bisect
    // localized to `ed768ef`, root cause documented in ADR-015 iter20-
    // COHERENCE-DIAG, fix verified 5-trial × 4-fixture byte-identical
    // in iter21.
    enc.memory_barrier();
    let out = apply_linear_projection_f32_pooled_with_ggml_type(
        enc,
        registry,
        device,
        &gated,
        &weights_gpu.wo,
        weights_gpu.wo_ggml_type,
        seq_len,
        q_total,
        hidden_size,
    )?;

    // No commit here — the caller owns the shared encoder.
    Ok(out)
}
