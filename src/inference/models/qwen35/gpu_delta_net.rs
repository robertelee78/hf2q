//! GPU-side weight containers and full forward-pass builder for the
//! Qwen3.5 Gated DeltaNet linear-attention layer (ADR-013 Decision 8, GPU path).
//!
//! This module bridges [`super::delta_net`]'s pure-Rust scalar reference
//! (the authoritative spec + test oracle) and the mlx-native GPU kernels.
//! It carries per-layer weights as `MlxBuffer` handles and exposes every
//! per-op dispatch as a small public function, composing them into
//! [`build_delta_net_layer`] — the end-to-end GPU forward pass.
//!
//! # Op order (mirrors the CPU ref verbatim — `delta_net.rs` step numbers)
//!
//! ```text
//!  1.  pre_norm         — RMSNorm(x, attn_norm, eps)            → x_norm [seq, H]
//!  2a. proj_qkv         — x_norm @ attn_qkv^T                   → qkv   [seq, QKV]
//!  2b. proj_z           — x_norm @ attn_gate^T                  → z     [seq, nv*dv]
//!  3.  ssm_conv_fwd     — causal 1D conv(qkv, ssm_conv1d, conv_state) → qkv_conv [seq, QKV]
//!  4.  split            — qkv_conv → Q [seq, nk, dk], K [seq, nk, dk], V [seq, nv, dv]
//!  5.  l2_norm_q        — L2Norm per head over dk               → Q_n
//!      l2_norm_k        — L2Norm per head over dk               → K_n
//!  6a. proj_alpha_logit — x_norm @ ssm_alpha^T + ssm_dt_bias    → alpha_logit [seq, nv]
//!  6b. proj_beta_logit  — x_norm @ ssm_beta^T                   → beta_logit  [seq, nv]
//!  6c. compute_g_beta   — g = softplus(alpha_logit) * exp(ssm_a); beta = sigmoid(beta_logit)
//!  7.  gated_delta_net  — GDN(Q_n, K_n, V, g, beta, state_in) → (attn_out, state_out)
//!  8.  ssm_norm_gate    — RMSNorm(attn_out, ssm_norm) * sigmoid(z) → gated
//!  9.  out_proj         — gated @ ssm_out^T                     → [seq, H]
//! ```
//!
//! # Layout notes
//!
//! All intermediate buffers are F32. The ssm_conv kernel uses
//! `[n_seqs, n_tokens, channels]` (token-major, channels innermost) for x/y,
//! and `[n_seqs, channels, K-1]` (channels outermost per seq) for state.
//! The kernel_w layout is `[channels, K]` (K innermost).
//!
//! The gated_delta_net kernel uses:
//! - q, k: `[n_tokens, n_k_heads, d_k]` (for n_seqs=1) — matches split output
//! - v: `[n_tokens, n_v_heads, d_v]`
//! - g, beta: `[n_tokens, n_v_heads]`
//! - state: `[d_k, d_v, n_v_heads, n_seqs]` — same as HybridKvCache recurrent layout
//!
//! # SSM conv state transpose
//!
//! The HybridKvCache `conv_state` buffer is zero-initialized and then written
//! by the ssm_conv state-update kernel in `[n_seqs, channels, K-1]` layout
//! (kernel layout). On first call the zero buffer is valid in any layout;
//! on subsequent calls we pass back what the kernel wrote. A CPU-side transpose
//! is performed on `old_state` read from the cache to convert from the buffer's
//! runtime layout into the kernel's expected layout. This mirrors P7b's
//! approach for the SDPA permute.
//!
//! # Kernel_w transpose
//!
//! The GGUF/CPU ref stores `ssm_conv1d` as `[K, channels]` (K outermost). The
//! ssm_conv kernel expects `[channels, K]` (K innermost). We transpose once at
//! upload time via `DeltaNetWeightsGpu::from_cpu` so the hot path pays no cost.
//!
//! # ADR status
//!
//! P8b: every op wired, parity test targets |GPU−CPU|∞ < 1e-3 F32.

use anyhow::{anyhow, Context, Result};
use mlx_native::ops::chunk_gated_delta_rule::{
    dispatch_chunk_gated_delta_rule_fwd, dispatch_chunk_gated_delta_rule_fwd_with_arena,
    ChunkGatedDeltaRuleParams, ChunkInternalArena, FIXED_BT,
};
use mlx_native::ops::compute_g_beta::dispatch_compute_g_beta;
use mlx_native::ops::dense_gemv_bf16::dense_gemv_bf16_f32;
use mlx_native::ops::dense_mm_bf16::{dense_matmul_bf16_f32_tensor, DenseMmBf16F32Params};
use mlx_native::ops::elementwise::{cast, scalar_mul_f32, CastDirection};
use mlx_native::ops::gated_delta_net::{
    build_gated_delta_net_params, dispatch_gated_delta_net, GatedDeltaNetParams,
};
// ADR-015 iter56/iter59 + ADR-013 P21 stage-4 — `simd_sum` GDN variant.
// Drop-in replacement for `dispatch_gated_delta_net` for decode (n_tokens=1)
// AND autoregressive prefill (Stage-4 unconditional when D_k % 32 == 0 &&
// D_k <= 128). Eliminates the 128-thread threadgroup_barrier stalls and fits
// the state row in registers (NSG=4 for D_k=128 → 16 bytes/thread).
//
// iter59 verified byte-identical output vs legacy kernel for n_tokens
// ∈ {1..32} in mlx-native/tests/test_gated_delta_net_decode.rs
// multi_token_nsg_*; Stage-4 measured 2.04x prefill speedup at pp726 with
// peer-parity coherence preserved through the entire seq_len range.
//
// iter66a rebase reconciliation: iter59-mtnsg's original `seq_len <= 32`
// upper bound was superseded by Stage-4's unconditional dispatch (measured
// gain holds through long-prefill); the decode-path NSG eligibility check
// at the build_delta_net_layer decode site (around line ~1547) is iter59's
// surviving distinct contribution that target Stage-4 did not cover.
use mlx_native::ops::gated_delta_net_decode::dispatch_gated_delta_net_decode;
use mlx_native::ops::l2_norm::dispatch_l2_norm;
use mlx_native::ops::qkv_split::{dispatch_qkv_split_f32, QkvSplitParams};
use mlx_native::ops::quantized_matmul_ggml::{GgmlQuantizedMatmulParams, GgmlType};
use mlx_native::ops::repeat_tiled::{dispatch_repeat_tiled_f32, RepeatTiledParams};
use mlx_native::ops::rms_norm;
use mlx_native::ops::ssm_conv::{dispatch_ssm_conv, dispatch_ssm_conv_with_capture, SsmConvParams};
use mlx_native::ops::transpose::transpose_2d;
// ADR-015 iter14: `build_ssm_norm_gate_params` lifted inline to
// `pooled_alloc_buffer` at every call site for unretained-refs ARC anchoring.
use mlx_native::ops::ssm_norm_gate::dispatch_ssm_norm_gate;
use mlx_native::{metal, DType, KernelRegistry, MlxBuffer, MlxDevice};

use super::delta_net::DeltaNetLayerWeights;
use super::encoder_stage::LayerEncoder;
use super::execution_dispatch::quantized_matmul_ggml;
use super::gpu_full_attn::{download_f32, upload_f32, upload_f32_weight, upload_q4_0_from_f32};
use crate::debug::INVESTIGATION_ENV;
use crate::serve::multi_seq_kv::SlotId;

/// Materialize the final per-token convolution capture into the inactive
/// ping-pong state buffer before the caller flips it current.
///
/// `dispatch_ssm_conv_with_capture` writes every state as
/// `[token, K-1, channels]`, but deliberately does not write the ordinary
/// `[channels, K-1]` `conv_state_out`. Speculative verification still flips
/// the ping-pong pair exactly once, so leaving `conv_state_out` untouched
/// would make stale state current after a fully accepted block. A view of
/// the last capture row plus the existing transpose kernel closes that gap in
/// the same command buffer; no host readback or second convolution is needed.
#[allow(clippy::too_many_arguments)]
fn materialize_final_conv_capture(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &metal::DeviceRef,
    conv_capture: &MlxBuffer,
    conv_state_out: &MlxBuffer,
    seq_len: u32,
    channels: u32,
    k_width: u32,
) -> Result<()> {
    let k_minus_one = k_width
        .checked_sub(1)
        .context("captured convolution requires k_width >= 2")? as usize;
    let channels = channels as usize;
    let per_token = k_minus_one
        .checked_mul(channels)
        .context("captured convolution row size overflow")?;
    let last_row = (seq_len as usize)
        .checked_sub(1)
        .context("captured convolution requires a non-empty token batch")?;
    let byte_offset = last_row
        .checked_mul(per_token)
        .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>()))
        .context("captured convolution byte offset overflow")?;
    let final_capture = conv_capture.slice_view(byte_offset as u64, per_token);
    encoder.memory_barrier();
    transpose_2d(
        encoder,
        registry,
        device,
        &final_capture,
        conv_state_out,
        k_minus_one,
        channels,
        DType::F32,
    )
    .context("transpose final convolution capture into ping-pong state")?;
    Ok(())
}

/// Wave 5b iter 5 — chunk-pipeline prefill threshold.
///
/// Prefill seq_lens strictly greater than this value (and a multiple of
/// `mlx_native::ops::chunk_gated_delta_rule::FIXED_BT = 64`) are eligible
/// to dispatch through the chunk-parallel delta-rule pipeline when
/// `HF2Q_CHUNK_SCAN_PREFILL=1` (with `HF2Q_UNSAFE_EXPERIMENTS=1` ack) is
/// set. Below this threshold the autoregressive per-token path always
/// runs (the chunk pipeline's setup cost is not amortized).
///
/// Equal to `FIXED_BT` so that "strictly greater" implies "at least one
/// full chunk past the chunk-1 boundary", giving the chunk pipeline the
/// minimum 2-chunk shape (T=128) where its parallelism wins.
pub const CHUNK_THRESHOLD: u32 = 64;

/// Wave 5b iter 5 — chunk-pipeline eligibility predicate for the Qwen3.6
/// delta-net forward path.
///
/// Returns `true` when:
/// - `HF2Q_CHUNK_SCAN_PREFILL=1` is set (with `HF2Q_UNSAFE_EXPERIMENTS=1` ack), AND
/// - `seq_len > CHUNK_THRESHOLD` (more than one full chunk past the boundary), AND
/// - `seq_len % FIXED_BT == 0` (chunk pipeline requires `t % bt == 0`), AND
/// - `d_k ∈ {128, 256}` (chunk pipeline supports K=128 natively;
///   ADR-033 §Pi Task #25 iter 19-22 added K=256 native variants
///   `chunk_inter_state_bf16_k256` + `chunk_o_bf16_k256` to support
///   Qwen3.6 head_dim=256).
///
/// All four must hold; any single failure routes to the autoregressive path.
pub(super) fn chunk_path_eligible(seq_len: u32, d_k: u32) -> bool {
    super::execution_dispatch::chunk_scan_prefill_enabled(INVESTIGATION_ENV.chunk_scan_prefill)
        && seq_len > CHUNK_THRESHOLD
        && seq_len % mlx_native::ops::chunk_gated_delta_rule::FIXED_BT == 0
        && (d_k == mlx_native::ops::chunk_gated_delta_rule::MAX_K // 128
            || d_k == mlx_native::ops::chunk_gated_delta_rule_bank_split::BANK_SPLIT_K)
    // 256
}

// ──────────────────────────────────────────────────────────────────────
// ADR-040 Phase A2b-cont — forward-path linear-attn dispatch slot routing
// ──────────────────────────────────────────────────────────────────────
//
// Closes the iter-A2b §6.1.23 deferral block: the ~15 `n_seqs = 1u32`
// hard-codes in this file represent an *intrinsic per-slot per-step*
// dispatch contract — the forward path generates one slot's tokens at
// a time, so the kernel is invoked with `n_seqs=1` PER CALL. What the
// A2b-cont lift adds is a `slot_id: SlotId` parameter on the three
// `build_delta_net_layer*` entry points so that the multi-seq
// `LinearAttnStateSlot` buffers (`conv_state`, `conv_state_scratch`,
// `recurrent`, `recurrent_scratch`, `capture_states`,
// `conv_capture_states`) are `slice_view`-narrowed to the per-slot
// region BEFORE being handed to the dispatch helpers (mlx-native).
//
// Layout proofs (verbatim from §6.1.23 / kv_cache.rs:7459-7475):
//
//   - recurrent / recurrent_scratch:
//       `[D_k, D_v, n_v_heads, n_seqs]`  col-major
//       per_seq_elems = D_k * D_v * n_v_heads
//       slot s byte_offset = s * per_seq_elems * 4   (F32)
//
//   - conv_state / conv_state_scratch:
//       `[channels, K-1, n_seqs]`  col-major
//       per_seq_elems = channels * (K-1)
//       slot s byte_offset = s * per_seq_elems * 4
//
//   - capture_states (recurrent capture, ADR-034 task #90 Step 3):
//       `[D_k, D_v, n_v_heads, n_tokens_max, n_seqs]`  col-major
//       per_seq_elems = D_k * D_v * n_v_heads * n_tokens_max
//       slot s byte_offset = s * per_seq_elems * 4
//
//   - conv_capture_states (conv1d capture, Step 4c):
//       `[n_seqs, n_tokens_max, K-1, channels]`  row-major (n_seqs OUTERMOST)
//       per_seq_elems = n_tokens_max * (K-1) * channels
//       slot s byte_offset = s * per_seq_elems * 4
//
// For `SlotId(0)` every byte_offset is 0 and every `slice_view` returns
// a buffer whose element_count exactly equals the kernel's single-seq
// validation target — so SlotId(0) is byte-equivalent to the pre-A2b-cont
// hard-coded path (pinned by H138).
//
// The kernel-side `n_seqs = 1u32` parameter is left in place by design:
// the hf2q forward path is per-slot per-step (multi-seq batched dispatch
// would require a single SDPA cross-batch which the autoregressive
// recurrence + chunk pipeline do not support cross-slot today). The
// `n_seqs=1u32` literals in this file therefore document a kernel-
// intrinsic single-seq dispatch contract, NOT a multi-seq capability
// gap. The capability gap was at the *buffer view* level, and is closed
// by the slot-region helpers below.

/// Per-slot byte offset + element count for the linear-attn `recurrent`
/// buffer of shape `[D_k, D_v, n_v_heads, n_seqs]` F32 (col-major).
///
/// Returns `(byte_offset, n_elements)` so the caller can:
///
/// ```ignore
/// let slot_view = recurrent.slice_view(byte_offset, n_elements);
/// ```
///
/// For `SlotId(0)` returns `(0, D_k * D_v * n_v_heads)` — a slice_view
/// with byte_offset 0 is byte-equivalent to passing the underlying
/// buffer directly when the kernel reads only single-seq sized state.
#[inline]
fn slot_recurrent_region(slot_id: SlotId, d_k: u32, d_v: u32, n_v_heads: u32) -> (u64, usize) {
    let n_elements = (d_k as usize) * (d_v as usize) * (n_v_heads as usize);
    let byte_offset = (slot_id.0 as u64)
        .checked_mul(n_elements as u64)
        .and_then(|e| e.checked_mul(std::mem::size_of::<f32>() as u64))
        .expect("slot recurrent byte offset overflow (slot * D_k * D_v * n_v_heads * 4)");
    (byte_offset, n_elements)
}

/// Per-slot byte offset + element count for the linear-attn `conv_state`
/// buffer of shape `[channels, K-1, n_seqs]` F32 (col-major).
#[inline]
fn slot_conv_state_region(slot_id: SlotId, conv_channels: u32, k_minus_one: u32) -> (u64, usize) {
    let n_elements = (conv_channels as usize) * (k_minus_one as usize);
    let byte_offset = (slot_id.0 as u64)
        .checked_mul(n_elements as u64)
        .and_then(|e| e.checked_mul(std::mem::size_of::<f32>() as u64))
        .expect("slot conv_state byte offset overflow (slot * channels * (K-1) * 4)");
    (byte_offset, n_elements)
}

/// Per-slot byte offset + element count for the linear-attn recurrent
/// `capture_states` buffer of shape
/// `[D_k, D_v, n_v_heads, n_tokens_max, n_seqs]` F32 (col-major;
/// n_seqs OUTERMOST). Per-slot per_seq_elems = D_k * D_v * n_v_heads *
/// n_tokens_max — matches the kernel-side `capture_required =
/// n_tokens * state_elems` at `n_seqs=1` per
/// `mlx-native/.../gated_delta_net_decode.rs:307-320` when
/// `n_tokens_max >= seq_len`.
///
/// `n_tokens_max` MUST be derived from the buffer's actual allocation
/// (capture_states.element_count() / (D_k * D_v * n_v_heads * n_seqs))
/// rather than from a forward-path local — callers can pass it as the
/// per-slot stride directly.
#[inline]
fn slot_capture_states_region(
    slot_id: SlotId,
    d_k: u32,
    d_v: u32,
    n_v_heads: u32,
    n_tokens_max: u32,
) -> (u64, usize) {
    let per_seq_elems =
        (d_k as usize) * (d_v as usize) * (n_v_heads as usize) * (n_tokens_max as usize);
    let byte_offset = (slot_id.0 as u64)
        .checked_mul(per_seq_elems as u64)
        .and_then(|e| e.checked_mul(std::mem::size_of::<f32>() as u64))
        .expect("slot capture_states byte offset overflow");
    (byte_offset, per_seq_elems)
}

/// Per-slot byte offset + element count for the linear-attn conv
/// `conv_capture_states` buffer of shape
/// `[n_seqs, n_tokens_max, K-1, channels]` F32 (row-major;
/// n_seqs OUTERMOST). Per-slot per_seq_elems = n_tokens_max * (K-1)
/// * channels.
#[inline]
fn slot_conv_capture_region(
    slot_id: SlotId,
    conv_channels: u32,
    k_minus_one: u32,
    n_tokens_max: u32,
) -> (u64, usize) {
    let per_seq_elems = (n_tokens_max as usize) * (k_minus_one as usize) * (conv_channels as usize);
    let byte_offset = (slot_id.0 as u64)
        .checked_mul(per_seq_elems as u64)
        .and_then(|e| e.checked_mul(std::mem::size_of::<f32>() as u64))
        .expect("slot conv_capture byte offset overflow");
    (byte_offset, per_seq_elems)
}

/// Convenience bundle: the four slot-narrowed ping-pong buffer views
/// produced by [`narrow_la_ping_pong_to_slot`]. Each view is a
/// zero-copy [`MlxBuffer`] clone with `byte_offset` set to the per-slot
/// region's start; for `SlotId(0)` every view is byte-equivalent to
/// the input buffer (offset == 0).
///
/// The `_capture_*` variants are produced separately by
/// [`narrow_capture_states_to_slot`] / [`narrow_conv_capture_to_slot`]
/// when the caller's K=N spec-decode arms are active.
pub(super) struct LaPingPongSlotView {
    pub(super) conv_state_in: MlxBuffer,
    pub(super) conv_state_out: MlxBuffer,
    pub(super) recurrent_in: MlxBuffer,
    pub(super) recurrent_out: MlxBuffer,
}

#[inline]
pub(super) fn narrow_la_ping_pong_to_slot(
    conv_state_in: &MlxBuffer,
    conv_state_out: &MlxBuffer,
    recurrent_in: &MlxBuffer,
    recurrent_out: &MlxBuffer,
    slot_id: SlotId,
    d_k: u32,
    d_v: u32,
    n_v_heads: u32,
    conv_channels: u32,
    k_minus_one: u32,
) -> LaPingPongSlotView {
    let (rec_off, rec_n) = slot_recurrent_region(slot_id, d_k, d_v, n_v_heads);
    let (conv_off, conv_n) = slot_conv_state_region(slot_id, conv_channels, k_minus_one);
    LaPingPongSlotView {
        conv_state_in: conv_state_in.slice_view(conv_off, conv_n),
        conv_state_out: conv_state_out.slice_view(conv_off, conv_n),
        recurrent_in: recurrent_in.slice_view(rec_off, rec_n),
        recurrent_out: recurrent_out.slice_view(rec_off, rec_n),
    }
}

#[inline]
fn narrow_capture_states_to_slot(
    capture: &MlxBuffer,
    slot_id: SlotId,
    d_k: u32,
    d_v: u32,
    n_v_heads: u32,
    n_seqs_alloc: u32,
    active_tokens: u32,
) -> MlxBuffer {
    // Derive n_tokens_max from the buffer's actual element count so a
    // forward-path mis-sizing surfaces inside the dispatcher's
    // validator (capture_required >= seq_len * state_elems for
    // n_seqs=1) rather than as a silent slot-zero write.
    let state_elems = (d_k as usize) * (d_v as usize) * (n_v_heads as usize);
    let total = capture.element_count();
    let per_seq_elems = total / (n_seqs_alloc as usize).max(1);
    debug_assert_eq!(
        per_seq_elems * (n_seqs_alloc as usize),
        total,
        "capture_states total ({}) must divide evenly by n_seqs ({})",
        total,
        n_seqs_alloc,
    );
    let n_tokens_max = if state_elems == 0 {
        0
    } else {
        per_seq_elems / state_elems
    };
    debug_assert!(active_tokens as usize <= n_tokens_max);
    let (off, _) = slot_capture_states_region(slot_id, d_k, d_v, n_v_heads, n_tokens_max as u32);
    capture.slice_view(off, state_elems * active_tokens as usize)
}

#[inline]
fn narrow_conv_capture_to_slot(
    conv_capture: &MlxBuffer,
    slot_id: SlotId,
    conv_channels: u32,
    k_minus_one: u32,
    n_seqs_alloc: u32,
    active_tokens: u32,
) -> MlxBuffer {
    let total = conv_capture.element_count();
    let per_seq_elems = total / (n_seqs_alloc as usize).max(1);
    debug_assert_eq!(
        per_seq_elems * (n_seqs_alloc as usize),
        total,
        "conv_capture_states total ({}) must divide evenly by n_seqs ({})",
        total,
        n_seqs_alloc,
    );
    let per_token_elems = (conv_channels as usize) * (k_minus_one as usize);
    let n_tokens_max = if per_token_elems == 0 {
        0
    } else {
        per_seq_elems / per_token_elems
    };
    debug_assert!(active_tokens as usize <= n_tokens_max);
    let (off, _) =
        slot_conv_capture_region(slot_id, conv_channels, k_minus_one, n_tokens_max as u32);
    conv_capture.slice_view(off, per_token_elems * active_tokens as usize)
}

/// `n_seqs` field for the kernel-side `GatedDeltaNetParams` /
/// `SsmConvParams` — fixed at 1 by design. See the long comment block
/// at the top of "ADR-040 Phase A2b-cont — forward-path linear-attn
/// dispatch slot routing" for the rationale: the hf2q forward path is
/// per-slot per-step, and per-slot multi-seq routing is realized via
/// `slice_view` on the cache buffers BEFORE dispatch (not via the
/// kernel's batched `n_seqs` axis). Centralized here so the audit
/// surface is small and grep-stable for future iters.
pub(super) const FORWARD_DISPATCH_N_SEQS: u32 = 1;

/// Mirror of the per-layer `qkv_channels = 2 * n_k_heads * d_k +
/// n_v_heads * d_v` formula used at every `build_delta_net_layer*`
/// entry. Centralized so the A2b-cont slot-region helpers above can
/// compute the conv_channels axis without duplicating the formula.
#[inline]
fn qkv_channels_for(n_k_heads: u32, n_v_heads: u32, d_k: u32, d_v: u32) -> u32 {
    2 * n_k_heads * d_k + n_v_heads * d_v
}

// ================================================================
// GPU weight container
// ================================================================

/// GPU-side weight handles for a single Qwen3.5 Gated DeltaNet layer.
///
/// Large projection weights (attn_qkv, attn_gate, ssm_alpha, ssm_beta,
/// ssm_out) are pre-cast to BF16 at load time to avoid per-inference
/// F32→BF16 casts in `apply_proj` (previously ~69ms per token across
/// 30 delta-net layers). Small weights (norms, conv, dt_bias, ssm_a)
/// stay F32 because they are consumed by custom kernels that require F32.
/// `ssm_conv1d_gpu` is stored transposed relative to the CPU/GGUF format
/// (see module-level layout notes).
#[derive(Clone)]
pub struct DeltaNetWeightsGpu {
    pub attn_norm: MlxBuffer,
    /// Post-attention RMSNorm weight: `[hidden_size]`.
    /// Applied to the residual stream after attention, before the FFN.
    pub post_attn_norm: MlxBuffer,
    /// QKV concat projection `[qkv_channels, hidden_size]` — GGUF row-major.
    pub attn_qkv: MlxBuffer,
    pub attn_qkv_ggml_type: GgmlType,
    /// Z-gate projection `[nv*dv, hidden_size]`.
    pub attn_gate: MlxBuffer,
    pub attn_gate_ggml_type: GgmlType,
    /// SSM conv1d kernel, transposed to `[qkv_channels, K]` for the GPU kernel.
    pub ssm_conv1d: MlxBuffer,
    /// Alpha logit projection `[nv, hidden_size]`.
    pub ssm_alpha: MlxBuffer,
    pub ssm_alpha_ggml_type: GgmlType,
    /// Alpha time-step bias `[nv]` — GPU buffer.
    pub ssm_dt_bias: MlxBuffer,
    /// Alpha time-step bias `[nv]` — CPU copy, avoids GPU download on hot path.
    pub ssm_dt_bias_cpu: Vec<f32>,
    /// Beta logit projection `[nv, hidden_size]`.
    pub ssm_beta: MlxBuffer,
    pub ssm_beta_ggml_type: GgmlType,
    /// Log-decay base `[nv]` — GPU buffer.
    pub ssm_a: MlxBuffer,
    /// Log-decay base `[nv]` — CPU copy, avoids GPU download on hot path.
    pub ssm_a_cpu: Vec<f32>,
    /// Output per-head RMSNorm `[dv]`, broadcast across value heads.
    pub ssm_norm: MlxBuffer,
    /// Output per-head RMSNorm `[dv]` — CPU copy for apply_ssm_norm_and_gate.
    pub ssm_norm_cpu: Vec<f32>,
    /// Output projection `[hidden_size, nv*dv]`.
    pub ssm_out: MlxBuffer,
    pub ssm_out_ggml_type: GgmlType,
    /// Width-32 load-once prepared planes of the large projections. Shared by
    /// clones and dropped with the last one, so model replacement cannot
    /// retain stale GPU buffers.
    pub(crate) prepared_m32: std::sync::Arc<super::prepared_projection::DeltaNetPlanes>,
}

impl DeltaNetWeightsGpu {
    /// Upload [`DeltaNetLayerWeights`] (CPU f32) to Metal buffers.
    ///
    /// Transposes `ssm_conv1d` from `[K, channels]` (CPU/GGUF) to
    /// `[channels, K]` (kernel layout) at upload time.
    pub fn from_cpu(
        weights: &DeltaNetLayerWeights,
        device: &MlxDevice,
        k_width: usize,
        qkv_channels: usize,
    ) -> Result<Self> {
        // Transpose ssm_conv1d: [K, channels] → [channels, K].
        let conv1d_t =
            transpose_k_channels_to_channels_k(&weights.ssm_conv1d, k_width, qkv_channels);
        Ok(Self {
            // Small F32 weights: consumed by custom kernels (rms_norm, ssm_conv,
            // compute_g_beta, ssm_norm_gate) that require F32 input.  W-5b.7
            // iter 2: registered with the weight pool's residency set via the
            // `_weight` helper so they're pinned for cold first-forward.
            attn_norm: upload_f32_weight(&weights.attn_norm, device)?,
            post_attn_norm: upload_f32_weight(&weights.post_attn_norm, device)?,
            ssm_conv1d: upload_f32_weight(&conv1d_t, device)?,
            ssm_dt_bias: upload_f32_weight(&weights.ssm_dt_bias, device)?,
            ssm_dt_bias_cpu: weights.ssm_dt_bias.clone(),
            ssm_a: upload_f32_weight(&weights.ssm_a, device)?,
            ssm_a_cpu: weights.ssm_a.clone(),
            ssm_norm: upload_f32_weight(&weights.ssm_norm, device)?,
            ssm_norm_cpu: weights.ssm_norm.clone(),
            // Large projection weights: quantized to Q4_0 GGML blocks for 3.56×
            // bandwidth reduction vs BF16.  Uses quantized_matmul_ggml dispatch_mv
            // (decode) / dispatch_mm (prefill) — same deterministic kernel as FFN.
            attn_qkv: upload_q4_0_from_f32(&weights.attn_qkv, device)?,
            attn_qkv_ggml_type: GgmlType::Q4_0,
            attn_gate: upload_q4_0_from_f32(&weights.attn_gate, device)?,
            attn_gate_ggml_type: GgmlType::Q4_0,
            ssm_alpha: upload_q4_0_from_f32(&weights.ssm_alpha, device)?,
            ssm_alpha_ggml_type: GgmlType::Q4_0,
            ssm_beta: upload_q4_0_from_f32(&weights.ssm_beta, device)?,
            ssm_beta_ggml_type: GgmlType::Q4_0,
            ssm_out: upload_q4_0_from_f32(&weights.ssm_out, device)?,
            ssm_out_ggml_type: GgmlType::Q4_0,
            prepared_m32: Default::default(),
        })
    }

}

// ================================================================
// Layout helpers
// ================================================================

/// Transpose a `[K, channels]` flat buffer to `[channels, K]`.
/// CPU/GGUF stores conv kernel as K outermost; the ssm_conv Metal kernel
/// reads `kernel_w[k, c]` at offset `c * K + k`.
fn transpose_k_channels_to_channels_k(src: &[f32], k: usize, channels: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; k * channels];
    for ki in 0..k {
        for c in 0..channels {
            // src[ki, c] = src[ki * channels + c]
            // dst[c, ki] = dst[c * k + ki]
            dst[c * k + ki] = src[ki * channels + c];
        }
    }
    dst
}

/// Transpose conv_state from `[K-1, channels]` (CPU/HybridKvCache zero init)
/// to the kernel's `[channels, K-1]` layout.
///
/// For n_seqs=1: the kernel reads `state[i, c, s]` at `c * (K-1) + i`.
/// The zero-initialized kv_cache buffer (or CPU ref's `[K-1, channels]`) has
/// `state[i * channels + c]`. This performs the conversion.
fn transpose_state_km1_c_to_c_km1(src: &[f32], km1: usize, channels: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; km1 * channels];
    for i in 0..km1 {
        for c in 0..channels {
            // src[i, c] = src[i * channels + c]
            // dst[c, i] = dst[c * km1 + i]
            dst[c * km1 + i] = src[i * channels + c];
        }
    }
    dst
}

/// Transpose conv_state from `[channels, K-1]` (kernel output) back to
/// `[K-1, channels]` (CPU ref / HybridKvCache layout convention).
fn transpose_state_c_km1_to_km1_c(src: &[f32], km1: usize, channels: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; km1 * channels];
    for c in 0..channels {
        for i in 0..km1 {
            // src[c, i] = src[c * km1 + i]
            // dst[i, c] = dst[i * channels + c]
            dst[i * channels + c] = src[c * km1 + i];
        }
    }
    dst
}

// ================================================================
// Individual op dispatchers
// ================================================================

/// Apply pre-attention RMSNorm to the residual stream input.
///
/// Output: `[seq_len, hidden_size]` F32.
pub fn apply_pre_norm(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    norm_weight: &MlxBuffer,
    seq_len: u32,
    hidden_size: u32,
    eps: f32,
) -> Result<MlxBuffer> {
    // ADR-012 §Optimize / Task #15: route per-decode-token scratch allocations
    // through the thread-local arena pool to amortize Metal `newBuffer` overhead.
    let out = super::decode_pool::pooled_alloc_buffer(
        device,
        (seq_len * hidden_size) as usize * 4,
        DType::F32,
        vec![seq_len as usize, hidden_size as usize],
    )
    .map_err(|e| anyhow!("alloc pre_norm out: {e}"))?;
    let mut params = super::decode_pool::pooled_alloc_buffer(device, 8, DType::F32, vec![2])
        .map_err(|e| anyhow!("alloc params: {e}"))?;
    {
        let s = params.as_mut_slice::<f32>().map_err(|e| anyhow!("{e}"))?;
        s[0] = eps;
        s[1] = hidden_size as f32;
    }
    crate::inference::native_observation::witness_command_rms_norm(
        encoder,input,seq_len as usize,hidden_size as usize,|encoder| {
        rms_norm::dispatch_rms_norm(
        encoder,
        registry,
        device.metal_device(),
        input,
        norm_weight,
        &out,
        &params,
        seq_len,
        hidden_size,
    )
    .context("dispatch_rms_norm pre_norm")
    })?;
    Ok(out)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Bf16ProjectionRoute {
    Gemv,
    TensorMm,
}

/// Select the source-BF16 projection route without inspecting process state.
///
/// The published mlx-native v0.11.1 GEMV kernel processes two output rows
/// per threadgroup and forms both row pointers before guarding the second
/// write. Until the native odd-width path is hardened, keep odd `N` on the
/// tensor-MM route. All Qwen3.8 DeltaNet projection widths are even.
fn bf16_projection_route(seq_len: u32, out_features: u32) -> Bf16ProjectionRoute {
    if seq_len == 1 && out_features % 2 == 0 {
        Bf16ProjectionRoute::Gemv
    } else {
        Bf16ProjectionRoute::TensorMm
    }
}

/// Apply a single linear projection: `output = input @ weight^T`.
///
/// Dispatches based on weight dtype:
/// - **U8** (Q4_0 GGML blocks): `quantized_matmul_ggml` (dispatch_mv for M=1 decode,
///   dispatch_mm for M>8 prefill). 3.56× less bandwidth than BF16; deterministic.
/// - **BF16**: paired-row GEMV for M=1 decode with even output width, otherwise
///   `dense_matmul_bf16_f32_tensor` (MMA tensor-core tiled GEMM).
/// - **F32**: inline cast to BF16 then MMA GEMM (legacy path).
///
/// Requires `in_features >= 32`.
pub fn apply_proj(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    seq_len: u32,
    in_features: u32,
    out_features: u32,
) -> Result<MlxBuffer> {
    apply_proj_with_ggml_type(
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
pub fn apply_proj_with_ggml_type(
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
    let out_bytes = (seq_len * out_features) as usize * 4;
    let mut dst = super::decode_pool::pooled_alloc_buffer(
        device,
        out_bytes,
        DType::F32,
        vec![seq_len as usize, out_features as usize],
    )
    .map_err(|e| anyhow!("alloc proj out: {e}"))?;

    match weight.dtype() {
        DType::U8 => {
            // Native GGML block path — storage type is part of the weight
            // contract and must never be guessed from DType::U8.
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
            if input.dtype() != DType::F32 || dst.dtype() != DType::F32 {
                return Err(anyhow!(
                    "apply_proj BF16 requires F32 input/output, got input={:?} output={:?}",
                    input.dtype(),
                    dst.dtype()
                ));
            }
            let params = DenseMmBf16F32Params {
                m: seq_len,
                n: out_features,
                k: in_features,
                src0_batch: 1,
                src1_batch: 1,
            };
            match bf16_projection_route(seq_len, out_features) {
                Bf16ProjectionRoute::Gemv => {
                    dense_gemv_bf16_f32(
                        encoder, registry, device, weight, input, &mut dst, &params,
                    )
                    .context("dense_gemv_bf16_f32 proj M=1")?;
                }
                Bf16ProjectionRoute::TensorMm => {
                    dense_matmul_bf16_f32_tensor(
                        encoder, registry, device, weight, input, &mut dst, &params,
                    )
                    .context("dense_matmul_bf16_f32_tensor proj")?;
                }
            }
        }
        DType::F32 => {
            crate::inference::native_codecs::project_f32(
                encoder, registry, device, input, weight, &dst, seq_len, in_features, out_features,
            )?;
        }
        other => {
            return Err(anyhow!("apply_proj: unsupported weight dtype {:?}", other));
        }
    }
    Ok(dst)
}

/// Allocate and prepare all SSM conv buffers, returning them for dispatch.
///
/// This helper allocates the output y buffer, new_state_buf, params_buf,
/// and uploads old_state (transposed). Caller is responsible for dispatch.
///
/// Returns `(old_state_buf, new_state_buf, y, params_buf, conv_params)`.
pub fn prepare_ssm_conv_buffers(
    device: &MlxDevice,
    old_conv_state_km1_c: &[f32], // [K-1, channels] CPU layout
    seq_len: u32,
    qkv_channels: u32,
    k_width: u32,
) -> Result<(MlxBuffer, MlxBuffer, MlxBuffer, MlxBuffer, SsmConvParams)> {
    let km1 = (k_width - 1) as usize;
    let channels = qkv_channels as usize;

    // Transpose old_state from [K-1, channels] → [channels, K-1] for the kernel.
    let old_state_ck = transpose_state_km1_c_to_c_km1(old_conv_state_km1_c, km1, channels);
    let old_state_buf = upload_f32(&old_state_ck, device)?;

    let s_elems = km1 * channels;
    let new_state_buf = device
        .alloc_buffer(s_elems * 4, DType::F32, vec![channels, km1])
        .map_err(|e| anyhow!("alloc new_state_buf: {e}"))?;

    let y = device
        .alloc_buffer(
            (seq_len * qkv_channels) as usize * 4,
            DType::F32,
            vec![seq_len as usize, qkv_channels as usize],
        )
        .map_err(|e| anyhow!("alloc ssm_conv y: {e}"))?;

    let mut params_buf = device
        .alloc_buffer(4 * 4, DType::U32, vec![4])
        .map_err(|e| anyhow!("alloc ssm_conv params: {e}"))?;
    {
        let s = params_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow!("{e}"))?;
        s[0] = qkv_channels;
        s[1] = seq_len;
        // ADR-040 §6.1.51 (iter-A2b-cont-test-helpers) — routed through
        // the centralizing `FORWARD_DISPATCH_N_SEQS` const seam established
        // by §6.1.40.  Value is still 1 (intrinsic per-slot per-step
        // dispatch contract); the indirection documents the audit surface.
        s[2] = FORWARD_DISPATCH_N_SEQS;
        s[3] = k_width;
    }

    let conv_params = SsmConvParams {
        channels: qkv_channels,
        n_tokens: seq_len,
        // ADR-040 §6.1.51 (iter-A2b-cont-test-helpers) — see s[2] above.
        n_seqs: FORWARD_DISPATCH_N_SEQS,
        k_width,
    };

    Ok((old_state_buf, new_state_buf, y, params_buf, conv_params))
}

/// Extract new_conv_state from GPU buffer after ssm_conv commit.
///
/// Downloads new_state_buf and transposes from [channels, K-1] → [K-1, channels].
pub fn extract_new_conv_state(
    new_state_buf: &MlxBuffer,
    km1: usize,
    channels: usize,
) -> Result<Vec<f32>> {
    let new_state_ck = download_f32(new_state_buf)?;
    Ok(transpose_state_c_km1_to_km1_c(&new_state_ck, km1, channels))
}

/// Run SSM causal conv1d + SiLU on the QKV projection.
///
/// `qkv_seq_major`: `[seq_len, qkv_channels]` F32 (token-major, channels
/// innermost) — this is the natural output of the QKV matmul and matches
/// the kernel's x layout for n_seqs=1.
///
/// `old_conv_state_km1_c`: `[K-1, channels]` F32 in CPU/HybridKvCache layout.
/// Transposed internally to `[channels, K-1]` (kernel layout) before dispatch.
///
/// Returns `(y, new_conv_state_km1_c)` where:
/// - `y`: `[seq_len, qkv_channels]` F32 — token-major output of conv.
/// - `new_conv_state_km1_c`: `[K-1, channels]` F32 in CPU layout (ready to
///   store back to HybridKvCache).
pub fn apply_ssm_conv(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    qkv_seq_major: &MlxBuffer,
    conv_kernel_transposed: &MlxBuffer, // [channels, K] already transposed
    old_conv_state_km1_c: &[f32],       // [K-1, channels] CPU layout
    seq_len: u32,
    qkv_channels: u32,
    k_width: u32,
) -> Result<(MlxBuffer, Vec<f32>)> {
    let km1 = (k_width - 1) as usize;
    let channels = qkv_channels as usize;

    let (old_state_buf, new_state_buf, y, params_buf, conv_params) =
        prepare_ssm_conv_buffers(device, old_conv_state_km1_c, seq_len, qkv_channels, k_width)?;

    let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc ssm_conv")?;
    dispatch_ssm_conv(
        &mut enc,
        registry,
        device.metal_device(),
        qkv_seq_major,
        conv_kernel_transposed,
        &old_state_buf,
        &new_state_buf,
        &y,
        &params_buf,
        conv_params,
    )
    .context("dispatch_ssm_conv")?;
    enc.commit_and_wait().context("commit ssm_conv")?;

    let new_state_km1_c = extract_new_conv_state(&new_state_buf, km1, channels)?;
    Ok((y, new_state_km1_c))
}

/// Apply per-head L2 norm to a `[seq * n_heads, head_dim]` F32 buffer.
///
/// Each row (one head for one token) is normalized independently over `head_dim`.
pub fn apply_l2_norm_per_head(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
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
    .map_err(|e| anyhow!("alloc l2_norm out: {e}"))?;
    let mut params_buf = super::decode_pool::pooled_alloc_buffer(device, 8, DType::F32, vec![2])
        .map_err(|e| anyhow!("alloc l2_norm params: {e}"))?;
    {
        let s = params_buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("{e}"))?;
        s[0] = eps;
        s[1] = dim as f32;
    }
    dispatch_l2_norm(
        encoder,
        registry,
        device.metal_device(),
        input,
        &out,
        &params_buf,
        rows,
        dim,
    )
    .context("dispatch_l2_norm")?;
    Ok(out)
}

// ================================================================
// ADR-015 iter74: caller-allocated `_into` variants
// ================================================================
//
// The three helpers below mirror `apply_pre_norm`, `apply_proj`, and
// `apply_l2_norm_per_head` but write into a caller-provided `out`/`dst`
// buffer and take a caller-provided `params` buffer. The caller is
// responsible for sizing both buffers correctly — the corresponding
// `DnPrefillArena` slot is sized at allocation time and validated by
// `DnPrefillArena::validate_fits` once per layer.
//
// Allocation behaviour: ZERO `pooled_alloc_buffer` calls on these paths.
// All buffer creation has been lifted to `DnPrefillArena::new` at the top of
// `forward_gpu_impl`. The non-`_into` originals are unchanged so the decode
// path inside `build_delta_net_layer` (`seq_len == 1`) and any callers
// outside the prefill loop keep their previous semantics.

/// Caller-allocated variant of [`apply_pre_norm`].
///
/// Writes the pre-attention RMSNorm into `out`. `params_buf` is a U-byte
/// caller-owned scratch (`[2]` F32) that this function fills with
/// `(eps, hidden_size as f32)`.
///
/// # Errors
///
/// - `params_buf` is not at least `[2]` F32.
/// - Underlying [`rms_norm::dispatch_rms_norm`] failure.
#[allow(clippy::too_many_arguments)]
pub fn apply_pre_norm_into(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    norm_weight: &MlxBuffer,
    out: &MlxBuffer,
    params_buf: &mut MlxBuffer,
    seq_len: u32,
    hidden_size: u32,
    eps: f32,
) -> Result<()> {
    {
        let s = params_buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("apply_pre_norm_into: params as_mut_slice: {e}"))?;
        s[0] = eps;
        s[1] = hidden_size as f32;
    }
    crate::inference::native_observation::witness_command_rms_norm(
        encoder,input,seq_len as usize,hidden_size as usize,|encoder| {
        rms_norm::dispatch_rms_norm(
        encoder,
        registry,
        device.metal_device(),
        input,
        norm_weight,
        out,
        params_buf,
        seq_len,
        hidden_size,
    )
    .context("dispatch_rms_norm pre_norm (arena)")
    })?;
    Ok(())
}

/// Caller-allocated variant of [`apply_proj`].
///
/// Writes `output = input @ weight^T` into `dst`. The branch logic mirrors
/// [`apply_proj`] verbatim — `U8` (Q4_0 GGML), `BF16` (paired-row GEMV for
/// M=1 decode with even output width, otherwise MMA), or `F32` (legacy inline
/// cast) — but skips the per-call `pooled_alloc_buffer` for the destination
/// buffer. The `F32` legacy path still pools its small inline-cast
/// `weight_bf16` scratch (rare on Qwen3.6 dwq46; kept for hygiene parity with
/// the original).
///
/// # Errors
///
/// - Unsupported `weight.dtype()`.
/// - Underlying matmul kernel failure.
#[allow(clippy::too_many_arguments)]
pub fn apply_proj_into(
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
    apply_proj_into_with_ggml_type(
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

#[allow(clippy::too_many_arguments)]
pub fn apply_proj_into_with_ggml_type(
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
    match weight.dtype() {
        DType::U8 => {
            let params = GgmlQuantizedMatmulParams {
                m: seq_len,
                n: out_features,
                k: in_features,
                ggml_type,
            };
            quantized_matmul_ggml(encoder, registry, device, input, weight, dst, &params)
                .with_context(|| format!("quantized_matmul_ggml {ggml_type:?} (arena)"))?;
        }
        DType::F16 => {
            crate::inference::native_codecs::project_f16(
                encoder, registry, device, input, weight, dst, seq_len, in_features, out_features,
            )?;
        }
        DType::BF16 => {
            if input.dtype() != DType::F32 || dst.dtype() != DType::F32 {
                return Err(anyhow!(
                    "apply_proj_into BF16 requires F32 input/output, got input={:?} output={:?}",
                    input.dtype(),
                    dst.dtype()
                ));
            }
            let params = DenseMmBf16F32Params {
                m: seq_len,
                n: out_features,
                k: in_features,
                src0_batch: 1,
                src1_batch: 1,
            };
            match bf16_projection_route(seq_len, out_features) {
                Bf16ProjectionRoute::Gemv => {
                    dense_gemv_bf16_f32(encoder, registry, device, weight, input, dst, &params)
                        .context("dense_gemv_bf16_f32 proj (arena M=1)")?;
                }
                Bf16ProjectionRoute::TensorMm => {
                    dense_matmul_bf16_f32_tensor(
                        encoder, registry, device, weight, input, dst, &params,
                    )
                    .context("dense_matmul_bf16_f32_tensor proj (arena)")?;
                }
            }
        }
        DType::F32 => {
            crate::inference::native_codecs::project_f32(
                encoder, registry, device, input, weight, dst, seq_len, in_features, out_features,
            )?;
        }
        other => {
            return Err(anyhow!(
                "apply_proj_into: unsupported weight dtype {:?}",
                other
            ));
        }
    }
    Ok(())
}

/// Caller-allocated variant of [`apply_l2_norm_per_head`].
///
/// Writes the per-head L2 norm into `out`. `params_buf` is a `[2]` F32
/// caller-owned scratch this function fills with `(eps, head_dim as f32)`.
///
/// # Errors
///
/// - `params_buf` is not at least `[2]` F32.
/// - Underlying [`dispatch_l2_norm`] failure.
#[allow(clippy::too_many_arguments)]
pub fn apply_l2_norm_per_head_into(
    encoder: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    out: &MlxBuffer,
    params_buf: &mut MlxBuffer,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    eps: f32,
) -> Result<()> {
    let rows = seq_len * n_heads;
    let dim = head_dim;
    {
        let s = params_buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("apply_l2_norm_per_head_into: params as_mut_slice: {e}"))?;
        s[0] = eps;
        s[1] = dim as f32;
    }
    dispatch_l2_norm(
        encoder,
        registry,
        device.metal_device(),
        input,
        out,
        params_buf,
        rows,
        dim,
    )
    .context("dispatch_l2_norm (arena)")?;
    Ok(())
}

/// Compute `g[t, vh] = softplus(alpha_logit[t, vh] + dt_bias[vh]) * (-ssm_a[vh])`
/// and `beta[t, vh] = sigmoid(beta_logit[t, vh])` on the CPU.
///
/// `ssm_a` stores `-exp(A_log)` (negated by convert_hf_to_gguf.py).
/// The original HF formula is `g = softplus(delta) * exp(A_log)`.
/// Since `ssm_a = -exp(A_log)`, we have `exp(A_log) = -ssm_a`, so
/// `g = softplus(delta) * (-ssm_a)`.  This keeps g positive so that
/// `alpha = exp(-g)` produced by the GDN kernel is in `(0, 1)`.
///
/// Both inputs are `[seq_len, nv]` F32 (token-major). Returns `(g, beta)` same
/// shape. Done CPU-side because nv is small (32 for MoE, 48 for dense) and the
/// op is not on the GPU hot-path for the parity test.
pub fn compute_g_and_beta_cpu(
    alpha_logit_cpu: &[f32], // [seq, nv]
    beta_logit_cpu: &[f32],  // [seq, nv]
    dt_bias: &[f32],         // [nv]
    ssm_a: &[f32],           // [nv]: pre-computed -A_log.exp() values, used directly
    seq_len: usize,
    nv: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut g = vec![0.0f32; seq_len * nv];
    let mut beta = vec![0.0f32; seq_len * nv];
    for t in 0..seq_len {
        for vh in 0..nv {
            let a_logit = alpha_logit_cpu[t * nv + vh] + dt_bias[vh];
            // ssm_a_gguf stores -exp(A_log) (negated in the GGUF converter).
            // Original HF formula: g = softplus(delta) * exp(A_log) = softplus * A
            // Conversion: ssm_a_gguf = -exp(A_log), so exp(A_log) = -ssm_a_gguf
            // Therefore: g = softplus(delta) * (-ssm_a[vh])
            // This keeps g positive so that alpha = exp(-g) is in (0, 1).
            g[t * nv + vh] = softplus_f32(a_logit) * (-ssm_a[vh]);
            beta[t * nv + vh] = sigmoid_f32(beta_logit_cpu[t * nv + vh]);
        }
    }
    (g, beta)
}

#[inline(always)]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        0.0
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Apply the fused Gated DeltaNet kernel.
///
/// # Inputs
///
/// - `q`, `k`: `[seq_len, n_k_heads, d_k]` F32 (token-major, d_k innermost).
/// - `v`: `[seq_len, n_v_heads, d_v]` F32.
/// - `g`, `beta`: `[seq_len, n_v_heads]` F32 GPU buffers (output of `compute_g_beta_gpu`).
/// - `state_in`: flat `[d_k * d_v * n_v_heads]` F32 GPU buffer.
///
/// # Returns
///
/// `(output, new_state_flat)` where:
/// - `output`: `[seq_len, n_v_heads, d_v]` F32 in token-major.
/// - `new_state_flat`: same layout as `state_in`.
#[allow(clippy::too_many_arguments)]
pub fn apply_gated_delta_net(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q: &MlxBuffer,
    k: &MlxBuffer,
    v: &MlxBuffer,
    g_buf: &MlxBuffer,
    beta_buf: &MlxBuffer,
    state_in: &MlxBuffer,
    seq_len: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
) -> Result<(MlxBuffer, MlxBuffer)> {
    // ADR-040 §6.1.40 iter-A2b-cont: `apply_gated_delta_net` is the
    // standalone test/helper variant that allocates its own state_out
    // buffer at single-seq size. The forward path's per-slot routing
    // happens in `build_delta_net_layer*` via slice_view BEFORE these
    // helpers are reached; this helper is intrinsically single-seq
    // per its allocation contract (no state_in/state_out shape
    // proxy back to a multi-seq cache).
    let n_seqs = FORWARD_DISPATCH_N_SEQS;
    // g_buf and beta_buf are already GPU buffers — no upload needed.
    // state_in is already a GPU buffer — no upload needed.

    // Allocate output and state_out.
    let out_elems = (n_v_heads * seq_len * d_v) as usize;
    let output_buf = device
        .alloc_buffer(out_elems * 4, DType::F32, vec![out_elems])
        .map_err(|e| anyhow!("alloc gdn output: {e}"))?;
    let state_elems = (d_k * d_v * n_v_heads) as usize; // per ADR-040 §6.1.40 single-seq dispatch
    let state_out_buf = device
        .alloc_buffer(state_elems * 4, DType::F32, vec![state_elems])
        .map_err(|e| anyhow!("alloc gdn state_out: {e}"))?;

    let params = GatedDeltaNetParams {
        d_k,
        d_v,
        n_k_heads,
        n_v_heads,
        n_tokens: seq_len,
        n_seqs,
    };
    let params_buf = build_gated_delta_net_params(device, params)
        .map_err(|e| anyhow!("build gdn params: {e}"))?;

    let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc gdn")?;
    dispatch_gated_delta_net(
        &mut enc,
        registry,
        device.metal_device(),
        q,
        k,
        v,
        g_buf,
        beta_buf,
        state_in,
        &output_buf,
        &state_out_buf,
        &params_buf,
        params,
    )
    .context("dispatch_gated_delta_net")?;
    enc.commit_and_wait().context("commit gdn")?;

    // Return state_out_buf as a GPU buffer — caller copies it back to slot.recurrent
    // via memcpy (unified memory write) to avoid a CPU round-trip.
    Ok((output_buf, state_out_buf))
}

/// Wave 5b iter 5 — chunk-parallel delta-rule prefill dispatch helper.
///
/// Wraps [`mlx_native::ops::chunk_gated_delta_rule::dispatch_chunk_gated_delta_rule_fwd`]
/// with hf2q-side buffer/layout conventions so callers can route long-prefill
/// (`seq_len > 64` and `seq_len % 64 == 0`) through the SOTA chunk-pipeline
/// path while keeping the same input/output contract as
/// [`apply_gated_delta_net`].
///
/// # Layout / semantic conversions
///
/// The autoregressive [`apply_gated_delta_net`] kernel and the chunk pipeline
/// share most layout conventions but differ on three points; this wrapper
/// owns the conversions internally:
///
/// 1. **dtype**: autoregressive q/k/v are F32; chunk pipeline expects BF16.
///    The wrapper allocates BF16 scratch buffers and dispatches
///    `cast_f32_to_bf16` for q, k, v.
/// 2. **g sign convention**: autoregressive `g` is positive (kernel computes
///    `alpha = exp(-g)`); chunk pipeline's `g_log_decay` follows FLA's
///    `log(alpha)` convention (negative when `alpha<1`). The wrapper applies
///    `g_log_decay = -1.0 * g` via `scalar_mul_f32`.
/// 3. **q-scale + l2-norm**: the chunk pipeline can apply both internally
///    (when `use_qk_l2norm=true` and `params.scale=K^-0.5`). However the
///    autoregressive callers pre-apply both, passing `q_scaled = q_l2 *
///    K^-0.5` and `k_normed = l2_norm(k)`. To match that contract, this
///    wrapper passes `use_qk_l2norm=false` and `scale=1.0` so the pre-
///    applied transformations are not re-applied.
///
/// # Output dtype handling
///
/// The chunk pipeline produces BF16 output `[B, T, H, V]`; the autoregressive
/// path returns F32 `[n_v_heads, seq_len, d_v]` (which equals
/// `[B=1, T=seq_len, H=n_v_heads, V=d_v]` in flat memory). The wrapper casts
/// the BF16 output back to F32 to keep the return shape/dtype identical.
///
/// `final_state` is F32 in both paths and shares the same flat memory layout
/// (`d_k * d_v * n_v_heads * 1` elements, d_k fastest), so it is returned
/// as-is.
///
/// # Inputs
///
/// All inputs are F32 GPU buffers, identical to [`apply_gated_delta_net`]:
/// - `q`        : `[seq_len, n_k_heads, d_k]` — pre-l2-normed AND pre-scaled.
/// - `k`        : `[seq_len, n_k_heads, d_k]` — pre-l2-normed.
/// - `v`        : `[seq_len, n_v_heads, d_v]`.
/// - `g_buf`    : `[seq_len, n_v_heads]` — positive log-decay (`alpha = exp(-g)`).
/// - `beta_buf` : `[seq_len, n_v_heads]`.
/// - `state_in` : `[d_k, d_v, n_v_heads, 1]` — recurrent state.
///
/// # Preconditions
///
/// - `seq_len % 64 == 0` (chunk pipeline requires `T % BT == 0` with `BT = 64`).
/// - `n_v_heads % n_k_heads == 0` (GQA constraint, validated downstream).
/// - `d_k <= 192`, `d_v <= 256` (chunk pipeline threadgroup-memory caps).
///
/// # Output buffers (caller-provided, iter58b)
///
/// Same shapes as [`apply_gated_delta_net`]:
/// - `output_buf`  : `[n_v_heads * seq_len * d_v]` F32 — caller-provided
///   buffer the chunk pipeline writes its F32 attention output into.
/// - `final_state` : `[d_k * d_v * n_v_heads]` F32 — caller-provided
///   buffer the chunk pipeline writes the updated recurrent state into.
///
/// iter58b refactor: previously this function allocated `output_buf` and
/// `final_state` internally and returned them as `(MlxBuffer, MlxBuffer)`.
/// The caller (`build_delta_net_layer` chunk-prefill branch) then read
/// `final_state.as_slice::<f32>()` and `copy_nonoverlapping`'d it into the
/// caller's `state_out` ping-pong buffer, forcing a `commit_and_wait` at
/// the wrapper boundary AND an extra unsafe CPU memcpy. Threading
/// caller-provided buffers eliminates both: the chunk pipeline writes
/// directly to the production ping-pong slot, and the wrapper's commit no
/// longer needs to wait (Metal serial-queue ordering keeps downstream
/// ops 8+9 correct without a CPU bridge).
#[allow(clippy::too_many_arguments)]
pub fn apply_gated_delta_net_chunk(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q: &MlxBuffer,
    k: &MlxBuffer,
    v: &MlxBuffer,
    g_buf: &MlxBuffer,
    beta_buf: &MlxBuffer,
    state_in: &MlxBuffer,
    output_buf: &MlxBuffer,
    final_state: &MlxBuffer,
    seq_len: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    use_qk_l2norm: bool,
    // Wave 5b.21 sunset (W-5b.20 forensic A/B closed): the `gqa_expand_legacy`
    // bool parameter and `HF2Q_GQA_EXPAND_LEGACY` env gate were removed after a
    // 30/30 PASS cross-path determinism audit at PP4106 (id 11 on every cell).
    // The GPU `dispatch_repeat_tiled_f32` path is now unconditional (folded
    // into the mega-encoder below). Standing parity bar:
    // `mlx-native/tests/test_repeat_tiled.rs::test_repeat_tiled_qwen36_27b_shape_seq128`
    // (and the matching `_pp4106` case) — bit-identical CPU reference.
) -> Result<()> {
    // Iter 5 contract: callers must already have applied l2-norm + q-scale
    // (matching the autoregressive `apply_gated_delta_net` interface).
    // `use_qk_l2norm=false` therefore signals "skip the chunk-pipeline's
    // internal l2-norm because q/k are already normed". The flag is wired
    // through for future call-site flexibility (e.g. an iter that defers
    // l2-norm until the chunk dispatch); when set true, `params.scale`
    // would also need to be `K^-0.5` rather than 1.0. Iter 5 callers MUST
    // pass `false` to preserve numerical equivalence with the autoregressive
    // path.
    if use_qk_l2norm {
        return Err(anyhow!(
            "apply_gated_delta_net_chunk: use_qk_l2norm=true is reserved for a \
             future iter that defers l2-norm to the chunk dispatch. Iter 5 \
             callers must pre-apply l2-norm (matching apply_gated_delta_net) \
             and pass use_qk_l2norm=false."
        ));
    }

    // Precondition: seq_len must be a multiple of FIXED_BT (= 64).
    // Callers (forward_gpu routing) gate `seq_len > 64 && seq_len % 64 == 0`
    // before dispatching here; we re-check defensively for unit-test safety.
    if seq_len == 0 || seq_len % FIXED_BT != 0 {
        return Err(anyhow!(
            "apply_gated_delta_net_chunk: seq_len ({}) must be a positive multiple \
             of FIXED_BT ({})",
            seq_len,
            FIXED_BT
        ));
    }

    // ADR-040 §6.1.40 iter-A2b-cont: kernel-intrinsic per-slot per-step
    // dispatch — `state_in` / `final_state` are already slot-narrowed
    // by the caller (`build_delta_net_layer*`) via the
    // `narrow_la_ping_pong_to_slot` helper. The chunk pipeline
    // processes ONE slot per call by design.
    let n_seqs = FORWARD_DISPATCH_N_SEQS;

    // Element counts.
    // Wave 5b.4: GQA-tiled expansion of q/k from Hg=n_k_heads to H=n_v_heads.
    //
    // The chunk-pipeline kernels (kkt, recompute_wu, chunk, chunk_o) compute
    // their GQA mapping as `kh = i_h / group_ratio` (block-style), inherited
    // from FLA's chunk_delta_h.py:64. The autoregressive Metal kernel and
    // mlx-native cpu_reference_f32 both use `k_head = v_head % n_k_heads`
    // (tiled-style), inherited from the peer's `ggml_repeat` semantics
    // (the row-broadcast convention).
    // (tiled-style row broadcasting).
    //
    // For Qwen3.6 GGUF tensor layout, **tiled** is the correct mapping —
    // confirmed by Wave 5b.3 pp4096 reproducer (commit c3e88a0): with
    // HF2Q_QWEN36_AUTOREG=1, hf2q matches llama-completion at token id 11.
    //
    // FLA's block-style mapping arises from HF transformers' default
    // GroupNorm-then-repeat_interleave layout, which Qwen3.6 GGUFs do NOT
    // honor. Wave 5b.4 audit (2026-04-27 HIGH) found this divergence at
    // unit-test seq_len=128, max_diff=1.6432e-2 (>300× the bf16-staging
    // expected ~5e-5).
    //
    // Fix: this wrapper pre-expands q and k from [T, Hg, K] to [T, H, K]
    // with TILED replication (`expanded[t, h, k] = src[t, h % Hg, k]`)
    // before dispatching to the chunk pipeline with `Hg' = H' = H`. The
    // chunk-pipeline kernels then degenerate to the no-GQA case where
    // `kh = i_h / 1 = i_h`, which (after our tiled pre-expansion) is the
    // tiled GQA convention. Cost: 2× memory + bandwidth on q/k for
    // n_v_heads/n_k_heads=2 (Qwen3.6 27B's actual ratio); still net 6.7×
    // faster than autoregressive at pp4096.
    //
    // No mlx-native kernel changes (per Wave 5b.4 directive: "Any of the
    // 6 chunk-pipeline kernel files for non-investigation purposes (only
    // add diagnostic instrumentation, behind a feature flag if it changes
    // hot-path semantics)" — wrapper-side fix only).
    let q_elems_exp = (seq_len * n_v_heads * d_k) as usize; // [T, H,  K] expanded
    let v_elems = (seq_len * n_v_heads * d_v) as usize; // [T, H, V]
    let g_elems = (seq_len * n_v_heads) as usize; // [T, H]
    let state_elems = (d_k * d_v * n_v_heads) as usize; // [H, V, K] (n_seqs=1)
    let out_elems_bf16 = v_elems; // [T, H, V] bf16
    let out_elems_f32 = (n_v_heads * seq_len * d_v) as usize; // matches autoregressive

    // ---- GQA pre-expansion: tiled-replicate q and k to [T, H, K] in F32. ----
    //
    // The fill is a Metal compute dispatch (`dispatch_repeat_tiled_f32`)
    // folded into the mega-encoder below. It writes
    // `dst[t, h, k] = src[t, h % Hg, k]` straight into the buffers consumed
    // by the F32→BF16 cast in stage A. A `memory_barrier()` separates the
    // writes from the cast reads (RAW dependency in the same encoder).
    //
    // Standing parity bar (post-W-5b.21 sunset of the legacy CPU triple-loop
    // path, 30/30 PASS at PP4106): the kernel is bit-identical to the
    // CPU reference at production shape — see
    // `mlx-native/tests/test_repeat_tiled.rs::test_repeat_tiled_qwen36_27b_shape_seq128`
    // (and the matching `_pp4106` case for full prefill scale).
    //
    // Wave 5b.8 measurement spike: time the GQA expansion + the BF16 +
    // output-buffer allocations + the encoder build + the final
    // commit_and_wait separately. All gated on `HF2Q_PROFILE_W5B8=1`.
    // Post-W-5b.20 the GPU fill runs inside the mega-encoder, so this
    // CPU-wall bucket only includes the buffer alloc (~µs); the actual GPU
    // work shows up under `chunk.enc_build` (encode-time) + `chunk.commit_wait`
    // (GPU execution).
    let _w5b8_expand = crate::inference::models::qwen35::wave5b8_profile::Section::start(
        crate::inference::models::qwen35::wave5b8_profile::SectionKind::ChunkGqaExpand,
    );
    let q_expanded = device
        .alloc_buffer(q_elems_exp * 4, DType::F32, vec![q_elems_exp])
        .map_err(|e| anyhow!("alloc q_expanded f32: {e}"))?;
    let k_expanded = device
        .alloc_buffer(q_elems_exp * 4, DType::F32, vec![q_elems_exp])
        .map_err(|e| anyhow!("alloc k_expanded f32: {e}"))?;
    drop(_w5b8_expand);
    let _w5b8_allocs = crate::inference::models::qwen35::wave5b8_profile::Section::start(
        crate::inference::models::qwen35::wave5b8_profile::SectionKind::ChunkAllocs,
    );
    // ---- Allocate BF16 scratch for q/k/v (chunk pipeline input dtype) ----
    let q_bf16 = device
        .alloc_buffer(q_elems_exp * 2, DType::BF16, vec![q_elems_exp])
        .map_err(|e| anyhow!("alloc q_bf16: {e}"))?;
    let k_bf16 = device
        .alloc_buffer(q_elems_exp * 2, DType::BF16, vec![q_elems_exp])
        .map_err(|e| anyhow!("alloc k_bf16: {e}"))?;
    let v_bf16 = device
        .alloc_buffer(v_elems * 2, DType::BF16, vec![v_elems])
        .map_err(|e| anyhow!("alloc v_bf16: {e}"))?;

    // ---- Allocate F32 scratch for sign-flipped g_log_decay ----
    let g_log_decay = device
        .alloc_buffer(g_elems * 4, DType::F32, vec![g_elems])
        .map_err(|e| anyhow!("alloc g_log_decay: {e}"))?;

    // ---- Allocate output buffers ----
    // Chunk pipeline writes bf16 output; we'll cast back to f32 at the end
    // into the caller-provided `output_buf`. iter58b: the F32 output AND
    // final_state buffers are now caller-provided (see fn doc-comment); we
    // only allocate the bf16 scratch the cast reads from.
    let o_bf16 = device
        .alloc_buffer(out_elems_bf16 * 2, DType::BF16, vec![out_elems_bf16])
        .map_err(|e| anyhow!("alloc o_bf16: {e}"))?;
    // Defensive size checks on the caller-provided buffers. The shape
    // contract is documented above; these guards turn a programmer error
    // into an early `Err` before any GPU dispatch corrupts memory.
    let final_state_bytes_needed = state_elems * std::mem::size_of::<f32>();
    if final_state.byte_len() < final_state_bytes_needed {
        return Err(anyhow!(
            "apply_gated_delta_net_chunk: final_state byte_len {} < required {} (state_elems={})",
            final_state.byte_len(),
            final_state_bytes_needed,
            state_elems
        ));
    }
    let output_bytes_needed = out_elems_f32 * std::mem::size_of::<f32>();
    if output_buf.byte_len() < output_bytes_needed {
        return Err(anyhow!(
            "apply_gated_delta_net_chunk: output_buf byte_len {} < required {} (out_elems_f32={})",
            output_buf.byte_len(),
            output_bytes_needed,
            out_elems_f32
        ));
    }

    // Build chunk-pipeline params. scale=1.0 because callers already applied
    // the K^-0.5 scale; use_qk_l2norm=false because callers already l2-normed.
    //
    // Wave 5b.4 fix: hg = h = n_v_heads after the tiled-GQA pre-expansion
    // above. The chunk-pipeline kernels' internal `kh = i_h / group_ratio`
    // mapping then reduces to `kh = i_h / 1 = i_h`, which (after our tiled
    // pre-expansion) is the tiled GQA convention — matching autoregressive
    // and the peer's ggml_repeat semantics for Qwen3.6.
    // pre-expansion) is the tiled GQA convention used by autoregressive
    // Qwen3.6 execution.
    let p = ChunkGatedDeltaRuleParams {
        b: n_seqs,
        t: seq_len,
        hg: n_v_heads,
        h: n_v_heads,
        k: d_k,
        v: d_v,
        bt: FIXED_BT,
        scale: 1.0_f32,
        use_qk_l2norm: false,
    };

    // ------------------------------------------------------------------
    // Single mega-encoder: cast → sign-flip → chunk pipeline → cast back.
    // All ops happen on the same Metal serial queue with explicit barriers
    // between RAW dependencies.
    // ------------------------------------------------------------------
    drop(_w5b8_allocs);
    let _w5b8_encbuild = crate::inference::models::qwen35::wave5b8_profile::Section::start(
        crate::inference::models::qwen35::wave5b8_profile::SectionKind::ChunkEncBuild,
    );
    let mut enc = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .context("enc apply_gated_delta_net_chunk")?;

    // Stage A0 (Wave 5b.20): GPU tiled-GQA broadcast
    //   `q_expanded[t, h, :] = q[t, h % Hg, :]`  (and same for k)
    // dispatched into the SAME mega-encoder as the cast that consumes them.
    // The `enc.memory_barrier()` after this block enforces the RAW
    // dependency on `q_expanded` / `k_expanded` between the repeat_tiled
    // writes and the F32→BF16 cast reads.
    //
    // Wave 5b.21 sunset note: the legacy CPU triple-loop fill (gated on
    // `HF2Q_GQA_EXPAND_LEGACY=1`) was removed after a 30/30 cross-path
    // determinism audit at PP4106; this dispatch is now unconditional.
    let rt_params = RepeatTiledParams {
        seq: seq_len,
        hg: n_k_heads,
        h: n_v_heads,
        k: d_k,
    };
    dispatch_repeat_tiled_f32(
        &mut enc,
        registry,
        device.metal_device(),
        q,
        &q_expanded,
        &rt_params,
    )
    .map_err(|e| anyhow!("dispatch_repeat_tiled_f32 q (W-5b.20): {e}"))?;
    dispatch_repeat_tiled_f32(
        &mut enc,
        registry,
        device.metal_device(),
        k,
        &k_expanded,
        &rt_params,
    )
    .map_err(|e| anyhow!("dispatch_repeat_tiled_f32 k (W-5b.20): {e}"))?;
    // RAW: q_expanded / k_expanded are written above and read by
    // the F32→BF16 cast immediately below.
    enc.memory_barrier();

    // Stage A: cast q_expanded/k_expanded/v from F32 → BF16. Three independent
    // dispatches (no inter-dependency), fused into one barrier-free batch.
    // Wave 5b.4: q/k are sourced from the GQA-tiled-expanded F32 buffers
    // (q_expanded/k_expanded) so the chunk-pipeline kernels see matched
    // [T, H, K] layouts and the internal `kh = i_h / group_ratio` mapping
    // (now group_ratio=1) becomes a no-op.
    cast(
        &mut enc,
        registry,
        device.metal_device(),
        &q_expanded,
        &q_bf16,
        q_elems_exp,
        CastDirection::F32ToBF16,
    )
    .context("cast q_expanded F32→BF16")?;
    cast(
        &mut enc,
        registry,
        device.metal_device(),
        &k_expanded,
        &k_bf16,
        q_elems_exp,
        CastDirection::F32ToBF16,
    )
    .context("cast k_expanded F32→BF16")?;
    cast(
        &mut enc,
        registry,
        device.metal_device(),
        v,
        &v_bf16,
        v_elems,
        CastDirection::F32ToBF16,
    )
    .context("cast v F32→BF16")?;

    // Stage B: sign-flip g → g_log_decay (FLA convention `g_log_decay = log(alpha)`
    // matches autoregressive `alpha = exp(-g)` only when g_log_decay = -g).
    scalar_mul_f32(
        &mut enc,
        registry,
        device.metal_device(),
        g_buf,
        &g_log_decay,
        g_elems,
        -1.0_f32,
    )
    .context("scalar_mul_f32 g_log_decay = -g")?;

    // Barrier: q_bf16 / k_bf16 / v_bf16 / g_log_decay are written above and
    // read by the chunk pipeline below — RAW dependency requires a barrier.
    enc.memory_barrier();

    // Stage C: chunk-pipeline orchestrator. State layout is identical
    // between autoregressive and chunk paths (flat `d_k * d_v * n_v_heads`
    // with d_k fastest), so `state_in` is passed through as `h0` directly
    // and `final_state` lands in our f32 output buffer.
    //
    // ADR-033 §Pi Task #25 iter 23 (2026-05-23): route K=256 to the
    // native K=256 dispatch added by iters 19-22. K=128 continues
    // through the original dispatch (unchanged path for Qwen3.5).
    if p.k == mlx_native::ops::chunk_gated_delta_rule_bank_split::BANK_SPLIT_K {
        mlx_native::ops::chunk_gated_delta_rule_bank_split::dispatch_chunk_gated_delta_rule_fwd_k256_bank_split(
            &mut enc,
            registry,
            device,
            &q_bf16,
            &k_bf16,
            &v_bf16,
            &g_log_decay,
            beta_buf,
            state_in,
            &o_bf16,
            final_state,
            p,
        )
        .map_err(|e| anyhow!("dispatch_chunk_gated_delta_rule_fwd_k256: {e}"))?;
    } else {
        dispatch_chunk_gated_delta_rule_fwd(
            &mut enc,
            registry,
            device,
            &q_bf16,
            &k_bf16,
            &v_bf16,
            &g_log_decay,
            beta_buf,
            state_in,
            &o_bf16,
            final_state,
            p,
        )
        .map_err(|e| anyhow!("dispatch_chunk_gated_delta_rule_fwd: {e}"))?;
    }

    // Barrier: o_bf16 is written by chunk pipeline and read by the cast below.
    enc.memory_barrier();

    // Stage D: cast output BF16 → F32 into caller-provided `output_buf`.
    cast(
        &mut enc,
        registry,
        device.metal_device(),
        &o_bf16,
        output_buf,
        out_elems_bf16,
        CastDirection::BF16ToF32,
    )
    .context("cast output BF16→F32")?;

    drop(_w5b8_encbuild);
    {
        // ADR-013 iter58b-fix (2026-04-30) — restore `commit_and_wait`.
        //
        // iter58b downgraded this to `enc.commit()` (no host wait) on the
        // claim that Metal serial-queue submission ordering between this
        // CB and the caller's downstream ops 8+9 CB was sufficient. That
        // claim is correct for *GPU-execution* ordering on the queue but
        // ignores the *residency-set-lifecycle* coupling: the wrapper-
        // internal `device.alloc_buffer` scratches (q_expanded,
        // k_expanded, q_bf16, k_bf16, v_bf16, g_log_decay, o_bf16, plus
        // the chunk-pipeline's own internal scratches) are registered
        // with the device-level `MTLResidencySet`, and their `Drop` (via
        // `MlxBufferStorage::drop` at /opt/mlx-native/src/buffer.rs:68-77)
        // stages a deferred `removeAllocation:` whose `[set commit]` is
        // flushed at the *next* `CommandEncoder::commit*` boundary
        // (encoder.rs:1426 / 1574). With `commit()` (no wait), the
        // wrapper returns before CB1 has executed, the scratches drop
        // and stage their removes, and the caller's ops 8+9
        // `commit_and_wait` flushes those removes BEFORE CB1 has run.
        // CB1's still-in-flight references to those buffers can then
        // race the residency-hint rescission — under the apex chunk-
        // prefill working set Metal is free to demote pages while the
        // GPU is mid-dispatch, producing garbage tensor values when the
        // chunk path fires (seq_len > 64 && seq_len % 64 == 0 &&
        // d_k == 128).
        //
        // The host wait restored here makes the wrapper's CB complete
        // before the wrapper-scope scratches drop, so the deferred
        // `removeAllocation:` staging happens on already-finished
        // buffers — harmless. iter58b's structural cleanup is otherwise
        // intact: caller still supplies `output_buf` + `final_state` as
        // `&MlxBuffer` parameters, the wrapper still returns
        // `Result<()>`, the unsafe `copy_nonoverlapping` and the
        // `as_slice::<f32>()` CPU bridge stay deleted.
        //
        // Perf cost: per iter58b's own re-measurement (b6f416b commit
        // body), this single restored wait is ~71µs on M5 Max — 0.06%
        // of a ~3650ms chunk-prefill, well below the +1pp gate.
        //
        // Unit-test note: parity tests in this module that read wrapper
        // outputs via CPU `download_f32` previously added their own
        // empty-encoder `commit_and_wait` drain after the wrapper call.
        // With this host wait restored those drains are no-ops, but
        // they remain in place (harmless and forward-compatible if the
        // wait is moved further out again).
        //
        // Independent-regression note (2026-04-30): the small-prompt
        // sourdough path (seq_len < 64) does NOT take the chunk path
        // and is not affected by this fix. The repro reported in
        // `feedback_agent_worktree_cwd_trap.md`-style spec is the
        // chat-template fallback regression — the apex GGUF lacks
        // `tokenizer.chat_template` metadata so hf2q falls back to the
        // hardcoded Gemma4 template (`src/serve/mod.rs:264-269`),
        // producing `<|think|><|turn>assistant\n<|bos>` Gemma-style
        // tokens that qwen35moe was never trained on. That regression
        // is orthogonal to this fix; addressing it requires either
        // adding `tokenizer.chat_template` to the GGUF or shipping a
        // qwen35moe-aware fallback in `render_chat_template`.
        let _w5b8_commit = crate::inference::models::qwen35::wave5b8_profile::Section::start(
            crate::inference::models::qwen35::wave5b8_profile::SectionKind::ChunkCommitWait,
        );
        enc.commit_and_wait_labeled("layer.gdn.chunk_attn")
            .context("commit_and_wait apply_gated_delta_net_chunk")?;
    }

    // iter58b: caller-provided `output_buf` and `final_state` have been
    // written by the now-completed chunk-pipeline encoder; nothing to return.
    Ok(())
}

/// Arena-aware variant of [`apply_gated_delta_net_chunk`] (ADR-015 iter78).
///
/// Identical semantics to [`apply_gated_delta_net_chunk`] but routes the 7
/// chunk-internal scratches (q_expanded, k_expanded, q_bf16, k_bf16, v_bf16,
/// g_log_decay, o_bf16) through a caller-owned [`super::ChunkAllocsArena`]
/// instead of allocating them per-call via [`MlxDevice::alloc_buffer`].
///
/// # Why
///
/// The 7 allocs in [`apply_gated_delta_net_chunk`] sit in a GPU-idle window
/// (immediately after the chunk-prep encoder's `commit_and_wait()`), so
/// their CPU-wall cost is fully exposed on the prefill critical path. At
/// apex pp4096 with 30 DN layers this is ~6 GB of per-prefill
/// `device.alloc_buffer` traffic with the iter72/iter74-shape cold-path
/// `[set commit]` storm. iter77's HIGH-confidence critical-path audit
/// (`/tmp/cfa-iter77/research/CRITICAL-PATH-AUDIT.md`) predicts -100 to
/// -180 ms wall savings at apex pp4096.
///
/// # Lifetime contract (iter58b protection preserved)
///
/// The arena is owned by `forward_gpu_impl` and outlives every per-layer
/// chunk encoder commit (the existing `enc.commit_and_wait_labeled(
/// "layer.gdn.chunk_attn")` at the end of this function still drains the
/// CB before the arena slots could possibly be re-used by the next layer's
/// `apply_gated_delta_net_chunk_with_arena` call). No `commit_and_wait` →
/// `commit` downgrade is introduced; the existing host-wait that closes
/// iter58b's residency-rescission failure mode (b6f416b) stays in place.
///
/// # Errors
///
/// - `seq_len == 0` or `seq_len % FIXED_BT != 0`.
/// - `use_qk_l2norm == true` (reserved for a future iter; iter78 callers
///   must pass `false`).
/// - Arena shape mismatch (`seq_len`, `n_v_heads`, `d_k`, `d_v` differ
///   from the values the arena was allocated with).
/// - Caller-provided `output_buf` or `final_state` shorter than required.
/// - Underlying mlx-native dispatch failure.
#[allow(clippy::too_many_arguments)]
pub fn apply_gated_delta_net_chunk_with_arena(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q: &MlxBuffer,
    k: &MlxBuffer,
    v: &MlxBuffer,
    g_buf: &MlxBuffer,
    beta_buf: &MlxBuffer,
    state_in: &MlxBuffer,
    output_buf: &MlxBuffer,
    final_state: &MlxBuffer,
    arena: &mut super::ChunkAllocsArena,
    // ADR-015 iter83: caller-owned ChunkInternalArena threading. When
    // `Some`, the chunk-pipeline orchestrator uses
    // `dispatch_chunk_gated_delta_rule_fwd_with_arena`, lifting the 7
    // large + 5 small internal scratches (g_cumsum, A_strict, A_inv, w,
    // u, h, v_new + 5 param buffers) to caller scope. When `None`,
    // falls back to the iter78 non-internal-arena dispatch (byte-
    // identical behaviour pre-iter83).
    chunk_internal_arena: Option<&mut ChunkInternalArena>,
    seq_len: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    use_qk_l2norm: bool,
) -> Result<()> {
    if use_qk_l2norm {
        return Err(anyhow!(
            "apply_gated_delta_net_chunk_with_arena: use_qk_l2norm=true is reserved \
             for a future iter that defers l2-norm to the chunk dispatch. iter78 \
             callers must pre-apply l2-norm (matching apply_gated_delta_net) and \
             pass use_qk_l2norm=false."
        ));
    }
    if seq_len == 0 || seq_len % FIXED_BT != 0 {
        return Err(anyhow!(
            "apply_gated_delta_net_chunk_with_arena: seq_len ({}) must be a positive \
             multiple of FIXED_BT ({})",
            seq_len,
            FIXED_BT
        ));
    }

    // Validate arena fits this call shape. iter78 deployment is on a
    // single model in a single forward pass; this is a guard against
    // accidental shape drift between the arena's allocation site
    // (forward_gpu_impl) and the per-layer call (build_delta_net_layer_with_arena).
    arena
        .validate_fits(seq_len, n_v_heads, d_k, d_v)
        .context("ChunkAllocsArena shape mismatch")?;

    // ADR-040 §6.1.40 iter-A2b-cont: kernel-intrinsic per-slot per-step
    // dispatch — state_in / final_state are already slot-narrowed by
    // the caller's `narrow_la_ping_pong_to_slot`.
    let n_seqs = FORWARD_DISPATCH_N_SEQS;
    let q_elems_exp = (seq_len * n_v_heads * d_k) as usize;
    let v_elems = (seq_len * n_v_heads * d_v) as usize;
    let g_elems = (seq_len * n_v_heads) as usize;
    let state_elems = (d_k * d_v * n_v_heads) as usize;
    let out_elems_bf16 = v_elems;
    let out_elems_f32 = (n_v_heads * seq_len * d_v) as usize;

    // Wave 5b.8 measurement spike: chunk.expand and chunk.allocs Section
    // markers preserved for like-for-like comparison with the non-arena
    // path. With caller-owned arena slots, both buckets should collapse
    // toward zero (no `device.alloc_buffer` calls inside the section).
    let _w5b8_expand = crate::inference::models::qwen35::wave5b8_profile::Section::start(
        crate::inference::models::qwen35::wave5b8_profile::SectionKind::ChunkGqaExpand,
    );
    drop(_w5b8_expand);
    let _w5b8_allocs = crate::inference::models::qwen35::wave5b8_profile::Section::start(
        crate::inference::models::qwen35::wave5b8_profile::SectionKind::ChunkAllocs,
    );
    // No device.alloc_buffer calls inside this Section — the arena slots
    // were allocated once at the top of forward_gpu_impl and live for the
    // full prefill. The Section marker stays in place so post-iter78
    // bench logs show the bucket collapsing to ~0 ms (validating the
    // alloc-elimination mechanism).
    drop(_w5b8_allocs);

    // Defensive byte_len() guards on the caller-provided `output_buf`
    // and `final_state` parameters (iter58b contract). These are NOT
    // arena slots — they are the production ping-pong slots threaded
    // straight into the chunk pipeline from the caller's
    // `kv_cache.linear_attn[...]`. Mirror the non-arena variant's
    // checks (gpu_delta_net.rs:1190-1206).
    let final_state_bytes_needed = state_elems * std::mem::size_of::<f32>();
    if final_state.byte_len() < final_state_bytes_needed {
        return Err(anyhow!(
            "apply_gated_delta_net_chunk_with_arena: final_state byte_len {} < \
             required {} (state_elems={})",
            final_state.byte_len(),
            final_state_bytes_needed,
            state_elems
        ));
    }
    let output_bytes_needed = out_elems_f32 * std::mem::size_of::<f32>();
    if output_buf.byte_len() < output_bytes_needed {
        return Err(anyhow!(
            "apply_gated_delta_net_chunk_with_arena: output_buf byte_len {} < \
             required {} (out_elems_f32={})",
            output_buf.byte_len(),
            output_bytes_needed,
            out_elems_f32
        ));
    }

    let p = ChunkGatedDeltaRuleParams {
        b: n_seqs,
        t: seq_len,
        hg: n_v_heads,
        h: n_v_heads,
        k: d_k,
        v: d_v,
        bt: FIXED_BT,
        scale: 1.0_f32,
        use_qk_l2norm: false,
    };

    // ------------------------------------------------------------------
    // Single mega-encoder: cast → sign-flip → chunk pipeline → cast back.
    // All ops happen on the same Metal serial queue with explicit
    // barriers between RAW dependencies. This is the iter58b contract
    // verbatim — only the alloc source changed (caller arena vs
    // device.alloc_buffer). The mega-encoder choreography, barrier
    // placement, and terminal `commit_and_wait_labeled` are unchanged.
    // ------------------------------------------------------------------
    let _w5b8_encbuild = crate::inference::models::qwen35::wave5b8_profile::Section::start(
        crate::inference::models::qwen35::wave5b8_profile::SectionKind::ChunkEncBuild,
    );
    let mut enc = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .context("enc apply_gated_delta_net_chunk_with_arena")?;

    // Stage A0: GPU tiled-GQA broadcast into arena slots.
    let rt_params = RepeatTiledParams {
        seq: seq_len,
        hg: n_k_heads,
        h: n_v_heads,
        k: d_k,
    };
    dispatch_repeat_tiled_f32(
        &mut enc,
        registry,
        device.metal_device(),
        q,
        &arena.q_expanded_buf,
        &rt_params,
    )
    .map_err(|e| anyhow!("dispatch_repeat_tiled_f32 q (arena): {e}"))?;
    dispatch_repeat_tiled_f32(
        &mut enc,
        registry,
        device.metal_device(),
        k,
        &arena.k_expanded_buf,
        &rt_params,
    )
    .map_err(|e| anyhow!("dispatch_repeat_tiled_f32 k (arena): {e}"))?;
    enc.memory_barrier();

    // Stage A: cast q_expanded/k_expanded/v from F32 → BF16 into arena slots.
    cast(
        &mut enc,
        registry,
        device.metal_device(),
        &arena.q_expanded_buf,
        &arena.q_bf16_buf,
        q_elems_exp,
        CastDirection::F32ToBF16,
    )
    .context("cast q_expanded F32→BF16 (arena)")?;
    cast(
        &mut enc,
        registry,
        device.metal_device(),
        &arena.k_expanded_buf,
        &arena.k_bf16_buf,
        q_elems_exp,
        CastDirection::F32ToBF16,
    )
    .context("cast k_expanded F32→BF16 (arena)")?;
    cast(
        &mut enc,
        registry,
        device.metal_device(),
        v,
        &arena.v_bf16_buf,
        v_elems,
        CastDirection::F32ToBF16,
    )
    .context("cast v F32→BF16 (arena)")?;

    // Stage B: sign-flip g → g_log_decay (FLA convention).
    scalar_mul_f32(
        &mut enc,
        registry,
        device.metal_device(),
        g_buf,
        &arena.g_log_decay_buf,
        g_elems,
        -1.0_f32,
    )
    .context("scalar_mul_f32 g_log_decay = -g (arena)")?;

    enc.memory_barrier();

    // Stage C: chunk-pipeline orchestrator. final_state lands in the
    // caller-provided buffer (NOT the arena).
    //
    // ADR-033 §Pi Task #25 iter 23 (2026-05-23): K=256 routes through
    // the new K=256 native dispatch. K=256 _with_arena variant deferred
    // to a follow-up iter — for now K=256 callers fall through to the
    // non-arena path (~270 MB of internal scratch allocated per call vs
    // arena-amortized; acceptable for correctness-first wiring).
    if p.k == mlx_native::ops::chunk_gated_delta_rule_bank_split::BANK_SPLIT_K {
        mlx_native::ops::chunk_gated_delta_rule_bank_split::dispatch_chunk_gated_delta_rule_fwd_k256_bank_split(
            &mut enc,
            registry,
            device,
            &arena.q_bf16_buf,
            &arena.k_bf16_buf,
            &arena.v_bf16_buf,
            &arena.g_log_decay_buf,
            beta_buf,
            state_in,
            &arena.o_bf16_buf,
            final_state,
            p,
        )
        .map_err(|e| anyhow!("dispatch_chunk_gated_delta_rule_fwd_k256 (arena fallback): {e}"))?;
    } else if let Some(ci_arena) = chunk_internal_arena {
        dispatch_chunk_gated_delta_rule_fwd_with_arena(
            &mut enc,
            registry,
            device,
            &arena.q_bf16_buf,
            &arena.k_bf16_buf,
            &arena.v_bf16_buf,
            &arena.g_log_decay_buf,
            beta_buf,
            state_in,
            &arena.o_bf16_buf,
            final_state,
            ci_arena,
            p,
        )
        .map_err(|e| anyhow!("dispatch_chunk_gated_delta_rule_fwd_with_arena: {e}"))?;
    } else {
        dispatch_chunk_gated_delta_rule_fwd(
            &mut enc,
            registry,
            device,
            &arena.q_bf16_buf,
            &arena.k_bf16_buf,
            &arena.v_bf16_buf,
            &arena.g_log_decay_buf,
            beta_buf,
            state_in,
            &arena.o_bf16_buf,
            final_state,
            p,
        )
        .map_err(|e| anyhow!("dispatch_chunk_gated_delta_rule_fwd (arena): {e}"))?;
    }

    enc.memory_barrier();

    // Stage D: cast output BF16 → F32 into caller-provided `output_buf`
    // (NOT the arena — output_buf is the production ping-pong slot).
    cast(
        &mut enc,
        registry,
        device.metal_device(),
        &arena.o_bf16_buf,
        output_buf,
        out_elems_bf16,
        CastDirection::BF16ToF32,
    )
    .context("cast output BF16→F32 (arena)")?;

    drop(_w5b8_encbuild);
    {
        // iter58b host wait preserved (b6f416b restoration). Without
        // this wait, the caller's downstream ops 8+9 `commit_and_wait`
        // would flush deferred `removeAllocation:` operations on
        // STILL-IN-FLIGHT references. With caller-owned arena slots
        // there are no per-call MlxBuffer drops at the end of this
        // function (the arena outlives it), but the chunk-pipeline's
        // OWN internal scratches (allocated inside
        // `dispatch_chunk_gated_delta_rule_fwd`) still need this drain
        // for the same iter58b reason — they drop when this encoder's
        // CB completes. Keeping `commit_and_wait_labeled` is the safe
        // structural contract iter78 inherits unchanged.
        //
        // ADR-019 Phase 3a iter89e2-I: PRESERVED. This is THE iter58b F2 fence
        // for the chunk-pipeline. Phase 3a does NOT touch this — relaxing it
        // requires the ChunkInternalArena lifetime audit deferred to Phase 3b.
        let _w5b8_commit = crate::inference::models::qwen35::wave5b8_profile::Section::start(
            crate::inference::models::qwen35::wave5b8_profile::SectionKind::ChunkCommitWait,
        );
        enc.commit_and_wait_labeled("layer.gdn.chunk_attn")
            .context("commit_and_wait apply_gated_delta_net_chunk_with_arena")?;
    }

    Ok(())
}

/// Apply per-head output RMSNorm then element-wise SiLU-gate multiply.
///
/// `attn_out`: `[seq_len, nv*dv]` F32.
/// `z_flat`: `[seq_len, nv*dv]` F32 (raw Z-gate logits before SiLU).
/// `ssm_norm_w`: `[dv]` F32 (RMSNorm weight, **broadcast** across all n_v_heads).
///   In the apex GGUF the ssm_norm tensor has shape `[D_v]` not `[n_v_heads * D_v]`.
///   The norm is applied independently to each `[dv]`-element head slice.
/// `n_v_heads`: number of value heads (nv).
/// `d_v`: per-head value dimension (dv).
///
/// Returns `[seq_len, nv*dv]` F32 = `RMSNorm_per_head(attn_out) * silu(z)`.
///
/// Gate: SiLU(x) = x / (1 + exp(-x)), matching the peer's build_norm_gated
/// which calls `ggml_silu(ctx0, gate)`.
/// Gate: `SiLU(x) = x / (1 + exp(-x))`.
///
/// This variant accepts CPU slices directly, avoiding GPU downloads.
/// Callers must ensure any pending GPU work for `attn_out_cpu` and `z_cpu`
/// has already been committed and downloaded before calling this function.
pub fn apply_ssm_norm_and_gate(
    _encoder: &mut mlx_native::CommandEncoder,
    _registry: &mut KernelRegistry,
    device: &MlxDevice,
    attn_out: &MlxBuffer,
    z_flat: &MlxBuffer,
    ssm_norm_w_cpu: &[f32], // CPU weight copy — no download needed
    seq_len: u32,
    z_channels: u32, // = n_v_heads * d_v
    eps: f32,
) -> Result<MlxBuffer> {
    // Download attn_out and z from GPU (results of prior GPU kernels).
    // ssm_norm_w is a weight constant — passed as CPU slice to avoid a download.
    let attn_out_cpu = download_f32(attn_out).context("download attn_out ssm_norm")?;
    let z_cpu = download_f32(z_flat).context("download z ssm_norm")?;

    let n_total = (seq_len * z_channels) as usize;
    let dv = ssm_norm_w_cpu.len(); // actual D_v from the norm weight shape
                                   // z_channels should be n_v_heads * dv, but we infer nv from the two:
    let nv = if dv > 0 { z_channels as usize / dv } else { 1 };

    let mut gated = vec![0.0f32; n_total];
    let seq = seq_len as usize;

    for t in 0..seq {
        for vh in 0..nv {
            let head_off = t * nv * dv + vh * dv;
            let head_row = &attn_out_cpu[head_off..head_off + dv];

            // Per-head RMSNorm with the D_v-element weight vector.
            let sum_sq: f32 = head_row.iter().map(|v| v * v).sum();
            let inv = ((sum_sq / (dv as f32)) + eps).sqrt().recip();
            for d in 0..dv {
                let normed_val = head_row[d] * inv * ssm_norm_w_cpu[d];
                let z_val = z_cpu[head_off + d];
                // SiLU: x / (1 + exp(-x)) — matches the peer's ggml_silu
                // SiLU: x / (1 + exp(-x)).
                let z_silu = z_val / (1.0 + (-z_val).exp());
                gated[head_off + d] = normed_val * z_silu;
            }
        }
    }

    upload_f32(&gated, device).context("upload ssm_norm_gated")
}

// ================================================================
// End-to-end layer builder
// ================================================================

/// Build the complete Qwen3.5 Gated DeltaNet linear-attention forward pass.
///
/// Implements ADR-013 Decision 8 op order end-to-end. Returns the
/// residual *contribution* `[seq_len, hidden_size]` F32 — the caller
/// computes `x + contribution` for the post-layer residual stream.
///
/// # State management
///
/// `conv_state_in` / `conv_state_out`: GPU-resident ping-pong buffers in
/// `[conv_channels, K-1, n_seqs]` layout (kernel native).  The ssm_conv kernel
/// reads from `conv_state_in` and writes the updated state to `conv_state_out`.
/// Caller swaps them (O(1) pointer swap) after each decode step.
///
/// `state_in` is the current recurrent state (read-only).
/// `state_out` is the destination for the updated recurrent state (write-only).
/// They MUST be different buffers (Metal prohibits aliased read-write bindings
/// in the same compute pass). The caller (e.g. forward_gpu.rs) is responsible
/// for swapping `state_in` / `state_out` between decode steps to implement a
/// zero-copy ping-pong, avoiding the prior 2 MB/layer CPU memcpy scheme.
///
/// `state_in`/`state_out` are `[d_k * d_v * n_v_heads]` F32 (kernel layout).
///
/// # Returns
///
/// `output`: `[seq_len, hidden_size]` F32.
#[allow(clippy::too_many_arguments)]
/// ADR-034 task #90 Step 3 (2026-05-21): when `state_capture` is `Some`,
/// the GDN decode dispatch routes through
/// [`mlx_native::ops::gated_delta_net_decode::dispatch_gated_delta_net_decode_with_capture`]
/// — writing per-position recurrent state into the supplied buffer for K=N
/// spec-decode partial-reject rollback (paired with
/// `HybridKvCache::rollback_la_to`).
///
/// Default callers pass `None` for byte-identical pre-#90 behavior.
#[allow(clippy::too_many_arguments)]
pub fn build_delta_net_layer(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    x: &MlxBuffer,
    weights: &DeltaNetWeightsGpu,
    conv_state_in: &MlxBuffer, // [conv_channels, K-1, n_seqs] GPU ping-pong (read)
    conv_state_out: &MlxBuffer, // [conv_channels, K-1, n_seqs] GPU ping-pong (write)
    state_in: &MlxBuffer,      // [D_k, D_v, n_v_heads, n_seqs] current recurrent state (read-only)
    state_out: &MlxBuffer, // [D_k, D_v, n_v_heads, n_seqs] next recurrent state (write-only, must != state_in)
    seq_len: u32,
    hidden_size: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    k_width: u32,
    rms_norm_eps: f32,
    // ADR-034 task #90 Step 3 (2026-05-21) — per-position recurrent
    // capture buffer.
    state_capture: Option<&MlxBuffer>,
    // ADR-034 task #90 Step 4c (2026-05-21) — per-position conv1d
    // capture buffer. Paired with `state_capture` (both Some or both
    // None — caller ensures via `HybridKvCache::ensure_la_capture`).
    // Shape `[n_seqs, n_tokens_capacity, K-1, channels]` F32 per the
    // mlx-native `dispatch_ssm_conv_with_capture` kernel contract.
    conv_state_capture: Option<&MlxBuffer>,
    // ADR-040 Phase A2b-cont (2026-05-30) — per-slot identity for the
    // multi-seq linear-attn KV cache buffers. `SlotId(0)` is
    // byte-equivalent to the pre-A2b-cont hard-coded `n_seqs=1u32`
    // path (slice_view at byte_offset=0 is a no-op on the kernel side,
    // and the dispatcher's element_count validation matches the
    // single-seq sizing exactly when the underlying buffer was alloc'd
    // at n_seqs=1).  `SlotId(N>0)` narrows the four ping-pong buffers
    // + the two optional capture buffers to the per-slot region per
    // §6.1.40 layout proofs. Pinned by H137-H143.
    slot_id: SlotId,
) -> Result<MlxBuffer> {
    // ADR-040 Phase A2b-cont — derive n_seqs_alloc from `state_in`'s
    // element count + the per-seq recurrent size. Cheaper than a new
    // parameter and self-consistent with the buffer the caller passed
    // in. `state_in.element_count() / (D_k*D_v*n_v_heads)` == the
    // allocation-time `n_seqs` for the LinearAttnStateSlot
    // (kv_cache.rs:2599-2613); a division-with-remainder check below
    // guards against caller-side shape drift.
    let per_seq_rec_elems = (d_k as usize) * (d_v as usize) * (n_v_heads as usize);
    let n_seqs_alloc: u32 = if per_seq_rec_elems == 0 {
        1
    } else {
        let total = state_in.element_count();
        if total % per_seq_rec_elems != 0 {
            return Err(anyhow!(
                "build_delta_net_layer: state_in element_count {} not divisible by \
                 per-seq recurrent elems {} (D_k*D_v*n_v_heads={}). Shape drift \
                 between caller and kernel-native layout — ADR-040 §6.1.40 lift",
                total,
                per_seq_rec_elems,
                per_seq_rec_elems,
            ));
        }
        (total / per_seq_rec_elems) as u32
    };
    if slot_id.0 >= n_seqs_alloc {
        return Err(anyhow!(
            "build_delta_net_layer: slot_id={} out of range (state_in n_seqs={}). \
             ADR-040 Phase A2b-cont per-slot routing contract.",
            slot_id.0,
            n_seqs_alloc,
        ));
    }
    // Narrow the 4 ping-pong buffers to the per-slot region. For
    // `SlotId(0)` every slice_view is byte_offset=0 (byte-equivalent
    // to pre-A2b-cont).
    let la_view = narrow_la_ping_pong_to_slot(
        conv_state_in,
        conv_state_out,
        state_in,
        state_out,
        slot_id,
        d_k,
        d_v,
        n_v_heads,
        /* conv_channels = */ qkv_channels_for(n_k_heads, n_v_heads, d_k, d_v),
        /* k_minus_one = */ k_width - 1,
    );
    let conv_state_in = &la_view.conv_state_in;
    let conv_state_out = &la_view.conv_state_out;
    let state_in = &la_view.recurrent_in;
    let state_out = &la_view.recurrent_out;
    // Narrow capture buffers to the per-slot region when active.
    let state_capture_view = state_capture.map(|b| {
        narrow_capture_states_to_slot(b, slot_id, d_k, d_v, n_v_heads, n_seqs_alloc, seq_len)
    });
    let conv_state_capture_view = conv_state_capture.map(|b| {
        narrow_conv_capture_to_slot(
            b,
            slot_id,
            /* conv_channels = */ qkv_channels_for(n_k_heads, n_v_heads, d_k, d_v),
            /* k_minus_one = */ k_width - 1,
            n_seqs_alloc,
            seq_len,
        )
    });
    let state_capture: Option<&MlxBuffer> = state_capture_view.as_ref();
    let conv_state_capture: Option<&MlxBuffer> = conv_state_capture_view.as_ref();
    let qkv_channels = 2 * n_k_heads * d_k + n_v_heads * d_v;
    let z_channels = n_v_heads * d_v;
    let q_span = n_k_heads * d_k;
    let k_span = n_k_heads * d_k;

    let _km1 = (k_width - 1) as usize;
    let _channels = qkv_channels as usize;
    let seq = seq_len as usize;
    // `nk` was consumed by the W-5b.18-era legacy CPU triple-loop path
    // removed in W-5b.19; the new `dispatch_qkv_split_f32` GPU kernel
    // takes `q_sp` / `k_sp` directly. Kept under a `_` prefix to preserve
    // documentation of the head-count value in this scope.
    let _nk = n_k_heads as usize;
    let nv = n_v_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let qkv_ch = qkv_channels as usize;
    let q_sp = q_span as usize;
    let k_sp = k_span as usize;

    let n_q_elems = (seq_len * n_k_heads * d_k) as usize;
    let q_scale_val = 1.0_f32 / (dk as f32).sqrt();
    let g_n = (seq_len * n_v_heads) as usize;
    let rows_op8 = seq_len * n_v_heads;
    let gated_elems = (rows_op8 * d_v) as usize;
    // ADR-040 §6.1.40 iter-A2b-cont: kernel-intrinsic per-slot per-step
    // dispatch — see `FORWARD_DISPATCH_N_SEQS` doc-comment.  Multi-seq
    // routing for slot N>0 is realized by the `narrow_la_ping_pong_to_slot`
    // + `narrow_capture_states_to_slot` + `narrow_conv_capture_to_slot`
    // slice_views above this block, NOT by changing this kernel param.
    let n_seqs = FORWARD_DISPATCH_N_SEQS;
    let out_elems = (n_v_heads * seq_len * d_v) as usize;

    // Pre-allocate ssm_conv output (qkv_conv) and params buffers.
    // conv_state_in/conv_state_out are slot-narrowed views from the kv_cache
    // (GPU ping-pong buffers in kernel-native layout) — no upload/download needed.
    //
    // ADR-012 §Optimize / Task #15: route every per-token scratch allocation
    // through the thread-local arena pool (`pooled_alloc_buffer`).  These
    // buffers' lifetimes are bounded by `build_delta_net_layer` itself; the
    // forward pass `reset_decode_pool` at the top of `forward_gpu_greedy`
    // recycles them on the next token.
    let qkv_conv = super::decode_pool::pooled_alloc_buffer(
        device,
        (seq_len * qkv_channels) as usize * 4,
        DType::F32,
        vec![seq as usize, qkv_ch],
    )
    .map_err(|e| anyhow!("alloc qkv_conv: {e}"))?;
    let mut ssm_params_buf =
        super::decode_pool::pooled_alloc_buffer(device, 4 * 4, DType::U32, vec![4])
            .map_err(|e| anyhow!("alloc ssm params: {e}"))?;
    {
        // ADR-040 §6.1.40 per-slot per-step dispatch: ssm_params n_seqs = 1.
        let s = ssm_params_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow!("{e}"))?;
        s[0] = qkv_channels;
        s[1] = seq_len;
        s[2] = FORWARD_DISPATCH_N_SEQS;
        s[3] = k_width;
    }
    let ssm_conv_params = SsmConvParams {
        channels: qkv_channels,
        n_tokens: seq_len,
        n_seqs: FORWARD_DISPATCH_N_SEQS,
        k_width,
    };
    let q_scaled =
        super::decode_pool::pooled_alloc_buffer(device, n_q_elems * 4, DType::F32, vec![n_q_elems])
            .map_err(|e| anyhow!("alloc q_scaled: {e}"))?;
    let g_buf = super::decode_pool::pooled_alloc_buffer(device, g_n * 4, DType::F32, vec![g_n])
        .map_err(|e| anyhow!("alloc g_buf: {e}"))?;
    let beta_buf = super::decode_pool::pooled_alloc_buffer(device, g_n * 4, DType::F32, vec![g_n])
        .map_err(|e| anyhow!("alloc beta_buf: {e}"))?;
    let mut g_params_buf = super::decode_pool::pooled_alloc_buffer(device, 8, DType::U32, vec![2])
        .map_err(|e| anyhow!("alloc g_params: {e}"))?;
    {
        let s = g_params_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow!("{e}"))?;
        s[0] = n_v_heads;
        s[1] = seq_len;
    }
    let gated_buf = super::decode_pool::pooled_alloc_buffer(
        device,
        gated_elems * 4,
        DType::F32,
        vec![gated_elems],
    )
    .map_err(|e| anyhow!("alloc op8 gated: {e}"))?;
    // ADR-015 iter14: lift mlx-native `build_ssm_norm_gate_params` /
    // `build_gated_delta_net_params` results to the per-decode-token
    // pool inline.  Both helpers internally do `device.alloc_buffer` and
    // return; without the lift their `MlxBuffer`'s only ARC anchor is
    // the local at this caller scope, and the encoder commit at line
    // ~1417 is `commit_labeled` (NO wait), so under unretained refs the
    // GPU may execute the dispatches AFTER the function's locals drop
    // (the next layer's `build_delta_net_layer` invocation, which begins
    // before the previous layer's GPU work completes).  Constructing
    // these inline via `pooled_alloc_buffer` puts them under the pool's
    // `in_use` ARC clone for the duration of the per-decode-token arena.
    let mut op8_params = super::decode_pool::pooled_alloc_buffer(device, 8, DType::F32, vec![2])
        .map_err(|e| anyhow!("alloc op8 params (pooled): {e}"))?;
    {
        let s = op8_params
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("{e}"))?;
        s[0] = rms_norm_eps;
        s[1] = d_v as f32;
    }
    let attn_out_buf =
        super::decode_pool::pooled_alloc_buffer(device, out_elems * 4, DType::F32, vec![out_elems])
            .map_err(|e| anyhow!("alloc gdn output: {e}"))?;
    // state_in and state_out are caller-provided buffers (ping-pong).
    // Metal requires distinct buffers for read and write bindings.
    let gdn_params = GatedDeltaNetParams {
        d_k,
        d_v,
        n_k_heads,
        n_v_heads,
        n_tokens: seq_len,
        n_seqs,
    };
    // 9 u32 per the mlx-native ADR-033 §Pi iter-25 params contract
    // (index 8 = q_scale_bits; 0 = legacy contract, caller pre-scales q).
    // Pooled alloc, so hand-built instead of build_gated_delta_net_params;
    // layout must mirror it exactly.
    let mut gdn_params_buf =
        super::decode_pool::pooled_alloc_buffer(device, 9 * 4, DType::U32, vec![9])
            .map_err(|e| anyhow!("alloc gdn params (pooled): {e}"))?;
    {
        let s = gdn_params_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow!("{e}"))?;
        s[0] = gdn_params.d_k;
        s[1] = gdn_params.d_v;
        s[2] = gdn_params.n_k_heads;
        s[3] = gdn_params.n_v_heads;
        s[4] = gdn_params.n_tokens;
        s[5] = gdn_params.n_seqs;
        s[6] = 0;
        s[7] = 0;
        s[8] = 0; // q_scale_bits — legacy (no fold-in)
    }

    let output = if seq == 1 {
        // ---- DECODE PATH (seq=1): single encoder for ALL ops 1-9 ----
        //
        // conv_state_in/conv_state_out are GPU-resident ping-pong buffers
        // in [channels, K-1] layout (kernel native).  The ssm_conv kernel
        // reads conv_state_in and writes conv_state_out directly — no CPU
        // transpose, no upload/download, no CPU wait for conv state extraction.
        //
        // All 9 ops fit in ONE command buffer (same as the original pre-split
        // design), restored now that the CPU round-trip is gone.  commit()
        // without wait pipelines into the next layer's fused_residual_norm.
        //
        // Barrier order:
        //   op1 → BARRIER → ops2a+2b+2c → BARRIER → op3 (ssm_conv)
        //   → BARRIER → ops5+6a+6b (l2_norm_q, l2_norm_k, alpha, beta)
        //   → BARRIER → q_scale + g_beta
        //   → BARRIER → op7 (GDN)
        //   → BARRIER → op8 (ssm_norm_gate)
        //   → BARRIER → op9 (out_proj)

        // Pre-create slice views into qkv_conv (CPU-side only, no GPU op).
        let q_gpu = qkv_conv.slice_view(0, q_sp);
        let k_gpu = qkv_conv.slice_view((q_sp * 4) as u64, k_sp);
        let v_gpu = qkv_conv.slice_view(((q_sp + k_sp) * 4) as u64, nv * dv);

        let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc ops1-9 decode")?;
        // Op 1: pre_norm
        let x_norm = apply_pre_norm(
            &mut enc,
            registry,
            device,
            x,
            &weights.attn_norm,
            seq_len,
            hidden_size,
            rms_norm_eps,
        )?;
        enc.memory_barrier();
        // Ops 2a+2b+2c: qkv_proj, z_proj (concurrent)
        let qkv_raw = apply_proj_with_ggml_type(
            &mut enc,
            registry,
            device,
            &x_norm,
            &weights.attn_qkv,
            weights.attn_qkv_ggml_type,
            seq_len,
            hidden_size,
            qkv_channels,
        )?;
        let z = apply_proj_with_ggml_type(
            &mut enc,
            registry,
            device,
            &x_norm,
            &weights.attn_gate,
            weights.attn_gate_ggml_type,
            seq_len,
            hidden_size,
            z_channels,
        )?;
        enc.memory_barrier();
        // Op 3: ssm_conv — reads conv_state_in (GPU ping-pong), writes qkv_conv + conv_state_out.
        // ADR-034 task #90 Step 4c (2026-05-21) — when conv_state_capture is
        // Some, route through the fused-capture variant which writes
        // per-position conv state for K=N spec-decode rollback. Legacy
        // path otherwise (byte-identical to pre-Step-4c).
        if let Some(conv_capture_buf) = conv_state_capture {
            dispatch_ssm_conv_with_capture(
                &mut enc,
                registry,
                device.metal_device(),
                &qkv_raw,
                &weights.ssm_conv1d,
                conv_state_in,
                &qkv_conv,
                conv_capture_buf,
                &ssm_params_buf,
                ssm_conv_params,
            )
            .context("dispatch_ssm_conv_with_capture ops3 decode (K=N spec)")?;
            materialize_final_conv_capture(
                &mut enc,
                registry,
                device.metal_device(),
                conv_capture_buf,
                conv_state_out,
                seq_len,
                qkv_channels,
                k_width,
            )?;
        } else {
            dispatch_ssm_conv(
                &mut enc,
                registry,
                device.metal_device(),
                &qkv_raw,
                &weights.ssm_conv1d,
                conv_state_in,
                conv_state_out,
                &qkv_conv,
                &ssm_params_buf,
                ssm_conv_params,
            )
            .context("dispatch_ssm_conv ops3")?;
        }
        enc.memory_barrier();
        // Ops 5+6a+6b: l2_norm_q, l2_norm_k, alpha, beta (concurrent)
        let q_l2 = apply_l2_norm_per_head(
            &mut enc,
            registry,
            device,
            &q_gpu,
            seq_len,
            n_k_heads,
            d_k,
            rms_norm_eps,
        )?;
        let k_normed = apply_l2_norm_per_head(
            &mut enc,
            registry,
            device,
            &k_gpu,
            seq_len,
            n_k_heads,
            d_k,
            rms_norm_eps,
        )?;
        let alpha_logit_buf = apply_proj_with_ggml_type(
            &mut enc,
            registry,
            device,
            &x_norm,
            &weights.ssm_alpha,
            weights.ssm_alpha_ggml_type,
            seq_len,
            hidden_size,
            n_v_heads,
        )?;
        let beta_logit_buf = apply_proj_with_ggml_type(
            &mut enc,
            registry,
            device,
            &x_norm,
            &weights.ssm_beta,
            weights.ssm_beta_ggml_type,
            seq_len,
            hidden_size,
            n_v_heads,
        )?;
        enc.memory_barrier();
        // q_scale + g_beta
        scalar_mul_f32(
            &mut enc,
            registry,
            device.metal_device(),
            &q_l2,
            &q_scaled,
            n_q_elems,
            q_scale_val,
        )
        .context("scalar_mul_f32 q_scale")?;
        dispatch_compute_g_beta(
            &mut enc,
            registry,
            device.metal_device(),
            &alpha_logit_buf,
            &beta_logit_buf,
            &weights.ssm_dt_bias,
            &weights.ssm_a,
            &g_buf,
            &beta_buf,
            &g_params_buf,
            seq_len,
            n_v_heads,
        )
        .context("dispatch_compute_g_beta")?;
        enc.memory_barrier();
        // Op 7: GDN — reads state_in, writes state_out (ping-pong buffers).
        // ADR-015 iter59: decode path (seq==1 → n_tokens=1) uses the NSG
        // `simd_sum` kernel when D_k is NSG-compatible (multiple of 32, ≤128)
        // — byte-identical to legacy kernel, barrier-free. Falls back to the
        // legacy 128-thread kernel for non-NSG shapes (e.g. test-only D_k=8).
        let nsg_compatible =
            d_k % 32 == 0 && d_k / 32 <= mlx_native::ops::gated_delta_net_decode::MAX_NSG;
        if nsg_compatible {
            // ADR-034 task #90 Step 3 (2026-05-21) — capture variant when
            // K=N spec-decode active. Captures per-position recurrent
            // state for rollback on partial-reject.
            if let Some(capture_buf) = state_capture {
                use mlx_native::ops::gated_delta_net_decode::dispatch_gated_delta_net_decode_with_capture;
                dispatch_gated_delta_net_decode_with_capture(
                    &mut enc,
                    registry,
                    device.metal_device(),
                    &q_scaled,
                    &k_normed,
                    &v_gpu,
                    &g_buf,
                    &beta_buf,
                    state_in,
                    &attn_out_buf,
                    state_out,
                    &gdn_params_buf,
                    capture_buf,
                    gdn_params,
                )
                .context(
                    "dispatch_gated_delta_net_decode_with_capture (build_delta_net_layer K=N spec)",
                )?;
            } else {
                dispatch_gated_delta_net_decode(
                    &mut enc,
                    registry,
                    device.metal_device(),
                    &q_scaled,
                    &k_normed,
                    &v_gpu,
                    &g_buf,
                    &beta_buf,
                    state_in,
                    &attn_out_buf,
                    state_out,
                    &gdn_params_buf,
                    gdn_params,
                )
                .context("dispatch_gated_delta_net_decode (build_delta_net_layer decode)")?;
            }
        } else {
            // Non-NSG-compatible shape: capture not supported on the
            // legacy 128-thread kernel (used only by test fixtures with
            // D_k=8 etc; production qwen3.5/3.6 always satisfies
            // NSG-compatible).
            //
            // ADR-034 task #90 Step 3 codex audit hardening (2026-05-21):
            // explicitly REJECT capture on the non-NSG path so a future
            // non-NSG production shape that enables capture doesn't
            // silently lose its rollback contract. Production never hits
            // this branch with state_capture=Some at HEAD.
            if state_capture.is_some() {
                return Err(anyhow!(
                    "build_delta_net_layer: state_capture is Some but D_k={} \
                     is not NSG-compatible (only D_k % 32 == 0 with D_k/32 \
                     <= MAX_NSG supports the capture kernel). Either disable \
                     capture for this shape or port the capture path to the \
                     legacy 128-thread kernel.",
                    d_k
                ));
            }
            dispatch_gated_delta_net(
                &mut enc,
                registry,
                device.metal_device(),
                &q_scaled,
                &k_normed,
                &v_gpu,
                &g_buf,
                &beta_buf,
                state_in,
                &attn_out_buf,
                state_out,
                &gdn_params_buf,
                gdn_params,
            )
            .context("dispatch_gated_delta_net (build_delta_net_layer decode, non-NSG shape)")?;
        }
        enc.memory_barrier();
        // Op 8: ssm_norm_gate
        dispatch_ssm_norm_gate(
            &mut enc,
            registry,
            device.metal_device(),
            &attn_out_buf,
            &weights.ssm_norm,
            &z,
            &gated_buf,
            &op8_params,
            rows_op8,
            d_v,
        )
        .context("dispatch_ssm_norm_gate")?;
        enc.memory_barrier();
        // Op 9: out_proj
        let output = apply_proj_with_ggml_type(
            &mut enc,
            registry,
            device,
            &gated_buf,
            &weights.ssm_out,
            weights.ssm_out_ggml_type,
            seq_len,
            z_channels,
            hidden_size,
        )?;
        // commit() without wait: output is fed into fused_residual_norm
        // on the same Metal serial queue; GPU ordering is guaranteed.
        // state_out/conv_state_out hold the updated states; caller swaps ping-pong.
        if super::execution_dispatch::source_teacher_scope_active() {
            enc.commit_and_wait_labeled("source_teacher.layer.delta_net.ops1-9")
                .context("complete source-teacher Delta decode")?;
        } else {
            enc.commit_labeled("layer.delta_net.ops1-9");
        }
        output
    } else {
        // ---- PREFILL PATH (seq>1): two encoders — CPU de-interleave between ----
        //
        // Multi-token prefill needs to download and de-interleave the qkv_conv
        // output to extract per-token Q/K/V buffers, so the two-encoder approach
        // is retained.
        let (x_norm, qkv_conv_out, z) = {
            let _w5b8 = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::LayerOps1to3,
            );
            let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc ops1-3 prefill")?;
            let x_norm = apply_pre_norm(
                &mut enc,
                registry,
                device,
                x,
                &weights.attn_norm,
                seq_len,
                hidden_size,
                rms_norm_eps,
            )?;
            enc.memory_barrier();
            let qkv_raw = apply_proj_with_ggml_type(
                &mut enc,
                registry,
                device,
                &x_norm,
                &weights.attn_qkv,
                weights.attn_qkv_ggml_type,
                seq_len,
                hidden_size,
                qkv_channels,
            )?;
            let z = apply_proj_with_ggml_type(
                &mut enc,
                registry,
                device,
                &x_norm,
                &weights.attn_gate,
                weights.attn_gate_ggml_type,
                seq_len,
                hidden_size,
                z_channels,
            )?;
            enc.memory_barrier();
            // ADR-034 task #90 Step 4c (2026-05-21) — prefill ssm_conv
            // also routes through capture variant when conv_state_capture
            // is engaged (K=N spec-decode batched verify path).
            if let Some(conv_capture_buf) = conv_state_capture {
                dispatch_ssm_conv_with_capture(
                    &mut enc,
                    registry,
                    device.metal_device(),
                    &qkv_raw,
                    &weights.ssm_conv1d,
                    conv_state_in,
                    &qkv_conv,
                    conv_capture_buf,
                    &ssm_params_buf,
                    ssm_conv_params,
                )
                .context("dispatch_ssm_conv_with_capture ops3 prefill (K=N spec)")?;
                materialize_final_conv_capture(
                    &mut enc,
                    registry,
                    device.metal_device(),
                    conv_capture_buf,
                    conv_state_out,
                    seq_len,
                    qkv_channels,
                    k_width,
                )?;
            } else {
                dispatch_ssm_conv(
                    &mut enc,
                    registry,
                    device.metal_device(),
                    &qkv_raw,
                    &weights.ssm_conv1d,
                    conv_state_in,
                    conv_state_out,
                    &qkv_conv,
                    &ssm_params_buf,
                    ssm_conv_params,
                )
                .context("dispatch_ssm_conv ops3 prefill")?;
            }
            // P21 Stage 3 hypothesis test: pooled scratches (qkv_raw/qkv_conv from
            // pooled_alloc_buffer), no CPU read between this and ops5-9. Downgrade
            // commit_and_wait → commit_labeled. If iter58b reproduces, revert.
            if super::execution_dispatch::source_teacher_scope_active() {
                enc.commit_and_wait_labeled("source_teacher.layer.gdn.ops1-3")
                    .context("complete source-teacher Delta prefill ops1-3")?;
            } else {
                enc.commit_labeled("layer.gdn.ops1-3");
                super::encoder_stage::retain_submitted(enc, "layer.gdn.ops1-3");
            }
            (x_norm, qkv_conv, z)
        };
        // conv_state_out now holds the updated conv state (caller swaps ping-pong).

        // De-interleave the fused QKV-conv tensor into separate Q / K / V
        // GPU buffers via the `mlx_native::ops::qkv_split::
        // dispatch_qkv_split_f32` GPU kernel — a single dispatch that writes
        // Q / K / V outputs in-place on Apple unified memory, no CPU↔GPU
        // transfer involved.
        //
        // W-5b.18 landed this kernel as the default with a forensic
        // `HF2Q_QKV_SPLIT_LEGACY=1` env-gated A/B fallback to the old
        // download_f32 + CPU triple-loop split + 3× upload_f32 path.
        // W-5b.19 sunset audit (commit `<this commit>`): 30/30 PASS at PP4106
        // (5 cold loads × 3 cold prefills × 2 paths, all token id 11) →
        // gate REMOVED. Standing parity bar: the bit-identical CPU
        // reference test in `mlx-native/tests/test_qkv_split.rs`.
        let v_sp = nv * dv;
        let (q_gpu, k_gpu, v_gpu) = {
            let _w5b8 = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::LayerQkvDeinterleave,
            );
            let _w5b17 = super::wave5b8_profile::Section::start_w5b17(
                super::wave5b8_profile::SectionKind::DnQkvGpuSplit,
            );
            // Allocate the three output buffers from the per-prefill-layer
            // arena pool; lifetimes are bounded by `build_delta_net_layer`.
            let q_gpu = super::decode_pool::pooled_alloc_buffer(
                device,
                seq * q_sp * 4,
                DType::F32,
                vec![seq, q_sp],
            )
            .map_err(|e| anyhow!("alloc q_gpu (W-5b.18): {e}"))?;
            let k_gpu = super::decode_pool::pooled_alloc_buffer(
                device,
                seq * k_sp * 4,
                DType::F32,
                vec![seq, k_sp],
            )
            .map_err(|e| anyhow!("alloc k_gpu (W-5b.18): {e}"))?;
            let v_gpu = super::decode_pool::pooled_alloc_buffer(
                device,
                seq * v_sp * 4,
                DType::F32,
                vec![seq, v_sp],
            )
            .map_err(|e| anyhow!("alloc v_gpu (W-5b.18): {e}"))?;

            let params = QkvSplitParams {
                seq: seq_len,
                q_sp: q_sp as u32,
                k_sp: k_sp as u32,
                v_sp: v_sp as u32,
            };

            let mut enc = device
                .command_encoder().map(crate::inference::native_observation::encoder)
                .context("enc qkv_split (W-5b.18) prefill")?;
            dispatch_qkv_split_f32(
                &mut enc,
                registry,
                device.metal_device(),
                &qkv_conv_out,
                &q_gpu,
                &k_gpu,
                &v_gpu,
                &params,
            )
            .map_err(|e| anyhow!("dispatch_qkv_split_f32 (W-5b.18): {e}"))?;
            // P21 Stage 3 hypothesis test: pooled q/k/v scratches, no CPU read.
            if super::execution_dispatch::source_teacher_scope_active() {
                enc.commit_and_wait_labeled("source_teacher.layer.gdn.qkv_split")
                    .context("complete source-teacher Delta QKV split")?;
            } else {
                enc.commit_labeled("layer.gdn.qkv_split");
                super::encoder_stage::retain_submitted(enc, "layer.gdn.qkv_split");
            }
            (q_gpu, k_gpu, v_gpu)
        };

        // Wave 5b iter 5 — chunk-pipeline prefill route.
        //
        // When `HF2Q_CHUNK_SCAN_PREFILL=1` is acked AND `seq_len > 64` AND
        // `seq_len % 64 == 0` AND `d_k == 128`, dispatch the chunk-parallel
        // delta-rule pipeline instead of the autoregressive per-token GDN.
        // ALL OTHER PATHS (autoregressive, decode seq=1) keep their iter-4
        // contract verbatim.
        let chunk_route = chunk_path_eligible(seq_len, d_k);

        // Wave 5b.3 walk-bar observability — log the routing decision exactly
        // once per process so external validators can confirm the chunk path
        // actually fired (vs silently falling through to the autoregressive
        // path when seq_len % 64 != 0 or d_k != 128). Static atomic = no
        // per-layer spam after first hit.
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            static CHUNK_LOGGED: AtomicBool = AtomicBool::new(false);
            static AUTOREG_LOGGED: AtomicBool = AtomicBool::new(false);
            if chunk_route {
                if !CHUNK_LOGGED.swap(true, Ordering::Relaxed) {
                    tracing::info!(
                        target: "hf2q::wave5b3",
                        seq_len, d_k,
                        "chunk-pipeline ENGAGED for prefill (HF2Q_CHUNK_SCAN_PREFILL=1)"
                    );
                }
            } else if INVESTIGATION_ENV.chunk_scan_prefill
                && !AUTOREG_LOGGED.swap(true, Ordering::Relaxed)
            {
                tracing::info!(
                    target: "hf2q::wave5b3",
                    seq_len, d_k,
                    "chunk-pipeline gate set but predicate FAILED — autoregressive path running (seq_len%64={}, d_k={})",
                    seq_len % 64, d_k
                );
            }
        }

        let output = if chunk_route {
            // ---- CHUNK PREFILL (3-encoder split) ----
            //
            // The chunk wrapper opens its own command encoder + commits, so we
            // split the existing single-encoder ops5-9 prefill into:
            //   E1: ops 5+6 (l2_norm, alpha, beta, q_scale, g_beta) — produces
            //       q_scaled / k_normed / g_buf / beta_buf.
            //   chunk: apply_gated_delta_net_chunk() — its own encoder; writes
            //       its F32 attention output into the outer-scope `attn_out_buf`
            //       AND its updated recurrent state directly into `state_out`
            //       (caller-provided ping-pong slot, iter58b).
            //   E2: ops 8+9 (ssm_norm_gate, out_proj).
            //
            // iter58b: previously the wrapper allocated its own output and
            // final-state buffers internally; the caller then `as_slice`+
            // memcpy'd the state into `state_out`, which forced the wrapper's
            // `commit_and_wait` (CPU bridge). Threading caller-provided
            // buffers eliminates both: the wrapper now `commit`s without
            // waiting, and Metal serial-queue ordering keeps E2 sequenced
            // behind the chunk pipeline.
            let k_normed_buf = {
                let _w5b8 = super::wave5b8_profile::Section::start(
                    super::wave5b8_profile::SectionKind::LayerChunkPrep,
                );
                let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc chunk-prep prefill")?;
                let q_l2 = apply_l2_norm_per_head(
                    &mut enc,
                    registry,
                    device,
                    &q_gpu,
                    seq_len,
                    n_k_heads,
                    d_k,
                    rms_norm_eps,
                )?;
                let k_normed = apply_l2_norm_per_head(
                    &mut enc,
                    registry,
                    device,
                    &k_gpu,
                    seq_len,
                    n_k_heads,
                    d_k,
                    rms_norm_eps,
                )?;
                let alpha_logit_buf = apply_proj_with_ggml_type(
                    &mut enc,
                    registry,
                    device,
                    &x_norm,
                    &weights.ssm_alpha,
                    weights.ssm_alpha_ggml_type,
                    seq_len,
                    hidden_size,
                    n_v_heads,
                )?;
                let beta_logit_buf = apply_proj_with_ggml_type(
                    &mut enc,
                    registry,
                    device,
                    &x_norm,
                    &weights.ssm_beta,
                    weights.ssm_beta_ggml_type,
                    seq_len,
                    hidden_size,
                    n_v_heads,
                )?;
                enc.memory_barrier();
                scalar_mul_f32(
                    &mut enc,
                    registry,
                    device.metal_device(),
                    &q_l2,
                    &q_scaled,
                    n_q_elems,
                    q_scale_val,
                )
                .context("scalar_mul_f32 q_scale chunk prefill")?;
                dispatch_compute_g_beta(
                    &mut enc,
                    registry,
                    device.metal_device(),
                    &alpha_logit_buf,
                    &beta_logit_buf,
                    &weights.ssm_dt_bias,
                    &weights.ssm_a,
                    &g_buf,
                    &beta_buf,
                    &g_params_buf,
                    seq_len,
                    n_v_heads,
                )
                .context("dispatch_compute_g_beta chunk prefill")?;
                enc.commit_and_wait().context("commit chunk-prep prefill")?;
                // q_scaled is the outer-scope pooled buffer (already populated
                // by `scalar_mul_f32` above); k_normed is the local l2-norm
                // output we just produced.
                k_normed
            };

            // Stage: chunk-parallel delta-rule pipeline (own encoder).
            //
            // iter58b: thread `attn_out_buf` (the outer-scope pooled F32
            // buffer already used by the autoregressive path at line ~1433)
            // and `state_out` (the caller-provided ping-pong slot) into the
            // chunk wrapper as caller-provided output buffers. The wrapper
            // writes its F32 attention output and final recurrent state
            // straight into these caller buffers, eliminating:
            //   - the `chunk_final_state.as_slice::<f32>()` CPU read that
            //     forced `commit_and_wait` inside the wrapper, and
            //   - the unsafe `copy_nonoverlapping` memcpy from a
            //     wrapper-owned allocation into `state_out`.
            // Metal serial-queue ordering keeps ops 8+9 below correctly
            // sequenced behind the wrapper's now-non-blocking `commit`.
            {
                let _w5b8 = super::wave5b8_profile::Section::start(
                    super::wave5b8_profile::SectionKind::LayerChunkCall,
                );
                apply_gated_delta_net_chunk(
                    device,
                    registry,
                    &q_scaled,
                    &k_normed_buf,
                    &v_gpu,
                    &g_buf,
                    &beta_buf,
                    state_in,
                    &attn_out_buf,
                    state_out,
                    seq_len,
                    n_k_heads,
                    n_v_heads,
                    d_k,
                    d_v,
                    /* use_qk_l2norm = */ false,
                )
                .context("apply_gated_delta_net_chunk prefill")?;
            }

            // E2: ops 8+9 (ssm_norm_gate, out_proj). Reads `attn_out_buf`,
            // which the chunk wrapper just wrote (matches autoregressive
            // path's contract at line ~1433 where `dispatch_gated_delta_net`
            // also writes into `attn_out_buf`). state_out has likewise been
            // written GPU-side by the chunk wrapper.
            let _w5b8_ops89 = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::LayerChunkOps8to9,
            );
            let mut enc = device
                .command_encoder().map(crate::inference::native_observation::encoder)
                .context("enc chunk ops8-9 prefill")?;
            dispatch_ssm_norm_gate(
                &mut enc,
                registry,
                device.metal_device(),
                &attn_out_buf,
                &weights.ssm_norm,
                &z,
                &gated_buf,
                &op8_params,
                rows_op8,
                d_v,
            )
            .context("dispatch_ssm_norm_gate chunk prefill")?;
            enc.memory_barrier();
            let output = apply_proj_with_ggml_type(
                &mut enc,
                registry,
                device,
                &gated_buf,
                &weights.ssm_out,
                weights.ssm_out_ggml_type,
                seq_len,
                z_channels,
                hidden_size,
            )?;
            enc.commit_and_wait_labeled("layer.gdn.ops8-9")
                .context("commit chunk ops8-9 prefill")?;
            output
        } else {
            // ---- AUTOREGRESSIVE PREFILL (iter-4 unchanged path) ----
            let _w5b8 = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::LayerAutoregOps5to9,
            );
            let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc ops5-9 prefill")?;
            let q_l2 = apply_l2_norm_per_head(
                &mut enc,
                registry,
                device,
                &q_gpu,
                seq_len,
                n_k_heads,
                d_k,
                rms_norm_eps,
            )?;
            let k_normed = apply_l2_norm_per_head(
                &mut enc,
                registry,
                device,
                &k_gpu,
                seq_len,
                n_k_heads,
                d_k,
                rms_norm_eps,
            )?;
            let alpha_logit_buf = apply_proj_with_ggml_type(
                &mut enc,
                registry,
                device,
                &x_norm,
                &weights.ssm_alpha,
                weights.ssm_alpha_ggml_type,
                seq_len,
                hidden_size,
                n_v_heads,
            )?;
            let beta_logit_buf = apply_proj_with_ggml_type(
                &mut enc,
                registry,
                device,
                &x_norm,
                &weights.ssm_beta,
                weights.ssm_beta_ggml_type,
                seq_len,
                hidden_size,
                n_v_heads,
            )?;
            enc.memory_barrier();
            scalar_mul_f32(
                &mut enc,
                registry,
                device.metal_device(),
                &q_l2,
                &q_scaled,
                n_q_elems,
                q_scale_val,
            )
            .context("scalar_mul_f32 q_scale prefill")?;
            dispatch_compute_g_beta(
                &mut enc,
                registry,
                device.metal_device(),
                &alpha_logit_buf,
                &beta_logit_buf,
                &weights.ssm_dt_bias,
                &weights.ssm_a,
                &g_buf,
                &beta_buf,
                &g_params_buf,
                seq_len,
                n_v_heads,
            )
            .context("dispatch_compute_g_beta prefill")?;
            enc.memory_barrier();
            // ADR-013 P21 stage-4 (2026-05-01) + ADR-015 iter59 / iter66a
            // rebase reconciliation: autoregressive prefill GDN uses the
            // simd_sum-based decode kernel (mirrors the peer's
            // kernel_gated_delta_net_f32_<NSG>) when D_k is supported.
            // simd_sum-based decode kernel when D_k is supported.
            // Per-thread register state shrinks from D_k floats to NSG=D_k/32
            // floats (32x lower at D_k=128) and cross-lane reductions become
            // single-cycle simd_sum vs threadgroup_barrier+shared_memory.
            // Measured at pp726: 2.04x prefill speedup (1010 -> 2061 t/s)
            // with unchanged output parity.
            //
            // iter66a note: iter59-mtnsg originally added a `seq_len <=
            // NSG_PREFILL_MAX_TOKENS` upper bound (32) here; Stage-4 supersedes
            // that gate — measured advantage holds unconditionally up through
            // pp726, so we keep Stage-4's unconditional path. The decode-path
            // NSG eligibility check (above, around line ~1547) survives from
            // iter59 since target never wrapped that call site.
            //
            // Fallback to dispatch_gated_delta_net for D_k not a multiple
            // of 32 or > 128 (NSG=4 cap) — preserves synthetic small-shape
            // test coverage and any future architecture with D_k != 128.
            let decode_kernel_eligible = d_k % 32 == 0 && d_k <= 128;
            if decode_kernel_eligible {
                // ADR-034 task #90 Step 4 codex audit (2026-05-21) — the
                // seq > 1 prefill branch was IGNORING state_capture even
                // when set. Route through dispatch_gated_delta_net_decode
                // _with_capture when capture is engaged, else legacy
                // dispatch_gated_delta_net_decode (byte-identical to
                // pre-Step-4).
                if let Some(capture_buf) = state_capture {
                    use mlx_native::ops::gated_delta_net_decode::dispatch_gated_delta_net_decode_with_capture;
                    dispatch_gated_delta_net_decode_with_capture(
                        &mut enc,
                        registry,
                        device.metal_device(),
                        &q_scaled,
                        &k_normed,
                        &v_gpu,
                        &g_buf,
                        &beta_buf,
                        state_in,
                        &attn_out_buf,
                        state_out,
                        &gdn_params_buf,
                        capture_buf,
                        gdn_params,
                    )
                    .context("dispatch_gated_delta_net_decode_with_capture prefill (K=N spec)")?;
                } else {
                    dispatch_gated_delta_net_decode(
                        &mut enc,
                        registry,
                        device.metal_device(),
                        &q_scaled,
                        &k_normed,
                        &v_gpu,
                        &g_buf,
                        &beta_buf,
                        state_in,
                        &attn_out_buf,
                        state_out,
                        &gdn_params_buf,
                        gdn_params,
                    )
                    .context("dispatch_gated_delta_net_decode prefill")?;
                }
            } else {
                if state_capture.is_some() {
                    return Err(anyhow!(
                        "build_delta_net_layer prefill: state_capture is Some but \
                         D_k={} not decode-kernel-eligible (D_k % 32 == 0 && D_k <= 128); \
                         capture path requires NSG-compatible shape.",
                        d_k
                    ));
                }
                dispatch_gated_delta_net(
                    &mut enc,
                    registry,
                    device.metal_device(),
                    &q_scaled,
                    &k_normed,
                    &v_gpu,
                    &g_buf,
                    &beta_buf,
                    state_in,
                    &attn_out_buf,
                    state_out,
                    &gdn_params_buf,
                    gdn_params,
                )
                .context("dispatch_gated_delta_net prefill (fallback)")?;
            }
            enc.memory_barrier();
            dispatch_ssm_norm_gate(
                &mut enc,
                registry,
                device.metal_device(),
                &attn_out_buf,
                &weights.ssm_norm,
                &z,
                &gated_buf,
                &op8_params,
                rows_op8,
                d_v,
            )
            .context("dispatch_ssm_norm_gate prefill")?;
            enc.memory_barrier();
            let output = apply_proj_with_ggml_type(
                &mut enc,
                registry,
                device,
                &gated_buf,
                &weights.ssm_out,
                weights.ssm_out_ggml_type,
                seq_len,
                z_channels,
                hidden_size,
            )?;
            // P21 Stage 3 hypothesis test: pooled scratches throughout ops5-9, no CPU read.
            // Output is fed into next encoder (FFN) on same Metal serial queue.
            if super::execution_dispatch::source_teacher_scope_active() {
                enc.commit_and_wait_labeled("source_teacher.layer.gdn.ops5-9")
                    .context("complete source-teacher Delta prefill ops5-9")?;
            } else {
                enc.commit_labeled("layer.gdn.ops5-9");
                super::encoder_stage::retain_submitted(enc, "layer.gdn.ops5-9");
            }
            output
        };
        // state_out/conv_state_out now hold updated states (caller swaps ping-pong).
        output
    };

    Ok(output)
}

// ================================================================
// ADR-015 iter74: arena-aware prefill `build_delta_net_layer_with_arena`
// ================================================================

/// Prefill-only Qwen3.5/3.6 DeltaNet layer using a caller-owned
/// [`super::DnPrefillArena`] for all transient scratches.
///
/// Arena-aware variant of [`build_delta_net_layer`] for `seq_len > 1`.
/// Routes both the autoregressive and chunk-pipeline prefill branches
/// through arena slots; ZERO `pooled_alloc_buffer` calls inside this
/// function, ZERO per-layer `device.alloc_buffer` calls. The arena is
/// validated for shape match once at entry.
///
/// **Decode (`seq_len == 1`) MUST NOT call this function** — it asserts
/// `seq_len > 1`. Decode keeps the unchanged thread-local
/// `decode_pool::pooled_alloc_buffer` path inside [`build_delta_net_layer`]
/// (or [`build_delta_net_layer_decode_into`] under the single-CB greedy
/// orchestrator).
///
/// **Output lifetime contract:** the final `out_proj` allocation is the
/// only buffer that crosses to the next layer (becomes its `hidden`).
/// Like [`super::dense_ffn_arena`]'s exclusion of `out_buf`, this output
/// is allocated through `super::decode_pool::pooled_alloc_buffer` (NOT
/// the arena). All other 22 buffers live in the arena and are reused
/// across all DN layers in the prefill.
///
/// # Errors
///
/// - `seq_len == 1` (debug-asserted; decode caller bug).
/// - Arena shape mismatch (different model loaded mid-prefill — operator
///   error, currently impossible in normal forward_gpu flow).
/// - Underlying mlx-native dispatch failure.
#[allow(clippy::too_many_arguments)]
pub fn build_delta_net_layer_with_arena(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    x: &MlxBuffer,
    weights: &DeltaNetWeightsGpu,
    conv_state_in: &MlxBuffer,
    conv_state_out: &MlxBuffer,
    state_in: &MlxBuffer,
    state_out: &MlxBuffer,
    arena: &mut super::DnPrefillArena,
    chunk_allocs_arena: Option<&mut super::ChunkAllocsArena>,
    // ADR-015 iter83: caller-owned ChunkInternalArena for the 7 large +
    // 5 small mlx-native-internal chunk-pipeline scratches. When `Some`,
    // routes the chunk-pipeline orchestrator through the
    // `_with_arena` dispatch variant. Workload-conditional (only fires
    // when chunk path is engaged for this prefill).
    chunk_internal_arena: Option<&mut ChunkInternalArena>,
    seq_len: u32,
    hidden_size: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    k_width: u32,
    rms_norm_eps: f32,
    // Optional per-position recurrent and convolution capture buffers used by
    // latest-turn recovery checkpoints and speculative verification.
    state_capture: Option<&MlxBuffer>,
    conv_state_capture: Option<&MlxBuffer>,
    // Joint prefill and cue fold ([`super::prefill_joint`]): run the
    // convolution and the recurrence as one dispatch per run of rows, each
    // from and into its own state (a lane's slot state, a boundary
    // checkpoint image, the shared-prefix scratch). `None` on every other
    // path, which scans all rows from `state_in` into `state_out`.
    runs: Option<&[super::prefill_joint::DnRun]>,
    // ADR-019 Phase 2 iter91: borrowed `&mut EncoderSession` for the
    // multi-stage chain.  `None` at env=0 (per-stage Plain CommandEncoder
    // shape, byte-identical to pre-iter91).  `Some(sess)` at env=1 — the
    // session is allocated once in `forward_gpu_impl` and threaded through
    // every helper that constructs a `LayerEncoder`.  The single internal
    // `LayerEncoder::from_session_or_plain` site (DN stage_a at line ~2673)
    // consumes the borrow via `as_deref_mut()`; the terminal
    // `fence_or_commit("layer.gdn.stage_a")` releases the borrow back to
    // the caller's `Option`.
    mut layer_session: Option<&mut mlx_native::EncoderSession>,
    // ADR-040 Phase A2b-cont (2026-05-30) — per-slot identity. See the
    // sister docstring at `build_delta_net_layer` (`gpu_delta_net.rs`
    // around line 2205).  SlotId(0) is byte-equivalent to the
    // pre-A2b-cont path (slice_view at offset 0 + element_count match);
    // SlotId(N>0) routes through the per-slot region of the multi-seq
    // LinearAttnStateSlot buffers.  Pinned by H137-H143.
    slot_id: SlotId,
) -> Result<MlxBuffer> {
    debug_assert!(
        seq_len > 1,
        "build_delta_net_layer_with_arena: seq_len must be > 1 (decode uses pooled path)"
    );
    // One command buffer per layer: with a session and the autoregressive
    // recurrence, every stage of the layer is encoded into the session's
    // open command buffer (the chunk-scan route commits and waits on a
    // command of its own, so it keeps the staged commits).
    let carry_stages = layer_session.is_some()
        && super::prefill_prepared::single_command_layers()
        && !chunk_path_eligible(seq_len, d_k);
    if let Some(runs) = runs {
        // A one-row dispatch is the decode kernel; the runs tile the rows.
        anyhow::ensure!(
            !runs.is_empty()
                && runs.iter().all(|run| run.rows >= 2)
                && runs.iter().map(|run| u64::from(run.rows)).sum::<u64>() == u64::from(seq_len)
                && runs
                    .iter()
                    .all(|run| u64::from(run.first) + u64::from(run.rows) <= u64::from(seq_len))
                && state_capture.is_none()
                && conv_state_capture.is_none(),
            "DeltaNet runs {:?} over {seq_len} rows with per-row capture {}",
            runs.iter().map(|run| (run.first, run.rows)).collect::<Vec<_>>(),
            state_capture.is_some() || conv_state_capture.is_some()
        );
    }

    // Validate arena fits the call shape. iter74 deployment is on a single
    // model in a single forward pass, so this is a guard against accidental
    // shape drift between the arena's allocation site (forward_gpu_impl)
    // and the per-layer call.
    arena
        .validate_fits(seq_len, hidden_size, n_k_heads, n_v_heads, d_k, d_v)
        .context("DnPrefillArena shape mismatch")?;

    let qkv_channels = 2 * n_k_heads * d_k + n_v_heads * d_v;
    let z_channels = n_v_heads * d_v;
    let q_span = n_k_heads * d_k;
    let k_span = n_k_heads * d_k;

    // ADR-040 Phase A2b-cont — slot-narrow the four ping-pong buffers.
    // Mirrors the sister narrowing at `build_delta_net_layer`. Caller's
    // `state_in.element_count()` divides by `D_k*D_v*n_v_heads` to give
    // `n_seqs_alloc`; out-of-range slot is a typed Err.
    let per_seq_rec_elems = (d_k as usize) * (d_v as usize) * (n_v_heads as usize);
    let n_seqs_alloc: u32 = if per_seq_rec_elems == 0 {
        1
    } else {
        let total = state_in.element_count();
        if total % per_seq_rec_elems != 0 {
            return Err(anyhow!(
                "build_delta_net_layer_with_arena: state_in element_count {} not \
                 divisible by per-seq recurrent elems {}.  ADR-040 §6.1.40 lift.",
                total,
                per_seq_rec_elems,
            ));
        }
        (total / per_seq_rec_elems) as u32
    };
    if slot_id.0 >= n_seqs_alloc {
        return Err(anyhow!(
            "build_delta_net_layer_with_arena: slot_id={} out of range \
             (state_in n_seqs={}).  ADR-040 Phase A2b-cont per-slot routing contract.",
            slot_id.0,
            n_seqs_alloc,
        ));
    }
    let la_view = narrow_la_ping_pong_to_slot(
        conv_state_in,
        conv_state_out,
        state_in,
        state_out,
        slot_id,
        d_k,
        d_v,
        n_v_heads,
        qkv_channels,
        k_width - 1,
    );
    let conv_state_in = &la_view.conv_state_in;
    let conv_state_out = &la_view.conv_state_out;
    let state_in = &la_view.recurrent_in;
    let state_out = &la_view.recurrent_out;
    let state_capture_view = state_capture.map(|buffer| {
        narrow_capture_states_to_slot(buffer, slot_id, d_k, d_v, n_v_heads, n_seqs_alloc, seq_len)
    });
    let conv_state_capture_view = conv_state_capture.map(|buffer| {
        narrow_conv_capture_to_slot(
            buffer,
            slot_id,
            qkv_channels,
            k_width - 1,
            n_seqs_alloc,
            seq_len,
        )
    });
    let state_capture = state_capture_view.as_ref();
    let conv_state_capture = conv_state_capture_view.as_ref();

    let _seq = seq_len as usize;
    let nv = n_v_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let _qkv_ch = qkv_channels as usize;
    let q_sp = q_span as usize;
    let k_sp = k_span as usize;

    let n_q_elems = (seq_len * n_k_heads * d_k) as usize;
    let q_scale_val = 1.0_f32 / (dk as f32).sqrt();
    let rows_op8 = seq_len * n_v_heads;
    // ADR-040 §6.1.40 iter-A2b-cont: per-slot per-step dispatch — see
    // `FORWARD_DISPATCH_N_SEQS` rationale.  Multi-seq routing is via
    // the slice_view narrowing above this block.
    let n_seqs = FORWARD_DISPATCH_N_SEQS;

    // Populate the small param buffers (caller-owned arena slots) once
    // per layer. Same value layout as the pooled originals.
    {
        let s = arena
            .ssm_params_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow!("DnPrefillArena ssm_params: {e}"))?;
        s[0] = qkv_channels;
        s[1] = seq_len;
        // ADR-040 §6.1.40 per-slot per-step dispatch.
        s[2] = FORWARD_DISPATCH_N_SEQS;
        s[3] = k_width;
    }
    {
        let s = arena
            .g_params_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow!("DnPrefillArena g_params: {e}"))?;
        s[0] = n_v_heads;
        s[1] = seq_len;
    }
    {
        let s = arena
            .op8_params_buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("DnPrefillArena op8_params: {e}"))?;
        s[0] = rms_norm_eps;
        s[1] = d_v as f32;
    }
    let gdn_params = GatedDeltaNetParams {
        d_k,
        d_v,
        n_k_heads,
        n_v_heads,
        n_tokens: seq_len,
        n_seqs,
    };
    {
        let s = arena
            .gdn_params_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow!("DnPrefillArena gdn_params: {e}"))?;
        s[0] = gdn_params.d_k;
        s[1] = gdn_params.d_v;
        s[2] = gdn_params.n_k_heads;
        s[3] = gdn_params.n_v_heads;
        s[4] = gdn_params.n_tokens;
        s[5] = gdn_params.n_seqs;
        s[6] = 0;
        s[7] = 0;
        s[8] = 0; // q_scale_bits — legacy (no fold-in), ADR-033 §Pi iter-25
    }
    let ssm_conv_params = SsmConvParams {
        channels: qkv_channels,
        n_tokens: seq_len,
        // ADR-040 §6.1.40 per-slot per-step dispatch contract.
        n_seqs: FORWARD_DISPATCH_N_SEQS,
        k_width,
    };

    // ---- Stage-A: ops1 + ops2a/2b + op3 + qkv_split (ADR-019 Phase 3a iter89e2-I) ----
    //
    // ADR-019 Phase 3a iter89e2-I (chunk-engaged path, mirrored on autoreg too
    // since both regimes share these pre-branch ops): collapses the legacy
    // separate ops1-3 CB + qkv_split CB into ONE Stage-A CB. Two
    // `commit_labeled` per DN layer → one. At 30 DN layers on chunk-engaged
    // 27B-dwq46: -30 CBs.
    //
    // F1 (persistent compute encoder): ADOPTED — one persistent encoder per
    // Stage-A CB now covers pre_norm + proj_qkv + proj_z + ssm_conv +
    // qkv_split (5 dispatches, previously split across 2 CBs).
    //
    // F2 (iter58b residency-rescission): PRESERVED. All Stage-A scratches
    // (`x_norm_buf`, `qkv_raw_buf`, `z_buf`, `qkv_conv_buf`, `q_split_buf`,
    // `k_split_buf`, `v_split_buf`, plus the small param buffers) are owned
    // by the caller-provided `DnPrefillArena`. The arena is allocated once
    // in `forward_gpu_impl` (`forward_gpu.rs:~1849-1862`) and dropped only
    // after the output-head terminal `commit_and_wait_labeled`. No
    // wrapper-local `MlxBuffer` drops occur within Stage-A — the
    // iter58b residency-rescission race is structurally unreachable.
    // Stage-A is non-blocking (`commit_labeled`); the chunk-prep
    // `commit_and_wait()` immediately following (line ~2808) plus the
    // chunk-attn `commit_and_wait_labeled("layer.gdn.chunk_attn")` (the
    // load-bearing iter58b F2 fence at `gpu_delta_net.rs:1757`) and the
    // ops8-9 `commit_and_wait_labeled` (line ~2904) are PRESERVED EXACTLY
    // — Phase 3a does NOT widen the F2 window.
    //
    // F11 (zero-init alloc): PRESERVED — Stage-A adds zero new
    // `device.alloc_buffer` calls. The legacy F32 weight-bf16 cast scratch
    // inside `apply_proj_into` (line ~737) is per-call pooled, unchanged
    // by this consolidation, and unused on Qwen3.6 dwq46 (Q4_0 weights
    // take the U8 path).
    //
    // RAW edges enforced by `enc.memory_barrier()` calls within the single
    // CB (replacing the implicit fence the legacy CB boundary provided):
    //   1. pre_norm → proj_qkv/proj_z (existing — preserved at write-of-
    //      x_norm_buf → read-of-x_norm_buf).
    //   2. proj_qkv/proj_z → ssm_conv (existing — preserved at write-of-
    //      qkv_raw_buf → read-of-qkv_raw_buf; proj_qkv & proj_z dispatch
    //      concurrently with no barrier between them, matching legacy).
    //   3. ssm_conv → qkv_split (NEW — replaces the legacy CB-boundary
    //      ordering between qkv_conv_buf write (op3) and qkv_conv_buf
    //      read (qkv_split). This is the load-bearing new barrier called
    //      out in §4.F5 of the Phase 3a design doc; the byte-exact unit
    //      test below is the empirical guard against forgetting it).
    let v_sp = nv * dv;
    // The BF16 copy of the normalized input, when the prepared prefill
    // route made one; the alpha/beta projection further down reuses it.
    let x_bf16: Option<MlxBuffer>;
    {
        let _w5b8 = super::wave5b8_profile::Section::start(
            super::wave5b8_profile::SectionKind::LayerOps1to3,
        );
        let _w5b17 = super::wave5b8_profile::Section::start_w5b17(
            super::wave5b8_profile::SectionKind::DnQkvGpuSplit,
        );
        // ADR-019 Phase 2 iter90: the per-stage encoder is now a `LayerEncoder`
        // (env=0 → Plain(CommandEncoder); env=1 → Sessioned(EncoderSession)).
        // Dispatch helpers below take `&mut CommandEncoder` and reach it via
        // `enc.encoder()`. The terminal `layer.gdn.stage_a` commit at the end
        // of this block routes through `LayerEncoder::fence_or_commit` which
        // emits `commit_labeled` on Plain (byte-identical to pre-iter90) and
        // `fence_stage + reset_for_next_stage` on Sessioned.
        // iter91: thread the optional session borrow into the LayerEncoder
        // constructor.  Under env=0 this is byte-identical to pre-iter91
        // (Plain CommandEncoder via device.command_encoder()).  Under env=1
        // the borrow is consumed for this stage and released at the
        // terminal `fence_or_commit("layer.gdn.stage_a")` below.
        //
        // Note: build_delta_net_layer_with_arena binds `layer_session` by
        // value at the function signature and shadows it here via a single
        // `Option::take`-like consumption — there's only one
        // LayerEncoder::from_session_or_plain site in this function, so we
        // can move the Option directly without `as_deref_mut`.
        let mut enc = LayerEncoder::from_session_or_plain(device, layer_session.as_deref_mut())
            .context("enc gdn stage_a prefill (arena)")?;
        apply_pre_norm_into(
            enc.encoder(),
            registry,
            device,
            x,
            &weights.attn_norm,
            &arena.x_norm_buf,
            &mut arena.pre_norm_params_buf,
            seq_len,
            hidden_size,
            rms_norm_eps,
        )?;
        enc.encoder().memory_barrier();
        x_bf16 = project_qkv_and_gate_into_arena(
            enc.encoder(),
            registry,
            device,
            weights,
            arena,
            seq_len,
            hidden_size,
            qkv_channels,
            z_channels,
            n_v_heads,
        )?;
        enc.encoder().memory_barrier();
        if let Some(runs) = runs {
            // One convolution per run, as the runs' own forwards dispatch
            // them: each reads the state its rows start from and leaves the
            // state behind its last row. A boundary run's state is also
            // kept in the checkpoint image's `[K-1, channels]` layout.
            let channels = qkv_channels as usize;
            for (index, run) in runs.iter().enumerate() {
                if index > 0 {
                    // A run may start from the state an earlier run wrote.
                    enc.encoder().memory_barrier();
                }
                dispatch_ssm_conv(
                    enc.encoder(),
                    registry,
                    device.metal_device(),
                    &super::prefill_joint::row_view(
                        &arena.qkv_raw_buf,
                        run.first,
                        run.rows,
                        channels,
                    ),
                    &weights.ssm_conv1d,
                    &run.conv_in,
                    &run.conv_out,
                    &super::prefill_joint::row_view(
                        &arena.qkv_conv_buf,
                        run.first,
                        run.rows,
                        channels,
                    ),
                    &run.ssm_params,
                    SsmConvParams {
                        n_tokens: run.rows,
                        ..ssm_conv_params
                    },
                )
                .with_context(|| format!("dispatch_ssm_conv run {index}"))?;
            }
            for run in runs {
                let Some(image) = run.conv_image.as_ref() else {
                    continue;
                };
                mlx_native::ops::copy::dispatch_strided_copy_f32(
                    enc.encoder(),
                    registry,
                    device.metal_device(),
                    &run.conv_out,
                    image,
                    &mlx_native::ops::copy::StridedCopyParams {
                        rows: k_width - 1,
                        cols: qkv_channels,
                        stride_row: 1,
                        stride_col: k_width - 1,
                    },
                )
                .context("boundary conv state into the checkpoint image")?;
            }
        } else if let Some(capture) = conv_state_capture {
            dispatch_ssm_conv_with_capture(
                enc.encoder(),
                registry,
                device.metal_device(),
                &arena.qkv_raw_buf,
                &weights.ssm_conv1d,
                conv_state_in,
                &arena.qkv_conv_buf,
                capture,
                &arena.ssm_params_buf,
                ssm_conv_params,
            )
            .context("dispatch_ssm_conv_with_capture ops3 (arena)")?;
            materialize_final_conv_capture(
                enc.encoder(),
                registry,
                device.metal_device(),
                capture,
                conv_state_out,
                seq_len,
                qkv_channels,
                k_width,
            )?;
        } else {
            dispatch_ssm_conv(
                enc.encoder(),
                registry,
                device.metal_device(),
                &arena.qkv_raw_buf,
                &weights.ssm_conv1d,
                conv_state_in,
                conv_state_out,
                &arena.qkv_conv_buf,
                &arena.ssm_params_buf,
                ssm_conv_params,
            )
            .context("dispatch_ssm_conv ops3 (arena)")?;
        }
        // ADR-019 Phase 3a iter89e2-I: NEW intra-CB RAW barrier between
        // ssm_conv's write to qkv_conv_buf and qkv_split's read of it.
        // Replaces the legacy CB-boundary ordering when ops1-3 and
        // qkv_split lived in separate CBs.
        enc.encoder().memory_barrier();
        let qkv_split_params = QkvSplitParams {
            seq: seq_len,
            q_sp: q_sp as u32,
            k_sp: k_sp as u32,
            v_sp: v_sp as u32,
        };
        dispatch_qkv_split_f32(
            enc.encoder(),
            registry,
            device.metal_device(),
            &arena.qkv_conv_buf,
            &arena.q_split_buf,
            &arena.k_split_buf,
            &arena.v_split_buf,
            &qkv_split_params,
        )
        .map_err(|e| anyhow!("dispatch_qkv_split_f32 (arena): {e}"))?;
        // ADR-019 Phase 2 iter90 STAGE_FENCE site (`layer.gdn.stage_a`):
        // env=0 → CommandEncoder::commit_labeled (byte-identical to
        //   pre-iter90 iter89e2-I shape);
        // env=1 → EncoderSession::fence_stage + reset_for_next_stage so the
        //   next stage waits on the MTLSharedEvent rather than the queue's
        //   FIFO drain. THE primary STAGE_FENCE site on the Qwen3.6 27B-DWQ46
        //   DN-dominated path (≈30 DN layers per chunk-engaged pp4096
        //   prefill).
        //
        // One command buffer per layer ([`carry_layer_stages`]): the stage
        // stays in the session's open command buffer and the recurrence
        // stage below is encoded behind it.
        if carry_stages {
            enc.carry_into_next_stage("layer.gdn.stage_a")
        } else {
            enc.fence_or_commit("layer.gdn.stage_a")
        }
        .context("fence/commit DN stage_a (arena)")?;
    }
    let _ = (k_sp, q_sp, v_sp); // shape sanity; locals used above

    // ---- ops 5-9 prefill (chunk OR autoregressive) ----
    let chunk_route = chunk_path_eligible(seq_len, d_k);
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        static CHUNK_LOGGED: AtomicBool = AtomicBool::new(false);
        static AUTOREG_LOGGED: AtomicBool = AtomicBool::new(false);
        if chunk_route {
            if !CHUNK_LOGGED.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    target: "hf2q::wave5b3",
                    seq_len, d_k,
                    "chunk-pipeline ENGAGED for prefill (HF2Q_CHUNK_SCAN_PREFILL=1) [arena]"
                );
            }
        } else if INVESTIGATION_ENV.chunk_scan_prefill
            && !AUTOREG_LOGGED.swap(true, Ordering::Relaxed)
        {
            tracing::info!(
                target: "hf2q::wave5b3",
                seq_len, d_k,
                "chunk-pipeline gate set but predicate FAILED — autoregressive path running (seq_len%64={}, d_k={}) [arena]",
                seq_len % 64, d_k
            );
        }
    }

    let output = if chunk_route {
        anyhow::ensure!(
            state_capture.is_none() && conv_state_capture.is_none() && runs.is_none(),
            "DeltaNet arena capture and per-run scans are supported only by the autoregressive prefill route"
        );
        // ---- CHUNK PREFILL (3-encoder split) — arena variant ----
        {
            let _w5b8 = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::LayerChunkPrep,
            );
            let mut enc = device
                .command_encoder().map(crate::inference::native_observation::encoder)
                .context("enc chunk-prep prefill (arena)")?;
            apply_l2_norm_per_head_into(
                &mut enc,
                registry,
                device,
                &arena.q_split_buf,
                &arena.q_l2_buf,
                &mut arena.l2_params_q_buf,
                seq_len,
                n_k_heads,
                d_k,
                rms_norm_eps,
            )?;
            apply_l2_norm_per_head_into(
                &mut enc,
                registry,
                device,
                &arena.k_split_buf,
                &arena.k_normed_buf,
                &mut arena.l2_params_k_buf,
                seq_len,
                n_k_heads,
                d_k,
                rms_norm_eps,
            )?;
            apply_proj_into_with_ggml_type(
                &mut enc,
                registry,
                device,
                &arena.x_norm_buf,
                &weights.ssm_alpha,
                weights.ssm_alpha_ggml_type,
                &mut arena.alpha_logit_buf,
                seq_len,
                hidden_size,
                n_v_heads,
            )?;
            apply_proj_into_with_ggml_type(
                &mut enc,
                registry,
                device,
                &arena.x_norm_buf,
                &weights.ssm_beta,
                weights.ssm_beta_ggml_type,
                &mut arena.beta_logit_buf,
                seq_len,
                hidden_size,
                n_v_heads,
            )?;
            enc.memory_barrier();
            scalar_mul_f32(
                &mut enc,
                registry,
                device.metal_device(),
                &arena.q_l2_buf,
                &arena.q_scaled_buf,
                n_q_elems,
                q_scale_val,
            )
            .context("scalar_mul_f32 q_scale chunk prefill (arena)")?;
            dispatch_compute_g_beta(
                &mut enc,
                registry,
                device.metal_device(),
                &arena.alpha_logit_buf,
                &arena.beta_logit_buf,
                &weights.ssm_dt_bias,
                &weights.ssm_a,
                &arena.g_buf,
                &arena.beta_buf,
                &arena.g_params_buf,
                seq_len,
                n_v_heads,
            )
            .context("dispatch_compute_g_beta chunk prefill (arena)")?;
            // ADR-019 Phase 3a iter89e2-I: PRESERVED. chunk-prep terminal
            // `commit_and_wait()` (unlabeled — note: ADR-019 §Phase 3 text
            // mistakenly described this as `commit_labeled`; the actual code
            // here at gpu_delta_net.rs has always been `commit_and_wait`).
            // This blocking fence is the F2-protective barrier ahead of the
            // chunk pipeline, which then issues its own
            // `commit_and_wait_labeled("layer.gdn.chunk_attn")` (the iter58b
            // F2 fence at line ~1757). DO NOT consolidate this — it bounds
            // the iter58b residency-rescission window for the chunk-internal
            // arena work that Phase 3b (deferred) is the proper home for.
            enc.commit_and_wait()
                .context("commit chunk-prep prefill (arena)")?;
        }

        {
            let _w5b8 = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::LayerChunkCall,
            );
            // ADR-015 iter78: route through ChunkAllocsArena when caller
            // supplied it. Same iter58b residency-rescission contract as
            // the non-arena variant — caller-owned scratches outlive every
            // per-layer chunk encoder commit, and the wrapper still ends
            // with `commit_and_wait_labeled("layer.gdn.chunk_attn")`.
            //
            // Falls back to per-call `device.alloc_buffer` when the
            // chunk_allocs_arena is None — defensive path for callers that
            // bypass the arena wiring (e.g. unit tests). In production
            // forward_gpu_impl always supplies it for chunk-eligible
            // prefill.
            if let Some(chunk_arena) = chunk_allocs_arena {
                apply_gated_delta_net_chunk_with_arena(
                    device,
                    registry,
                    &arena.q_scaled_buf,
                    &arena.k_normed_buf,
                    &arena.v_split_buf,
                    &arena.g_buf,
                    &arena.beta_buf,
                    state_in,
                    &arena.attn_out_buf,
                    state_out,
                    chunk_arena,
                    chunk_internal_arena,
                    seq_len,
                    n_k_heads,
                    n_v_heads,
                    d_k,
                    d_v,
                    /* use_qk_l2norm = */ false,
                )
                .context("apply_gated_delta_net_chunk_with_arena prefill (arena)")?;
            } else {
                apply_gated_delta_net_chunk(
                    device,
                    registry,
                    &arena.q_scaled_buf,
                    &arena.k_normed_buf,
                    &arena.v_split_buf,
                    &arena.g_buf,
                    &arena.beta_buf,
                    state_in,
                    &arena.attn_out_buf,
                    state_out,
                    seq_len,
                    n_k_heads,
                    n_v_heads,
                    d_k,
                    d_v,
                    /* use_qk_l2norm = */ false,
                )
                .context("apply_gated_delta_net_chunk prefill (arena)")?;
            }
        }

        let _w5b8_ops89 = super::wave5b8_profile::Section::start(
            super::wave5b8_profile::SectionKind::LayerChunkOps8to9,
        );
        let mut enc = device
            .command_encoder().map(crate::inference::native_observation::encoder)
            .context("enc chunk ops8-9 prefill (arena)")?;
        dispatch_ssm_norm_gate(
            &mut enc,
            registry,
            device.metal_device(),
            &arena.attn_out_buf,
            &weights.ssm_norm,
            &arena.z_buf,
            &arena.gated_buf,
            &arena.op8_params_buf,
            rows_op8,
            d_v,
        )
        .context("dispatch_ssm_norm_gate chunk prefill (arena)")?;
        enc.memory_barrier();
        // Final out_proj — output crosses to next layer; pooled_alloc_buffer
        // path keeps existing residency contract (matches non-arena variant).
        let output = project_arena_output(
            &mut enc,
            registry,
            device,
            &arena.gated_buf,
            weights,
            seq_len,
            z_channels,
            hidden_size,
        )?;
        // ADR-019 Phase 3a iter89e2-I: PRESERVED. chunk ops8-9 terminal
        // `commit_and_wait_labeled` is the load-bearing F2 / residual-handoff
        // fence that closes the chunk-engaged DN layer. DO NOT consolidate —
        // the residual handoff into the FFN tower's first encoder relies on
        // this blocking commit; relaxing it is Phase 3b territory along with
        // the chunk-internal arena audit.
        enc.commit_and_wait_labeled("layer.gdn.ops8-9")
            .context("commit chunk ops8-9 prefill (arena)")?;
        output
    } else {
        // ---- AUTOREGRESSIVE PREFILL — arena variant ----
        let _w5b8 = super::wave5b8_profile::Section::start(
            super::wave5b8_profile::SectionKind::LayerAutoregOps5to9,
        );
        let mut carried_stage = if carry_stages {
            Some(
                LayerEncoder::from_session_or_plain(device, layer_session.as_deref_mut())
                    .context("enc ops5-9 prefill (arena, carried)")?,
            )
        } else {
            None
        };
        let mut own_command = if carry_stages {
            None
        } else {
            Some(
                device
                    .command_encoder()
                    .map(crate::inference::native_observation::encoder)
                    .context("enc ops5-9 prefill (arena)")?,
            )
        };
        let mut enc: &mut mlx_native::CommandEncoder =
            match (carried_stage.as_mut(), own_command.as_mut()) {
                (Some(stage), _) => stage.encoder(),
                (None, Some(command)) => command,
                (None, None) => unreachable!("one of the two encoders exists"),
            };
        apply_l2_norm_per_head_into(
            &mut enc,
            registry,
            device,
            &arena.q_split_buf,
            &arena.q_l2_buf,
            &mut arena.l2_params_q_buf,
            seq_len,
            n_k_heads,
            d_k,
            rms_norm_eps,
        )?;
        apply_l2_norm_per_head_into(
            &mut enc,
            registry,
            device,
            &arena.k_split_buf,
            &arena.k_normed_buf,
            &mut arena.l2_params_k_buf,
            seq_len,
            n_k_heads,
            d_k,
            rms_norm_eps,
        )?;
        let fused_logits = match x_bf16
            .as_ref()
            .filter(|_| alpha_beta_prefill_prepared(weights, seq_len, hidden_size, n_v_heads))
        {
            Some(x_bf16) => {
                let fused = super::prepared_projection::project_alpha_beta(
                    &mut enc,
                    registry,
                    device,
                    x_bf16,
                    &weights.ssm_alpha,
                    &weights.ssm_beta,
                    weights.ssm_alpha_ggml_type,
                    &weights.prepared_m32,
                    seq_len,
                    hidden_size,
                    n_v_heads,
                )?;
                // The split reads the fused logits.
                enc.memory_barrier();
                Some(super::prepared_projection::split_alpha_beta(
                    &mut enc, registry, device, &fused, seq_len, n_v_heads,
                )?)
            }
            None => {
                apply_proj_into_with_ggml_type(
                    &mut enc,
                    registry,
                    device,
                    &arena.x_norm_buf,
                    &weights.ssm_alpha,
                    weights.ssm_alpha_ggml_type,
                    &mut arena.alpha_logit_buf,
                    seq_len,
                    hidden_size,
                    n_v_heads,
                )?;
                apply_proj_into_with_ggml_type(
                    &mut enc,
                    registry,
                    device,
                    &arena.x_norm_buf,
                    &weights.ssm_beta,
                    weights.ssm_beta_ggml_type,
                    &mut arena.beta_logit_buf,
                    seq_len,
                    hidden_size,
                    n_v_heads,
                )?;
                None
            }
        };
        let (alpha_logits, beta_logits) = match fused_logits.as_ref() {
            Some((alpha, beta)) => (alpha, beta),
            None => (&arena.alpha_logit_buf, &arena.beta_logit_buf),
        };
        enc.memory_barrier();
        scalar_mul_f32(
            &mut enc,
            registry,
            device.metal_device(),
            &arena.q_l2_buf,
            &arena.q_scaled_buf,
            n_q_elems,
            q_scale_val,
        )
        .context("scalar_mul_f32 q_scale prefill (arena)")?;
        dispatch_compute_g_beta(
            &mut enc,
            registry,
            device.metal_device(),
            alpha_logits,
            beta_logits,
            &weights.ssm_dt_bias,
            &weights.ssm_a,
            &arena.g_buf,
            &arena.beta_buf,
            &arena.g_params_buf,
            seq_len,
            n_v_heads,
        )
        .context("dispatch_compute_g_beta prefill (arena)")?;
        enc.memory_barrier();
        // Stage-4 unconditional NSG-decode kernel where supported.
        let decode_kernel_eligible = d_k % 32 == 0 && d_k <= 128;
        if let Some(runs) = runs {
            // One scan per run, as the runs' own forwards dispatch them:
            // each starts from its own recurrent state and leaves the state
            // behind its last row.
            anyhow::ensure!(
                decode_kernel_eligible,
                "DeltaNet per-run scans require an NSG-compatible key dimension"
            );
            let key_width = (n_k_heads * d_k) as usize;
            let value_width = (n_v_heads * d_v) as usize;
            let heads = n_v_heads as usize;
            for (index, run) in runs.iter().enumerate() {
                if index > 0 {
                    // A run may start from the state an earlier run wrote.
                    enc.memory_barrier();
                }
                let rows_of = |buffer: &MlxBuffer, width: usize| {
                    super::prefill_joint::row_view(buffer, run.first, run.rows, width)
                };
                dispatch_gated_delta_net_decode(
                    &mut enc,
                    registry,
                    device.metal_device(),
                    &rows_of(&arena.q_scaled_buf, key_width),
                    &rows_of(&arena.k_normed_buf, key_width),
                    &rows_of(&arena.v_split_buf, value_width),
                    &rows_of(&arena.g_buf, heads),
                    &rows_of(&arena.beta_buf, heads),
                    &run.recurrent_in,
                    &rows_of(&arena.attn_out_buf, value_width),
                    &run.recurrent_out,
                    &run.gdn_params,
                    GatedDeltaNetParams {
                        n_tokens: run.rows,
                        ..gdn_params
                    },
                )
                .with_context(|| format!("dispatch_gated_delta_net_decode run {index}"))?;
            }
        } else if decode_kernel_eligible {
            if let Some(capture) = state_capture {
                use mlx_native::ops::gated_delta_net_decode::dispatch_gated_delta_net_decode_with_capture;
                dispatch_gated_delta_net_decode_with_capture(
                    &mut enc,
                    registry,
                    device.metal_device(),
                    &arena.q_scaled_buf,
                    &arena.k_normed_buf,
                    &arena.v_split_buf,
                    &arena.g_buf,
                    &arena.beta_buf,
                    state_in,
                    &arena.attn_out_buf,
                    state_out,
                    &arena.gdn_params_buf,
                    capture,
                    gdn_params,
                )
                .context("dispatch_gated_delta_net_decode_with_capture prefill (arena)")?;
            } else {
                dispatch_gated_delta_net_decode(
                    &mut enc,
                    registry,
                    device.metal_device(),
                    &arena.q_scaled_buf,
                    &arena.k_normed_buf,
                    &arena.v_split_buf,
                    &arena.g_buf,
                    &arena.beta_buf,
                    state_in,
                    &arena.attn_out_buf,
                    state_out,
                    &arena.gdn_params_buf,
                    gdn_params,
                )
                .context("dispatch_gated_delta_net_decode prefill (arena)")?;
            }
        } else {
            anyhow::ensure!(
                state_capture.is_none(),
                "DeltaNet arena capture requires an NSG-compatible key dimension"
            );
            dispatch_gated_delta_net(
                &mut enc,
                registry,
                device.metal_device(),
                &arena.q_scaled_buf,
                &arena.k_normed_buf,
                &arena.v_split_buf,
                &arena.g_buf,
                &arena.beta_buf,
                state_in,
                &arena.attn_out_buf,
                state_out,
                &arena.gdn_params_buf,
                gdn_params,
            )
            .context("dispatch_gated_delta_net prefill (arena fallback)")?;
        }
        enc.memory_barrier();
        dispatch_ssm_norm_gate(
            &mut enc,
            registry,
            device.metal_device(),
            &arena.attn_out_buf,
            &weights.ssm_norm,
            &arena.z_buf,
            &arena.gated_buf,
            &arena.op8_params_buf,
            rows_op8,
            d_v,
        )
        .context("dispatch_ssm_norm_gate prefill (arena)")?;
        enc.memory_barrier();
        // Final out_proj — output crosses to next layer; pooled path keeps
        // existing residency contract.
        let output = project_arena_output(
            &mut enc,
            registry,
            device,
            &arena.gated_buf,
            weights,
            seq_len,
            z_channels,
            hidden_size,
        )?;
        match (carried_stage, own_command) {
            (Some(stage), _) => stage
                .carry_into_next_stage("layer.gdn.ops5-9")
                .context("carry DN ops5-9 (arena)")?,
            (None, Some(mut command)) => {
                command.commit_labeled("layer.gdn.ops5-9");
                super::encoder_stage::retain_submitted(command, "layer.gdn.ops5-9");
            }
            (None, None) => unreachable!("one of the two encoders exists"),
        }
        output
    };

    Ok(output)
}

/// Whether the alpha and beta logit projections of an arena prefill layer
/// run as one prepared product (see
/// [`super::prepared_projection::project_alpha_beta`]).
fn alpha_beta_prefill_prepared(
    weights: &DeltaNetWeightsGpu,
    seq_len: u32,
    hidden_size: u32,
    n_v_heads: u32,
) -> bool {
    weights.ssm_alpha_ggml_type == weights.ssm_beta_ggml_type
        && weights.ssm_beta.dtype() == DType::U8
        && super::prefill_prepared::admits(
            seq_len,
            &weights.ssm_alpha,
            weights.ssm_alpha_ggml_type,
            hidden_size,
            super::prepared_projection::alpha_beta_rows(n_v_heads),
        )
}

/// Whether every projection of an arena prefill layer (qkv, gate, alpha
/// with beta, output) takes the prepared row-tile MM in the open
/// [`super::prefill_prepared::PrefillScope`], so that each of its output
/// rows depends on that input row alone.
pub(crate) fn prefill_products_prepared(
    weights: &DeltaNetWeightsGpu,
    hidden_size: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
) -> bool {
    use super::prefill_prepared::admits;
    let qkv_channels = 2 * n_k_heads * d_k + n_v_heads * d_v;
    let z_channels = n_v_heads * d_v;
    admits(
        2,
        &weights.attn_qkv,
        weights.attn_qkv_ggml_type,
        hidden_size,
        qkv_channels,
    ) && admits(
        2,
        &weights.attn_gate,
        weights.attn_gate_ggml_type,
        hidden_size,
        z_channels,
    ) && alpha_beta_prefill_prepared(weights, 2, hidden_size, n_v_heads)
        && admits(
            2,
            &weights.ssm_out,
            weights.ssm_out_ggml_type,
            z_channels,
            hidden_size,
        )
}

/// The qkv and gate projections of an arena prefill layer, from
/// `arena.x_norm_buf` into `arena.qkv_raw_buf` and `arena.z_buf`. Inside a
/// routed [`super::prefill_prepared::PrefillScope`] each admitted weight runs
/// the prepared row-tile MM on one shared BF16 copy of the activation;
/// otherwise the canonical dispatcher. Returns that BF16 copy, which the
/// layer's alpha/beta projection reuses.
#[allow(clippy::too_many_arguments)]
fn project_qkv_and_gate_into_arena(
    enc: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weights: &DeltaNetWeightsGpu,
    arena: &mut super::DnPrefillArena,
    seq_len: u32,
    hidden_size: u32,
    qkv_channels: u32,
    z_channels: u32,
    n_v_heads: u32,
) -> Result<Option<MlxBuffer>> {
    use super::{prefill_prepared, prepared_projection};
    let qkv_prepared = prefill_prepared::admits(
        seq_len,
        &weights.attn_qkv,
        weights.attn_qkv_ggml_type,
        hidden_size,
        qkv_channels,
    );
    let gate_prepared = prefill_prepared::admits(
        seq_len,
        &weights.attn_gate,
        weights.attn_gate_ggml_type,
        hidden_size,
        z_channels,
    );
    let x_bf16 = if qkv_prepared
        || gate_prepared
        || alpha_beta_prefill_prepared(weights, seq_len, hidden_size, n_v_heads)
    {
        let x_bf16 = prepared_projection::bf16_input(
            enc,
            registry,
            device,
            &arena.x_norm_buf,
            seq_len,
            hidden_size,
        )?;
        // The prepared projections read the BF16 copy this cast writes.
        enc.memory_barrier();
        Some(x_bf16)
    } else {
        None
    };
    match x_bf16.as_ref().filter(|_| qkv_prepared) {
        Some(x_bf16) => prepared_projection::project_into(
            enc,
            registry,
            device,
            x_bf16,
            &weights.attn_qkv,
            weights.attn_qkv_ggml_type,
            &weights.prepared_m32.qkv,
            &arena.qkv_raw_buf,
            seq_len,
            hidden_size,
            qkv_channels,
        )?,
        None => apply_proj_into_with_ggml_type(
            enc,
            registry,
            device,
            &arena.x_norm_buf,
            &weights.attn_qkv,
            weights.attn_qkv_ggml_type,
            &mut arena.qkv_raw_buf,
            seq_len,
            hidden_size,
            qkv_channels,
        )?,
    }
    match x_bf16.as_ref().filter(|_| gate_prepared) {
        Some(x_bf16) => prepared_projection::project_into(
            enc,
            registry,
            device,
            x_bf16,
            &weights.attn_gate,
            weights.attn_gate_ggml_type,
            &weights.prepared_m32.gate,
            &arena.z_buf,
            seq_len,
            hidden_size,
            z_channels,
        )?,
        None => apply_proj_into_with_ggml_type(
            enc,
            registry,
            device,
            &arena.x_norm_buf,
            &weights.attn_gate,
            weights.attn_gate_ggml_type,
            &mut arena.z_buf,
            seq_len,
            hidden_size,
            z_channels,
        )?,
    }
    Ok(x_bf16)
}

/// The output projection of an arena prefill layer from `gated` into a
/// pooled `[seq_len, hidden_size]` buffer: the prepared row-tile MM inside a
/// routed [`super::prefill_prepared::PrefillScope`], the canonical
/// dispatcher otherwise.
#[allow(clippy::too_many_arguments)]
fn project_arena_output(
    enc: &mut mlx_native::CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    gated: &MlxBuffer,
    weights: &DeltaNetWeightsGpu,
    seq_len: u32,
    z_channels: u32,
    hidden_size: u32,
) -> Result<MlxBuffer> {
    use super::{prefill_prepared, prepared_projection};
    if !prefill_prepared::admits(
        seq_len,
        &weights.ssm_out,
        weights.ssm_out_ggml_type,
        z_channels,
        hidden_size,
    ) {
        return apply_proj_with_ggml_type(
            enc,
            registry,
            device,
            gated,
            &weights.ssm_out,
            weights.ssm_out_ggml_type,
            seq_len,
            z_channels,
            hidden_size,
        );
    }
    let gated_bf16 =
        prepared_projection::bf16_input(enc, registry, device, gated, seq_len, z_channels)?;
    // The prepared projection reads the BF16 copy this cast writes.
    enc.memory_barrier();
    prepared_projection::project(
        enc,
        registry,
        device,
        &gated_bf16,
        &weights.ssm_out,
        weights.ssm_out_ggml_type,
        &weights.prepared_m32.out,
        seq_len,
        z_channels,
        hidden_size,
    )
}

// ================================================================
// ADR-015 P3 Stage 1: caller-driven single-CB DeltaNet (decode-only)
// ================================================================

/// Decode-only Qwen3.5/3.6 DeltaNet layer, encoded into the caller's
/// command buffer.
///
/// Mirrors [`build_delta_net_layer`] for `seq_len == 1` (decode), but
/// takes `enc: &mut CommandEncoder` from the caller and DOES NOT commit.
/// The caller (forward_gpu_greedy single-CB orchestrator) is responsible
/// for committing the shared encoder once all per-layer attention work
/// is encoded.
///
/// ADR-015 P3 Stage 1: collapses 1 CB/DeltaNet-layer into the shared
/// caller encoder.  All 7 intra-encoder barriers from the legacy decode
/// path are preserved bit-for-bit (P1 audit row :899/:909/:916/:932/:945
/// /:953/:961, separating op1 → ops2a/b/c → op3 ssm_conv → ops5/6 →
/// q_scale+g_beta → op7 GDN → op8 → op9):
///
/// ```text
///   op1 (pre_norm) → BARRIER →
///   ops2a+2b+2c (qkv_proj, z_proj concurrent) → BARRIER →
///   op3 (ssm_conv) → BARRIER →
///   ops5+6a+6b (l2_norm_q, l2_norm_k, alpha, beta) → BARRIER →
///   q_scale + g_beta → BARRIER →
///   op7 (GDN) → BARRIER →
///   op8 (ssm_norm_gate) → BARRIER →
///   op9 (out_proj)
/// ```
///
/// # Errors
///
/// - `seq_len != 1` (decode-only path).
/// - Any underlying mlx-native dispatch failure.
#[allow(clippy::too_many_arguments)]
pub fn build_delta_net_layer_decode_into(
    enc: &mut mlx_native::CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    x: &MlxBuffer,
    weights: &DeltaNetWeightsGpu,
    conv_state_in: &MlxBuffer,
    conv_state_out: &MlxBuffer,
    state_in: &MlxBuffer,
    state_out: &MlxBuffer,
    seq_len: u32,
    hidden_size: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    k_width: u32,
    rms_norm_eps: f32,
    // ADR-040 Phase A2b-cont (2026-05-30) — per-slot identity. Sister
    // to `build_delta_net_layer` (no capture buffers here — decode_into
    // is the legacy-greedy single-CB shape that doesn't engage K=N
    // spec-decode rollback).  SlotId(0) is byte-equivalent to
    // pre-A2b-cont. Pinned by H137-H143.
    slot_id: SlotId,
) -> Result<MlxBuffer> {
    debug_assert_eq!(
        seq_len, 1,
        "build_delta_net_layer_decode_into: seq_len must be 1"
    );

    let qkv_channels = 2 * n_k_heads * d_k + n_v_heads * d_v;
    let z_channels = n_v_heads * d_v;
    let q_span = n_k_heads * d_k;
    let k_span = n_k_heads * d_k;

    let nv = n_v_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let qkv_ch = qkv_channels as usize;
    let q_sp = q_span as usize;
    let k_sp = k_span as usize;

    // ADR-040 Phase A2b-cont — slot-narrow the four ping-pong buffers.
    let per_seq_rec_elems = (d_k as usize) * (d_v as usize) * (n_v_heads as usize);
    let n_seqs_alloc: u32 = if per_seq_rec_elems == 0 {
        1
    } else {
        let total = state_in.element_count();
        if total % per_seq_rec_elems != 0 {
            return Err(anyhow!(
                "build_delta_net_layer_decode_into: state_in element_count {} not \
                 divisible by per-seq recurrent elems {}.  ADR-040 §6.1.40 lift.",
                total,
                per_seq_rec_elems,
            ));
        }
        (total / per_seq_rec_elems) as u32
    };
    if slot_id.0 >= n_seqs_alloc {
        return Err(anyhow!(
            "build_delta_net_layer_decode_into: slot_id={} out of range \
             (state_in n_seqs={}).  ADR-040 Phase A2b-cont per-slot routing contract.",
            slot_id.0,
            n_seqs_alloc,
        ));
    }
    let la_view = narrow_la_ping_pong_to_slot(
        conv_state_in,
        conv_state_out,
        state_in,
        state_out,
        slot_id,
        d_k,
        d_v,
        n_v_heads,
        qkv_channels,
        k_width - 1,
    );
    let conv_state_in = &la_view.conv_state_in;
    let conv_state_out = &la_view.conv_state_out;
    let state_in = &la_view.recurrent_in;
    let state_out = &la_view.recurrent_out;

    let n_q_elems = (seq_len * n_k_heads * d_k) as usize;
    let q_scale_val = 1.0_f32 / (dk as f32).sqrt();
    let g_n = (seq_len * n_v_heads) as usize;
    let rows_op8 = seq_len * n_v_heads;
    let gated_elems = (rows_op8 * d_v) as usize;
    // ADR-040 §6.1.40 — kernel-intrinsic per-slot per-step dispatch.
    let n_seqs = FORWARD_DISPATCH_N_SEQS;
    let out_elems = (n_v_heads * seq_len * d_v) as usize;

    // ---- Pool-allocated scratch buffers (same layout as legacy decode) ----
    let qkv_conv = super::decode_pool::pooled_alloc_buffer(
        device,
        (seq_len * qkv_channels) as usize * 4,
        DType::F32,
        vec![seq_len as usize, qkv_ch],
    )
    .map_err(|e| anyhow!("alloc qkv_conv (decode_into): {e}"))?;
    let mut ssm_params_buf =
        super::decode_pool::pooled_alloc_buffer(device, 4 * 4, DType::U32, vec![4])
            .map_err(|e| anyhow!("alloc ssm params (decode_into): {e}"))?;
    {
        // ADR-040 §6.1.40 per-slot per-step dispatch.
        let s = ssm_params_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow!("{e}"))?;
        s[0] = qkv_channels;
        s[1] = seq_len;
        s[2] = FORWARD_DISPATCH_N_SEQS;
        s[3] = k_width;
    }
    let ssm_conv_params = SsmConvParams {
        channels: qkv_channels,
        n_tokens: seq_len,
        n_seqs: FORWARD_DISPATCH_N_SEQS,
        k_width,
    };
    let q_scaled =
        super::decode_pool::pooled_alloc_buffer(device, n_q_elems * 4, DType::F32, vec![n_q_elems])
            .map_err(|e| anyhow!("alloc q_scaled (decode_into): {e}"))?;
    let g_buf = super::decode_pool::pooled_alloc_buffer(device, g_n * 4, DType::F32, vec![g_n])
        .map_err(|e| anyhow!("alloc g_buf (decode_into): {e}"))?;
    let beta_buf = super::decode_pool::pooled_alloc_buffer(device, g_n * 4, DType::F32, vec![g_n])
        .map_err(|e| anyhow!("alloc beta_buf (decode_into): {e}"))?;
    let mut g_params_buf = super::decode_pool::pooled_alloc_buffer(device, 8, DType::U32, vec![2])
        .map_err(|e| anyhow!("alloc g_params (decode_into): {e}"))?;
    {
        let s = g_params_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow!("{e}"))?;
        s[0] = n_v_heads;
        s[1] = seq_len;
    }
    let gated_buf = super::decode_pool::pooled_alloc_buffer(
        device,
        gated_elems * 4,
        DType::F32,
        vec![gated_elems],
    )
    .map_err(|e| anyhow!("alloc op8 gated (decode_into): {e}"))?;
    // ADR-015 iter14: same lift as `build_delta_net_layer` decode arm —
    // mlx-native's `build_*_params` allocators hand out `device.alloc_buffer`
    // results that drop ARC at function return; under unretained refs the
    // GPU dispatches that read these params may execute AFTER the drop.
    // Pool-anchor them inline.
    let mut op8_params = super::decode_pool::pooled_alloc_buffer(device, 8, DType::F32, vec![2])
        .map_err(|e| anyhow!("alloc op8 params (decode_into, pooled): {e}"))?;
    {
        let s = op8_params
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("{e}"))?;
        s[0] = rms_norm_eps;
        s[1] = d_v as f32;
    }
    let attn_out_buf =
        super::decode_pool::pooled_alloc_buffer(device, out_elems * 4, DType::F32, vec![out_elems])
            .map_err(|e| anyhow!("alloc gdn output (decode_into): {e}"))?;
    let gdn_params = GatedDeltaNetParams {
        d_k,
        d_v,
        n_k_heads,
        n_v_heads,
        n_tokens: seq_len,
        n_seqs,
    };
    // 9 u32 per the mlx-native ADR-033 §Pi iter-25 params contract
    // (index 8 = q_scale_bits; 0 = legacy contract, caller pre-scales q).
    let mut gdn_params_buf =
        super::decode_pool::pooled_alloc_buffer(device, 9 * 4, DType::U32, vec![9])
            .map_err(|e| anyhow!("alloc gdn params (decode_into, pooled): {e}"))?;
    {
        let s = gdn_params_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow!("{e}"))?;
        s[0] = gdn_params.d_k;
        s[1] = gdn_params.d_v;
        s[2] = gdn_params.n_k_heads;
        s[3] = gdn_params.n_v_heads;
        s[4] = gdn_params.n_tokens;
        s[5] = gdn_params.n_seqs;
        s[6] = 0;
        s[7] = 0;
        s[8] = 0; // q_scale_bits — legacy (no fold-in)
    }

    // ---- Sliced views of qkv_conv (CPU-side only) ----
    let q_gpu = qkv_conv.slice_view(0, q_sp);
    let k_gpu = qkv_conv.slice_view((q_sp * 4) as u64, k_sp);
    let v_gpu = qkv_conv.slice_view(((q_sp + k_sp) * 4) as u64, nv * dv);

    // ---- Op 1: pre_norm ----
    let x_norm = apply_pre_norm(
        enc,
        registry,
        device,
        x,
        &weights.attn_norm,
        seq_len,
        hidden_size,
        rms_norm_eps,
    )?;
    // Barrier preserved at legacy gpu_delta_net.rs:899 position.
    enc.memory_barrier();

    // ---- Ops 2a+2b+2c: qkv_proj, z_proj (concurrent) ----
    let qkv_raw = apply_proj_with_ggml_type(
        enc,
        registry,
        device,
        &x_norm,
        &weights.attn_qkv,
        weights.attn_qkv_ggml_type,
        seq_len,
        hidden_size,
        qkv_channels,
    )?;
    let z = apply_proj_with_ggml_type(
        enc,
        registry,
        device,
        &x_norm,
        &weights.attn_gate,
        weights.attn_gate_ggml_type,
        seq_len,
        hidden_size,
        z_channels,
    )?;
    // Barrier preserved at legacy gpu_delta_net.rs:909 position.
    enc.memory_barrier();

    // ---- Op 3: ssm_conv ----
    dispatch_ssm_conv(
        enc,
        registry,
        device.metal_device(),
        &qkv_raw,
        &weights.ssm_conv1d,
        conv_state_in,
        conv_state_out,
        &qkv_conv,
        &ssm_params_buf,
        ssm_conv_params,
    )
    .context("dispatch_ssm_conv ops3 (decode_into)")?;
    // Barrier preserved at legacy gpu_delta_net.rs:916 position.
    enc.memory_barrier();

    // ---- Ops 5+6a+6b: l2_norm_q, l2_norm_k, alpha, beta (concurrent) ----
    let q_l2 = apply_l2_norm_per_head(
        enc,
        registry,
        device,
        &q_gpu,
        seq_len,
        n_k_heads,
        d_k,
        rms_norm_eps,
    )?;
    let k_normed = apply_l2_norm_per_head(
        enc,
        registry,
        device,
        &k_gpu,
        seq_len,
        n_k_heads,
        d_k,
        rms_norm_eps,
    )?;
    let alpha_logit_buf = apply_proj_with_ggml_type(
        enc,
        registry,
        device,
        &x_norm,
        &weights.ssm_alpha,
        weights.ssm_alpha_ggml_type,
        seq_len,
        hidden_size,
        n_v_heads,
    )?;
    let beta_logit_buf = apply_proj_with_ggml_type(
        enc,
        registry,
        device,
        &x_norm,
        &weights.ssm_beta,
        weights.ssm_beta_ggml_type,
        seq_len,
        hidden_size,
        n_v_heads,
    )?;
    // Barrier preserved at legacy gpu_delta_net.rs:932 position.
    enc.memory_barrier();

    // ---- q_scale + g_beta ----
    scalar_mul_f32(
        enc,
        registry,
        device.metal_device(),
        &q_l2,
        &q_scaled,
        n_q_elems,
        q_scale_val,
    )
    .context("scalar_mul_f32 q_scale (decode_into)")?;
    dispatch_compute_g_beta(
        enc,
        registry,
        device.metal_device(),
        &alpha_logit_buf,
        &beta_logit_buf,
        &weights.ssm_dt_bias,
        &weights.ssm_a,
        &g_buf,
        &beta_buf,
        &g_params_buf,
        seq_len,
        n_v_heads,
    )
    .context("dispatch_compute_g_beta (decode_into)")?;
    // Barrier preserved at legacy gpu_delta_net.rs:945 position.
    enc.memory_barrier();

    // ---- Op 7: GDN — reads state_in, writes state_out ----
    // ADR-015 iter56 — decode path uses the `simd_sum` variant which mirrors
    // the peer's `kernel_gated_delta_net_f32_<NSG>` threading model. Same
    // bit-equivalent math (cpu_reference + unfused-GPU parity tests under
    // ADR-015 iter56 — decode uses the `simd_sum` threading model. Same
    // bit-equivalent math (CPU reference + unfused-GPU parity tests under
    // `mlx-native/tests/test_gated_delta_net_decode.rs`; smoke parity
    // verified byte-identical to `dispatch_gated_delta_net` on apex
    // q4_0-flat 4-prompt × 32-token greedy generation) but without the
    // threadgroup_barrier+shared-memory stalls of the 128-thread variant.
    dispatch_gated_delta_net_decode(
        enc,
        registry,
        device.metal_device(),
        &q_scaled,
        &k_normed,
        &v_gpu,
        &g_buf,
        &beta_buf,
        state_in,
        &attn_out_buf,
        state_out,
        &gdn_params_buf,
        gdn_params,
    )
    .context("dispatch_gated_delta_net_decode (decode_into)")?;
    // Barrier preserved at legacy gpu_delta_net.rs:953 position.
    enc.memory_barrier();

    // ---- Op 8: ssm_norm_gate ----
    dispatch_ssm_norm_gate(
        enc,
        registry,
        device.metal_device(),
        &attn_out_buf,
        &weights.ssm_norm,
        &z,
        &gated_buf,
        &op8_params,
        rows_op8,
        d_v,
    )
    .context("dispatch_ssm_norm_gate (decode_into)")?;
    // Barrier preserved at legacy gpu_delta_net.rs:961 position.
    enc.memory_barrier();

    // ---- Op 9: out_proj ----
    let output = apply_proj_with_ggml_type(
        enc,
        registry,
        device,
        &gated_buf,
        &weights.ssm_out,
        weights.ssm_out_ggml_type,
        seq_len,
        z_channels,
        hidden_size,
    )?;

    // No commit here — the caller owns the shared encoder.
    Ok(output)
}
