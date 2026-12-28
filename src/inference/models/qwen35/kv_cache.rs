//! Hybrid KV cache for Qwen3.5 (full-attn KV + linear-attn SSM state).
//!
//! ADR-013 Decision 11. The Qwen3.5 layer stack is heterogeneous: full-
//! attention layers need a token-indexed K/V cache (standard transformer
//! behavior); linear-attention (Gated DeltaNet) layers need a recurrent
//! state matrix plus a 1D conv ring-buffer. This module owns all three,
//! allocated up-front and indexed per-layer.
//!
//! # Layout summary
//!
//! ```text
//! HybridKvCache
//!   full_attn:  Vec<FullAttnKvSlot>   len = # full-attention layers
//!     ┌─ k: MlxBuffer [head_dim, n_kv, max_seq_len, n_seqs]  f32
//!     ├─ v: MlxBuffer [head_dim, n_kv, max_seq_len, n_seqs]  f32
//!     └─ current_len:  Vec<u32>        one per seq
//!   mtp_slot: Option<FullAttnKvSlot>   present when nextn_predict_layers > 0
//!   linear_attn: Vec<LinearAttnStateSlot>  len = # linear-attention layers
//!     ├─ conv_state:         MlxBuffer [conv_channels, K-1, n_seqs] f32 (kernel native)
//!     ├─ conv_state_scratch: MlxBuffer [conv_channels, K-1, n_seqs] f32 (ping-pong)
//!     └─ recurrent:          MlxBuffer [D_k, D_v, num_v_heads, n_seqs] f32
//! ```
//!
//! # Per-layer ordering
//!
//! The `full_attn` vec is indexed by full-attention *rank* (0, 1, 2, ... for
//! the N-th full-attention layer in the model), NOT by original layer index.
//! Same for `linear_attn`. Callers use [`HybridKvCache::slot_index_for_layer`]
//! to translate a model layer index to the correct slot.
//!
//! For Qwen3.5-MoE (40 layers, full_attention_interval=4):
//! - Layer indices 3, 7, 11, ..., 39 are full-attention → full_attn[0..10].
//! - All other layers are linear-attention → linear_attn[0..30].
//!
//! # CPU reference
//!
//! The scalar CPU reference implementation for Gated DeltaNet (used as the
//! P7/P8 parity oracle) lives in
//! [`mlx_native::ops::gated_delta_net::cpu_reference_f32`] — we re-export
//! rather than duplicate.

use anyhow::{anyhow, Context, Result};
use mlx_native::ops::flash_attn_vec_tq_hb::{TqHbDecodeRow, TqHbRowKernel};
use mlx_native::{DType, MlxBuffer, MlxDevice};
use std::sync::atomic::{AtomicU64, Ordering};

pub use super::gqa_q2_policy::Qwen35TqSdpaParams;
#[allow(unused_imports)]
pub use mlx_native::ops::gated_delta_net::cpu_reference_f32 as gated_delta_net_cpu_ref;

use super::gqa_q2_policy::use_gqa_q2_tq_sdpa;
use super::{Qwen35Config, Qwen35LayerKind};

mod allocation_plan;
mod la_restore;
mod slot_spill;
mod demand_backing;
pub(crate) use demand_backing::KvBudgetExceeded;
mod source_teacher;
use allocation_plan::{
    ensure_capture_with, CaptureAllocationPlan, CaptureRole, ExistingCapture,
    HybridCacheAllocationPlan,
};
pub(crate) use la_restore::{LaAnchorImage, LaAnchorRestorePlan, LaRestoreRoute};
pub use slot_spill::HybridKvSlotSpill;
pub(crate) use slot_spill::HybridKvSlotSpillRestoreReceipt;

static NEXT_CACHE_LINEAGE: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotStateLineage {
    cache: u64,
    slot: u32,
    generation: u64,
}

pub(super) use source_teacher::{
    plan_qwen35_base_text_cache, prepare_qwen35_base_text_cache, PreparedQwen35BaseTextCacheV1,
};

/// Per-full-attention-layer KV slot.
pub struct FullAttnKvSlot {
    /// Conventional keys buffer
    /// `[n_seqs, n_kv_heads, max_seq_len, head_dim]` F32. Present only
    /// when TQ KV is disabled; production TQ slots do not retain an F32
    /// shadow copy.
    pub k: Option<MlxBuffer>,
    /// Values buffer — same shape and dtype as `k`.
    pub v: Option<MlxBuffer>,
    /// Per-seq write cursor. `current_len[s]` = number of tokens already
    /// stored for sequence s.
    pub current_len: Vec<u32>,
    /// Prefix actually written by cache producers/copies. Metadata-only cursor
    /// changes do not initialize backing; rollback never lowers this high water.
    pub(crate) initialized_len: Vec<u32>,
    /// Production TQ K/V buffers. `Some` when the cache is constructed
    /// with `tq_kv_active = true` (the default and canonical-launcher
    /// path); `None` for the explicit `HF2Q_TQ_KV=0` F32 control path.
    pub tq: Option<TqFullAttnKvBuffers>,
}

/// Per-linear-attention-layer SSM state + conv ring buffer.
pub struct LinearAttnStateSlot {
    /// DeltaNet conv1d ring buffer (active read buffer): `[conv_channels, K-1, n_seqs]` f32.
    ///
    /// Layout matches the ssm_conv kernel's expected `state[i, c, s]` at offset
    /// `s * (K-1) * channels + c * (K-1) + i`, i.e. channels-major with K-1 stride 1.
    /// Ping-pong semantics (ADR-040 M-QWEN, PER-SLOT): which physical
    /// buffer is "current" vs "scratch" for a given slot is decided by
    /// that slot's [`Self::pp_flipped`] parity — read via
    /// [`LinearAttnStateSlot::conv_bufs_for_slot`], flip after a slot's
    /// step via [`LinearAttnStateSlot::swap_for_slot`]. Never assume this
    /// named field is current for any particular slot.
    pub conv_state: MlxBuffer,
    /// DeltaNet conv1d ring buffer (scratch, write target for ssm_conv kernel).
    /// Same shape as `conv_state`.  Swapped after each decode step.
    pub conv_state_scratch: MlxBuffer,
    /// DeltaNet recurrent state (current): `[D_k, D_v, num_v_heads, n_seqs]` f32.
    ///
    /// Ping-pong semantics (ADR-040 M-QWEN, PER-SLOT): current/scratch
    /// roles per slot are decided by [`Self::pp_flipped`] — read via
    /// [`LinearAttnStateSlot::recurrent_bufs_for_slot`], flip via
    /// [`LinearAttnStateSlot::swap_for_slot`] (zero copies, zero
    /// allocations, and — unlike the pre-M-QWEN whole-buffer swap —
    /// zero effect on other slots).
    pub recurrent: MlxBuffer,
    /// DeltaNet recurrent state (scratch, write target for GDN kernel).
    /// Same shape as `recurrent`.  Swapped with `recurrent` each decode step.
    pub recurrent_scratch: MlxBuffer,
    /// ADR-034 task #90 Step 2 (2026-05-21) — per-position recurrent
    /// state capture buffer for K=N speculative decoding partial-reject
    /// rollback.
    ///
    /// Shape: `[D_k, D_v, num_v_heads, n_tokens_max, n_seqs]` f32 with
    /// `D_k` innermost — same as `recurrent` extended with a `n_tokens_max`
    /// axis. `n_tokens_max` = `MAX_SPEC_DEPTH + 1` (≤ 8 for current
    /// implementation; the prefill chunk path never uses this slot).
    ///
    /// `None` (the default) when the cache was constructed in non-spec
    /// mode — non-capture `dispatch_gated_delta_net_decode` is used and
    /// the recurrent-only ping-pong is byte-identical to pre-#90 behavior.
    ///
    /// `Some(buf)` when the cache was constructed via
    /// [`HybridKvCache::new_with_spec_decode_capacity`]. The K=N spec
    /// runner routes `build_delta_net_layer` through
    /// `dispatch_gated_delta_net_decode_with_capture`, which writes
    /// per-position state into `capture_states` each token. On partial-
    /// reject of K drafts, a slot-aware worker restores
    /// `capture_states[..., accepted_idx, ...]` into the slot's CURRENT
    /// recurrent buffer (parity-aware, ADR-040 M-QWEN) through
    /// [`HybridKvCache::rollback_la`]. Host-only callers use
    /// [`HybridKvCache::rollback_la_to`].
    ///
    /// Memory cost (Qwen 3.5/3.6 D_k=D_v=128, n_v_heads=8, n_seqs=1,
    /// n_tokens_max=4): 2 MB per LA layer. ~60-90 MB total per forward
    /// across 30+ LA layers. Allocated once per spec-decode cache
    /// construction; freed when the cache drops.
    pub capture_states: Option<MlxBuffer>,
    /// ADR-034 task #90 Step 4c (2026-05-21) — per-position conv1d
    /// state capture buffer for K=N speculative decoding rollback.
    ///
    /// Shape: `[n_seqs, n_tokens_max, K-1, channels]` F32 with channels
    /// innermost — matches the mlx-native
    /// `dispatch_ssm_conv_with_capture` kernel (commit 92e322b) buffer 4
    /// contract.
    ///
    /// `None` (default) when cache was constructed in non-spec mode —
    /// non-capture `dispatch_ssm_conv` is used and conv ping-pong is
    /// byte-identical to pre-#90 behavior.
    ///
    /// `Some(buf)` when [`HybridKvCache::ensure_la_capture`] has been
    /// called. The K=N spec runner routes `build_delta_net_layer`
    /// through the capture variant, which writes per-position conv state.
    /// On partial-reject of K drafts, a slot-aware worker restores
    /// `conv_capture_states[..., accepted_idx, ...]` into the slot's CURRENT
    /// conv buffer through [`HybridKvCache::rollback_la`] — paired with the
    /// recurrent capture rollback to fully restore DeltaNet state. Host-only
    /// callers use [`HybridKvCache::rollback_la_to`].
    ///
    /// Memory cost (Qwen 3.5/3.6 conv_channels=8192, K-1=3, n_seqs=1,
    /// n_tokens_max=4): 384 KB per LA layer. ~12 MB total per forward
    /// across 30+ LA layers.
    pub conv_capture_states: Option<MlxBuffer>,
    /// ADR-040 M-QWEN (2026-07-01) — PER-SLOT ping-pong parity.
    ///
    /// `pp_flipped[slot] == false` ⇒ that slot's CURRENT state lives in the
    /// `conv_state`/`recurrent` fields and its WRITE target is the
    /// `*_scratch` fields; `true` ⇒ roles reversed. One bit per slot
    /// because conv + recurrent always swap together (all swap sites).
    ///
    /// WHY: the buffers hold ALL `n_seqs` slots' state (`[.., n_seqs]`),
    /// but a decode tick writes only the ticking slot's region — the old
    /// whole-buffer `std::mem::swap` after one slot's tick flipped the
    /// read/write roles under every OTHER active slot, so their next tick
    /// read stale state. Invisible at N=1 (serial + engine-N=1 pins byte-
    /// exact); corrupted output at N≥2 concurrent (M-QWEN N=8 gate,
    /// 2026-07-01). Access the buffers via
    /// [`LinearAttnStateSlot::conv_bufs_for_slot`] /
    /// [`LinearAttnStateSlot::recurrent_bufs_for_slot`] and swap via
    /// [`LinearAttnStateSlot::swap_for_slot`]; never assume the named
    /// field is "current" for a given slot.
    pub pp_flipped: Vec<bool>,
}

impl FullAttnKvSlot {
    pub(crate) fn commit_written_rows(&mut self, slot: usize, end: u32) {
        self.initialized_len[slot] = self.initialized_len[slot].max(end);
        self.current_len[slot] = end;
    }

    /// ADR-027 Phase B iter-9 — encode one token's K and V into the
    /// TQ-active byte-packed buffers via mlx-native's
    /// `dispatch_hadamard_quantize_kv_hb`.
    ///
    /// The kernel applies in-place FWHT + Lloyd-Max quantization onto
    /// `k_token` / `v_token` (both F32, shape `[n_kv_heads, head_dim]`)
    /// and writes the resulting U8 indices + F32 norms into
    /// `self.tq.k_packed` / `k_norms` / `v_packed` / `v_norms` at
    /// `write_pos`.
    ///
    /// **Caller contract (matches the GPU kernel's invariant):**
    /// - `self.tq` MUST be `Some` — the slot must have been constructed
    ///   via [`HybridKvCache::new_with_options`] with `tq_kv_active = true`.
    /// - `head_dim` must be 256 or 512 (kernel requirement).
    /// - `codebook_bits` must be 5, 6, or 8.
    /// - `cache_capacity` must equal the current materialized FA capacity
    ///   (`HybridKvCache::full_attn_capacity`), because the kernel offset is
    ///   `head*capacity*head_dim + write_pos*head_dim + dim`.
    /// - `write_pos < cache_capacity` for the global path; the kernel
    ///   wraps for the sliding path.
    ///
    /// **Production call site (iter-10):** the qwen35 forward path
    /// (`gpu_full_attn::full_attn_layer_gpu`) calls this once per
    /// (full-attn-layer × token) when `slot.tq.is_some()`. The decoded
    /// SDPA dispatch via `flash_attn_vec_tq_hb` reads from the same
    /// buffers without an F32 round-trip.
    ///
    /// **Iter-9 scope:** wrapper + GPU dispatch tests only. Iter-10
    /// wires this into `full_attn_layer_gpu`; iter-11 ships the SDPA
    /// dispatch + NRMSE-vs-F32 parity validation.
    ///
    /// # Errors
    ///
    /// - Returns `Err` if `self.tq.is_none()` (mantra: fail loud, no
    ///   silent fallback to F32 path).
    /// - Propagates errors from the GPU encode kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_token_to_tq(
        &mut self,
        k_token: &MlxBuffer,
        v_token: &MlxBuffer,
        n_kv_heads: u32,
        head_dim: u32,
        cache_capacity: u32,
        write_pos: u32,
        is_sliding: bool,
        scale_factor_d512: f32,
        codebook_bits: u32,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<()> {
        let tq = self.tq.as_mut().ok_or_else(|| {
            anyhow!(
                "FullAttnKvSlot::encode_token_to_tq: slot.tq is None — slot was not \
                 constructed in TQ-active mode (HybridKvCache::new_with_options \
                 tq_kv_active=true required)"
            )
        })?;
        let metal_dev = device.metal_device();
        // K side.
        mlx_native::ops::hadamard_quantize_kv::dispatch_hadamard_quantize_kv_hb(
            encoder,
            registry,
            metal_dev,
            k_token,
            &tq.k_packed,
            &tq.k_norms,
            n_kv_heads,
            head_dim,
            cache_capacity,
            write_pos,
            is_sliding,
            scale_factor_d512,
            codebook_bits,
        )
        .map_err(|e| anyhow!("encode_token_to_tq: dispatch_hadamard_quantize_kv_hb K: {e}"))?;
        // V side.
        mlx_native::ops::hadamard_quantize_kv::dispatch_hadamard_quantize_kv_hb(
            encoder,
            registry,
            metal_dev,
            v_token,
            &tq.v_packed,
            &tq.v_norms,
            n_kv_heads,
            head_dim,
            cache_capacity,
            write_pos,
            is_sliding,
            scale_factor_d512,
            codebook_bits,
        )
        .map_err(|e| anyhow!("encode_token_to_tq: dispatch_hadamard_quantize_kv_hb V: {e}"))?;
        Ok(())
    }

    /// ADR-027 Phase B iter-14 — multi-token TQ encode for prefill.
    ///
    /// Loops mlx-native's `dispatch_hadamard_quantize_kv_hb_seq` (per-token
    /// dispatch with successive `src_offset` values) to encode `n_tokens`
    /// positions of the seq-major K or V buffer into this slot's TQ
    /// buffers, starting at cache slot `cache_write_pos_start`.
    ///
    /// **Caller contract:**
    /// - `self.tq` MUST be `Some` (TQ-active mode required).
    /// - `kv_seq_major` is F32 with at least
    ///   `n_tokens × num_kv_heads × head_dim` elements (seq-major layout
    ///   `[n_tokens, num_kv_heads, head_dim]`); typical production
    ///   passing the K or V projection output before it lands in the
    ///   F32 cache.
    /// - `is_k = true` selects the K-side TQ buffers; `false` selects V.
    ///   This keeps the prefill encode loop in `gpu_full_attn` clean —
    ///   one call per side per layer per chunk.
    ///
    /// Iter-15 wires this at all 4 KV write sites in
    /// `gpu_full_attn::full_attn_layer_gpu` (decode, prefill, fused
    /// stage_ab prefill, decode_into).
    ///
    /// # Errors
    ///
    /// - `Err` if `self.tq.is_none()`.
    /// - Propagates errors from the GPU encode kernel (head_dim ∈
    ///   {256, 512}, codebook_bits ∈ {5, 6, 8}, src_size validation,
    ///   non-sliding overflow at `write_pos_start + n_tokens >
    ///   cache_capacity`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_seq_tokens_to_tq_for_slot(
        &mut self,
        kv_seq_major: &MlxBuffer,
        is_k: bool,
        n_tokens: u32,
        n_kv_heads: u32,
        head_dim: u32,
        cache_capacity: u32,
        cache_write_pos_start: u32,
        src_tok_offset: u32,
        is_sliding: bool,
        scale_factor_d512: f32,
        codebook_bits: u32,
        slot_id: crate::serve::multi_seq_kv::SlotId,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<()> {
        let tq = self.tq.as_mut().ok_or_else(|| {
            anyhow!(
                "encode_seq_tokens_to_tq: slot.tq is None — slot was not \
                 constructed in TQ-active mode"
            )
        })?;
        let views = tq.slot_views(slot_id, n_kv_heads, cache_capacity, head_dim)?;
        let (packed, norms) = if is_k {
            (&views.k_packed, &views.k_norms)
        } else {
            (&views.v_packed, &views.v_norms)
        };
        mlx_native::ops::hadamard_quantize_kv::dispatch_hadamard_quantize_kv_hb_seq(
            encoder,
            registry,
            device.metal_device(),
            kv_seq_major,
            packed,
            norms,
            n_kv_heads,
            head_dim,
            cache_capacity,
            cache_write_pos_start,
            n_tokens,
            src_tok_offset,
            is_sliding,
            scale_factor_d512,
            codebook_bits,
        )
        .map_err(|e| {
            anyhow!(
                "encode_seq_tokens_to_tq: dispatch_hadamard_quantize_kv_hb_seq \
                 ({} side, n_tokens={n_tokens}, write_pos_start={cache_write_pos_start}): {e}",
                if is_k { "K" } else { "V" }
            )
        })?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_seq_tokens_to_tq(
        &mut self,
        kv_seq_major: &MlxBuffer,
        is_k: bool,
        n_tokens: u32,
        n_kv_heads: u32,
        head_dim: u32,
        cache_capacity: u32,
        cache_write_pos_start: u32,
        src_tok_offset: u32,
        is_sliding: bool,
        scale_factor_d512: f32,
        codebook_bits: u32,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<()> {
        self.encode_seq_tokens_to_tq_for_slot(
            kv_seq_major,
            is_k,
            n_tokens,
            n_kv_heads,
            head_dim,
            cache_capacity,
            cache_write_pos_start,
            src_tok_offset,
            is_sliding,
            scale_factor_d512,
            codebook_bits,
            crate::serve::multi_seq_kv::SlotId(0),
            encoder,
            registry,
            device,
        )
    }

    /// ADR-027 Phase B iter-10 — dispatch the TQ SDPA kernel
    /// (`flash_attn_vec_tq_hb`) consuming this slot's `tq` buffers.
    ///
    /// **Caller contract (mirrors the GPU kernel):**
    /// - `self.tq` MUST be `Some` (constructed via
    ///   [`HybridKvCache::new_with_options`] with `tq_kv_active=true`).
    /// - `q` MUST be FWHT-rotated by the caller before this call (see
    ///   `mlx_native::ops::fwht_standalone::dispatch_fwht_f32`).
    ///   Shape: `[num_heads, head_dim]` F32.
    /// - `output` is the F32 destination buffer; the caller MUST apply
    ///   inverse FWHT to it after this call returns.
    ///   Shape: `[num_heads, head_dim]` F32.
    /// - `tmp` scratch buffer sized via
    ///   `mlx_native::ops::flash_attn_vec_tq_hb::tmp_buffer_bytes(...)`
    ///   (only used when NWG > 1; the kernel writes directly to
    ///   `output` when NWG == 1).
    /// - If K/V were encoded earlier on the same command encoder, the caller
    ///   MUST issue `encoder.memory_barrier()` before this dispatch. Metal may
    ///   overlap concurrent compute dispatches otherwise; production Qwen
    ///   decode does this at both cache-write call sites.
    ///
    /// **Iter-10 scope (this method):** dispatch wrapper + GPU sanity
    /// tests (output is finite + non-zero on real Metal). The full
    /// F32-baseline NRMSE-vs-TQ parity test is iter-11; the
    /// production-decode integration in `gpu_full_attn::full_attn_
    /// layer_gpu` is also iter-11.
    ///
    /// # Errors
    ///
    /// - Returns `Err` if `self.tq.is_none()` (mantra: fail loud).
    /// - Propagates errors from the GPU SDPA kernel (head_dim ∈
    ///   {256, 512}, codebook_bits ∈ {5, 6, 8}, kv_seq_len > 0,
    ///   kv_capacity ≥ kv_seq_len, …).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_tq_sdpa_for_slot(
        &self,
        q: &MlxBuffer,
        output: &MlxBuffer,
        tmp: &MlxBuffer,
        params: &Qwen35TqSdpaParams,
        slot_id: crate::serve::multi_seq_kv::SlotId,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<()> {
        let row = self.tq_decode_row_for_slot(params, slot_id, 1)?;
        mlx_native::ops::flash_attn_vec_tq_hb::flash_attn_vec_tq_hb_rows(
            encoder,
            registry,
            device,
            &[row.bind(q, output, tmp)],
        )
        .map_err(|e| anyhow!("dispatch_tq_sdpa: {:?} TQ-HB attention: {e}", row.kernel))?;
        Ok(())
    }

    /// The decode attention of `slot_id` under `params` as one of the `rows`
    /// rows of an `mlx_native::ops::flash_attn_vec_tq_hb::flash_attn_vec_tq_hb_rows`
    /// pass: the slot's cache views, the kernel parameters, and the kernel
    /// (`use_gqa_q2_tq_sdpa` selects the cooperative GQA-Q2 kernel, otherwise
    /// the scalar one; both give the same bits). A single row issues exactly
    /// the dispatches of the single-row mlx-native call; several rows share
    /// one barrier.
    pub(crate) fn tq_decode_row_for_slot(
        &self,
        params: &Qwen35TqSdpaParams,
        slot_id: crate::serve::multi_seq_kv::SlotId,
        rows: usize,
    ) -> Result<TqDecodeRow> {
        let tq = self.tq.as_ref().ok_or_else(|| {
            anyhow!(
                "FullAttnKvSlot::dispatch_tq_sdpa: slot.tq is None — slot was \
                 not constructed in TQ-active mode (HybridKvCache::new_with_options \
                 tq_kv_active=true required)"
            )
        })?;
        let views = tq.slot_views(
            slot_id,
            params.num_kv_heads,
            params.kv_capacity,
            params.head_dim,
        )?;
        let kernel_params = mlx_native::ops::flash_attn_vec_tq_hb::FlashAttnVecTqHbParams {
            num_heads: params.num_heads,
            num_kv_heads: params.num_kv_heads,
            head_dim: params.head_dim,
            kv_seq_len: params.kv_seq_len,
            kv_capacity: params.kv_capacity,
            scale: params.scale,
            mask_type: params.mask_type,
            sliding_window: params.sliding_window,
            softcap: params.softcap,
            ring_start: params.ring_start,
            scale_factor_d512: params.scale_factor_d512,
            codebook_bits: params.codebook_bits,
            // ADR-028 iter-106: caller pre-rotates Q (qwen35 path keeps
            // current FWHT-pre dispatch).
            fuse_fwht_pre: 0,
            // ADR-028 iter-127a Path D: NSG axis. iter-127a scaffolds with
            // NSG=1 default (byte-identical). Adaptive policy lands once
            // cross-simdgroup reduce is verified at NSG=2,4.
            nsg: mlx_native::ops::flash_attn_vec_tq_hb::compute_nsg(params.kv_seq_len),
        };
        let kernel = if use_gqa_q2_tq_sdpa(params, rows) {
            static FIRST_GQA_Q2: std::sync::Once = std::sync::Once::new();
            FIRST_GQA_Q2.call_once(|| {
                tracing::info!(
                    kv_seq_len = params.kv_seq_len,
                    num_heads = params.num_heads,
                    num_kv_heads = params.num_kv_heads,
                    "Qwen TQ-HB decode selected GQA-cooperative Q2 attention"
                );
            });
            TqHbRowKernel::Gqa(mlx_native::ops::flash_attn_vec_tq_hb::GqaTile::Q2)
        } else {
            TqHbRowKernel::Scalar
        };
        Ok(TqDecodeRow {
            views,
            params: kernel_params,
            kernel,
        })
    }

    /// Write one new token per joint row into this layer's TQ cache:
    /// row `r` of `k_rows` / `v_rows` (`[rows, n_kv_heads * head_dim]` F32,
    /// rows `0..rows.len()`) lands at position `rows[r].1` of slot
    /// `rows[r].0`, with one batched dispatch per side and no barrier.
    ///
    /// Each row's codes and norms are bitwise those of
    /// [`Self::encode_seq_tokens_to_tq_for_slot`] with `n_tokens = 1` at the
    /// same position (same Hadamard + Lloyd-Max arithmetic; only the slot and
    /// position addressing is per row — mlx-native's batched-encode parity
    /// gate and `test_qwen36_attn_rows`). The `(slot, position)` pairs must be
    /// distinct (a verify window writes several positions of one slot) and
    /// every position inside the capacity. The caller orders readers of the
    /// cache after this call with a barrier and advances the cursors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rows_to_tq(
        &self,
        k_rows: &MlxBuffer,
        v_rows: &MlxBuffer,
        rows: &[(crate::serve::multi_seq_kv::SlotId, u32)],
        n_kv_heads: u32,
        head_dim: u32,
        cache_capacity: u32,
        codebook_bits: u32,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<()> {
        let tq = self
            .tq
            .as_ref()
            .ok_or_else(|| anyhow!("encode_rows_to_tq: slot.tq is None"))?;
        let n_seqs = tq.k_packed.shape().first().copied().unwrap_or(0);
        for (index, &(slot_id, position)) in rows.iter().enumerate() {
            anyhow::ensure!(
                (slot_id.0 as usize) < n_seqs && position < cache_capacity,
                "encode_rows_to_tq: row {index} slot {} position {position} outside \
                 n_seqs={n_seqs}, capacity={cache_capacity}",
                slot_id.0
            );
            anyhow::ensure!(
                !rows[..index].contains(&(slot_id, position)),
                "encode_rows_to_tq: slot {} position {position} appears twice",
                slot_id.0
            );
        }
        let row_elements = (n_kv_heads as usize) * (head_dim as usize);
        anyhow::ensure!(
            k_rows.element_count() >= rows.len() * row_elements
                && v_rows.element_count() >= rows.len() * row_elements,
            "encode_rows_to_tq: K/V rows hold fewer than {} rows of {row_elements}",
            rows.len()
        );
        let u32_rows = |values: &mut dyn Iterator<Item = u32>, label: &str| -> Result<MlxBuffer> {
            let mut buffer = super::decode_pool::pooled_alloc_buffer(
                device,
                rows.len() * std::mem::size_of::<u32>(),
                DType::U32,
                vec![rows.len()],
            )
            .map_err(|e| anyhow!("encode_rows_to_tq: allocate {label}: {e}"))?;
            for (dst, value) in buffer
                .as_mut_slice::<u32>()
                .map_err(|e| anyhow!("encode_rows_to_tq: map {label}: {e}"))?
                .iter_mut()
                .zip(values)
            {
                *dst = value;
            }
            Ok(buffer)
        };
        let slot_ids = u32_rows(&mut rows.iter().map(|&(slot, _)| slot.0), "slot ids")?;
        let positions = u32_rows(&mut rows.iter().map(|&(_, position)| position), "positions")?;
        for (side, src, packed, norms) in [
            ("K", k_rows, &tq.k_packed, &tq.k_norms),
            ("V", v_rows, &tq.v_packed, &tq.v_norms),
        ] {
            mlx_native::ops::hadamard_quantize_kv::dispatch_hadamard_quantize_kv_hb_batched(
                encoder,
                registry,
                device.metal_device(),
                src,
                packed,
                norms,
                &slot_ids,
                &positions,
                rows.len() as u32,
                n_kv_heads,
                head_dim,
                cache_capacity,
                false,
                1.0,
                codebook_bits,
            )
            .map_err(|e| anyhow!("encode_rows_to_tq: {side} batched encode: {e}"))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_tq_sdpa(
        &self,
        q: &MlxBuffer,
        output: &MlxBuffer,
        tmp: &MlxBuffer,
        params: &Qwen35TqSdpaParams,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<()> {
        self.dispatch_tq_sdpa_for_slot(
            q,
            output,
            tmp,
            params,
            crate::serve::multi_seq_kv::SlotId(0),
            encoder,
            registry,
            device,
        )
    }

    /// ADR-027 Phase B iter-31 (sub-sub-iter 23c-β.2) — dequantize a
    /// sequence of TQ-encoded K (or V) positions back to F32 in the
    /// FWHT-rotated domain, into a fresh GPU temp buffer. This is the
    /// bridge that lets the existing dense F32 prefill SDPA kernel read
    /// from a TQ-only KV cache (post-iter-32 F32-alloc-drop).
    ///
    /// **Output layout:** `[num_kv_heads, n_tokens, head_dim]` F32 — the
    /// head-major layout the dense prefill SDPA already expects (matches
    /// hf2q's full-attn KV cache shape `[n_seqs=1, n_kv_heads, max_seq,
    /// head_dim]` minus the leading `n_seqs` axis).
    ///
    /// **Output domain:** FWHT-rotated. The caller of this helper is
    /// expected to pre-rotate Q with the same FWHT before SDPA, then
    /// post-rotate the SDPA output to undo. This is the same convention
    /// the iter-15 decode-TQ chain (`dispatch_decode_sdpa_with_optional_tq`)
    /// uses; the prefill wiring (iter-32) follows it.
    ///
    /// **Codebook bits:** sourced from
    /// `crate::debug::INVESTIGATION_ENV.tq_codebook_bits` (matches the
    /// production write-side default — Gemma at `forward_mlx.rs:2313`,
    /// hf2q `gpu_full_attn::write_kv_with_optional_tq_encode`); falls
    /// back to 8 if env contains an unexpected value.
    ///
    /// # Arguments
    ///
    /// * `is_k`           — `true` to dequant K, `false` to dequant V.
    /// * `n_tokens`       — number of consecutive cache positions
    ///   `[start_pos..start_pos+n_tokens)` to dequant.
    /// * `start_pos`      — first cache position to read (inclusive).
    /// * `cache_capacity` — current materialized FA capacity, used as the
    ///   per-head stride; not the logical `max_seq_len` admission limit.
    ///
    /// # Errors
    ///
    /// - `Err` if `self.tq.is_none()` (mantra: fail loud — caller must
    ///   construct the slot via `HybridKvCache::new_with_options(..,
    ///   tq_kv_active=true)`).
    /// - `Err` if `start_pos + n_tokens > cache_capacity` (preflight
    ///   inside `dispatch_tq_dequantize_hb_kv_seq`).
    /// - Propagates GPU alloc / dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_seq_to_temp_f32_for_slot(
        &self,
        is_k: bool,
        n_tokens: u32,
        start_pos: u32,
        cache_capacity: u32,
        n_kv_heads: u32,
        head_dim: u32,
        slot_id: crate::serve::multi_seq_kv::SlotId,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<MlxBuffer> {
        // Fail before allocating, as before the `_into` split.
        if self.tq.is_none() {
            return Err(anyhow!(
                "FullAttnKvSlot::dequant_seq_to_temp_f32: slot.tq is None — slot \
                 was not constructed in TQ-active mode (HybridKvCache::new_with_options \
                 tq_kv_active=true required)"
            ));
        }

        let n_elems = (n_kv_heads as usize) * (n_tokens as usize) * (head_dim as usize);
        let dst = device
            .alloc_buffer(
                n_elems * 4,
                DType::F32,
                vec![n_kv_heads as usize, n_tokens as usize, head_dim as usize],
            )
            .map_err(|e| {
                anyhow!(
                "dequant_seq_to_temp_f32: alloc temp [{n_kv_heads},{n_tokens},{head_dim}] f32: {e}"
            )
            })?;

        self.dequant_seq_into_f32_for_slot(
            is_k,
            n_tokens,
            start_pos,
            cache_capacity,
            n_kv_heads,
            head_dim,
            slot_id,
            &dst,
            encoder,
            registry,
            device,
        )?;

        Ok(dst)
    }

    /// [`Self::dequant_seq_to_temp_f32_for_slot`] into the caller's F32 `dst`
    /// instead of a fresh allocation: the same dispatch writes the first
    /// `n_kv_heads · n_tokens · head_dim` elements of `dst` as
    /// `[n_kv_heads, n_tokens, head_dim]` (FWHT-rotated domain).
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_seq_into_f32_for_slot(
        &self,
        is_k: bool,
        n_tokens: u32,
        start_pos: u32,
        cache_capacity: u32,
        n_kv_heads: u32,
        head_dim: u32,
        slot_id: crate::serve::multi_seq_kv::SlotId,
        dst: &MlxBuffer,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<()> {
        let tq = self
            .tq
            .as_ref()
            .ok_or_else(|| anyhow!("FullAttnKvSlot::dequant_seq_into_f32: slot.tq is None"))?;
        let n_elems = (n_kv_heads as usize) * (n_tokens as usize) * (head_dim as usize);
        if dst.dtype() != DType::F32 || dst.byte_len() < n_elems * 4 {
            return Err(anyhow!(
                "dequant_seq_into_f32: dst must be F32 with at least {n_elems} elements, \
                 got {:?} of {} bytes",
                dst.dtype(),
                dst.byte_len()
            ));
        }

        // Codebook-bits source: same INVESTIGATION_ENV cache the
        // write-side uses, with the same {5,6,8} validation + fallback to
        // 8 (mirrors gpu_full_attn::write_kv_with_optional_tq_encode and
        // dispatch_decode_sdpa_with_optional_tq). Reading via LazyLock
        // avoids per-call env::var().
        let cb_env = crate::debug::INVESTIGATION_ENV.tq_codebook_bits;
        let codebook_bits: u32 = if matches!(cb_env, 5 | 6 | 8) {
            cb_env
        } else {
            8
        };

        let views = tq.slot_views(slot_id, n_kv_heads, cache_capacity, head_dim)?;
        let (packed, norms) = if is_k {
            (&views.k_packed, &views.k_norms)
        } else {
            (&views.v_packed, &views.v_norms)
        };

        // scale_factor_d512=1.0: matches the "bare" per-block norm
        // convention the iter-15 decode TQ chain uses (and the iter-13
        // GPU litmus test PASS confirms is correct under NRMSE 0.008).
        mlx_native::ops::tq_dequantize_kv::dispatch_tq_dequantize_hb_kv_seq(
            encoder,
            registry,
            device.metal_device(),
            packed,
            norms,
            dst,
            n_kv_heads,
            head_dim,
            cache_capacity,
            start_pos,
            n_tokens,
            /*scale_factor_d512=*/ 1.0,
            codebook_bits,
        )
        .map_err(|e| anyhow!("dequant_seq_to_temp_f32: dispatch_tq_dequantize_hb_kv_seq: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_seq_to_temp_f32(
        &self,
        is_k: bool,
        n_tokens: u32,
        start_pos: u32,
        cache_capacity: u32,
        n_kv_heads: u32,
        head_dim: u32,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<MlxBuffer> {
        self.dequant_seq_to_temp_f32_for_slot(
            is_k,
            n_tokens,
            start_pos,
            cache_capacity,
            n_kv_heads,
            head_dim,
            crate::serve::multi_seq_kv::SlotId(0),
            encoder,
            registry,
            device,
        )
    }

    /// ADR-027 Phase B iter-32 (sub-sub-iter 23c-β.3) — dequant + un-rotate
    /// chain: dequant TQ to temp F32 (rotated domain), then apply
    /// `FWHT × sign-undo` per-(head, position) chunk so the output is in the
    /// **original (unrotated) F32 K/V domain**.
    ///
    /// **Why this exists:** the existing dense F32 prefill SDPA kernel
    /// (`apply_flash_attn_prefill_seq_major_resume` and friends) reads
    /// K/V in the unrotated domain. Dropping in
    /// `dequant_seq_to_temp_f32_unrotated` as a `slot.k.as_ref()` replacement
    /// makes the dense prefill SDPA work against TQ-only KV with no
    /// kernel changes (iter-33 wires this into the production path).
    ///
    /// **Round-trip property:** for any K written via
    /// `encode_seq_tokens_to_tq`, this helper recovers K to within the
    /// quant round-trip floor (iter-13 NRMSE 0.008 on single-position;
    /// `dequant_seq_to_temp_f32_unrotated_recovers_original_within_nrmse_threshold`
    /// validates this seq variant under the same 0.15 ADR-007 §F-0.3
    /// threshold at production cache shape).
    ///
    /// Output layout: same as `dequant_seq_to_temp_f32`
    /// (`[n_kv_heads, n_tokens, head_dim]` head-major F32) — only the
    /// values change (now in the unrotated domain).
    ///
    /// **Internal pipeline (single GPU encoder):**
    /// 1. `dispatch_tq_dequantize_hb_kv_seq` (iter-30) →  temp_f32 (rotated).
    /// 2. RAW barrier (FWHT-undo reads what dequant just wrote).
    /// 3. `dispatch_fwht_sign_undo_f32` with `num_heads = n_kv_heads * n_tokens`
    ///    — each (head, token) chunk of `head_dim` elements is one
    ///    independent rotation group; the kernel's threadgroup-per-head
    ///    grid fans out across all `(n_kv_heads × n_tokens)` chunks.
    ///
    /// # Errors
    ///
    /// Same as `dequant_seq_to_temp_f32` plus FWHT dispatch errors
    /// (`head_dim` ∉ {256, 512}).
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_seq_to_temp_f32_unrotated_for_slot(
        &self,
        is_k: bool,
        n_tokens: u32,
        start_pos: u32,
        cache_capacity: u32,
        n_kv_heads: u32,
        head_dim: u32,
        slot_id: crate::serve::multi_seq_kv::SlotId,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<MlxBuffer> {
        // (1) Dequant in the rotated domain.
        let dst = self.dequant_seq_to_temp_f32_for_slot(
            is_k,
            n_tokens,
            start_pos,
            cache_capacity,
            n_kv_heads,
            head_dim,
            slot_id,
            encoder,
            registry,
            device,
        )?;
        Self::undo_dequant_rotation_in_place(
            &dst, n_tokens, n_kv_heads, head_dim, encoder, registry, device,
        )?;

        Ok(dst)
    }

    /// [`Self::dequant_seq_to_temp_f32_unrotated_for_slot`] into the caller's
    /// F32 `dst` instead of a fresh allocation: the same two dispatches (and
    /// the barrier between them) leave the first
    /// `n_kv_heads · n_tokens · head_dim` elements of `dst` in the unrotated
    /// domain as `[n_kv_heads, n_tokens, head_dim]`.
    ///
    /// No tensor allocation is performed. A caller may reuse a bounded
    /// `[n_kv_heads, tile_tokens, head_dim]` F32 tile across cache ranges;
    /// `n_tokens` determines its tight head stride, including the short tail.
    /// Both native dispatchers copy their per-range parameters into inline
    /// encoder bytes, so queued ranges never share mutable parameter storage.
    /// The caller must barrier after the tile's last reader before reusing it,
    /// and retain its owning root through the checked success or error drain.
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_seq_into_f32_unrotated_for_slot(
        &self,
        is_k: bool,
        n_tokens: u32,
        start_pos: u32,
        cache_capacity: u32,
        n_kv_heads: u32,
        head_dim: u32,
        slot_id: crate::serve::multi_seq_kv::SlotId,
        dst: &MlxBuffer,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<()> {
        self.dequant_seq_into_f32_for_slot(
            is_k,
            n_tokens,
            start_pos,
            cache_capacity,
            n_kv_heads,
            head_dim,
            slot_id,
            dst,
            encoder,
            registry,
            device,
        )?;
        Self::undo_dequant_rotation_in_place(
            dst, n_tokens, n_kv_heads, head_dim, encoder, registry, device,
        )
    }

    /// Steps (2)–(3) of the unrotated dequant: barrier, then FWHT × sign-undo
    /// over the first `n_kv_heads · n_tokens` rows of `head_dim` in `dst`.
    fn undo_dequant_rotation_in_place(
        dst: &MlxBuffer,
        n_tokens: u32,
        n_kv_heads: u32,
        head_dim: u32,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<()> {
        // (2) RAW barrier: FWHT-undo kernel reads what dequant just wrote.
        encoder.memory_barrier();

        // (3) Per-(head, token) FWHT × sign-undo. The fwht_sign_undo
        // kernel processes `num_heads` independent chunks of `head_dim`
        // elements; we fan out across all `n_kv_heads × n_tokens` chunks
        // by passing the product as `num_heads`. Layout: temp_f32 is
        // `[n_kv_heads, n_tokens, head_dim]` flattened — each (h, t) chunk
        // of `head_dim` elements is one rotation group at offset
        // `(h * n_tokens + t) * head_dim`.
        let total_chunks = n_kv_heads.checked_mul(n_tokens).ok_or_else(|| {
            anyhow!(
                "dequant_seq_to_temp_f32_unrotated: n_kv_heads ({n_kv_heads}) × \
                 n_tokens ({n_tokens}) overflow u32"
            )
        })?;
        mlx_native::ops::fwht_standalone::dispatch_fwht_sign_undo_f32(
            encoder,
            registry,
            device.metal_device(),
            dst,
            total_chunks,
            head_dim,
        )
        .map_err(|e| anyhow!("dequant_seq_to_temp_f32_unrotated: dispatch_fwht_sign_undo_f32: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequant_seq_to_temp_f32_unrotated(
        &self,
        is_k: bool,
        n_tokens: u32,
        start_pos: u32,
        cache_capacity: u32,
        n_kv_heads: u32,
        head_dim: u32,
        encoder: &mut mlx_native::CommandEncoder,
        registry: &mut mlx_native::KernelRegistry,
        device: &MlxDevice,
    ) -> Result<MlxBuffer> {
        self.dequant_seq_to_temp_f32_unrotated_for_slot(
            is_k,
            n_tokens,
            start_pos,
            cache_capacity,
            n_kv_heads,
            head_dim,
            crate::serve::multi_seq_kv::SlotId(0),
            encoder,
            registry,
            device,
        )
    }
}

impl LinearAttnStateSlot {
    /// ADR-040 M-QWEN — (current, scratch) conv-state buffers FOR ONE SLOT,
    /// honoring that slot's ping-pong parity. "current" is the read buffer
    /// for the slot's next forward; "scratch" is its write target. Callers
    /// narrow to the slot region downstream (`narrow_la_ping_pong_to_slot`);
    /// the parity only decides which physical buffer plays which role for
    /// THIS slot.
    #[inline]
    pub fn conv_bufs_for_slot(
        &self,
        slot: crate::serve::scheduler::SlotId,
    ) -> (&MlxBuffer, &MlxBuffer) {
        if self.pp_flipped[slot.0 as usize] {
            (&self.conv_state_scratch, &self.conv_state)
        } else {
            (&self.conv_state, &self.conv_state_scratch)
        }
    }

    /// ADR-040 M-QWEN — (current, scratch) recurrent-state buffers for one
    /// slot, honoring that slot's ping-pong parity (see
    /// [`Self::conv_bufs_for_slot`]).
    #[inline]
    pub fn recurrent_bufs_for_slot(
        &self,
        slot: crate::serve::scheduler::SlotId,
    ) -> (&MlxBuffer, &MlxBuffer) {
        if self.pp_flipped[slot.0 as usize] {
            (&self.recurrent_scratch, &self.recurrent)
        } else {
            (&self.recurrent, &self.recurrent_scratch)
        }
    }

    /// ADR-040 M-QWEN — mutable CURRENT conv-state buffer for one slot
    /// (parity-aware). For writers that must land in the slot's live
    /// state (e.g. spec-decode rollback), never the named field directly.
    #[inline]
    pub fn conv_current_mut(&mut self, slot: crate::serve::scheduler::SlotId) -> &mut MlxBuffer {
        if self.pp_flipped[slot.0 as usize] {
            &mut self.conv_state_scratch
        } else {
            &mut self.conv_state
        }
    }

    /// ADR-040 M-QWEN — mutable CURRENT recurrent-state buffer for one
    /// slot (parity-aware). See [`Self::conv_current_mut`].
    #[inline]
    pub fn recurrent_current_mut(
        &mut self,
        slot: crate::serve::scheduler::SlotId,
    ) -> &mut MlxBuffer {
        if self.pp_flipped[slot.0 as usize] {
            &mut self.recurrent_scratch
        } else {
            &mut self.recurrent
        }
    }

    /// ADR-040 M-QWEN — flip ONE slot's ping-pong parity after its decode/
    /// prefill step wrote new state into that slot's scratch. O(1) bit
    /// flip; the physical buffers never move, so other slots' read/write
    /// roles are untouched (the whole-buffer `std::mem::swap` this
    /// replaces corrupted every other active slot at N≥2 concurrent —
    /// M-QWEN root cause, 2026-07-01). Covers BOTH conv and recurrent
    /// (they always swap together).
    #[inline]
    pub fn swap_for_slot(&mut self, slot: crate::serve::scheduler::SlotId) {
        let i = slot.0 as usize;
        self.pp_flipped[i] = !self.pp_flipped[i];
    }
}

/// Top-level hybrid cache holding both full-attention and linear-attention
/// per-layer state.
pub struct HybridKvCache {
    lineage_id: u64,
    pub full_attn: Vec<FullAttnKvSlot>,
    /// Full-attention KV slot for the appended MTP block at
    /// `layer_idx == cfg.num_hidden_layers`; absent for non-MTP GGUFs.
    pub mtp_slot: Option<FullAttnKvSlot>,
    pub linear_attn: Vec<LinearAttnStateSlot>,
    /// Logical context limit per sequence, independent of materialized backing.
    pub max_seq_len: u32,
    pub n_seqs: u32,
    /// Number of DeltaNet conv channels (derived from config; cached here so
    /// tests and update helpers don't need to recompute).
    pub conv_channels: u32,
    /// Precomputed `full_attn_rank` for each model layer index, for O(1)
    /// lookup in the hot path.
    per_layer_slot: Vec<LayerSlot>,
    /// ADR-027 Phase B iter-28 (sub-iter 23b) — cache records its own
    /// TQ-active mode at construction time. Today this mirrors
    /// `slot.tq.is_some()` for every full-attn slot, but having it on the
    /// cache itself is the precondition for sub-iter 23c, where
    /// `FullAttnKvSlot.k`/`v` become `Option<MlxBuffer>` and the alloc
    /// branch needs to know whether to skip the F32 K/V allocation. Kept
    /// `pub` for symmetry with `n_seqs` / `max_seq_len` (read-only state
    /// derived from constructor inputs).
    pub tq_kv_active: bool,
    /// ADR-059 — the device handle this cache's buffers live on (a cheap
    /// `Clone` of the shared device/queue Arc). Stored at allocation so
    /// cache-side operations that must dispatch Metal work without a
    /// caller-supplied device — the TQ graft splice's encode pass — can
    /// do so; every buffer here is already on this device.
    pub device: MlxDevice,
    /// Capture-to-state restore route. Constructors default to the host path;
    /// only the SlotAware Qwen worker resolves the production override.
    la_restore_route: LaRestoreRoute,
    /// Lazily initialized because host restores and non-SlotAware caches never
    /// compile or use the strided-copy pipeline.
    la_restore_registry: Option<mlx_native::KernelRegistry>,
    /// Capture storage may remain allocated between agentic turns, but the
    /// capture kernels must run only while this flag is set. Keeping activity
    /// separate from allocation avoids re-creating hundreds of megabytes of
    /// per-position DeltaNet buffers on every short cached continuation.
    la_capture_active_tokens: Option<u32>,
    /// ADR-059 — per-slot graft region length. Positions
    /// `0..graft_len[slot]` of every full-attention layer are fabricated
    /// history spliced by [`Self::splice_graft_for_slot`]; `0` = no graft.
    /// The region is immutable reserved state: truncation floors at it
    /// ([`Self::truncate_full_attn_to_for_slot`]), fork copies it with the
    /// slot (`fork_seq`), and dropping the slot releases it (`drop_seq`).
    /// It is never conversational history — the engine excludes it from
    /// `retained_prefix` and transcript reconstruction.
    pub graft_len: Vec<u32>,
    /// Monotonic identity of each slot's physical cache lineage. Append-only
    /// writes preserve it; reset, graft replacement, drop and fork advance it.
    slot_state_generation: Vec<u64>,
    /// Physical FA row stride; initialized high waters live with each FA slot.
    fa_backing_rows: u32,
    /// Conservative lifetime requested-byte charge. Replacement/drop is not a
    /// release receipt; failed growth allocations are not refunded.
    fa_allocation_charge: usize,
    fa_allocation_budget: Option<usize>,
    /// Last queue that actually encoded target/MTP writes, not necessarily
    /// the distinct queue used to provision these shared-storage roots.
    fa_producer_device: Option<MlxDevice>,
}

/// Resolved slot index for a given model layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerSlot {
    Full(u32),   // index into `full_attn`
    Linear(u32), // index into `linear_attn`
}

impl std::fmt::Debug for HybridKvCacheSnapshot {
    /// Surface only counts + total bytes — `MlxBuffer` does not implement
    /// `Debug` (Metal device handles can't be safely printed) and
    /// dumping per-element contents would be useless at this scale (GB).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HybridKvCacheSnapshot")
            .field("full_attn_layers", &self.full_attn_k.len())
            .field("linear_attn_layers", &self.linear_conv.len())
            .field("has_mtp", &self.mtp.is_some())
            .field("total_bytes", &self.total_bytes())
            .finish()
    }
}

/// Deep-copy snapshot of a [`HybridKvCache`] — owns fresh `MlxBuffer`
/// allocations holding byte-equal contents at snapshot time.
///
/// Wedge-3 / ADR-005 iter-216 Phase B.  Used by `HybridPromptCache`
/// (engine_qwen35.rs Phase C) to save post-prefill cache state for replay
/// on the next equivalent prompt.  See [`HybridKvCache::snapshot`] for
/// the deep-copy contract and the DeltaNet ping-pong note.
///
/// **ADR-027 Phase B sub-sub-iter 23a-β (Optional fields)**: full-attn
/// K/V are Optional so iter-34 (sub-sub-iter 23c-β.5) can drop the F32
/// backing in TQ mode without producing zero-byte garbage. iter-23a-β
/// added the type; iter-34 flipped the alloc to actually emit `None` in
/// TQ-active mode for the realized 3.94× per-slot memory savings. The
/// codec at `qwen35_hybrid_persistor.rs` extracts via
/// `.as_ref().expect()` with explicit pinning; v3 codec (iter-36)
/// adds `kv_present: u8` + `tq_present: u8` per-slot flags so the
/// envelope round-trips both Optional K/V AND Optional TQ state.
pub struct HybridKvCacheSnapshot {
    /// One per full-attn layer (e.g. 16 for Qwen3.6 27B): K matrix
    /// bytes. `None` in TQ-only mode (iter-34 alloc-drop production
    /// path); `Some(buf)` on F32 path (legacy `tq_kv_active=false`).
    pub full_attn_k: Vec<Option<MlxBuffer>>,
    /// One per full-attn layer: V matrix bytes. Same Optional
    /// semantics as `full_attn_k`.
    pub full_attn_v: Vec<Option<MlxBuffer>>,
    /// One per full-attn layer: per-seq write cursor at snapshot time.
    pub full_attn_current_len: Vec<Vec<u32>>,
    /// **ADR-027 Phase B iter-35 (sub-iter 23d-α):** one per full-attn
    /// layer — TQ-encoded K/V state at snapshot time. `Some(_)` when
    /// the source slot had `slot.tq.is_some()` (i.e. `tq_kv_active=true`
    /// at construction); `None` for legacy F32-only slots.
    ///
    /// Pairs with [`Self::full_attn_k`]: iter-34 (F32 alloc-drop) made
    /// `full_attn_k`/`full_attn_v` `None` per slot when in TQ mode —
    /// without this TQ snapshot field, restore would leave the new
    /// cache's cursor-visible TQ rows unwritten and decode would produce
    /// garbage (LCP-resume in TQ-only mode would silently break).
    /// iter-35 closes that gap by mirroring TQ state into the snapshot.
    pub full_attn_tq: Vec<Option<TqKvSnapshot>>,
    /// MTP slot snapshot (present only when the source cache had one).
    pub mtp: Option<MtpKvSnapshot>,
    /// One per linear-attn (DeltaNet) layer: active conv-state bytes.
    /// Scratch is intentionally NOT snapshotted — see [`HybridKvCache::snapshot`].
    pub linear_conv: Vec<MlxBuffer>,
    /// One per linear-attn layer: active recurrent state bytes.
    pub linear_recurrent: Vec<MlxBuffer>,
}

/// Slot-local prompt-boundary checkpoint for agentic replay with different
/// generation parameters.
///
/// Full-attention K/V is append-only, so decoding after a prompt does not
/// modify the prompt rows. Rewinding one physical slot therefore needs only
/// its per-layer cursors plus the fixed-size DeltaNet state. Keeping the
/// sequence K/V in place avoids a prompt-length-sized duplicate allocation
/// for every agent slot.
#[derive(Clone)]
pub struct HybridKvSlotAnchor {
    prompt_len: usize,
    lineage: SlotStateLineage,
    graft_len: u32,
    full_attn_current_len: Vec<u32>,
    mtp_current_len: Option<u32>,
    linear_image: Option<LaAnchorImage>,
}

impl HybridKvSlotAnchor {
    /// Physical bytes retained outside the live cache for this checkpoint.
    pub fn total_bytes(&self) -> usize {
        self.linear_image
            .as_ref()
            .map_or(0, LaAnchorImage::total_bytes)
    }

    /// Whether both checkpoints retain the same complete image owner.
    /// Images are one right-sized allocation, never disjoint slice owners.
    pub(crate) fn shares_payload_owner_with(&self, other: &Self) -> bool {
        match (&self.linear_image, &other.linear_image) {
            (Some(left), Some(right)) => left.shares_owner_with(right),
            _ => false,
        }
    }

    pub fn prompt_len(&self) -> usize {
        self.prompt_len
    }

}

/// **ADR-027 Phase B iter-35 (sub-iter 23d-α)** — deep-copy snapshot of
/// one full-attn slot's TQ-encoded K/V buffers (mirrors
/// [`TqFullAttnKvBuffers`]). Owned `MlxBuffer` allocations whose contents
/// byte-equal the source `slot.tq.k_packed`/`k_norms`/`v_packed`/`v_norms`
/// at snapshot time.
///
/// Why deep-copy and NOT Arc::clone: same rationale as the F32
/// snapshot path (see [`HybridKvCacheSnapshot`] doc-comment) — the live
/// cache's TQ buffers continue to be written by subsequent decode
/// steps; aliasing would let the snapshot drift in lockstep, defeating
/// the purpose of capturing pre-decode state.
pub struct TqKvSnapshot {
    /// Byte-packed K indices `[n_seqs, n_kv_heads, max_seq_len, head_dim]` U8.
    pub k_packed: MlxBuffer,
    /// K per-(seq, head, position) F32 norms.
    pub k_norms: MlxBuffer,
    /// Byte-packed V indices, same shape as `k_packed`.
    pub v_packed: MlxBuffer,
    /// V per-(seq, head, position) F32 norms, same shape as `k_norms`.
    pub v_norms: MlxBuffer,
    /// Mirrors [`TqFullAttnKvBuffers::norms_per_pos`] — captured so
    /// restore can validate shape consistency without re-deriving from
    /// `head_dim`.
    pub norms_per_pos: u32,
}

impl TqKvSnapshot {
    /// Total owned bytes — sum of all 4 buffer byte_lens.
    pub fn total_bytes(&self) -> usize {
        self.k_packed.byte_len()
            + self.k_norms.byte_len()
            + self.v_packed.byte_len()
            + self.v_norms.byte_len()
    }
}

/// ADR-027 Phase B iter-18 — full-attention KV byte breakdown.
///
/// Returned by [`HybridKvCache::full_attn_bytes_breakdown`]. Captures
/// per-component byte counts so operators can quantify TQ memory cost
/// vs F32 baseline empirically (and verify the iter-19 F32-drop savings
/// land as projected).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FullAttnKvBytesBreakdown {
    /// Sum of `slot.k.byte_len() + slot.v.byte_len()` across every
    /// full-attn slot (regular + optional MTP). Always non-zero today;
    /// iter-19 will make this zero in TQ mode.
    pub f32_k_v_bytes: usize,
    /// Sum of `slot.tq.k_packed.byte_len() + slot.tq.v_packed.byte_len()`
    /// across every TQ-active slot. Zero when `tq_kv_active=false`.
    pub tq_packed_bytes: usize,
    /// Sum of `slot.tq.k_norms.byte_len() + slot.tq.v_norms.byte_len()`
    /// across every TQ-active slot. Zero when `tq_kv_active=false`.
    pub tq_norms_bytes: usize,
    /// Number of full-attn slots in `full_attn` (does NOT include MTP).
    pub n_full_attn_slots: usize,
    /// `true` iff `mtp_slot` is `Some` (one extra slot's worth of bytes
    /// is in the totals above).
    pub has_mtp_slot: bool,
}

impl FullAttnKvBytesBreakdown {
    /// Total bytes (F32 + TQ packed + TQ norms). Useful for `kv_alloc`
    /// banner reporting + memory budget enforcement.
    pub fn total_bytes(&self) -> usize {
        self.f32_k_v_bytes + self.tq_packed_bytes + self.tq_norms_bytes
    }

    /// Total TQ bytes (packed + norms). Zero when not in TQ mode.
    pub fn tq_total_bytes(&self) -> usize {
        self.tq_packed_bytes + self.tq_norms_bytes
    }

    /// Projected savings ratio (`f32_bytes / tq_bytes`) once iter-19
    /// drops the F32 backing. Returns `None` when `tq_total_bytes() == 0`
    /// (legacy F32-only path; no TQ buffers to compare against).
    pub fn projected_iter19_savings_ratio(&self) -> Option<f64> {
        if self.tq_total_bytes() == 0 {
            return None;
        }
        Some(self.f32_k_v_bytes as f64 / self.tq_total_bytes() as f64)
    }
}

/// MTP slot snapshot — same shape as a `FullAttnKvSlot` snapshot but kept
/// as a dedicated struct so `Option<MtpKvSnapshot>` is explicit rather
/// than overloading `full_attn_k`/`full_attn_v` with a sentinel.
///
/// **ADR-027 Phase B sub-sub-iter 23a-α (Optional fields) + iter-34
/// (alloc-drop)**: K/V are Optional so iter-34 can drop the F32 backing
/// in TQ mode without producing zero-byte garbage. iter-23a-α added the
/// type; iter-34 flipped alloc to actually emit `None`. Producers and
/// consumers always emit/expect `Some` (no behavior change today).
/// `MtpKvSnapshot` itself stays `Option<MtpKvSnapshot>` at the
/// `HybridKvCacheSnapshot.mtp` level — that signals "MTP slot present
/// at all"; the inner `Option<MlxBuffer>` signals "F32 backing present
/// for the MTP slot's K/V".
pub struct MtpKvSnapshot {
    pub k: Option<MlxBuffer>,
    pub v: Option<MlxBuffer>,
    pub current_len: Vec<u32>,
    /// **ADR-027 Phase B iter-35 (sub-iter 23d-α):** MTP slot's TQ
    /// snapshot. Same Optional semantics as `HybridKvCacheSnapshot::full_attn_tq`.
    pub tq: Option<TqKvSnapshot>,
}

impl HybridKvCacheSnapshot {
    /// Total bytes the snapshot owns across all KV / SSM slots.  Useful
    /// for memory accounting + tracing the per-prompt cache footprint.
    pub fn total_bytes(&self) -> usize {
        let mut n = 0usize;
        let tq_bytes = |tq: &TqKvSnapshot| {
            tq.k_packed.byte_len()
                + tq.k_norms.byte_len()
                + tq.v_packed.byte_len()
                + tq.v_norms.byte_len()
        };
        // ADR-027 sub-sub-iter 23a-β: Optional full-attn K/V — sum only Some.
        for k in &self.full_attn_k {
            if let Some(buf) = k {
                n += buf.byte_len();
            }
        }
        for v in &self.full_attn_v {
            if let Some(buf) = v {
                n += buf.byte_len();
            }
        }
        for tq in self.full_attn_tq.iter().flatten() {
            n += tq_bytes(tq);
        }
        if let Some(s) = &self.mtp {
            // ADR-027 sub-sub-iter 23a-α: Optional MTP K/V — sum only Some.
            if let Some(buf) = &s.k {
                n += buf.byte_len();
            }
            if let Some(buf) = &s.v {
                n += buf.byte_len();
            }
            if let Some(tq) = &s.tq {
                n += tq_bytes(tq);
            }
        }
        for c in &self.linear_conv {
            n += c.byte_len();
        }
        for r in &self.linear_recurrent {
            n += r.byte_len();
        }
        n
    }
}

impl crate::serve::kv_persist::lcp_registry::ByteSized for HybridKvCacheSnapshot {
    /// Exact byte count of the snapshot across all KV / SSM slots.
    /// Delegates to `self.total_bytes()` which sums every `MlxBuffer::byte_len()`.
    fn byte_len(&self) -> u64 {
        self.total_bytes() as u64
    }
}

/// Allocate a fresh `MlxBuffer` of the same byte-length / dtype / shape
/// as `src`, and memcpy the source bytes into it.  Used by the snapshot
/// path to produce buffers that DON'T alias the source.
fn deep_copy_buffer(device: &MlxDevice, src: &MlxBuffer) -> Result<MlxBuffer> {
    let byte_len = src.byte_len();
    let dtype = src.dtype();
    let shape = src.shape().to_vec();
    let mut dst = device
        .alloc_buffer(byte_len, dtype, shape)
        .map_err(|e| anyhow!("deep_copy_buffer allocation: {e}"))?;
    let src_bytes = src
        .as_slice::<u8>()
        .map_err(|e| anyhow!("deep_copy_buffer src as_slice: {e}"))?;
    let dst_bytes = dst
        .as_mut_slice::<u8>()
        .map_err(|e| anyhow!("deep_copy_buffer dst as_mut_slice: {e}"))?;
    anyhow::ensure!(
        src_bytes.len() == dst_bytes.len(),
        "deep_copy_buffer byte-length mismatch (src={} dst={})",
        src_bytes.len(),
        dst_bytes.len()
    );
    dst_bytes.copy_from_slice(src_bytes);
    Ok(dst)
}

/// Deep-copy only the first `n_tokens` positions of a rank-4 sequence
/// buffer into a compact allocation whose sequence axis is exactly
/// `n_tokens`.  LCP checkpoints need the valid prefix, not the unused tail
/// of the request-sized cache allocation.
fn deep_copy_buffer_prefix(
    device: &MlxDevice,
    src: &MlxBuffer,
    n_tokens: usize,
    name: &str,
) -> Result<MlxBuffer> {
    let src_shape = src.shape();
    anyhow::ensure!(
        src_shape.len() == 4,
        "deep_copy_buffer_prefix ({name}): shape rank {} != 4",
        src_shape.len()
    );
    anyhow::ensure!(
        n_tokens > 0 && n_tokens <= src_shape[2],
        "deep_copy_buffer_prefix ({name}): n_tokens={n_tokens} outside 1..={}",
        src_shape[2]
    );
    let mut dst_shape = src_shape.to_vec();
    dst_shape[2] = n_tokens;
    let byte_len = dst_shape
        .iter()
        .try_fold(src.dtype().size_of(), |bytes, dim| bytes.checked_mul(*dim))
        .ok_or_else(|| anyhow!("deep_copy_buffer_prefix ({name}): byte length overflow"))?;
    let mut dst = device
        .alloc_buffer(byte_len, src.dtype(), dst_shape)
        .map_err(|e| anyhow!("deep_copy_buffer_prefix ({name}) allocation: {e}"))?;
    let src_bytes = src
        .as_slice::<u8>()
        .map_err(|e| anyhow!("deep_copy_buffer_prefix ({name}) src as_slice: {e}"))?;
    let dst_bytes = dst
        .as_mut_slice::<u8>()
        .map_err(|e| anyhow!("deep_copy_buffer_prefix ({name}) dst as_mut_slice: {e}"))?;
    let n_seqs = src_shape[0];
    let n_kv_heads = src_shape[1];
    let src_max_seq = src_shape[2];
    let head_pos_bytes = src_shape[3] * src.dtype().size_of();
    let copy_bytes = n_tokens * head_pos_bytes;
    let src_head_stride_bytes = src_max_seq * head_pos_bytes;
    let dst_head_stride_bytes = copy_bytes;
    let src_seq_stride_bytes = n_kv_heads * src_head_stride_bytes;
    let dst_seq_stride_bytes = n_kv_heads * dst_head_stride_bytes;
    for seq in 0..n_seqs {
        let src_seq_off = seq * src_seq_stride_bytes;
        let dst_seq_off = seq * dst_seq_stride_bytes;
        for head in 0..n_kv_heads {
            let src_off = src_seq_off + head * src_head_stride_bytes;
            let dst_off = dst_seq_off + head * dst_head_stride_bytes;
            dst_bytes[dst_off..dst_off + copy_bytes]
                .copy_from_slice(&src_bytes[src_off..src_off + copy_bytes]);
        }
    }
    Ok(dst)
}

fn deep_copy_snapshot_sequence_buffer(
    device: &MlxDevice,
    src: &MlxBuffer,
    prefix_tokens: Option<usize>,
    name: &str,
) -> Result<MlxBuffer> {
    match prefix_tokens {
        Some(n_tokens) => deep_copy_buffer_prefix(device, src, n_tokens, name),
        None => deep_copy_buffer(device, src),
    }
}

/// ADR-017 Phase E.a B.5 — partial-position copy of full-attn slot
/// K/V buffers.  Both source and destination have shape
/// `[n_seqs, n_kv_heads, max_seq_len_*, head_dim]` (rank-4, the
/// `FullAttnKvSlot::new` layout) with F32 elements; we copy the first
/// `n_tokens` positions per (seq, head).
///
/// The two buffers may have DIFFERENT `max_seq_len` dimensions; the
/// per-head stride differs accordingly.  All other dimensions
/// (`n_seqs`, `n_kv_heads`, `head_dim`) MUST match.
fn partial_copy_slot(
    src: &MlxBuffer,
    dst: &mut MlxBuffer,
    n_tokens: usize,
    name: &str,
) -> Result<()> {
    let src_shape = src.shape();
    let dst_shape = dst.shape();
    anyhow::ensure!(
        src_shape.len() == 4,
        "partial_copy_slot ({name}): src shape rank {} != 4 (expected \
         [n_seqs, n_kv_heads, max_seq_len, head_dim])",
        src_shape.len()
    );
    anyhow::ensure!(
        dst_shape.len() == 4,
        "partial_copy_slot ({name}): dst shape rank {} != 4 (expected \
         [n_seqs, n_kv_heads, max_seq_len, head_dim])",
        dst_shape.len()
    );
    let src_n_seqs = src_shape[0];
    let src_n_kv = src_shape[1];
    let src_max_seq = src_shape[2];
    let src_d = src_shape[3];
    let dst_n_seqs = dst_shape[0];
    let dst_n_kv = dst_shape[1];
    let dst_max_seq = dst_shape[2];
    let dst_d = dst_shape[3];
    anyhow::ensure!(
        src_n_seqs == dst_n_seqs && src_n_kv == dst_n_kv && src_d == dst_d,
        "partial_copy_slot ({name}): non-seq-dim mismatch — \
         src=[{src_n_seqs}, {src_n_kv}, _, {src_d}] vs \
         dst=[{dst_n_seqs}, {dst_n_kv}, _, {dst_d}]"
    );
    anyhow::ensure!(
        n_tokens <= src_max_seq && n_tokens <= dst_max_seq,
        "partial_copy_slot ({name}): n_tokens={n_tokens} exceeds capacity \
         (src_max_seq={src_max_seq}, dst_max_seq={dst_max_seq})"
    );
    if n_tokens == 0 {
        return Ok(());
    }
    let elem_size = src.dtype().size_of();
    anyhow::ensure!(
        elem_size == dst.dtype().size_of(),
        "partial_copy_slot ({name}): dtype size mismatch"
    );
    // Innermost (head_dim) is contiguous; per-head positions are
    // `head_dim` elements at the same stride for both buffers.
    let head_pos_bytes = src_d * elem_size;
    let copy_bytes = n_tokens * head_pos_bytes;
    // Per-head stride: max_seq_len * head_dim * elem_size.
    let src_head_stride_bytes = src_max_seq * head_pos_bytes;
    let dst_head_stride_bytes = dst_max_seq * head_pos_bytes;
    // Per-seq stride: n_kv_heads * max_seq_len * head_dim * elem_size.
    let src_seq_stride_bytes = src_n_kv * src_head_stride_bytes;
    let dst_seq_stride_bytes = dst_n_kv * dst_head_stride_bytes;

    let src_bytes = src
        .as_slice::<u8>()
        .map_err(|e| anyhow!("partial_copy_slot ({name}) src as_slice: {e}"))?;
    let dst_bytes = dst
        .as_mut_slice::<u8>()
        .map_err(|e| anyhow!("partial_copy_slot ({name}) dst as_mut_slice: {e}"))?;

    for seq in 0..src_n_seqs {
        let src_seq_off = seq * src_seq_stride_bytes;
        let dst_seq_off = seq * dst_seq_stride_bytes;
        for head in 0..src_n_kv {
            let src_off = src_seq_off + head * src_head_stride_bytes;
            let dst_off = dst_seq_off + head * dst_head_stride_bytes;
            dst_bytes[dst_off..dst_off + copy_bytes]
                .copy_from_slice(&src_bytes[src_off..src_off + copy_bytes]);
        }
    }
    Ok(())
}

/// Memcpy bytes from `src` to `dst`.  Both buffers must have equal
/// `byte_len`; mismatches are caller bugs (different cache shapes) and
/// surface as Err.
fn copy_buffer_bytes(src: &MlxBuffer, dst: &mut MlxBuffer) -> Result<()> {
    anyhow::ensure!(
        src.byte_len() == dst.byte_len(),
        "copy_buffer_bytes: byte-length mismatch (src={} dst={})",
        src.byte_len(),
        dst.byte_len()
    );
    let src_bytes = src
        .as_slice::<u8>()
        .map_err(|e| anyhow!("copy_buffer_bytes src as_slice: {e}"))?;
    let dst_bytes = dst
        .as_mut_slice::<u8>()
        .map_err(|e| anyhow!("copy_buffer_bytes dst as_mut_slice: {e}"))?;
    dst_bytes.copy_from_slice(src_bytes);
    Ok(())
}

fn copy_slot_region_out(
    src: &MlxBuffer,
    slot_idx: usize,
    n_seqs: usize,
    name: &str,
) -> Result<Vec<u8>> {
    anyhow::ensure!(n_seqs > 0, "copy_slot_region_out ({name}): n_seqs is zero");
    anyhow::ensure!(
        slot_idx < n_seqs,
        "copy_slot_region_out ({name}): slot {slot_idx} outside n_seqs={n_seqs}"
    );
    let src_bytes = src
        .as_slice::<u8>()
        .with_context(|| format!("copy_slot_region_out ({name}) as_slice"))?;
    anyhow::ensure!(
        src_bytes.len() % n_seqs == 0,
        "copy_slot_region_out ({name}): byte length {} not divisible by n_seqs={n_seqs}",
        src_bytes.len()
    );
    let per_slot = src_bytes.len() / n_seqs;
    let start = slot_idx * per_slot;
    Ok(src_bytes[start..start + per_slot].to_vec())
}

fn copy_slot_region_in(
    src: &[u8],
    dst: &mut MlxBuffer,
    slot_idx: usize,
    n_seqs: usize,
    name: &str,
) -> Result<()> {
    anyhow::ensure!(n_seqs > 0, "copy_slot_region_in ({name}): n_seqs is zero");
    anyhow::ensure!(
        slot_idx < n_seqs,
        "copy_slot_region_in ({name}): slot {slot_idx} outside n_seqs={n_seqs}"
    );
    let dst_bytes = dst
        .as_mut_slice::<u8>()
        .with_context(|| format!("copy_slot_region_in ({name}) as_mut_slice"))?;
    anyhow::ensure!(
        dst_bytes.len() % n_seqs == 0,
        "copy_slot_region_in ({name}): byte length {} not divisible by n_seqs={n_seqs}",
        dst_bytes.len()
    );
    let per_slot = dst_bytes.len() / n_seqs;
    anyhow::ensure!(
        src.len() == per_slot,
        "copy_slot_region_in ({name}): checkpoint bytes {} != destination slot bytes {per_slot}",
        src.len()
    );
    let start = slot_idx * per_slot;
    dst_bytes[start..start + per_slot].copy_from_slice(src);
    Ok(())
}

/// DeltaNet 1D conv kernel width — Qwen3.5 uses 4; kept as a constant here so
/// the conv-state allocation math is explicit. If the config ever varies, the
/// value is the runtime authority (`cfg.linear_conv_kernel_dim`).
pub const DELTA_NET_CONV_K: u32 = 4;

impl HybridKvCache {
    /// Authoritative number of valid full-attention tokens for one physical
    /// agent slot. Bytes at or above this cursor are not observable.
    pub(crate) fn sequence_len_for_slot(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<u32, crate::serve::multi_seq_kv::MultiSeqError> {
        crate::serve::multi_seq_kv::MultiSeqKvCache::seq_len(self, slot)
    }

    fn slot_state_lineage(
        &self, slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<SlotStateLineage> {
        Ok(SlotStateLineage {
            cache: self.lineage_id,
            slot: slot.0,
            generation: self.slot_state_generation(slot)?,
        })
    }

    fn validate_slot_anchor_identity(
        &self, slot: crate::serve::multi_seq_kv::SlotId, anchor: &HybridKvSlotAnchor,
    ) -> Result<()> {
        anyhow::ensure!(
            self.slot_state_lineage(slot)? == anchor.lineage,
            "plan_slot_anchor_restore: slot lineage changed"
        );
        anyhow::ensure!(
            self.graft_len.get(slot.0 as usize) == Some(&anchor.graft_len),
            "plan_slot_anchor_restore: graft identity changed"
        );
        anyhow::ensure!(
            anchor.prompt_len <= self.max_seq_len as usize,
            "plan_slot_anchor_restore: prompt_len={} exceeds max_seq_len={}",
            anchor.prompt_len, self.max_seq_len
        );
        Ok(())
    }

    pub(crate) fn slot_state_generation(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<u64> {
        self.slot_state_generation
            .get(slot.0 as usize)
            .copied()
            .ok_or_else(|| anyhow!("slot state generation missing for slot {}", slot.0))
    }

    fn advance_slot_state_generation(&mut self, slot_idx: usize) {
        self.slot_state_generation[slot_idx] = self.slot_state_generation[slot_idx]
            .checked_add(1)
            .expect("Qwen slot state generation overflow");
    }

    /// Verify that every verifier full-attention layer has committed the same
    /// request-local cursor before the serving driver publishes a resumable
    /// prefill boundary.
    ///
    /// `sequence_len_for_slot` intentionally remains a cheap canonical read
    /// for metrics. Scheduler transaction boundaries need a release-mode
    /// check: a command-buffer or restore defect must not let layer 0 advance
    /// the public token ledger while another verifier layer remains behind.
    /// The optional MTP cache has an independent speculative cursor: ordinary
    /// base prefill does not advance it, and speculative decoding advances it
    /// relative to its own proposal window. It must therefore be snapshotted
    /// and restored, but never compared to the verifier prompt cursor here.
    pub(crate) fn validate_sequence_len_for_slot(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
        expected: usize,
    ) -> Result<()> {
        let slot_idx = slot.0 as usize;
        anyhow::ensure!(
            slot_idx < self.n_seqs as usize,
            "validate_sequence_len_for_slot: slot {} outside n_seqs={}",
            slot.0,
            self.n_seqs
        );
        let expected = u32::try_from(expected)
            .context("validate_sequence_len_for_slot: expected cursor exceeds u32")?;
        anyhow::ensure!(
            !self.full_attn.is_empty(),
            "validate_sequence_len_for_slot: Qwen cache has no full-attention layers"
        );
        for (layer_idx, full) in self.full_attn.iter().enumerate() {
            let actual = full.current_len.get(slot_idx).copied().ok_or_else(|| {
                anyhow!(
                    "validate_sequence_len_for_slot: full_attn[{layer_idx}] cursor missing for slot {}",
                    slot.0
                )
            })?;
            anyhow::ensure!(
                actual == expected,
                "validate_sequence_len_for_slot: full_attn[{layer_idx}] cursor={actual} != expected={expected} for slot {}",
                slot.0
            );
        }
        Ok(())
    }

    /// Verify the target and optional MTP attention cursors at an exact
    /// speculative transaction boundary.
    ///
    /// Ordinary Qwen serving intentionally keeps the MTP cursor independent;
    /// callers must opt into this stronger invariant only after mirroring the
    /// same target batch through `MtpWeights::process_target_batch`.
    pub(crate) fn validate_speculative_cursors_for_slot(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
        expected: usize,
    ) -> Result<()> {
        self.validate_sequence_len_for_slot(slot, expected)?;
        let slot_idx = slot.0 as usize;
        let expected = u32::try_from(expected)
            .context("validate_speculative_cursors_for_slot: expected cursor exceeds u32")?;
        let mtp = self
            .mtp_slot
            .as_ref()
            .context("validate_speculative_cursors_for_slot: MTP slot missing")?;
        let actual = mtp.current_len.get(slot_idx).copied().ok_or_else(|| {
            anyhow!(
                "validate_speculative_cursors_for_slot: MTP cursor missing for slot {}",
                slot.0
            )
        })?;
        anyhow::ensure!(
            actual == expected,
            "validate_speculative_cursors_for_slot: MTP cursor={actual} != expected={expected} for slot {}",
            slot.0
        );
        Ok(())
    }

    /// Capture one slot's prompt boundary without duplicating append-only
    /// full-attention K/V rows. The recurrent payload is one right-sized
    /// shared-storage image, produced through the configured P4b route.
    pub(crate) fn snapshot_slot_anchor(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        prompt_len: usize,
    ) -> Result<HybridKvSlotAnchor> {
        let slot_idx = slot.0 as usize;
        let n_seqs = self.n_seqs as usize;
        anyhow::ensure!(
            slot_idx < n_seqs,
            "snapshot_slot_anchor: slot {} outside n_seqs={}",
            slot.0,
            self.n_seqs
        );
        anyhow::ensure!(
            prompt_len > 0 && prompt_len <= self.max_seq_len as usize,
            "snapshot_slot_anchor: prompt_len={prompt_len} outside 1..={}",
            self.max_seq_len
        );
        let mut full_attn_current_len = Vec::with_capacity(self.full_attn.len());
        for (layer_idx, full) in self.full_attn.iter().enumerate() {
            let cursor = *full.current_len.get(slot_idx).ok_or_else(|| {
                anyhow!("snapshot_slot_anchor: full_attn[{layer_idx}] cursor missing")
            })?;
            anyhow::ensure!(
                cursor as usize == prompt_len,
                "snapshot_slot_anchor: full_attn[{layer_idx}] cursor={cursor} != prompt_len={prompt_len} for slot {}",
                slot.0
            );
            full_attn_current_len.push(cursor);
        }
        let mtp_current_len = self
            .mtp_slot
            .as_ref()
            .map(|mtp| {
                mtp.current_len.get(slot_idx).copied().ok_or_else(|| {
                    anyhow!(
                        "snapshot_slot_anchor: MTP cursor missing for slot {}",
                        slot.0
                    )
                })
            })
            .transpose()?;
        let linear_image = self.snapshot_la_anchor(slot)?;
        Ok(HybridKvSlotAnchor {
            prompt_len,
            lineage: self.slot_state_lineage(slot)?,
            graft_len: self.graft_len[slot_idx],
            full_attn_current_len,
            mtp_current_len,
            linear_image: Some(linear_image),
        })
    }

    /// The checkpoint [`Self::snapshot_slot_anchor`] would have taken at
    /// `prompt_len`, for a forward that ran past that boundary and wrote the
    /// slot's DeltaNet state there into `image` itself (the cue fold). The
    /// full-attention rows below the boundary are in place, as for any
    /// anchor, so the cursors are the boundary's; the MTP cursor is the live
    /// one, which a target-only forward does not move.
    pub(crate) fn slot_anchor_at_boundary(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
        prompt_len: usize,
        image: LaAnchorImage,
    ) -> Result<HybridKvSlotAnchor> {
        let slot_idx = slot.0 as usize;
        anyhow::ensure!(
            slot_idx < self.n_seqs as usize,
            "slot_anchor_at_boundary: slot {} outside n_seqs={}",
            slot.0,
            self.n_seqs
        );
        anyhow::ensure!(
            prompt_len > 0 && prompt_len <= self.max_seq_len as usize,
            "slot_anchor_at_boundary: prompt_len={prompt_len} outside 1..={}",
            self.max_seq_len
        );
        anyhow::ensure!(
            image.layer_count() == self.linear_attn.len()
                && image.total_bytes() == self.slot_anchor_image_bytes()?,
            "slot_anchor_at_boundary: image does not have this cache's layout"
        );
        let boundary = u32::try_from(prompt_len)
            .context("slot_anchor_at_boundary: prompt_len does not fit u32")?;
        for (layer_idx, full) in self.full_attn.iter().enumerate() {
            let cursor = *full.current_len.get(slot_idx).ok_or_else(|| {
                anyhow!("slot_anchor_at_boundary: full_attn[{layer_idx}] cursor missing")
            })?;
            anyhow::ensure!(
                cursor > boundary,
                "slot_anchor_at_boundary: full_attn[{layer_idx}] cursor={cursor} is not past the boundary {prompt_len} for slot {}",
                slot.0
            );
        }
        let mtp_current_len = self
            .mtp_slot
            .as_ref()
            .map(|mtp| {
                mtp.current_len.get(slot_idx).copied().ok_or_else(|| {
                    anyhow!(
                        "slot_anchor_at_boundary: MTP cursor missing for slot {}",
                        slot.0
                    )
                })
            })
            .transpose()?;
        Ok(HybridKvSlotAnchor {
            prompt_len,
            lineage: self.slot_state_lineage(slot)?,
            graft_len: self.graft_len[slot_idx],
            full_attn_current_len: vec![boundary; self.full_attn.len()],
            mtp_current_len,
            linear_image: Some(image),
        })
    }

    /// Preflight every cursor, image extent and destination before restore.
    /// The returned plan owns all bounded views and can be applied once.
    pub(crate) fn plan_slot_anchor_restore(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
        anchor: &HybridKvSlotAnchor,
    ) -> Result<LaAnchorRestorePlan> {
        self.validate_slot_anchor_identity(slot, anchor)?;
        let image = anchor
            .linear_image
            .as_ref()
            .context("plan_slot_anchor_restore: recurrent image missing")?;
        self.plan_anchor_restore(
            slot,
            image,
            &anchor.full_attn_current_len,
            anchor.mtp_current_len,
        )
    }

    /// Apply a fully preflighted slot restore atomically with respect to
    /// observable cursors: bytes complete before any cursor or parity changes.
    pub(crate) fn apply_slot_anchor_restore(&mut self, plan: LaAnchorRestorePlan) -> Result<()> {
        self.apply_anchor_restore(plan)
    }

    /// Allocate the full hybrid cache for a Qwen3.5 (dense or MoE) model.
    ///
    /// Allocates:
    /// - For each full-attention layer in `cfg.layer_types`: two f32 buffers
    ///   of shape `[head_dim, n_kv_heads, max_seq_len, n_seqs]`.
    /// - For each linear-attention layer: conv-state of shape `[K-1, conv_channels, n_seqs]`
    ///   and recurrent state of shape `[D_k, D_v, num_v_heads, n_seqs]`.
    ///
    /// Recurrent semantic state is explicitly zero-initialized at the end of
    /// `new()` via [`Self::reset`]. Full-attention and TQ arenas use the
    /// overwrite contract: their tails are uninitialized and inaccessible
    /// until the per-slot cursor makes a row visible.
    ///
    /// **ADR-015 iter61a (broken-window fix):** the prior implementation
    /// relied on `MTLResourceOptions::StorageModeShared` returning zeroed
    /// pages "on first access" via the OS page-zeroing path.  Empirically
    /// this is NOT guaranteed on macOS / Apple Silicon — a freshly
    /// allocated Metal buffer can contain residual bytes from a recently
    /// freed allocation in the same process / device heap region (the
    /// Metal allocator coalesces and recycles pages within its private
    /// pool before the OS sees the free).  In a cold process this even
    /// surfaces as run-to-run non-determinism: the heap state at the
    /// moment Metal services `newBufferWithLength` differs across cold
    /// invocations.
    ///
    /// Concretely this caused divergent decoded tokens at temperature=0
    /// (greedy) on Qwen3.5/3.6: the DeltaNet `ssm_conv` kernel reads
    /// `conv_state_in` (K-1 history rows) on the very first prefill call
    /// before any decode step has populated it, and the
    /// `gated_delta_net` kernel similarly reads `state_in` (the
    /// recurrent state) on the same first call.  Garbage in those
    /// buffers contaminates the prefill logits, which are argmax'd to
    /// produce the first decoded token — different garbage on each cold
    /// run, different first tokens, different generations.  The
    /// `feedback_no_broken_windows` standing directive applies: fix at
    /// the source rather than relying on undefined initialization.
    ///
    /// # Memory footprint
    ///
    /// The full-attention K/V caches dominate at long context. Example
    /// (Qwen3.5-MoE at max_position_embeddings = 262144, n_seqs = 1):
    /// - Per full-attn layer: 256*2*262144*1*4 = 512 MB × 2 (K+V) = 1 GB
    /// - Total for 10 full-attn layers ≈ 10 GB of KV cache alone.
    ///
    /// `max_seq_len` remains the logical admission limit. Only
    /// `min(max_seq_len, 16384)` FA rows are initially materialized; later
    /// appends grow backing without reducing the configured serving context.
    ///
    /// # Errors
    ///
    /// Returns an error if any buffer allocation fails or if `max_seq_len`
    /// or `n_seqs` is zero.
    pub fn new(
        cfg: &Qwen35Config,
        device: &MlxDevice,
        max_seq_len: u32,
        n_seqs: u32,
    ) -> Result<Self> {
        // ADR-027 Phase B iter-8: legacy constructor delegates to the
        // tq-aware variant with tq_kv_active=false. ALL 71 existing
        // call sites stay unchanged; production TQ-active dispatch
        // routes through `new_with_options` from iter-9 forward.
        Self::new_with_options(cfg, device, max_seq_len, n_seqs, false)
    }

    /// ADR-027 Phase B iter-8 — tq-aware constructor. When
    /// `tq_kv_active = true` each full-attention slot (including the
    /// optional MTP slot) is augmented with a [`TqFullAttnKvBuffers`]
    /// alongside its existing F32 K/V buffers (shadow-cache pattern,
    /// mirrors Gemma's `dense_kvs` + `leg_hb_encoded` co-existence at
    /// `forward_mlx.rs:739+824`).
    ///
    /// In iter-8 the TQ buffers were allocation-only scratch;
    /// the SDPA dispatch + KV-write branches that consume them are
    /// iter-9 scope. iter-11 (post-NRMSE-parity) drops the F32 backing
    /// in TQ mode for the full 3.94× memory savings claim from §1.
    ///
    /// Linear-attn slots are unchanged regardless of `tq_kv_active`
    /// (DeltaNet SSM state is already compressed; per ADR-027 §3
    /// non-goal "TQ on linear-attn DeltaNet state").
    ///
    /// # Errors
    ///
    /// Same preconditions as [`Self::new`] plus any TQ allocation
    /// failure (propagated from [`alloc_tq_full_attn_buffers`]).
    pub fn new_with_options(
        cfg: &Qwen35Config,
        device: &MlxDevice,
        max_seq_len: u32,
        n_seqs: u32,
        tq_kv_active: bool,
    ) -> Result<Self> {
        let mut cache =
            Self::allocate_with_profile(cfg, device, max_seq_len, n_seqs, tq_kv_active, true)?;
        // Full-attention storage is intentionally uninitialized: its cursor
        // is zero and every readable position is overwritten before the
        // cursor advances. Recurrent DeltaNet state remains semantic-zero.
        cache.reset_all_buffers();
        Ok(cache)
    }

    /// Conservative configured payload envelope charged before boot, including
    /// MTP and eventual full FA capacity. Materializing fewer rows must not
    /// shrink the live-RAM allowance for full-context snapshots and anchors.
    pub(crate) fn initial_cache_payload_bytes(
        cfg: &Qwen35Config,
        max_seq_len: u32,
        n_seqs: u32,
        tq_kv_active: bool,
    ) -> Result<u64> {
        let plan = HybridCacheAllocationPlan::new(
            cfg, max_seq_len, n_seqs, tq_kv_active, true,
        )?;
        u64::try_from(plan.total_bytes).context("boot KV payload exceeds u64")
    }

    fn allocate_with_profile(
        cfg: &Qwen35Config,
        device: &MlxDevice,
        max_seq_len: u32,
        n_seqs: u32,
        tq_kv_active: bool,
        include_mtp: bool,
    ) -> Result<Self> {
        let fa_backing_rows = demand_backing::initial_rows(max_seq_len);
        let plan = HybridCacheAllocationPlan::new(
            cfg, fa_backing_rows, n_seqs, tq_kv_active, include_mtp,
        )?;
        let allocated = plan.allocate_with(|root| root.allocate(device))?;
        let conv_channels = plan.conv_channels;
        let mut full_attn = Vec::new();
        let mut linear_attn = Vec::new();
        let mut per_layer_slot = Vec::with_capacity(cfg.layer_types.len());
        let mut mtp_slot = None;
        for (slot_plan, roots) in plan.slots.iter().zip(allocated) {
            match slot_plan.slot {
                LayerSlot::Full(_) => {
                    let slot =
                        full_attn_slot_from_roots(roots, n_seqs, tq_kv_active, slot_plan.norms);
                    if slot_plan.mtp {
                        mtp_slot = Some(slot);
                    } else {
                        per_layer_slot.push(slot_plan.slot);
                        full_attn.push(slot);
                    }
                }
                LayerSlot::Linear(_) => {
                    per_layer_slot.push(slot_plan.slot);
                    linear_attn.push(linear_attn_slot_from_roots(roots, n_seqs));
                }
            }
        }

        Ok(HybridKvCache {
            lineage_id: NEXT_CACHE_LINEAGE.fetch_add(1, Ordering::Relaxed),
            full_attn,
            mtp_slot,
            linear_attn,
            max_seq_len,
            n_seqs,
            conv_channels,
            per_layer_slot,
            tq_kv_active,
            device: device.clone(),
            la_restore_route: LaRestoreRoute::Host,
            la_restore_registry: None,
            la_capture_active_tokens: None,
            graft_len: vec![0; n_seqs as usize],
            slot_state_generation: vec![0; n_seqs as usize],
            fa_backing_rows,
            fa_allocation_charge: plan.total_bytes,
            fa_allocation_budget: None,
            fa_producer_device: None,
        })
    }

    /// Reset semantic state without touching unread full-attention pages.
    ///
    /// Full K/V is observable below `current_len`; reset lowers cursors but
    /// does not clear initialized high waters or write unread FA tails.
    /// Demand growth preserves those initialized rows at their real stride.
    /// DeltaNet recurrent/conv state is semantic input, so [`Self::reset`]
    /// still zeros those comparatively small buffers.
    ///
    /// `pub(crate)` because the qwen35 `--benchmark` 5-iter loop in
    /// `src/serve/mod.rs::cmd_generate_qwen35` calls this between
    /// iterations to re-establish the exact byte-state a freshly
    /// constructed cache would have, without paying the allocator cost
    /// of full reallocation each iter.
    pub(crate) fn reset_all_buffers(&mut self) {
        self.reset();
    }

    /// Translate a model layer index (0..num_hidden_layers) to the matching
    /// slot in this cache.
    pub fn slot_index_for_layer(&self, layer_idx: u32) -> Option<LayerSlot> {
        self.per_layer_slot.get(layer_idx as usize).copied()
    }

    /// ADR-027 Phase B iter-18 — full-attention KV memory breakdown.
    ///
    /// Sums byte counts across every full-attn slot (regular + optional
    /// MTP) split into:
    /// - F32 K/V backing buffers (legacy + shadow-cache mode)
    /// - TQ packed indices (U8, present iff `tq_kv_active=true`)
    /// - TQ per-position norms (F32, present iff `tq_kv_active=true`)
    ///
    /// **Operator-driven mantra**: "TQ for all models we support, as well
    /// or better than peers." Peer KV-quant systems (KIVI, vLLM) ship
    /// 3-4× memory savings vs F32. Iter-15 wired the TQ chain alongside
    /// F32 (shadow cache) so output matches F32 byte-identically; iter-19
    /// will drop the F32 backing in TQ mode for the full 3.94× savings
    /// at qwen36 8K shape (33.55 MB F32 → 8.52 MB TQ per slot).
    ///
    /// This method gives operators the empirical numbers to size that
    /// gap before iter-19 lands. Tests pin the breakdown at qwen36 8K
    /// AND 32K shapes so any silent allocator drift surfaces immediately.
    pub fn full_attn_bytes_breakdown(&self) -> FullAttnKvBytesBreakdown {
        let mut f32_k_v_bytes: usize = 0;
        let mut tq_packed_bytes: usize = 0;
        let mut tq_norms_bytes: usize = 0;
        for slot in &self.full_attn {
            // iter-29 (sub-sub-iter 23c-α) + iter-34 (sub-sub-iter
            // 23c-β.5): None means TQ-only mode (iter-34 alloc-drop
            // production path); contributes 0 F32 bytes — exactly the
            // load-bearing 3.94× memory savings the iter-34 regression-pin
            // test `full_attn_bytes_breakdown_tq_on_drops_f32_at_qwen36_32k`
            // checks (340 MiB total at 32K vs 1.34 GB F32-only baseline).
            if let Some(buf) = slot.k.as_ref() {
                f32_k_v_bytes += buf.byte_len();
            }
            if let Some(buf) = slot.v.as_ref() {
                f32_k_v_bytes += buf.byte_len();
            }
            if let Some(tq) = &slot.tq {
                tq_packed_bytes += tq.k_packed.byte_len() + tq.v_packed.byte_len();
                tq_norms_bytes += tq.k_norms.byte_len() + tq.v_norms.byte_len();
            }
        }
        if let Some(slot) = self.mtp_slot.as_ref() {
            if let Some(buf) = slot.k.as_ref() {
                f32_k_v_bytes += buf.byte_len();
            }
            if let Some(buf) = slot.v.as_ref() {
                f32_k_v_bytes += buf.byte_len();
            }
            if let Some(tq) = &slot.tq {
                tq_packed_bytes += tq.k_packed.byte_len() + tq.v_packed.byte_len();
                tq_norms_bytes += tq.k_norms.byte_len() + tq.v_norms.byte_len();
            }
        }
        FullAttnKvBytesBreakdown {
            f32_k_v_bytes,
            tq_packed_bytes,
            tq_norms_bytes,
            n_full_attn_slots: self.full_attn.len(),
            has_mtp_slot: self.mtp_slot.is_some(),
        }
    }

    /// Reset all per-seq write cursors and zero out the recurrent/conv state.
    /// Does NOT zero the K/V buffers (callers overwrite them on subsequent
    /// tokens).
    /// Truncate every full-attention slot's `current_len[0]` to
    /// `new_len`. Independently from the MTP slot (see
    /// [`HybridKvCache::truncate_mtp_to`]) because the two slot families
    /// have different base offsets: full-attn slots get populated during
    /// prefill (`current_len` starts at `prompt_len`), but MTP slot
    /// starts empty at decode (`current_len = 0`).
    ///
    /// **Use case (ADR-034 K=N speculative, partial reject)**: after a
    /// batched verifier forward has written `spec_k + 1` positions but
    /// only `accepted + 1` of them are valid (the rest were drafted
    /// off-path tokens that the target rejected), this method rolls
    /// each full-attn slot back so next iter's forward writes start at
    /// the correct slot index. Without rollback the next iter's writes
    /// append AFTER the stale entries, leaving duplicate rope-positions
    /// in the slot — attention double-counts those positions and quality
    /// degrades (the "the the the…" / "** ** **" attractor bug at K=N
    /// chain).
    ///
    /// Targets only `full_attn` slots. Linear-attention DeltaNet state
    /// is invariant under this call (its recurrent / conv-state buffers
    /// don't carry a per-token cursor).
    pub fn truncate_full_attn_to(&mut self, new_len: u32) {
        for slot in self.full_attn.iter_mut() {
            for c in slot.current_len.iter_mut() {
                if *c > new_len {
                    *c = new_len;
                }
            }
        }
    }

    /// Truncate the optional MTP slot's `current_len[0]` to `new_len`.
    /// Counterpart to [`HybridKvCache::truncate_full_attn_to`] for the
    /// MTP-draft slot in K=N speculative decoding.
    pub fn truncate_mtp_to(&mut self, new_len: u32) {
        if let Some(slot) = self.mtp_slot.as_mut() {
            for c in slot.current_len.iter_mut() {
                if *c > new_len {
                    *c = new_len;
                }
            }
        }
    }

    /// ADR-040 Phase B4d (2026-05-30) — per-slot variant of
    /// [`Self::truncate_full_attn_to`].  Decrements only
    /// `current_len[slot.0]` on every full-attn slot; sibling slots'
    /// cursors are byte-untouched.  Bounds-first per A2b iter-1.5
    /// cfa-finding-F5: returns `Err` BEFORE any cursor mutation if
    /// `slot.0 >= n_seqs` (read from the canonical
    /// `current_len.len()` shape on the first full-attn slot — same
    /// invariant `seq_len(slot)` enforces).
    ///
    /// **Use case (ADR-040 Phase B4d spec-decode at SlotId(N>0))**:
    /// the K=N partial-reject path in [`super::spec_decode::SpecDecode::run_prompt`]
    /// rolls back the active slot's `current_len[slot.0]` after a
    /// batched verify wrote `spec_k + 1` positions but only
    /// `accepted + 1` were valid.  Sibling slots in other in-flight
    /// requests under the SlotAware scheduler (Phase C2c/C2d) must
    /// not have their cursors touched by this rollback.
    ///
    /// # Errors
    /// - `slot.0 >= n_seqs` (where `n_seqs` is the configured n_seqs
    ///   axis on the cache): returns `Err` with a clear "ADR-040
    ///   Phase B4d per-slot truncate contract" diagnostic.
    pub fn truncate_full_attn_to_for_slot(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        new_len: u32,
    ) -> Result<()> {
        // Bounds-FIRST per A2b iter-1.5 cfa-finding-F5.  The canonical
        // `n_seqs` for the cursor axis is the length of
        // `current_len` on the first full-attn slot.  An empty
        // `full_attn` Vec also fails (the spec-decode path requires
        // at least one full-attn slot via the prefill contract).
        let n_seqs = self
            .full_attn
            .first()
            .map(|s| s.current_len.len() as u32)
            .ok_or_else(|| {
                anyhow!(
                    "HybridKvCache::truncate_full_attn_to_for_slot({:?}, new_len={}): \
                     ADR-040 Phase B4d per-slot truncate contract — empty full_attn slot vec",
                    slot,
                    new_len,
                )
            })?;
        if slot.0 >= n_seqs {
            return Err(anyhow!(
                "HybridKvCache::truncate_full_attn_to_for_slot({:?}, new_len={}): \
                 ADR-040 Phase B4d per-slot truncate contract — slot {} >= n_seqs {}",
                slot,
                new_len,
                slot.0,
                n_seqs,
            ));
        }
        // ADR-059: the graft region is immutable reserved state — a
        // truncate may lower the cursor to the region boundary but never
        // into it. Ungrafted slots have floor 0 (behavior unchanged).
        let graft_floor = self.graft_len.get(slot.0 as usize).copied().unwrap_or(0);
        let new_len = new_len.max(graft_floor);
        for slot_data in self.full_attn.iter_mut() {
            // Defensive shape guard: if a sibling layer disagrees with
            // the canonical n_seqs it's a multi-layer invariant
            // violation; treat as the bounds-check above already
            // would have caught.
            if let Some(cur) = slot_data.current_len.get_mut(slot.0 as usize) {
                if *cur > new_len {
                    *cur = new_len;
                }
            }
        }
        Ok(())
    }

    /// ADR-059 — graft region length for one physical slot (`0` =
    /// ungrafted). The region occupies cache positions `0..len` of every
    /// full-attention layer and is never truncated, compacted, or served
    /// as conversational history.
    ///
    /// Staged primitive per the `multi_seq_kv.rs` iter-1 pattern: tested
    /// here, glued into the live serve path by the `--kv-graft` engine
    /// wiring increment.
    pub fn graft_region_for_slot(&self, slot: crate::serve::multi_seq_kv::SlotId) -> Result<u32> {
        let slot_idx = slot.0 as usize;
        anyhow::ensure!(
            slot_idx < self.n_seqs as usize,
            "graft_region_for_slot: slot {} outside n_seqs={}",
            slot.0,
            self.n_seqs
        );
        Ok(self.graft_len[slot_idx])
    }

    /// ADR-059 — splice a graft bank into one physical slot's
    /// full-attention caches as fabricated history at positions
    /// `0..n_slots` (the `full_attn_kv` site). Returns the graft length:
    /// the position offset every subsequent write/read for this slot must
    /// apply (engine-side wiring; this method owns the cache bytes, the
    /// cursors, and the region tag only).
    ///
    /// Contract (fail-closed, no fallbacks):
    /// - `bank.hook_point` must be `full_attn_kv` (bind validated the
    ///   site against the model; re-asserted here).
    /// - A zero-slot canary bank is a no-op returning `0` — the plumbing
    ///   canary for the bit-exact no-op gate.
    /// - The slot must be fresh (every full-attn cursor 0) and ungrafted.
    ///   Changing or re-applying a graft mid-session requires dropping
    ///   the slot first: existing KV state retains steering effects
    ///   (ADR-059 reset semantics).
    /// - The bank must cover EVERY full-attention layer (validated at
    ///   bind; re-asserted so a splice can never create per-layer cursor
    ///   divergence — cursors are homogeneous across full-attn slots by
    ///   production invariant).
    /// - Substrate dispatch: an F32 control path (`tq_kv_active=false`)
    ///   writes the bank rows directly into the F32 K/V backing; a
    ///   TQ-active production cache ENCODES the bank rows through the
    ///   same hadamard-quantize kernel prefill uses
    ///   ([`Self::splice_graft_tq_rows`]) so graft rows and prefill rows
    ///   are quantized identically in this process — never a silent F32
    ///   fallback on a TQ cache (the `glp.mode` discipline applied to
    ///   cache media).
    /// - The MTP drafter slot is deliberately NOT spliced: speculative
    ///   proposals are verified against the (grafted) target logits, so
    ///   an ungrafted drafter affects proposal quality only, never
    ///   accepted output.
    ///
    /// Staged primitive per the `multi_seq_kv.rs` iter-1 pattern: tested
    /// here, glued into the live serve path by the `--kv-graft` engine
    /// wiring increment.
    pub fn splice_graft_for_slot(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        bank: &crate::inference::graft::GraftBank,
    ) -> Result<u32> {
        use crate::inference::graft::GraftHookPoint;
        let slot_idx = slot.0 as usize;
        anyhow::ensure!(
            slot_idx < self.n_seqs as usize,
            "splice_graft_for_slot: slot {} outside n_seqs={}",
            slot.0,
            self.n_seqs
        );
        anyhow::ensure!(
            bank.hook_point == GraftHookPoint::FullAttnKv,
            "splice_graft_for_slot: site {:?} is not implemented",
            bank.hook_point.as_str()
        );
        let n_slots = bank.n_slots;
        if n_slots == 0 {
            return Ok(0);
        }
        anyhow::ensure!(
            self.graft_len[slot_idx] == 0,
            "splice_graft_for_slot: slot {} already carries a graft; drop the \
             slot before re-splicing (ADR-059 reset semantics)",
            slot.0
        );
        anyhow::ensure!(
            n_slots <= self.max_seq_len,
            "splice_graft_for_slot: n_slots={n_slots} exceeds max_seq_len={}",
            self.max_seq_len
        );
        for (rank, full) in self.full_attn.iter().enumerate() {
            anyhow::ensure!(
                full.current_len[slot_idx] == 0,
                "splice_graft_for_slot: full_attn[{rank}] cursor for slot {} is {} \
                 (not fresh); a graft occupies positions 0..{n_slots}",
                slot.0,
                full.current_len[slot_idx]
            );
        }
        self.ensure_fa_backing(n_slots as usize)?;
        if self.tq_kv_active {
            self.splice_graft_tq_rows(slot, bank, n_slots)?;
        } else {
            let n_seqs_us = self.n_seqs as usize;
            let max_len_us = self.full_attn_capacity() as usize;
            for (graph_layer, slot_of) in self.per_layer_slot.iter().enumerate() {
                let LayerSlot::Full(rank) = slot_of else {
                    continue;
                };
                let layer_kv = bank.layers.get(&(graph_layer as u32)).ok_or_else(|| {
                    anyhow!(
                        "splice_graft_for_slot: bank does not cover full-attention \
                         layer {graph_layer} (complete site coverage required; the \
                         bind should have rejected this bank)"
                    )
                })?;
                let full = &mut self.full_attn[*rank as usize];
                let k = full.k.as_mut().ok_or_else(|| {
                    anyhow!(
                        "splice_graft_for_slot: layer {graph_layer} K buffer missing \
                         on an F32 control-path cache (tq_kv_active=false requires \
                         the F32 backing)"
                    )
                })?;
                splice_rows_into_buffer(
                    k,
                    &layer_kv.k,
                    slot_idx,
                    n_slots,
                    bank.n_kv_heads,
                    bank.head_dim,
                    max_len_us,
                    n_seqs_us,
                    graph_layer,
                    "K",
                )?;
                let v = full.v.as_mut().ok_or_else(|| {
                    anyhow!(
                        "splice_graft_for_slot: layer {graph_layer} V buffer missing \
                         on an F32 control-path cache (tq_kv_active=false requires \
                         the F32 backing)"
                    )
                })?;
                splice_rows_into_buffer(
                    v,
                    &layer_kv.v,
                    slot_idx,
                    n_slots,
                    bank.n_kv_heads,
                    bank.head_dim,
                    max_len_us,
                    n_seqs_us,
                    graph_layer,
                    "V",
                )?;
                full.commit_written_rows(slot_idx, n_slots);
            }
        }
        self.graft_len[slot_idx] = n_slots;
        self.advance_slot_state_generation(slot_idx);
        Ok(n_slots)
    }

    /// ADR-059 TQ substrate — encode a graft bank's F32 rows into one
    /// slot's TQ packed/norm buffers through the production encoder
    /// (`encode_seq_tokens_to_tq_for_slot` →
    /// `dispatch_hadamard_quantize_kv_hb_seq`): the identical codebook-bits
    /// resolution, norm scheme, and kernel prefill uses, so graft rows and
    /// prefill rows quantize identically in this process. The bank's
    /// position-major `[n_slots, n_kv_heads, head_dim]` rows are the same
    /// token-major layout the encoder consumes; rows are uploaded once and
    /// encoded at `write_pos_start = 0` (the graft occupies positions
    /// `0..n_slots`).
    ///
    /// The encoder + registry are splice-local: the hadamard kernel is
    /// base-registered, and a cold admission (the only splice site) is
    /// about to run a full prefill that dwarfs one pipeline compile.
    fn splice_graft_tq_rows(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        bank: &crate::inference::graft::GraftBank,
        n_slots: u32,
    ) -> Result<()> {
        let slot_idx = slot.0 as usize;
        anyhow::ensure!(
            bank.head_dim == 256 || bank.head_dim == 512,
            "splice_graft_for_slot: TQ-active graft requires head_dim 256 or 512 \
             (got {}); the hadamard quantize kernel encodes no other dim — use \
             the F32 control path (HF2Q_TQ_KV=0) for this fixture",
            bank.head_dim
        );
        // Codebook bits: the same env resolution as the production write
        // path (`write_kv_with_optional_tq_encode`) — graft rows must
        // quantize under the SAME codebook as this process's prefill rows.
        let codebook_bits = crate::debug::INVESTIGATION_ENV.tq_codebook_bits;
        let cb_bits = if matches!(codebook_bits, 5 | 6 | 8) {
            codebook_bits
        } else {
            8
        };
        let heads = bank.n_kv_heads as u32;
        let head_dim = bank.head_dim as u32;
        let rows = n_slots as usize * heads as usize * head_dim as usize;
        let mut registry = mlx_native::KernelRegistry::new();
        let mut encoder = self
            .device
            .command_encoder()
            .map(crate::inference::native_observation::encoder)
            .context("graft TQ splice: command encoder")?;
        for (graph_layer, slot_of) in self.per_layer_slot.iter().enumerate() {
            let LayerSlot::Full(rank) = slot_of else {
                continue;
            };
            let layer_kv = bank.layers.get(&(graph_layer as u32)).ok_or_else(|| {
                anyhow!(
                    "splice_graft_for_slot: bank does not cover full-attention \
                     layer {graph_layer} (complete site coverage required; the \
                     bind should have rejected this bank)"
                )
            })?;
            anyhow::ensure!(
                layer_kv.k.len() == rows && layer_kv.v.len() == rows,
                "splice_graft_for_slot: layer {graph_layer} bank row count mismatch \
                 (k={}, v={}, expected {rows})",
                layer_kv.k.len(),
                layer_kv.v.len()
            );
            let upload = |values: &[f32], label: &'static str| -> Result<mlx_native::MlxBuffer> {
                let mut buf = self
                    .device
                    .alloc_buffer(
                        rows * std::mem::size_of::<f32>(),
                        mlx_native::DType::F32,
                        vec![n_slots as usize, heads as usize, head_dim as usize],
                    )
                    .with_context(|| {
                        format!("graft TQ splice {label} upload (layer {graph_layer})")
                    })?;
                buf.as_mut_slice::<f32>()
                    .with_context(|| format!("graft TQ splice {label} upload mapping"))?
                    .copy_from_slice(values);
                Ok(buf)
            };
            let k_buf = upload(&layer_kv.k, "K")?;
            let v_buf = upload(&layer_kv.v, "V")?;
            let full = &mut self.full_attn[*rank as usize];
            anyhow::ensure!(
                full.tq.is_some(),
                "splice_graft_for_slot: layer {graph_layer} TQ buffers missing on a \
                 tq_kv_active cache (allocation invariant violated)"
            );
            full.encode_seq_tokens_to_tq_for_slot(
                &k_buf,
                true,
                n_slots,
                heads,
                head_dim,
                self.fa_backing_rows,
                0,
                0,
                false,
                1.0,
                cb_bits,
                slot,
                &mut encoder,
                &mut registry,
                &self.device,
            )
            .with_context(|| format!("graft TQ encode K (layer {graph_layer})"))?;
            full.encode_seq_tokens_to_tq_for_slot(
                &v_buf,
                false,
                n_slots,
                heads,
                head_dim,
                self.fa_backing_rows,
                0,
                0,
                false,
                1.0,
                cb_bits,
                slot,
                &mut encoder,
                &mut registry,
                &self.device,
            )
            .with_context(|| format!("graft TQ encode V (layer {graph_layer})"))?;
            full.commit_written_rows(slot_idx, n_slots);
        }
        encoder
            .commit_and_wait()
            .context("graft TQ splice: commit and wait")?;
        Ok(())
    }

    /// ADR-059 gate-7 derivation support — extract positions `0..n_slots`
    /// of every full-attention layer's F32 K/V for one slot as graft-bank
    /// rows (position-major `[n_slots, n_kv_heads, head_dim]`, the bank
    /// container layout). This is the self-donor primitive: a bank derived
    /// from the model's OWN prefill of a donor prompt — phantom-kv's v1
    /// `prefill_kv` arm through hf2q's own stack, so the bank is produced
    /// by the same kernels (RoPE, layout) that will read it back.
    ///
    /// Contract (fail-closed):
    /// - F32 control path only (`tq_kv_active=false` — derivation runs
    ///   with `HF2Q_TQ_KV=0`); a TQ-active cache refuses by name.
    /// - The slot must be clean (`graft_len == 0`) — never derive from a
    ///   grafted cache.
    /// - Every full-attention cursor must cover `n_slots` (the donor
    ///   prefill was at least that long).
    /// - Returns `(graph_layer, k_rows, v_rows)` per covered layer, in
    ///   graph-layer order — exactly the layers a complete-coverage bank
    ///   must carry.
    pub fn extract_full_attn_rows_for_graft(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
        n_slots: u32,
    ) -> Result<Vec<(u32, Vec<f32>, Vec<f32>)>> {
        let slot_idx = slot.0 as usize;
        anyhow::ensure!(
            slot_idx < self.n_seqs as usize,
            "extract_full_attn_rows_for_graft: slot {} outside n_seqs={}",
            slot.0,
            self.n_seqs
        );
        anyhow::ensure!(
            n_slots > 0,
            "extract_full_attn_rows_for_graft: n_slots must be > 0"
        );
        anyhow::ensure!(
            !self.tq_kv_active,
            "extract_full_attn_rows_for_graft: TQ-active caches refuse derivation \
             (run the donor prefill on the F32 control path, HF2Q_TQ_KV=0)"
        );
        anyhow::ensure!(
            self.graft_len[slot_idx] == 0,
            "extract_full_attn_rows_for_graft: slot {} carries a graft; never derive \
             from a grafted cache",
            slot.0
        );
        let shape = self
            .full_attn
            .first()
            .and_then(|full| full.k.as_ref())
            .map(|k| k.shape().to_vec())
            .ok_or_else(|| {
                anyhow!(
                    "extract_full_attn_rows_for_graft: no F32 K backing on the first \
                     full-attention layer (F32 control path required)"
                )
            })?;
        anyhow::ensure!(
            shape.len() == 4,
            "extract_full_attn_rows_for_graft: unexpected K buffer rank {:?}",
            shape
        );
        let heads = shape[1];
        let max_len = shape[2];
        let head_dim = shape[3];
        anyhow::ensure!(
            (heads as u64) * (head_dim as u64) > 0,
            "extract_full_attn_rows_for_graft: degenerate head geometry"
        );

        let mut out = Vec::new();
        for (graph_layer, slot_of) in self.per_layer_slot.iter().enumerate() {
            let LayerSlot::Full(rank) = slot_of else {
                continue;
            };
            let full = &self.full_attn[*rank as usize];
            anyhow::ensure!(
                full.current_len[slot_idx] >= n_slots,
                "extract_full_attn_rows_for_graft: layer {graph_layer} cursor {} does \
                 not cover n_slots={n_slots}; the donor prefill was too short",
                full.current_len[slot_idx]
            );
            let extract = |buf: &MlxBuffer, side: &'static str| -> Result<Vec<f32>> {
                let src = buf.as_slice::<f32>().with_context(|| {
                    format!(
                        "extract_full_attn_rows_for_graft: {side} readback (layer {graph_layer})"
                    )
                })?;
                let mut rows = vec![0f32; n_slots as usize * heads * head_dim];
                for position in 0..n_slots as usize {
                    for head in 0..heads {
                        // Cache layout [n_seqs, heads, max_seq_len,
                        // head_dim]; bank layout [n_slots, heads,
                        // head_dim] (position-major).
                        let src_base = ((slot_idx * heads + head) * max_len + position) * head_dim;
                        let dst_base = (position * heads + head) * head_dim;
                        rows[dst_base..dst_base + head_dim]
                            .copy_from_slice(&src[src_base..src_base + head_dim]);
                    }
                }
                Ok(rows)
            };
            let k = full.k.as_ref().ok_or_else(|| {
                anyhow!(
                    "extract_full_attn_rows_for_graft: layer {graph_layer} K backing \
                     missing (F32 control path required)"
                )
            })?;
            let v = full.v.as_ref().ok_or_else(|| {
                anyhow!(
                    "extract_full_attn_rows_for_graft: layer {graph_layer} V backing \
                     missing (F32 control path required)"
                )
            })?;
            out.push((graph_layer as u32, extract(k, "K")?, extract(v, "V")?));
        }
        anyhow::ensure!(
            !out.is_empty(),
            "extract_full_attn_rows_for_graft: cache has no full-attention layers"
        );
        Ok(out)
    }

    /// ADR-059 — re-establish the graft region tag on a cache whose graft
    /// rows arrived via snapshot restore instead of a live splice (the
    /// capacity-growth path allocates a fresh cache — tag zeroed — and
    /// `restore_partial` brings the rows but not the tag). The rows must
    /// already be present: every full-attn cursor must cover `n_slots`.
    /// Never writes bytes; refuses a double mark.
    pub fn mark_graft_region_for_slot(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        n_slots: u32,
    ) -> Result<()> {
        let slot_idx = slot.0 as usize;
        anyhow::ensure!(
            slot_idx < self.n_seqs as usize,
            "mark_graft_region_for_slot: slot {} outside n_seqs={}",
            slot.0,
            self.n_seqs
        );
        anyhow::ensure!(
            n_slots > 0,
            "mark_graft_region_for_slot: n_slots must be > 0"
        );
        anyhow::ensure!(
            self.graft_len[slot_idx] == 0,
            "mark_graft_region_for_slot: slot {} already carries a graft region",
            slot.0
        );
        for (rank, full) in self.full_attn.iter().enumerate() {
            anyhow::ensure!(
                full.current_len[slot_idx] >= n_slots,
                "mark_graft_region_for_slot: full_attn[{rank}] cursor {} for slot {} \
                 does not cover the restored graft region ({n_slots}) — the snapshot \
                 restore must precede the mark",
                full.current_len[slot_idx],
                slot.0
            );
        }
        self.graft_len[slot_idx] = n_slots;
        Ok(())
    }

    /// ADR-040 Phase B4d (2026-05-30) — per-slot variant of
    /// [`Self::truncate_mtp_to`].  Decrements only the MTP slot's
    /// `current_len[slot.0]`; sibling slots' MTP cursors are
    /// byte-untouched.  Bounds-first per A2b iter-1.5 cfa-finding-F5.
    /// No-op if `self.mtp_slot.is_none()` (the model lacks MTP).
    ///
    /// # Errors
    /// - `slot.0 >= n_seqs` on the MTP slot's `current_len` axis:
    ///   returns `Err` with a clear "ADR-040 Phase B4d per-slot
    ///   truncate contract" diagnostic.
    pub fn truncate_mtp_to_for_slot(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        new_len: u32,
    ) -> Result<()> {
        let Some(mtp) = self.mtp_slot.as_mut() else {
            return Ok(());
        };
        let n_seqs = mtp.current_len.len() as u32;
        if slot.0 >= n_seqs {
            return Err(anyhow!(
                "HybridKvCache::truncate_mtp_to_for_slot({:?}, new_len={}): \
                 ADR-040 Phase B4d per-slot truncate contract — slot {} >= n_seqs {}",
                slot,
                new_len,
                slot.0,
                n_seqs,
            ));
        }
        if let Some(cur) = mtp.current_len.get_mut(slot.0 as usize) {
            if *cur > new_len {
                *cur = new_len;
            }
        }
        Ok(())
    }

    /// ADR-034 task #90 Step 2 (2026-05-21) — lazily allocate the
    /// per-position capture buffer on every linear-attention slot for
    /// K=N speculative decoding. Idempotent: re-calling with the SAME
    /// `n_tokens_max` is a no-op; re-calling with a LARGER value
    /// reallocates (re-allocations clear the existing capture content).
    ///
    /// Caller MUST invoke this once before entering a K=N spec-decode
    /// loop with `n_tokens_max = MAX_SPEC_DEPTH + 1`. After this returns
    /// Ok, every `linear_attn[i].capture_states` is `Some(buf)` with
    /// shape `[D_k, D_v, num_v_heads, n_tokens_max, n_seqs]` F32
    /// (matching the mlx-native `dispatch_gated_delta_net_decode_with_capture`
    /// kernel's buffer 9 contract — see project_adr034_task90_gdn_kernel_shipped).
    ///
    /// On partial-reject of K drafts, [`Self::rollback_la_to`] copies
    /// `capture_states[..., accepted_idx, ...]` → `recurrent` (active).
    ///
    /// # Errors
    /// Returns `Err` when buffer alloc fails (OOM).
    pub fn ensure_la_capture(
        &mut self,
        cfg: &Qwen35Config,
        device: &MlxDevice,
        n_tokens_max: u32,
    ) -> Result<()> {
        let n_seqs = self.n_seqs;
        let slots = &mut self.linear_attn;
        ensure_capture_with(&mut self.la_capture_active_tokens, n_tokens_max, || {
            // Snapshot full backing extents before any new root allocation.
            // Positive requests are already inactive if metadata/planning fails.
            let mut existing = Vec::new();
            existing
                .try_reserve_exact(slots.len())
                .context("capture metadata reservation failed")?;
            for slot in slots.iter() {
                existing.push([
                    slot.capture_states
                        .as_ref()
                        .map(ExistingCapture::from_buffer)
                        .transpose()?,
                    slot.conv_capture_states
                        .as_ref()
                        .map(ExistingCapture::from_buffer)
                        .transpose()?,
                ]);
            }
            let plan = CaptureAllocationPlan::new(cfg, n_seqs, n_tokens_max, &existing)?;
            plan.apply_with(
                |root| root.allocate(device),
                |index, role, buffer| {
                    let slot = &mut slots[index];
                    match role {
                        CaptureRole::Recurrent => slot.capture_states = Some(buffer),
                        CaptureRole::Conv => slot.conv_capture_states = Some(buffer),
                    }
                },
            )
        })
    }

    /// End a bounded capture operation while retaining its grow-only storage.
    /// Ordinary single-token decode sees capture as inactive and therefore
    /// stays on the non-capture kernels. A later capture of equal or smaller
    /// depth reuses the same buffers without Metal allocation or zero-fill.
    pub fn clear_la_capture(&mut self) {
        self.la_capture_active_tokens = None;
    }

    /// Whether the next forward must write per-position DeltaNet capture
    /// state. Allocation alone is deliberately not an activity signal.
    #[inline]
    pub fn la_capture_active(&self) -> bool {
        self.la_capture_active_tokens.is_some()
    }

    /// Requested capture depth for the active forward. Retained buffers may
    /// have a larger physical capacity; callers bind a zero-copy prefix view
    /// of exactly this many token positions to the capture kernels.
    #[inline]
    pub fn la_capture_active_tokens(&self) -> Option<u32> {
        self.la_capture_active_tokens
    }

    /// ADR-034 task #90 Step 2 (2026-05-21) + ADR-040 Phase A2b (2026-05-29) —
    /// roll back ONE sequence slot's linear-attention recurrent + conv state
    /// to `capture_states[..., accepted_idx, ...]` for that slot. Called on
    /// partial-reject in K=N spec-decode.
    ///
    /// **ADR-040 Phase A2b multi-seq lift (2026-05-29):**
    /// Pre-A2b the signature was `rollback_la_to(accepted_idx: u32)` and the
    /// rollback was inherently slot-blind (used `state_elems = whole_recurrent`
    /// which only coincides with per-seq elems at `n_seqs == 1`). The new
    /// signature takes an explicit `slot: SlotId` and rolls back ONLY that
    /// slot's per-seq slice. Other slots' recurrent + conv_state buffers are
    /// byte-untouched.
    ///
    /// **Layout — recurrent (col-major in shape vec)**:
    /// - shape `[D_k, D_v, n_v_heads, n_seqs]` (kv_cache.rs:2284-2289)
    /// - per-seq elems = `D_k * D_v * n_v_heads` (NOT `recurrent.element_count()`)
    /// - slot `s` offset in `recurrent` = `s * per_seq_elems`
    ///
    /// **Layout — capture (col-major in shape vec)**:
    /// - shape `[D_k, D_v, n_v_heads, n_tokens_max, n_seqs]` (kv_cache.rs:1479)
    /// - matches mlx-native `dispatch_gated_delta_net_decode_with_capture`:
    ///   `state_capture_seq_stride = n_tokens * (n_v_heads * D_v * D_k)`,
    ///   `state_capture_token_stride = n_v_heads * D_v * D_k`
    ///   (see `gated_delta_net_decode_capture.metal` lines 37-46)
    /// - slot `s`, token `t` offset = `s * (n_tokens_max * per_seq_elems) +
    ///   t * per_seq_elems`
    ///
    /// **Layout — conv_state (col-major in shape vec)**:
    /// - shape `[channels, K-1, n_seqs]` (kv_cache.rs:2268)
    /// - per-seq elems = `channels * (K-1)`
    /// - slot `s` offset = `s * per_seq_elems`
    ///
    /// **Layout — conv_capture (row-major in shape vec)**:
    /// - shape `[n_seqs, n_tokens_max, K-1, channels]` (kv_cache.rs:1493)
    /// - per-seq-token elems = `(K-1) * channels`
    /// - slot `s`, token `t` offset = `s * (n_tokens_max * per_seq_elems) +
    ///   t * per_seq_elems`
    ///
    /// Pre-conditions:
    /// - [`Self::ensure_la_capture`] was called for this cache.
    /// - `slot.0 < self.n_seqs`.
    /// - `accepted_idx < n_tokens_max` (the value passed to
    ///   `ensure_la_capture`).
    /// - The most-recent forward through these LA slots used
    ///   `dispatch_gated_delta_net_decode_with_capture` (i.e. wrote
    ///   per-position states into `capture_states`).
    ///
    /// Post-condition: every `linear_attn[i].recurrent` and
    /// `linear_attn[i].conv_state`'s slice for `slot` contains
    /// `capture_states[..., accepted_idx, slot]` and
    /// `conv_capture_states[slot, accepted_idx, ..., ...]` respectively.
    /// All other slots' bytes are unchanged. The `recurrent_scratch` /
    /// `conv_state_scratch` buffers are left untouched (overwritten by the
    /// next forward).
    ///
    /// # Errors
    /// - `slot.0 >= self.n_seqs` (bounds-first per iter-1.5 cfa-finding-F5)
    /// - Any slot lacks `capture_states` (caller bug: forgot
    ///   `ensure_la_capture`)
    /// - `accepted_idx >= n_tokens_max`
    pub fn rollback_la_to(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        accepted_idx: u32,
    ) -> Result<()> {
        // ADR-040 Phase A2b (2026-05-29) — bounds-first per iter-1.5
        // cfa-finding-F5 ordering. The legacy n_seqs > 1 guard at
        // kv_cache.rs:1567 is REPLACED with a real per-slot routing
        // path. Layout proof + slice math in the doc-comment above.
        if slot.0 >= self.n_seqs {
            return Err(anyhow!(
                "rollback_la_to: SlotOutOfRange slot={} max_slots={} \
                 (ADR-040 Phase A2b multi-seq lift; HybridKvCache constructed \
                 with n_seqs={})",
                slot.0,
                self.n_seqs,
                self.n_seqs,
            ));
        }
        let slot_idx = slot.0 as usize;
        let n_seqs = self.n_seqs as usize;
        // ADR-034 task #90 Step 4c (2026-05-21) — rollback also copies
        // the per-position conv state. Both buffers must be allocated
        // (ensure_la_capture allocates them in lockstep) for the
        // rollback to be consistent. Mismatch is a caller bug.
        for (i, slot_data) in self.linear_attn.iter_mut().enumerate() {
            let capture = slot_data.capture_states.as_ref().ok_or_else(|| {
                anyhow!(
                    "rollback_la_to: linear_attn[{}].capture_states is None — \
                     caller must call ensure_la_capture before rollback",
                    i
                )
            })?;
            // ADR-040 Phase A2b — per-seq math (NOT whole-buffer):
            //   recurrent_total_elems = per_seq_elems * n_seqs
            //   capture_total_elems   = per_seq_elems * n_tokens_max * n_seqs
            let recurrent_total = slot_data.recurrent.element_count();
            let capture_total = capture.element_count();
            if recurrent_total % n_seqs != 0 {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}].recurrent elements {} \
                     not divisible by n_seqs {} (layout invariant broken)",
                    i,
                    recurrent_total,
                    n_seqs
                ));
            }
            let per_seq_elems = recurrent_total / n_seqs;
            if per_seq_elems == 0 {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}] per_seq_elems == 0 \
                     (degenerate cfg)",
                    i
                ));
            }
            if capture_total % (per_seq_elems * n_seqs) != 0 {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}].capture_states elements {} \
                     not a multiple of per_seq_elems*n_seqs ({} * {} = {})",
                    i,
                    capture_total,
                    per_seq_elems,
                    n_seqs,
                    per_seq_elems * n_seqs
                ));
            }
            let n_tokens_max = capture_total / (per_seq_elems * n_seqs);
            if (accepted_idx as usize) >= n_tokens_max {
                return Err(anyhow!(
                    "rollback_la_to: accepted_idx {} >= n_tokens_max {} \
                     for linear_attn[{}]",
                    accepted_idx,
                    n_tokens_max,
                    i
                ));
            }
            // Copy capture[slot, accepted_idx, ...] → recurrent[slot, ...]
            // per the layout proof above.
            let capture_slice = capture
                .as_slice::<f32>()
                .map_err(|e| anyhow!("rollback_la_to: linear_attn[{}].capture as_slice: {e}", i))?;
            let capture_seq_stride = n_tokens_max * per_seq_elems;
            let src_offset =
                slot_idx * capture_seq_stride + (accepted_idx as usize) * per_seq_elems;
            let src_end = src_offset + per_seq_elems;
            if src_end > capture_slice.len() {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}] capture src range [{}..{}) \
                     exceeds buffer len {} (slot={} accepted_idx={} \
                     n_tokens_max={} per_seq_elems={})",
                    i,
                    src_offset,
                    src_end,
                    capture_slice.len(),
                    slot_idx,
                    accepted_idx,
                    n_tokens_max,
                    per_seq_elems
                ));
            }
            // Copy into a temporary so we can drop the immutable borrow
            // before taking &mut on recurrent.
            let src_owned: Vec<f32> = capture_slice[src_offset..src_end].to_vec();
            // ADR-040 M-QWEN: rollback must land in the slot's CURRENT
            // recurrent buffer (parity-aware), not the named field.
            let dst = slot_data
                .recurrent_current_mut(slot)
                .as_mut_slice::<f32>()
                .map_err(|e| {
                    anyhow!(
                        "rollback_la_to: linear_attn[{}].recurrent as_mut_slice: {e}",
                        i
                    )
                })?;
            let dst_offset = slot_idx * per_seq_elems;
            let dst_end = dst_offset + per_seq_elems;
            if dst_end > dst.len() {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}] recurrent dst range \
                     [{}..{}) exceeds buffer len {} (slot={} per_seq_elems={})",
                    i,
                    dst_offset,
                    dst_end,
                    dst.len(),
                    slot_idx,
                    per_seq_elems
                ));
            }
            dst[dst_offset..dst_end].copy_from_slice(&src_owned);

            // ADR-034 task #90 Step 4c (2026-05-21) + ADR-040 Phase A2b
            // (2026-05-29) — also roll back the conv1d ring buffer.
            //
            // Active conv_state layout: `[channels, K-1, n_seqs]` col-major
            // ⇒ slot `s` offset in conv_state = s * (channels * K-1).
            //
            // Capture conv layout: `[n_seqs, n_tokens_max, K-1, channels]`
            // row-major ⇒ slot `s`, token `t` offset in conv_capture =
            // s * (n_tokens_max * K-1 * channels) + t * (K-1 * channels).
            //
            // Per-token slice in capture is `[K-1, channels]` (channels
            // innermost). Active layout is `[channels, K-1]` (K-1
            // innermost), so we re-index per (k_i, c) — same as legacy.
            let conv_capture = slot_data.conv_capture_states.as_ref().ok_or_else(|| {
                anyhow!(
                    "rollback_la_to: linear_attn[{}].conv_capture_states is None — \
                     ensure_la_capture must allocate both buffers in lockstep",
                    i
                )
            })?;
            let conv_state_total = slot_data.conv_state.element_count();
            let conv_capture_total = conv_capture.element_count();
            if conv_state_total % n_seqs != 0 {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}].conv_state elements {} \
                     not divisible by n_seqs {} (layout invariant broken)",
                    i,
                    conv_state_total,
                    n_seqs
                ));
            }
            let conv_per_seq = conv_state_total / n_seqs;
            if conv_per_seq == 0 {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}] conv_per_seq == 0",
                    i
                ));
            }
            if conv_capture_total % (conv_per_seq * n_seqs) != 0 {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}].conv_capture_states elems {} \
                     not a multiple of conv_per_seq*n_seqs ({} * {} = {})",
                    i,
                    conv_capture_total,
                    conv_per_seq,
                    n_seqs,
                    conv_per_seq * n_seqs
                ));
            }
            let conv_n_tokens_max = conv_capture_total / (conv_per_seq * n_seqs);
            if (accepted_idx as usize) >= conv_n_tokens_max {
                return Err(anyhow!(
                    "rollback_la_to: accepted_idx {} >= conv n_tokens_max {} \
                     for linear_attn[{}]",
                    accepted_idx,
                    conv_n_tokens_max,
                    i
                ));
            }
            let conv_per_t = conv_per_seq;
            let conv_capture_slice = conv_capture.as_slice::<f32>().map_err(|e| {
                anyhow!(
                    "rollback_la_to: linear_attn[{}].conv_capture as_slice: {e}",
                    i
                )
            })?;
            let conv_capture_seq_stride = conv_n_tokens_max * conv_per_t;
            let conv_src_offset =
                slot_idx * conv_capture_seq_stride + (accepted_idx as usize) * conv_per_t;
            let conv_src_end = conv_src_offset + conv_per_t;
            if conv_src_end > conv_capture_slice.len() {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}] conv_capture src range \
                     [{}..{}) exceeds buffer len {} (slot={} accepted_idx={} \
                     conv_n_tokens_max={} conv_per_t={})",
                    i,
                    conv_src_offset,
                    conv_src_end,
                    conv_capture_slice.len(),
                    slot_idx,
                    accepted_idx,
                    conv_n_tokens_max,
                    conv_per_t
                ));
            }
            let conv_src_owned: Vec<f32> =
                conv_capture_slice[conv_src_offset..conv_src_end].to_vec();

            // Re-index from capture [K-1, channels] (channels innermost)
            // to active conv_state [channels, K-1] (K-1 innermost).
            let conv_shape = slot_data.conv_state.shape().to_vec();
            // conv_state shape per the allocation plan: [channels, K-1, n_seqs]
            if conv_shape.len() < 2 {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}].conv_state shape too short: {:?}",
                    i,
                    conv_shape
                ));
            }
            let channels = conv_shape[0];
            let k_minus1 = conv_shape[1];
            if channels * k_minus1 != conv_per_t {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}] conv_state channels*k_minus1 ({}*{}={}) != \
                     per_t ({})",
                    i,
                    channels,
                    k_minus1,
                    channels * k_minus1,
                    conv_per_t
                ));
            }
            // ADR-040 M-QWEN: parity-aware CURRENT conv buffer (see above).
            let conv_dst = slot_data
                .conv_current_mut(slot)
                .as_mut_slice::<f32>()
                .map_err(|e| {
                    anyhow!(
                        "rollback_la_to: linear_attn[{}].conv_state as_mut_slice: {e}",
                        i
                    )
                })?;
            // Slot offset into conv_dst: per the col-major layout above.
            let conv_dst_slot_offset = slot_idx * conv_per_seq;
            let conv_dst_slot_end = conv_dst_slot_offset + conv_per_seq;
            if conv_dst_slot_end > conv_dst.len() {
                return Err(anyhow!(
                    "rollback_la_to: linear_attn[{}] conv_state dst slot range \
                     [{}..{}) exceeds buffer len {} (slot={} conv_per_seq={})",
                    i,
                    conv_dst_slot_offset,
                    conv_dst_slot_end,
                    conv_dst.len(),
                    slot_idx,
                    conv_per_seq
                ));
            }
            let conv_dst_slot = &mut conv_dst[conv_dst_slot_offset..conv_dst_slot_end];
            // Capture layout: capture[i, c] at offset i*channels + c
            // (channels innermost). conv_state layout: state[c, i] at
            // offset c*k_minus1 + i (k_minus1 innermost). Re-index:
            for k_i in 0..k_minus1 {
                for c in 0..channels {
                    let src_idx = k_i * channels + c;
                    let dst_idx = c * k_minus1 + k_i;
                    conv_dst_slot[dst_idx] = conv_src_owned[src_idx];
                }
            }
        }
        Ok(())
    }

    /// Re-select the pre-forward DeltaNet ping-pong buffers for one slot.
    ///
    /// A batched decode writes every linear-attention layer into its inactive
    /// buffer and flips that slot exactly once after the forward completes.
    /// When a speculative transaction is rejected in full, the previous
    /// recurrent and convolution state is therefore still intact in the
    /// opposite buffer. Flipping once restores it without a CPU copy; the
    /// caller must then replay the valid target token normally.
    pub fn rewind_la_ping_pong_for_slot(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<()> {
        anyhow::ensure!(
            slot.0 < self.n_seqs,
            "rewind_la_ping_pong_for_slot: slot {} outside n_seqs={}",
            slot.0,
            self.n_seqs
        );
        for linear in &mut self.linear_attn {
            linear.swap_for_slot(slot);
        }
        Ok(())
    }

    /// **ADR-040 iter-C2d-cont-kernel iter-1 (2026-05-29)** — per-slot
    /// reset for the persistent multi-seq `HybridKvCache` worker hot path.
    ///
    /// Counterpart to [`Self::reset`] (which zeros **every** slot) that
    /// targets a SINGLE [`SlotId`]'s per-seq slice. Used by
    /// `engine_qwen35::generate_qwen35_once_slot_aware` to clear a slot's
    /// state at request entry + exit so the persistent cache is
    /// request-isolated within the slot — the next request to land on
    /// the same slot sees a zero-cursor full-attn cache + zero
    /// recurrent/conv state.
    ///
    /// **Layout proof** (mirror of A2b §6.1.23 `rollback_la_to`):
    /// - **full_attn.current_len**: `Vec<u32>` of length `n_seqs`. Per-slot
    ///   reset → set `current_len[slot_idx] = 0`; other slots untouched.
    /// - **full_attn.k / v (F32, when present)**: shape
    ///   `[n_seqs, n_kv_heads, max_seq_len, head_dim]` row-major.
    ///   Per-seq elems = `n_kv_heads * max_seq_len * head_dim`.
    ///   Slot `s` offset = `s * per_seq_elems`. **NOT zeroed**: the SDPA
    ///   read path masks against `current_len[slot_idx]`, so stale bytes
    ///   beyond the cursor are unreadable — matches the existing
    ///   per-request `alloc_kv_cache_for_request` path (the cursor, not tail
    ///   contents, defines readability).
    /// - **full_attn.tq (when present)**: same `[n_seqs, n_kv_heads,
    ///   max_seq_len, head_dim]` shape over k_packed / k_norms / v_packed /
    ///   v_norms. Same logic as F32 K/V — NOT zeroed; cursor masks.
    /// - **mtp_slot (when present)**: same layout as full_attn; reset
    ///   `current_len[slot_idx] = 0`.
    /// - **linear_attn.conv_state**: shape `[conv_channels, K-1, n_seqs]`
    ///   col-major. Per-seq elems = `conv_channels * (K-1)`. Slot `s`
    ///   offset = `s * per_seq_elems`. **MUST be zeroed**: the DeltaNet
    ///   conv1d kernel reads the ring buffer unconditionally (no cursor
    ///   mask), so stale bytes WOULD corrupt the next request.
    /// - **linear_attn.conv_state_scratch**: ping-pong scratch.
    ///   ALSO zeroed (the kernel swaps active/scratch; a stale scratch
    ///   slot would flip into active and be read).
    /// - **linear_attn.recurrent**: shape `[D_k, D_v, n_v_heads, n_seqs]`
    ///   col-major. Per-seq elems = `D_k * D_v * n_v_heads`. Slot `s`
    ///   offset = `s * per_seq_elems`. **MUST be zeroed**: recurrent
    ///   state has no cursor; the next request's first delta-net step
    ///   would read stale state and corrupt the run.
    /// - **linear_attn.recurrent_scratch**: ping-pong scratch. ALSO
    ///   zeroed (same reason as conv_state_scratch).
    /// - **capture_states / conv_capture_states**: spec-decode-only;
    ///   NOT zeroed by this fn (the spec-decode runner explicitly
    ///   captures every step before reading, so stale bytes are
    ///   structurally unreachable).
    ///
    /// # Errors
    /// - `slot.0 >= self.n_seqs` (bounds-first per A2b iter-1.5
    ///   cfa-finding-F5 ordering).
    ///
    /// # Per-slot byte-equivalence pin
    ///
    /// At `slot = SlotId(0)` AND `n_seqs == 1` this is byte-equivalent
    /// to [`Self::reset`] (the for-loop iterates exactly one slot,
    /// zeros exactly the same bytes). H53 pins this in the test
    /// module via element-count + slice-offset assertions.
    pub fn reset_for_slot(&mut self, slot: crate::serve::multi_seq_kv::SlotId) -> Result<()> {
        // Bounds-first per A2b §6.1.23 iter-1.5 cfa-finding-F5.
        if slot.0 >= self.n_seqs {
            return Err(anyhow!(
                "reset_for_slot: SlotOutOfRange slot={} max_slots={} \
                 (ADR-040 iter-C2d-cont-kernel iter-1 multi-seq lift; \
                 HybridKvCache constructed with n_seqs={})",
                slot.0,
                self.n_seqs,
                self.n_seqs,
            ));
        }
        let slot_idx = slot.0 as usize;
        let n_seqs = self.n_seqs as usize;

        // 1. full_attn slots — reset per-slot current_len cursor.
        for fa in self.full_attn.iter_mut() {
            if let Some(c) = fa.current_len.get_mut(slot_idx) {
                *c = 0;
            }
        }
        // 1.5 ADR-059 — release the per-slot graft region tag with the
        // cursor (the region's rows become unobservable exactly like any
        // other stale rows; a fresh request re-splices at admission).
        if let Some(g) = self.graft_len.get_mut(slot_idx) {
            *g = 0;
        }
        // 2. mtp_slot (optional) — reset per-slot current_len cursor.
        if let Some(fa) = self.mtp_slot.as_mut() {
            if let Some(c) = fa.current_len.get_mut(slot_idx) {
                *c = 0;
            }
        }
        // 3. linear_attn slots — zero per-slot conv_state +
        // conv_state_scratch + recurrent + recurrent_scratch slices.
        // Capture buffers (capture_states / conv_capture_states) are
        // spec-decode-only and explicitly overwritten by the capture
        // dispatch on every step; not zeroed here.
        for (i, la) in self.linear_attn.iter_mut().enumerate() {
            // conv_state — layout [conv_channels, K-1, n_seqs] col-major
            //                     → per_seq_elems = conv_state.element_count() / n_seqs.
            let total_conv = la.conv_state.element_count();
            if total_conv % n_seqs != 0 {
                return Err(anyhow!(
                    "reset_for_slot: linear_attn[{}].conv_state elements {} \
                     not divisible by n_seqs {} (layout invariant broken)",
                    i,
                    total_conv,
                    n_seqs
                ));
            }
            let per_seq_conv = total_conv / n_seqs;
            // recurrent — layout [D_k, D_v, n_v_heads, n_seqs] col-major.
            let total_rec = la.recurrent.element_count();
            if total_rec % n_seqs != 0 {
                return Err(anyhow!(
                    "reset_for_slot: linear_attn[{}].recurrent elements {} \
                     not divisible by n_seqs {} (layout invariant broken)",
                    i,
                    total_rec,
                    n_seqs
                ));
            }
            let per_seq_rec = total_rec / n_seqs;
            // Pair scratch buffers — same shapes by construction.
            let total_conv_scratch = la.conv_state_scratch.element_count();
            let total_rec_scratch = la.recurrent_scratch.element_count();
            if total_conv_scratch != total_conv {
                return Err(anyhow!(
                    "reset_for_slot: linear_attn[{}] conv_state_scratch elements \
                     {} != conv_state elements {} (ping-pong shape broken)",
                    i,
                    total_conv_scratch,
                    total_conv
                ));
            }
            if total_rec_scratch != total_rec {
                return Err(anyhow!(
                    "reset_for_slot: linear_attn[{}] recurrent_scratch elements \
                     {} != recurrent elements {} (ping-pong shape broken)",
                    i,
                    total_rec_scratch,
                    total_rec
                ));
            }
            // Zero per-slot slice in each of the 4 buffers.
            {
                let s = la.conv_state.as_mut_slice::<f32>().map_err(|e| {
                    anyhow!(
                        "reset_for_slot: linear_attn[{}].conv_state as_mut_slice: {e}",
                        i
                    )
                })?;
                let start = slot_idx * per_seq_conv;
                let end = start + per_seq_conv;
                for v in &mut s[start..end] {
                    *v = 0.0;
                }
            }
            {
                let s = la.conv_state_scratch.as_mut_slice::<f32>().map_err(|e| {
                    anyhow!(
                        "reset_for_slot: linear_attn[{}].conv_state_scratch as_mut_slice: {e}",
                        i
                    )
                })?;
                let start = slot_idx * per_seq_conv;
                let end = start + per_seq_conv;
                for v in &mut s[start..end] {
                    *v = 0.0;
                }
            }
            {
                let s = la.recurrent.as_mut_slice::<f32>().map_err(|e| {
                    anyhow!(
                        "reset_for_slot: linear_attn[{}].recurrent as_mut_slice: {e}",
                        i
                    )
                })?;
                let start = slot_idx * per_seq_rec;
                let end = start + per_seq_rec;
                for v in &mut s[start..end] {
                    *v = 0.0;
                }
            }
            {
                let s = la.recurrent_scratch.as_mut_slice::<f32>().map_err(|e| {
                    anyhow!(
                        "reset_for_slot: linear_attn[{}].recurrent_scratch as_mut_slice: {e}",
                        i
                    )
                })?;
                let start = slot_idx * per_seq_rec;
                let end = start + per_seq_rec;
                for v in &mut s[start..end] {
                    *v = 0.0;
                }
            }
            // ADR-040 M-QWEN: both ping-pong buffers are zeroed for this
            // slot → parity back to canonical (named fields = current).
            la.pp_flipped[slot_idx] = false;
        }
        self.advance_slot_state_generation(slot_idx);
        Ok(())
    }

    pub fn reset(&mut self) {
        for slot in self.full_attn.iter_mut() {
            for c in slot.current_len.iter_mut() {
                *c = 0;
            }
        }
        // ADR-059: reset re-establishes freshly-constructed state — the
        // graft region tag is released with the cursors (re-splice to
        // re-graft; the graft bytes below the old cursor become
        // unobservable exactly like any other stale rows).
        for g in self.graft_len.iter_mut() {
            *g = 0;
        }
        if let Some(slot) = self.mtp_slot.as_mut() {
            for c in slot.current_len.iter_mut() {
                *c = 0;
            }
        }
        for slot in self.linear_attn.iter_mut() {
            // Zero f32 buffers in place. Safe because f32 all-zero bit pattern
            // is a valid 0.0.
            if let Ok(s) = slot.conv_state.as_mut_slice::<f32>() {
                for v in s.iter_mut() {
                    *v = 0.0;
                }
            }
            if let Ok(s) = slot.conv_state_scratch.as_mut_slice::<f32>() {
                for v in s.iter_mut() {
                    *v = 0.0;
                }
            }
            if let Ok(s) = slot.recurrent.as_mut_slice::<f32>() {
                for v in s.iter_mut() {
                    *v = 0.0;
                }
            }
            if let Ok(s) = slot.recurrent_scratch.as_mut_slice::<f32>() {
                for v in s.iter_mut() {
                    *v = 0.0;
                }
            }
            // Reset ping-pong ownership after zeroing semantic state.
            for f in slot.pp_flipped.iter_mut() {
                *f = false;
            }
        }
        for generation in &mut self.slot_state_generation {
            *generation = generation
                .checked_add(1)
                .expect("Qwen slot state generation overflow");
        }
    }

    /// Take a cursor-bounded deep-copy snapshot of the live serial cache.
    ///
    /// Wedge-3 / ADR-005 iter-216 Phase B.  The snapshot owns *fresh*
    /// `MlxBuffer` allocations whose contents byte-equal the corresponding
    /// buffers at snapshot time.  Used by `HybridPromptCache` to save
    /// post-prefill cache state and replay it for the next equivalent
    /// prompt, mirroring Gemma's `PromptCache` shape but with the hybrid
    /// (full-attn K/V + DeltaNet conv-state + recurrent state) surface.
    ///
    /// # Why deep-copy and NOT Arc::clone
    ///
    /// `MlxBuffer`'s underlying allocation is an `Arc<MetalBuffer>` — an
    /// `Arc::clone` would alias the buffer and a subsequent decode call
    /// (which writes into the cache through `forward_gpu`) would mutate
    /// the snapshot in lock-step with the live cache, defeating the
    /// purpose of caching pre-decode state.  Deep-copy via
    /// `device.alloc_buffer` + byte-level memcpy detaches the snapshot
    /// from the live cache so the snapshot is stable across any number of
    /// subsequent forward passes.
    ///
    /// # Ping-pong note (DeltaNet)
    ///
    /// `LinearAttnStateSlot::conv_state` and `recurrent` are the *active*
    /// (read) buffers under the kernel's ping-pong contract.  After each
    /// decode step the caller swaps them with the corresponding scratch
    /// buffer.  The snapshot only captures the active buffers — the
    /// scratch contents at snapshot time are post-write garbage that the
    /// next forward pass overwrites unconditionally, so they carry no
    /// semantic state.  On restore, scratch is left untouched (the next
    /// forward will write into it then swap; the swap exchange is
    /// purely a pointer operation, no copy).
    ///
    /// # Errors
    ///
    /// Propagates from any `MlxDevice::alloc_buffer` call (zero-byte
    /// alloc, OOM) and from `MlxBuffer::as_slice<u8>` / `as_mut_slice<u8>`
    /// (impossible in correct operation: every snapshot buffer is sized
    /// to its source's byte length).
    pub fn snapshot(&self, device: &MlxDevice) -> Result<HybridKvCacheSnapshot> {
        anyhow::ensure!(
            self.n_seqs == 1,
            "snapshot: full-cache snapshots are unsafe for overwrite-backed multi-sequence tails; use snapshot_prefix for an explicit live prefix"
        );
        let live_tokens =
            self.sequence_len_for_slot(crate::serve::multi_seq_kv::SlotId(0))? as usize;
        anyhow::ensure!(
            live_tokens > 0,
            "snapshot: cache has no cursor-visible sequence bytes"
        );
        self.snapshot_inner(device, Some(live_tokens), None)
    }

    /// Take an LCP snapshot whose full-attention/MTP sequence buffers own
    /// exactly `n_tokens` positions. DeltaNet state remains a full copy
    /// because it is fixed-size recurrent state rather than a sequence-axis
    /// cache. The compact snapshot is restored with [`Self::restore_partial`].
    pub fn snapshot_prefix(
        &self,
        device: &MlxDevice,
        n_tokens: usize,
    ) -> Result<HybridKvCacheSnapshot> {
        anyhow::ensure!(n_tokens > 0, "snapshot_prefix: n_tokens must be > 0");
        self.snapshot_inner(device, Some(n_tokens), None)
    }

    /// Take a compact LCP snapshot after a captured multi-token forward while
    /// preserving the live cache at the end of that forward. Full-attention
    /// and MTP buffers are sliced at `n_tokens`; DeltaNet recurrent and conv
    /// state are read from the per-position capture buffers at
    /// `capture_index` rather than from the live end-of-forward state.
    /// The MTP cursor is the live cursor clamped to `n_tokens`; an ordinary
    /// forward never advances it, so it is not forced to the boundary.
    ///
    /// This lets agentic serving process a short changed suffix in one GPU
    /// forward and still retain the stable boundary immediately before a
    /// generation-only chat-template tail. The ordinary alternative requires
    /// two forwards (stable prefix, then template tail), whose fixed dispatch
    /// cost dominates short follow-up turns.
    ///
    /// The current LCP serving path is serial (`n_seqs == 1`). Slot-aware
    /// scheduling does not expose LCP resume, so this method rejects a
    /// multi-sequence cache rather than inventing cross-slot capture semantics.
    pub fn snapshot_prefix_from_capture(
        &self,
        device: &MlxDevice,
        n_tokens: usize,
        capture_index: usize,
    ) -> Result<HybridKvCacheSnapshot> {
        anyhow::ensure!(
            self.n_seqs == 1,
            "snapshot_prefix_from_capture: n_seqs={} != 1",
            self.n_seqs
        );
        let mut snapshot = self.snapshot_inner(device, Some(n_tokens), Some(capture_index))?;

        for lengths in &mut snapshot.full_attn_current_len {
            for length in lengths {
                *length = n_tokens as u32;
            }
        }
        Ok(snapshot)
    }

    fn snapshot_inner(
        &self,
        device: &MlxDevice,
        prefix_tokens: Option<usize>,
        linear_capture_index: Option<usize>,
    ) -> Result<HybridKvCacheSnapshot> {
        let mut full_attn_k = Vec::with_capacity(self.full_attn.len());
        let mut full_attn_v = Vec::with_capacity(self.full_attn.len());
        let mut full_attn_current_len = Vec::with_capacity(self.full_attn.len());
        // ADR-027 Phase B iter-35 (sub-iter 23d-α): per-slot TQ snapshot
        // mirrors slot.tq state so iter-34's TQ-only F32-drop survives
        // LCP-resume (snapshot → restore would otherwise leave TQ
        // cursor-visible rows unwritten in the new request's cache → garbage
        // decode).
        let mut full_attn_tq = Vec::with_capacity(self.full_attn.len());
        for slot in &self.full_attn {
            // ADR-027 sub-sub-iter 23c-α: slot.k/v are Optional. None
            // marks iter-30 TQ-only state (no F32 backing); snapshot
            // pushes None to mirror. iter-34 makes None the production
            // norm under tq_kv_active=true.
            full_attn_k.push(match slot.k.as_ref() {
                Some(buf) => Some(
                    deep_copy_snapshot_sequence_buffer(device, buf, prefix_tokens, "full_attn.k")
                        .context("snapshot full_attn.k")?,
                ),
                None => None,
            });
            full_attn_v.push(match slot.v.as_ref() {
                Some(buf) => Some(
                    deep_copy_snapshot_sequence_buffer(device, buf, prefix_tokens, "full_attn.v")
                        .context("snapshot full_attn.v")?,
                ),
                None => None,
            });
            // iter-35: capture slot.tq when present (deep-copy each of
            // the 4 TQ buffers so the snapshot is detached from the
            // live cache and stable across subsequent decode writes).
            full_attn_tq.push(match slot.tq.as_ref() {
                Some(tq) => Some(TqKvSnapshot {
                    k_packed: deep_copy_snapshot_sequence_buffer(
                        device,
                        &tq.k_packed,
                        prefix_tokens,
                        "full_attn.tq.k_packed",
                    )
                    .context("snapshot full_attn.tq.k_packed")?,
                    k_norms: deep_copy_snapshot_sequence_buffer(
                        device,
                        &tq.k_norms,
                        prefix_tokens,
                        "full_attn.tq.k_norms",
                    )
                    .context("snapshot full_attn.tq.k_norms")?,
                    v_packed: deep_copy_snapshot_sequence_buffer(
                        device,
                        &tq.v_packed,
                        prefix_tokens,
                        "full_attn.tq.v_packed",
                    )
                    .context("snapshot full_attn.tq.v_packed")?,
                    v_norms: deep_copy_snapshot_sequence_buffer(
                        device,
                        &tq.v_norms,
                        prefix_tokens,
                        "full_attn.tq.v_norms",
                    )
                    .context("snapshot full_attn.tq.v_norms")?,
                    norms_per_pos: tq.norms_per_pos,
                }),
                None => None,
            });
            full_attn_current_len.push(slot.current_len.clone());
        }
        let mtp = match &self.mtp_slot {
            Some(slot) => Some(MtpKvSnapshot {
                // iter-23c-α: same Optional bridge as full_attn above.
                k: match slot.k.as_ref() {
                    Some(buf) => Some(
                        deep_copy_snapshot_sequence_buffer(device, buf, prefix_tokens, "mtp.k")
                            .context("snapshot mtp.k")?,
                    ),
                    None => None,
                },
                v: match slot.v.as_ref() {
                    Some(buf) => Some(
                        deep_copy_snapshot_sequence_buffer(device, buf, prefix_tokens, "mtp.v")
                            .context("snapshot mtp.v")?,
                    ),
                    None => None,
                },
                // Only the copied prefix is addressable in the snapshot,
                // and the MTP cursor is independent of the target cursor
                // (ordinary forwards never write the MTP slot). Record the
                // true live cursor, truncated to the copied prefix.
                current_len: match prefix_tokens {
                    Some(n_tokens) => {
                        let boundary = u32::try_from(n_tokens).unwrap_or(u32::MAX);
                        slot.current_len
                            .iter()
                            .map(|&cursor| cursor.min(boundary))
                            .collect()
                    }
                    None => slot.current_len.clone(),
                },
                // iter-35: MTP slot's TQ snapshot (same shape as
                // full-attn slots when present).
                tq: match slot.tq.as_ref() {
                    Some(tq) => Some(TqKvSnapshot {
                        k_packed: deep_copy_snapshot_sequence_buffer(
                            device,
                            &tq.k_packed,
                            prefix_tokens,
                            "mtp.tq.k_packed",
                        )
                        .context("snapshot mtp.tq.k_packed")?,
                        k_norms: deep_copy_snapshot_sequence_buffer(
                            device,
                            &tq.k_norms,
                            prefix_tokens,
                            "mtp.tq.k_norms",
                        )
                        .context("snapshot mtp.tq.k_norms")?,
                        v_packed: deep_copy_snapshot_sequence_buffer(
                            device,
                            &tq.v_packed,
                            prefix_tokens,
                            "mtp.tq.v_packed",
                        )
                        .context("snapshot mtp.tq.v_packed")?,
                        v_norms: deep_copy_snapshot_sequence_buffer(
                            device,
                            &tq.v_norms,
                            prefix_tokens,
                            "mtp.tq.v_norms",
                        )
                        .context("snapshot mtp.tq.v_norms")?,
                        norms_per_pos: tq.norms_per_pos,
                    }),
                    None => None,
                },
            }),
            None => None,
        };
        let mut linear_conv = Vec::with_capacity(self.linear_attn.len());
        let mut linear_recurrent = Vec::with_capacity(self.linear_attn.len());
        // ADR-040 M-QWEN: snapshots are PARITY-CANONICAL — each slot's
        // region is taken from whichever physical buffer is CURRENT for
        // that slot (per-slot ping-pong parity), assembled into one
        // canonical buffer. Keeps the on-disk/codec format unchanged
        // (restore_from writes named fields + resets parity to false).
        // Both layouts are slot-major (slot region = total/n_seqs,
        // offset slot*per_seq — same math as rollback_la_to).
        let canonicalize = |named: &MlxBuffer,
                            scratch: &MlxBuffer,
                            pp: &[bool],
                            what: &str|
         -> Result<MlxBuffer> {
            let mut out =
                deep_copy_buffer(device, named).with_context(|| format!("snapshot {what}"))?;
            if pp.iter().any(|&f| f) {
                let s = scratch
                    .as_slice::<f32>()
                    .with_context(|| format!("snapshot {what} scratch as_slice"))?;
                let d = out
                    .as_mut_slice::<f32>()
                    .with_context(|| format!("snapshot {what} out as_mut_slice"))?;
                let n = pp.len();
                anyhow::ensure!(
                    n > 0 && d.len() % n == 0,
                    "snapshot {what}: elements {} not divisible by n_seqs {}",
                    d.len(),
                    n
                );
                let per = d.len() / n;
                for (i, &flipped) in pp.iter().enumerate() {
                    if flipped {
                        d[i * per..(i + 1) * per].copy_from_slice(&s[i * per..(i + 1) * per]);
                    }
                }
            }
            Ok(out)
        };
        for (layer_idx, slot) in self.linear_attn.iter().enumerate() {
            if let Some(capture_index) = linear_capture_index {
                let recurrent_capture = slot.capture_states.as_ref().ok_or_else(|| {
                    anyhow!(
                        "snapshot_prefix_from_capture: linear_attn[{layer_idx}] recurrent capture missing"
                    )
                })?;
                let recurrent_per_token = slot.recurrent.element_count();
                anyhow::ensure!(
                    recurrent_per_token > 0
                        && recurrent_capture.element_count() % recurrent_per_token == 0,
                    "snapshot_prefix_from_capture: linear_attn[{layer_idx}] recurrent capture shape mismatch"
                );
                let recurrent_capacity = recurrent_capture.element_count() / recurrent_per_token;
                anyhow::ensure!(
                    capture_index < recurrent_capacity,
                    "snapshot_prefix_from_capture: capture_index={capture_index} >= recurrent capacity={recurrent_capacity} at layer {layer_idx}"
                );
                let recurrent_src = recurrent_capture.as_slice::<u8>().with_context(|| {
                    format!("linear_attn[{layer_idx}] recurrent capture as_slice")
                })?;
                let recurrent_start = capture_index * recurrent_per_token;
                let recurrent_end = recurrent_start + recurrent_per_token;
                let recurrent_start_bytes = recurrent_start * std::mem::size_of::<f32>();
                let recurrent_end_bytes = recurrent_end * std::mem::size_of::<f32>();
                let mut recurrent_snapshot = device
                    .alloc_buffer(
                        slot.recurrent.byte_len(),
                        slot.recurrent.dtype(),
                        slot.recurrent.shape().to_vec(),
                    )
                    .with_context(|| {
                        format!("linear_attn[{layer_idx}] recurrent snapshot allocation")
                    })?;
                recurrent_snapshot
                    .as_mut_slice::<u8>()
                    .with_context(|| {
                        format!("linear_attn[{layer_idx}] recurrent snapshot as_mut_slice")
                    })?
                    .copy_from_slice(&recurrent_src[recurrent_start_bytes..recurrent_end_bytes]);

                let conv_capture = slot.conv_capture_states.as_ref().ok_or_else(|| {
                    anyhow!(
                        "snapshot_prefix_from_capture: linear_attn[{layer_idx}] conv capture missing"
                    )
                })?;
                let conv_shape = slot.conv_state.shape();
                anyhow::ensure!(
                    conv_shape.len() == 3 && conv_shape[2] == 1,
                    "snapshot_prefix_from_capture: linear_attn[{layer_idx}] conv shape {:?} is not [channels, K-1, 1]",
                    conv_shape
                );
                let channels = conv_shape[0];
                let k_minus_one = conv_shape[1];
                let conv_per_token = channels * k_minus_one;
                anyhow::ensure!(
                    conv_per_token > 0 && conv_capture.element_count() % conv_per_token == 0,
                    "snapshot_prefix_from_capture: linear_attn[{layer_idx}] conv capture shape mismatch"
                );
                let conv_capacity = conv_capture.element_count() / conv_per_token;
                anyhow::ensure!(
                    capture_index < conv_capacity,
                    "snapshot_prefix_from_capture: capture_index={capture_index} >= conv capacity={conv_capacity} at layer {layer_idx}"
                );
                let conv_src = conv_capture
                    .as_slice::<u8>()
                    .with_context(|| format!("linear_attn[{layer_idx}] conv capture as_slice"))?;
                let conv_start = capture_index * conv_per_token;
                let f32_bytes = std::mem::size_of::<f32>();
                let conv_start_bytes = conv_start * f32_bytes;
                let conv_src =
                    &conv_src[conv_start_bytes..conv_start_bytes + conv_per_token * f32_bytes];
                let mut conv_snapshot = device
                    .alloc_buffer(
                        slot.conv_state.byte_len(),
                        slot.conv_state.dtype(),
                        slot.conv_state.shape().to_vec(),
                    )
                    .with_context(|| {
                        format!("linear_attn[{layer_idx}] conv snapshot allocation")
                    })?;
                let conv_dst = conv_snapshot.as_mut_slice::<u8>().with_context(|| {
                    format!("linear_attn[{layer_idx}] conv snapshot as_mut_slice")
                })?;
                // Capture is [K-1, channels]; the active cache is
                // [channels, K-1]. Preserve every f32 payload bit.
                for k_idx in 0..k_minus_one {
                    for channel in 0..channels {
                        let src_byte = (k_idx * channels + channel) * f32_bytes;
                        let dst_byte = (channel * k_minus_one + k_idx) * f32_bytes;
                        conv_dst[dst_byte..dst_byte + f32_bytes]
                            .copy_from_slice(&conv_src[src_byte..src_byte + f32_bytes]);
                    }
                }
                linear_conv.push(conv_snapshot);
                linear_recurrent.push(recurrent_snapshot);
            } else {
                linear_conv.push(canonicalize(
                    &slot.conv_state,
                    &slot.conv_state_scratch,
                    &slot.pp_flipped,
                    "conv_state",
                )?);
                linear_recurrent.push(canonicalize(
                    &slot.recurrent,
                    &slot.recurrent_scratch,
                    &slot.pp_flipped,
                    "recurrent",
                )?);
            }
        }
        Ok(HybridKvCacheSnapshot {
            full_attn_k,
            full_attn_v,
            full_attn_current_len,
            full_attn_tq,
            mtp,
            linear_conv,
            linear_recurrent,
        })
    }

    /// Memcpy the snapshot's per-slot bytes back into this cache's owned
    /// buffers and restore per-seq write cursors.
    ///
    /// Wedge-3 / ADR-005 iter-216 Phase B.  Pairs with [`Self::snapshot`].
    /// The cache's existing `MlxBuffer` allocations are reused — only their
    /// contents are overwritten, so the cache shape (max_seq_len, n_seqs,
    /// per-layer-slot vectors) MUST match the snapshot's source cache.
    /// Mismatches surface as length-comparison errors.
    ///
    /// # Errors
    ///
    /// Returns Err when:
    /// - the snapshot's slot count doesn't match `self`'s
    /// - any per-slot byte length disagrees (would mean a different
    ///   `cfg`-shape cache — caller bug)
    /// - any `as_slice` / `as_mut_slice` call fails
    pub fn restore_from(&mut self, snapshot: &HybridKvCacheSnapshot) -> Result<()> {
        let required = snapshot.full_attn_current_len.iter().flatten()
            .chain(snapshot.mtp.iter().flat_map(|mtp| mtp.current_len.iter()))
            .copied().max().unwrap_or(0);
        self.ensure_fa_backing(required as usize)?;
        anyhow::ensure!(
            snapshot.full_attn_k.len() == self.full_attn.len(),
            "restore_from: full_attn slot count mismatch ({} snapshot vs {} cache)",
            snapshot.full_attn_k.len(),
            self.full_attn.len()
        );
        anyhow::ensure!(
            snapshot.linear_conv.len() == self.linear_attn.len(),
            "restore_from: linear_attn slot count mismatch ({} snapshot vs {} cache)",
            snapshot.linear_conv.len(),
            self.linear_attn.len()
        );
        // iter-35 (sub-iter 23d-α): full_attn_tq must align with full_attn_k
        // count (snapshot producer iter-35 always pushes one entry per slot).
        anyhow::ensure!(
            snapshot.full_attn_tq.len() == snapshot.full_attn_k.len(),
            "restore_from: snapshot full_attn_tq.len ({}) != full_attn_k.len ({})",
            snapshot.full_attn_tq.len(),
            snapshot.full_attn_k.len()
        );
        for (slot, (k_snap, (v_snap, (tq_snap, len_snap)))) in self.full_attn.iter_mut().zip(
            snapshot.full_attn_k.iter().zip(
                snapshot.full_attn_v.iter().zip(
                    snapshot
                        .full_attn_tq
                        .iter()
                        .zip(snapshot.full_attn_current_len.iter()),
                ),
            ),
        ) {
            // ADR-027 sub-sub-iter 23c-α: Optional full-attn K/V on
            // BOTH source (iter-23a-β) AND destination (iter-23c-α).
            // Restore is a no-op when either side is None — matches
            // iter-30 TQ-only mode where SDPA reads slot.tq directly
            // and F32 backing is absent on both sides.
            if let (Some(k_buf), Some(dst_k)) = (k_snap, slot.k.as_mut()) {
                demand_backing::copy_rows(k_buf, dst_k, len_snap).context("restore full_attn.k")?;
            }
            if let (Some(v_buf), Some(dst_v)) = (v_snap, slot.v.as_mut()) {
                demand_backing::copy_rows(v_buf, dst_v, len_snap).context("restore full_attn.v")?;
            }
            // iter-35 (sub-iter 23d-α): TQ restore. Mirrors F32 path's
            // (Some,Some) source/destination guard. When source has TQ
            // (iter-34 production case under tq_kv_active=true) AND
            // destination slot has TQ buffers, copy all 4 byte payloads.
            if let (Some(tq_src), Some(tq_dst)) = (tq_snap, slot.tq.as_mut()) {
                demand_backing::copy_rows(&tq_src.k_packed, &mut tq_dst.k_packed, len_snap)
                    .context("restore full_attn.tq.k_packed")?;
                demand_backing::copy_rows(&tq_src.k_norms, &mut tq_dst.k_norms, len_snap)
                    .context("restore full_attn.tq.k_norms")?;
                demand_backing::copy_rows(&tq_src.v_packed, &mut tq_dst.v_packed, len_snap)
                    .context("restore full_attn.tq.v_packed")?;
                demand_backing::copy_rows(&tq_src.v_norms, &mut tq_dst.v_norms, len_snap)
                    .context("restore full_attn.tq.v_norms")?;
            }
            anyhow::ensure!(
                len_snap.len() == slot.current_len.len(),
                "restore_from: full_attn current_len shape mismatch"
            );
            for (index, &end) in len_snap.iter().enumerate() {
                slot.commit_written_rows(index, end);
            }
        }
        match (&snapshot.mtp, self.mtp_slot.as_mut()) {
            (Some(snap), Some(slot)) => {
                // ADR-027 sub-sub-iter 23c-α: Optional MTP K/V on
                // BOTH source (iter-23a-α) AND destination
                // (iter-23c-α). Restore is a no-op when either side is
                // None — matches iter-30 TQ-only mode.
                if let (Some(snap_k), Some(dst_k)) = (&snap.k, slot.k.as_mut()) {
                    demand_backing::copy_rows(snap_k, dst_k, &snap.current_len).context("restore mtp.k")?;
                }
                if let (Some(snap_v), Some(dst_v)) = (&snap.v, slot.v.as_mut()) {
                    demand_backing::copy_rows(snap_v, dst_v, &snap.current_len).context("restore mtp.v")?;
                }
                // iter-35: MTP TQ restore.
                if let (Some(tq_src), Some(tq_dst)) = (&snap.tq, slot.tq.as_mut()) {
                    demand_backing::copy_rows(&tq_src.k_packed, &mut tq_dst.k_packed, &snap.current_len)
                        .context("restore mtp.tq.k_packed")?;
                    demand_backing::copy_rows(&tq_src.k_norms, &mut tq_dst.k_norms, &snap.current_len)
                        .context("restore mtp.tq.k_norms")?;
                    demand_backing::copy_rows(&tq_src.v_packed, &mut tq_dst.v_packed, &snap.current_len)
                        .context("restore mtp.tq.v_packed")?;
                    demand_backing::copy_rows(&tq_src.v_norms, &mut tq_dst.v_norms, &snap.current_len)
                        .context("restore mtp.tq.v_norms")?;
                }
                anyhow::ensure!(
                    snap.current_len.len() == slot.current_len.len(),
                    "restore_from: mtp current_len shape mismatch"
                );
                for (index, &end) in snap.current_len.iter().enumerate() {
                    slot.commit_written_rows(index, end);
                }
            }
            (None, None) => {}
            (Some(_), None) | (None, Some(_)) => {
                anyhow::bail!(
                    "restore_from: mtp_slot presence mismatch between snapshot and cache"
                );
            }
        }
        for (slot, (conv_snap, rec_snap)) in self.linear_attn.iter_mut().zip(
            snapshot
                .linear_conv
                .iter()
                .zip(snapshot.linear_recurrent.iter()),
        ) {
            copy_buffer_bytes(conv_snap, &mut slot.conv_state).context("restore conv_state")?;
            copy_buffer_bytes(rec_snap, &mut slot.recurrent).context("restore recurrent")?;
            // ADR-040 M-QWEN: snapshots are parity-canonical (current
            // state assembled into the named fields), so restoring makes
            // the named fields current for EVERY slot.
            for f in slot.pp_flipped.iter_mut() {
                *f = false;
            }
        }
        Ok(())
    }

    /// ADR-017 Phase E.a B.5 — partial-position restore for LCP resume
    /// across requests with DIFFERENT max_seq_len.
    ///
    /// `restore_from` requires byte-equal slot K/V buffer sizes (same
    /// max_seq_len at snapshot time and restore time).  For LCP partial-
    /// prefill resume, the snapshot's source request and the new request
    /// typically have DIFFERENT prompt lengths and therefore different
    /// per-request `max_seq_len` allocations (see
    /// `engine_qwen35.rs::alloc_kv_cache_for_request` — `max_seq =
    /// (prompt_len + max_tokens + 64).max(128)`).  Byte-copy fails.
    ///
    /// `restore_partial` instead copies, per full-attn head, only the
    /// first `n_tokens` positions of K and V — the slot positions that
    /// hold the cached prefix at snapshot time.  The destination
    /// `max_seq_len` may be larger; the unused tail [n_tokens..max_seq]
    /// is left zero-initialised (which the kernel never reads thanks
    /// to `kL`-aware tile bounds).  Sets `slot.current_len[0] =
    /// n_tokens` for each full-attn slot.
    ///
    /// TQ-active mode (ADR-027 sub-iter 23d-γ): when a slot carries TQ
    /// buffers on both sides (`slot.tq` Some in snapshot AND cache),
    /// the same first-`n_tokens`-per-head partial copy is applied to
    /// `k_packed` / `v_packed` (U8) and `k_norms` / `v_norms` (F32) so
    /// the TQ-only decode/resume chain sees the restored prefix state.
    ///
    /// DeltaNet recurrent + conv state buffers are NOT sized to
    /// `max_seq_len` (they're sized to model dimensions only) — those
    /// are byte-copied directly via `copy_buffer_bytes`, same as
    /// `restore_from`.
    ///
    /// MTP slot: the first `n_tokens` positions are copied like the regular
    /// full-attn slots, but the MTP cursor is restored from the snapshot
    /// (clamped to `n_tokens`) rather than forced to `n_tokens`. Ordinary
    /// target forwards never write the MTP slot, so its cursor is
    /// independent of the target sequence length; forcing it would claim
    /// MTP K/V positions that were never written.
    ///
    /// # Errors
    ///
    /// * Slot count mismatch (different model architecture).
    /// * `n_tokens` exceeds either source or destination per-head
    ///   capacity.
    /// * Per-head buffer size derivation fails (snapshot or destination
    ///   not in `[n_kv_heads, max_seq, head_dim]` shape).
    pub fn restore_partial(
        &mut self,
        snapshot: &HybridKvCacheSnapshot,
        n_tokens: usize,
    ) -> Result<()> {
        self.ensure_fa_backing(n_tokens)?;
        anyhow::ensure!(
            snapshot.full_attn_k.len() == self.full_attn.len(),
            "restore_partial: full_attn slot count mismatch ({} snapshot vs {} cache)",
            snapshot.full_attn_k.len(),
            self.full_attn.len()
        );
        anyhow::ensure!(
            snapshot.linear_conv.len() == self.linear_attn.len(),
            "restore_partial: linear_attn slot count mismatch ({} snapshot vs {} cache)",
            snapshot.linear_conv.len(),
            self.linear_attn.len()
        );

        // iter-35 (sub-iter 23d-α) guard mirrored from `restore_from`:
        // snapshot producers always push one TQ entry per full-attn slot.
        anyhow::ensure!(
            snapshot.full_attn_tq.len() == snapshot.full_attn_k.len(),
            "restore_partial: snapshot full_attn_tq.len ({}) != full_attn_k.len ({})",
            snapshot.full_attn_tq.len(),
            snapshot.full_attn_k.len()
        );

        // Per-slot partial-position copy.  Each slot has shape
        // [n_kv_heads, max_seq_len, head_dim] with F32 elements.  Copy
        // first n_tokens positions per head.
        for (slot, (k_snap, (v_snap, tq_snap))) in self.full_attn.iter_mut().zip(
            snapshot.full_attn_k.iter().zip(
                snapshot
                    .full_attn_v
                    .iter()
                    .zip(snapshot.full_attn_tq.iter()),
            ),
        ) {
            // ADR-027 sub-sub-iter 23c-α: Optional full-attn K/V on
            // BOTH source AND destination. Restore is a no-op when
            // either side is None.
            if let (Some(k_buf), Some(dst_k)) = (k_snap, slot.k.as_mut()) {
                partial_copy_slot(k_buf, dst_k, n_tokens, "full_attn.k")?;
            }
            if let (Some(v_buf), Some(dst_v)) = (v_snap, slot.v.as_mut()) {
                partial_copy_slot(v_buf, dst_v, n_tokens, "full_attn.v")?;
            }
            // ADR-027 sub-iter 23d-γ (2026-08-03): TQ partial restore.
            // Without this branch an LCP resume under production
            // `tq_kv_active=true` left every TQ buffer ZERO-INITIALIZED
            // while `current_len` advanced past the boundary — the
            // resumed request attended over zeroed K/V for the entire
            // cached prefix (silent coherence corruption; surfaced as
            // the serve-side disk-persist panic investigation).
            // `partial_copy_slot` is dtype-size generic (raw u8 slices),
            // so the U8 packed buffers and the F32 norms buffers both
            // route through it; the norms buffer's innermost axis is
            // `norms_per_pos`, which the per-head stride math handles
            // identically.
            if let (Some(tq_src), Some(tq_dst)) = (tq_snap, slot.tq.as_mut()) {
                partial_copy_slot(
                    &tq_src.k_packed,
                    &mut tq_dst.k_packed,
                    n_tokens,
                    "full_attn.tq.k_packed",
                )?;
                partial_copy_slot(
                    &tq_src.k_norms,
                    &mut tq_dst.k_norms,
                    n_tokens,
                    "full_attn.tq.k_norms",
                )?;
                partial_copy_slot(
                    &tq_src.v_packed,
                    &mut tq_dst.v_packed,
                    n_tokens,
                    "full_attn.tq.v_packed",
                )?;
                partial_copy_slot(
                    &tq_src.v_norms,
                    &mut tq_dst.v_norms,
                    n_tokens,
                    "full_attn.tq.v_norms",
                )?;
            }
            // current_len[0] = n_tokens (the LCP boundary the snapshot
            // was taken at; subsequent prefill chunks will write at
            // positions [n_tokens..]).
            anyhow::ensure!(
                !slot.current_len.is_empty(),
                "restore_partial: slot.current_len is empty"
            );
            for index in 0..slot.current_len.len() {
                slot.commit_written_rows(index, n_tokens as u32);
            }
        }

        // MTP slot (when present).
        match (&snapshot.mtp, self.mtp_slot.as_mut()) {
            (Some(snap), Some(slot)) => {
                // ADR-027 sub-sub-iter 23c-α: Optional MTP K/V on BOTH
                // source AND destination.
                if let (Some(snap_k), Some(dst_k)) = (&snap.k, slot.k.as_mut()) {
                    partial_copy_slot(snap_k, dst_k, n_tokens, "mtp.k")?;
                }
                if let (Some(snap_v), Some(dst_v)) = (&snap.v, slot.v.as_mut()) {
                    partial_copy_slot(snap_v, dst_v, n_tokens, "mtp.v")?;
                }
                // ADR-027 sub-iter 23d-γ: MTP TQ partial restore (same
                // gap + same fix as the full-attn slots above).
                if let (Some(tq_src), Some(tq_dst)) = (&snap.tq, slot.tq.as_mut()) {
                    partial_copy_slot(
                        &tq_src.k_packed,
                        &mut tq_dst.k_packed,
                        n_tokens,
                        "mtp.tq.k_packed",
                    )?;
                    partial_copy_slot(
                        &tq_src.k_norms,
                        &mut tq_dst.k_norms,
                        n_tokens,
                        "mtp.tq.k_norms",
                    )?;
                    partial_copy_slot(
                        &tq_src.v_packed,
                        &mut tq_dst.v_packed,
                        n_tokens,
                        "mtp.tq.v_packed",
                    )?;
                    partial_copy_slot(
                        &tq_src.v_norms,
                        &mut tq_dst.v_norms,
                        n_tokens,
                        "mtp.tq.v_norms",
                    )?;
                }
                anyhow::ensure!(
                    !slot.current_len.is_empty(),
                    "restore_partial: mtp slot.current_len is empty"
                );
                anyhow::ensure!(
                    snap.current_len.len() == slot.current_len.len(),
                    "restore_partial: mtp current_len shape mismatch ({} snapshot vs {} cache)",
                    snap.current_len.len(),
                    slot.current_len.len()
                );
                let boundary = u32::try_from(n_tokens)
                    .context("restore_partial: n_tokens exceeds u32 cursor range")?;
                for (index, &src) in snap.current_len.iter().enumerate() {
                    slot.commit_written_rows(index, src.min(boundary));
                }
            }
            (None, None) => {}
            (Some(_), None) | (None, Some(_)) => {
                anyhow::bail!(
                    "restore_partial: mtp_slot presence mismatch between snapshot and cache"
                );
            }
        }

        // DeltaNet conv + recurrent state are NOT sized to max_seq_len
        // (they're per-head/per-model dimensions only) — byte-copy
        // directly.  Snapshot taken at any prompt position has correct
        // recurrent state at THAT position; we want exactly that state.
        for (slot, (conv_snap, rec_snap)) in self.linear_attn.iter_mut().zip(
            snapshot
                .linear_conv
                .iter()
                .zip(snapshot.linear_recurrent.iter()),
        ) {
            copy_buffer_bytes(conv_snap, &mut slot.conv_state)
                .context("restore_partial conv_state")?;
            copy_buffer_bytes(rec_snap, &mut slot.recurrent)
                .context("restore_partial recurrent")?;
            // ADR-040 M-QWEN: snapshot is parity-canonical → named fields
            // become current for every slot after restore.
            for f in slot.pp_flipped.iter_mut() {
                *f = false;
            }
        }
        Ok(())
    }

    /// Total allocated bytes across all slots (for memory accounting / logs).
    pub fn total_bytes(&self) -> usize {
        let mut n = self.full_attn_bytes_breakdown().total_bytes();
        for s in &self.linear_attn {
            n += s.conv_state.element_count() * 4
                + s.conv_state_scratch.element_count() * 4
                + s.recurrent.element_count() * 4
                + s.recurrent_scratch.element_count() * 4;
            // ADR-034 task #90 Step 2 (2026-05-21) — count capture
            // buffer when allocated (None in non-spec mode = 0 bytes).
            if let Some(buf) = s.capture_states.as_ref() {
                n += buf.element_count() * 4;
            }
            // ADR-034 task #90 Step 4c (2026-05-21) — count conv capture
            // companion buffer when allocated.
            if let Some(buf) = s.conv_capture_states.as_ref() {
                n += buf.element_count() * 4;
            }
        }
        n
    }
}

/// DeltaNet conv1d input channel count = Q + K + V total per-token width:
///
///   conv_channels = 2 * (n_k_heads * D_k) + n_v_heads * D_v
///
/// For Qwen3.5-MoE: 2*16*128 + 32*128 = 8192.
/// For Qwen3.5 dense: 2*16*128 + 48*128 = 10240.
pub fn conv_channels_for(cfg: &Qwen35Config) -> u32 {
    2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
        + cfg.linear_num_value_heads * cfg.linear_value_head_dim
}

fn full_attn_slot_from_roots(
    roots: Vec<MlxBuffer>,
    n_seqs: u32,
    tq: bool,
    norms: u32,
) -> FullAttnKvSlot {
    let (k, v, tq) = if tq {
        (None, None, Some(tq_full_attn_from_roots(roots, norms)))
    } else {
        debug_assert_eq!(roots.len(), 2);
        let mut roots = roots.into_iter();
        (
            Some(roots.next().expect("planned K")),
            Some(roots.next().expect("planned V")),
            None,
        )
    };
    FullAttnKvSlot {
        k,
        v,
        tq,
        current_len: vec![0; n_seqs as usize],
        initialized_len: vec![0; n_seqs as usize],
    }
}

fn linear_attn_slot_from_roots(roots: Vec<MlxBuffer>, n_seqs: u32) -> LinearAttnStateSlot {
    debug_assert_eq!(roots.len(), 4);
    let mut roots = roots.into_iter();
    LinearAttnStateSlot {
        conv_state: roots.next().expect("planned conv"),
        conv_state_scratch: roots.next().expect("planned conv scratch"),
        recurrent: roots.next().expect("planned recurrent"),
        recurrent_scratch: roots.next().expect("planned recurrent scratch"),
        capture_states: None,
        conv_capture_states: None,
        pp_flipped: vec![false; n_seqs as usize],
    }
}

fn tq_full_attn_from_roots(roots: Vec<MlxBuffer>, norms_per_pos: u32) -> TqFullAttnKvBuffers {
    debug_assert_eq!(roots.len(), 4);
    let mut roots = roots.into_iter();
    TqFullAttnKvBuffers {
        k_packed: roots.next().expect("planned TQ K packed"),
        k_norms: roots.next().expect("planned TQ K norms"),
        v_packed: roots.next().expect("planned TQ V packed"),
        v_norms: roots.next().expect("planned TQ V norms"),
        norms_per_pos,
    }
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-027 Phase B iter-7 — TQ-active full-attn KV buffer infra (additive)
// ──────────────────────────────────────────────────────────────────────────
//
// Qwen full-attention TQ storage extends the native three-axis kernel layout
// with an outer sequence/agent axis. The production allocator, cache writer,
// decode attention, prefill resume, and persistence paths all consume this
// representation directly; F32 buffers exist only in the explicit opt-out
// regime.

/// ADR-027 Phase B iter-7 — TQ-active K/V buffer set for one full-attn
/// slot (qwen35). Holds Hadamard-rotated 8-bit-quantized K/V indices and
/// per-position F32 norms.
///
/// Shape convention matches the qwen35 F32 cache layout (4D with `n_seqs`
/// as the outer axis), differing from Gemma's HbKvBuffers shape which is
/// 3D (no batch axis). The mlx-native `flash_attn_vec_tq_hb` kernel reads
/// the inner three axes `[n_kv_heads, max_seq_len, head_dim]` per
/// sequence; the n_seqs outer dimension is consumed at the call site.
///
/// Constructed by [`alloc_tq_full_attn_buffers`] and installed by the
/// `HybridKvCache` allocator when TQ mode is active.
pub struct TqFullAttnKvBuffers {
    /// Byte-packed K indices `[n_seqs, n_kv_heads, max_seq_len, head_dim]`
    /// U8.  One byte per element (8-bit Lloyd-Max codebook index).
    pub k_packed: MlxBuffer,
    /// K per-(seq, head, position) F32 norms.  Shape:
    /// `[n_seqs, n_kv_heads, max_seq_len, norms_per_pos]` F32.
    /// At head_dim=256 (qwen35 / qwen35moe) `norms_per_pos = 1`;
    /// at head_dim=512 it would be 2 (matches Gemma's formula).
    pub k_norms: MlxBuffer,
    /// Byte-packed V indices, same shape as `k_packed`.
    pub v_packed: MlxBuffer,
    /// V per-(seq, head, position) F32 norms, same shape as `k_norms`.
    pub v_norms: MlxBuffer,
    /// Number of F32 norms per position (1 for head_dim=256;
    /// 2 for head_dim=512).  Cached so SDPA dispatch (iter-8) doesn't
    /// recompute from `head_dim`.
    pub norms_per_pos: u32,
}

struct TqFullAttnSlotViews {
    k_packed: MlxBuffer,
    k_norms: MlxBuffer,
    v_packed: MlxBuffer,
    v_norms: MlxBuffer,
}

/// One slot's TQ-HB decode attention, ready to bind to its Q, output and
/// split-K scratch (see [`FullAttnKvSlot::tq_decode_row_for_slot`]).
pub(crate) struct TqDecodeRow {
    views: TqFullAttnSlotViews,
    params: mlx_native::ops::flash_attn_vec_tq_hb::FlashAttnVecTqHbParams,
    kernel: TqHbRowKernel,
}

impl TqDecodeRow {
    /// The `flash_attn_vec_tq_hb_rows` row reading the pre-rotated `q`
    /// (`[num_heads, head_dim]`) and writing the rotated-domain `output`.
    pub(crate) fn bind<'a>(
        &'a self,
        q: &'a MlxBuffer,
        output: &'a MlxBuffer,
        tmp: &'a MlxBuffer,
    ) -> TqHbDecodeRow<'a> {
        TqHbDecodeRow {
            q,
            k_packed: &self.views.k_packed,
            k_norms: &self.views.k_norms,
            v_packed: &self.views.v_packed,
            v_norms: &self.views.v_norms,
            output,
            tmp,
            params: self.params,
            kernel: self.kernel,
        }
    }
}

impl TqFullAttnKvBuffers {
    /// Zero-copy views for one sequence in the outer `n_seqs` axis. The MLX
    /// kernels remain single-sequence kernels; Metal buffer offsets select
    /// the agent slot without changing their math.
    fn slot_views(
        &self,
        slot_id: crate::serve::multi_seq_kv::SlotId,
        n_kv_heads: u32,
        cache_capacity: u32,
        head_dim: u32,
    ) -> Result<TqFullAttnSlotViews> {
        let n_seqs = self.k_packed.shape().first().copied().unwrap_or(0);
        anyhow::ensure!(
            (slot_id.0 as usize) < n_seqs,
            "TQ slot {} out of range for n_seqs={n_seqs}",
            slot_id.0
        );
        let packed_elems = (n_kv_heads as usize)
            .checked_mul(cache_capacity as usize)
            .and_then(|value| value.checked_mul(head_dim as usize))
            .ok_or_else(|| anyhow!("TQ packed slot extent overflow"))?;
        let norms_elems = (n_kv_heads as usize)
            .checked_mul(cache_capacity as usize)
            .and_then(|value| value.checked_mul(self.norms_per_pos as usize))
            .ok_or_else(|| anyhow!("TQ norm slot extent overflow"))?;
        let packed_offset = (slot_id.0 as u64)
            .checked_mul(packed_elems as u64)
            .ok_or_else(|| anyhow!("TQ packed slot offset overflow"))?;
        let norms_offset = (slot_id.0 as u64)
            .checked_mul(norms_elems as u64)
            .and_then(|value| value.checked_mul(std::mem::size_of::<f32>() as u64))
            .ok_or_else(|| anyhow!("TQ norm slot offset overflow"))?;
        Ok(TqFullAttnSlotViews {
            k_packed: self.k_packed.slice_view(packed_offset, packed_elems),
            k_norms: self.k_norms.slice_view(norms_offset, norms_elems),
            v_packed: self.v_packed.slice_view(packed_offset, packed_elems),
            v_norms: self.v_norms.slice_view(norms_offset, norms_elems),
        })
    }
}

/// Number of F32 norms per (seq, head, position) for a given head_dim.
/// Mirrors mlx-native's formula at `forward_mlx.rs:2326`:
/// `(head_dim / 256).max(1)`.
///
/// Returns 1 for head_dim ∈ [1, 256] (qwen35 + qwen35moe production at
/// head_dim=256).  Returns 2 for head_dim=512.  Returns 3 for head_dim
/// ∈ [768, 1023] etc. — but production qwen35 head_dim is always 256,
/// so this is conservative future-proofing only.
#[inline]
pub fn tq_norms_per_pos_for(head_dim: u32) -> u32 {
    (head_dim / 256).max(1)
}

/// Allocate one full-attn slot's worth of TQ-active K/V buffers (U8
/// packed + F32 norms) for overwrite. Mirrors the production shape
/// the mlx-native `flash_attn_vec_tq_hb` kernel consumes per sequence,
/// extended with the qwen35 `n_seqs` outer axis.
///
/// **Iter-7 scope:** standalone allocator only — no `HybridKvCache`
/// integration yet.  Iter-8 wires this into the per-slot allocator.
///
/// # Errors
///
/// Returns an error if any buffer allocation fails or if `max_seq_len`
/// or `n_seqs` is zero (mirrors `HybridKvCache::new`'s preflight).
pub fn alloc_tq_full_attn_buffers(
    cfg: &Qwen35Config,
    device: &MlxDevice,
    max_seq_len: u32,
    n_seqs: u32,
) -> Result<TqFullAttnKvBuffers> {
    let (roots, norms) = allocation_plan::tq_roots(cfg, max_seq_len, n_seqs)?;
    let buffers = allocation_plan::allocate_roots_with(&roots, |root| root.allocate(device))?;
    Ok(tq_full_attn_from_roots(buffers, norms))
}

/// Total bytes the TQ-active full-attn slot occupies (sum of all 4
/// buffers).  Useful for memory accounting + the parity test.
impl TqFullAttnKvBuffers {
    pub fn total_bytes(&self) -> usize {
        self.k_packed.byte_len()
            + self.k_norms.byte_len()
            + self.v_packed.byte_len()
            + self.v_norms.byte_len()
    }
}

impl std::fmt::Debug for TqFullAttnKvBuffers {
    /// Surface only counts + total bytes — `MlxBuffer` does not implement
    /// `Debug` (Metal device handles can't be safely printed). Mirrors
    /// the `HybridKvCacheSnapshot` Debug impl above.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TqFullAttnKvBuffers")
            .field("k_packed_bytes", &self.k_packed.byte_len())
            .field("k_norms_bytes", &self.k_norms.byte_len())
            .field("v_packed_bytes", &self.v_packed.byte_len())
            .field("v_norms_bytes", &self.v_norms.byte_len())
            .field("norms_per_pos", &self.norms_per_pos)
            .field("total_bytes", &self.total_bytes())
            .finish()
    }
}

/// Compute the F32 K+V byte count for one full-attn slot at the given
/// shape.  Matches the production F32 allocation-plan formula.  Used
/// by the iter-7 parity test to assert the TQ savings ratio.
pub fn full_attn_slot_f32_bytes(cfg: &Qwen35Config, max_seq_len: u32, n_seqs: u32) -> usize {
    let elems = (n_seqs as usize)
        * (cfg.num_key_value_heads as usize)
        * (max_seq_len as usize)
        * (cfg.head_dim as usize);
    // K + V, 4 bytes each (F32).
    2 * elems * std::mem::size_of::<f32>()
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A2a iter-2a — MultiSeqKvCache impl for HybridKvCache.
//
// Scope (per dossier §4 iter-2a + §2.10 R1):
//   * FULL-ATTENTION slot lift + MTP slot lift.  Both buffers carry
//     `n_seqs` as the outermost axis in their 4-D shape (kv_cache.rs:
//     2226-2236), and their per-seq cursor is `current_len: Vec<u32>`
//     of length `n_seqs` (kv_cache.rs:2213, 2247).  No new kernels
//     needed for the iter-2a surface (which mutates cursors only —
//     buffer-content writes land in Phase B iter-3 forward-path slot
//     threading per ADR-040 §2.2 + dossier §2.10 R2).
//
//   * LINEAR-ATTENTION: DEFERRED to Phase A2b.  Per dossier §2.1.4
//     and §2.10 R1, the spec-decode capture buffer at
//     kv_cache.rs:1476-1480 has the n_tokens_max axis OUTSIDE n_seqs,
//     and the `rollback_la_to` guard at kv_cache.rs:1567 explicitly
//     errors when `n_seqs > 1`.  The recurrent state alone scales
//     linearly (H1 verifies this), but `LinearAttnStateSlot` has no
//     logical "cursor" — recurrent state is updated in-kernel during
//     decode, not via a per-call cursor bump.  Therefore the trait's
//     `append_for_seq` / `drop_seq` on linear-attn slots are no-ops
//     in Phase A2a (the trait mutates cursors only; the linear-attn
//     state will be lifted when Phase A2b reshapes the capture buffer
//     and lifts the rollback guard).
//
//   * `fork_seq` cross-slot: DEFERRED to Phase A2b/A2c.  Per dossier
//     §2.10 R5, same-buffer cross-region memcpy via
//     `dispatch_kv_cache_copy_seq_*` is a NEW kernel pattern that
//     needs its own unit-test arc.  Phase A2a returns `SlotOom` for
//     any cross-slot fork to signal "kernel-dispatch path not yet
//     implemented"; the same-slot (`src == dst`) case is a no-op
//     success.  This is a sequenced contract, not a stub: the impl
//     ships as soon as the kernel arc lands.  Per cfa-finding-F2
//     (no `Err::NotImplemented` variant on `MultiSeqError`) we re-use
//     the existing `SlotOom` discriminant with sentinel byte values
//     `(needed_bytes=0, budget_bytes=0)` — operators reading the
//     error message see a clear "out of memory" shape that maps to
//     the Decision #19 429 + Retry-After upstream path while iter-A2c
//     wires the real kernel dispatch.
//
//   * Persistor multi-seq round-trip test: deferred to Phase A2a
//     follow-up (the persistor wire format at
//     `qwen35_hybrid_persistor.rs:171-175` already threads `n_seqs`,
//     but the test lives in a different file tree under
//     `src/serve/kv_persist/families/` and is out of scope for the
//     `src/inference/models/qwen35/kv_cache.rs`-only edit boundary
//     of Phase A2a).
//
// LayoutNotSupported is NEVER returned: HybridKvCache only supports
// `SeparateSlots`, and `Paged` is an alternate construction that this
// type does not expose.  Bounds-first ordering per iter-1.5
// cfa-finding-F5 is preserved across all four methods.
// ──────────────────────────────────────────────────────────────────────────

/// ADR-059 — write one graft bank side's rows into a full-attention
/// slot buffer for one physical slot.
///
/// Bank rows are `[n_slots, n_kv_heads, head_dim]` (position-major); the
/// cache buffer is `[n_seqs, n_kv_heads, max_seq_len, head_dim]`
/// (head-major with the position axis innermost). Element destination
/// for (slot `s`, head `h`, position `p`) is
/// `((s * n_kv_heads + h) * max_seq_len + p) * head_dim`.
///
/// Geometry is re-asserted at the buffer level (the bind already checked
/// it against the model GGUF): the buffer's per-position element count
/// must equal the bank's `n_kv_heads * head_dim`, and the row length
/// must be exactly `n_slots` positions.
fn splice_rows_into_buffer(
    buffer: &mut MlxBuffer,
    rows: &[f32],
    slot_idx: usize,
    n_slots: u32,
    bank_heads: usize,
    bank_head_dim: usize,
    max_seq_len: usize,
    n_seqs: usize,
    graph_layer: usize,
    side: &str,
) -> Result<()> {
    let per_pos = buffer.element_count() / (n_seqs * max_seq_len);
    anyhow::ensure!(
        per_pos == bank_heads * bank_head_dim,
        "splice_graft_for_slot: layer {graph_layer} {side} geometry mismatch: \
         buffer holds {per_pos} elements per position, bank holds \
         {}x{}={}",
        bank_heads,
        bank_head_dim,
        bank_heads * bank_head_dim
    );
    anyhow::ensure!(
        rows.len() == n_slots as usize * per_pos,
        "splice_graft_for_slot: layer {graph_layer} {side} row length {} != \
         n_slots({n_slots}) x {per_pos}",
        rows.len()
    );
    let cache = buffer
        .as_mut_slice::<f32>()
        .with_context(|| format!("splice_graft_for_slot: layer {graph_layer} {side}"))?;
    for p in 0..n_slots as usize {
        for h in 0..bank_heads {
            let src_start = p * per_pos + h * bank_head_dim;
            let src = &rows[src_start..src_start + bank_head_dim];
            let dst = ((slot_idx * bank_heads + h) * max_seq_len + p) * bank_head_dim;
            cache[dst..dst + bank_head_dim].copy_from_slice(src);
        }
    }
    Ok(())
}

impl crate::serve::multi_seq_kv::MultiSeqKvCache for HybridKvCache {
    fn layout(&self) -> crate::serve::multi_seq_kv::MultiSeqLayout {
        crate::serve::multi_seq_kv::MultiSeqLayout::SeparateSlots
    }

    fn slot_count(&self) -> u32 {
        // `HybridKvCache::n_seqs` is already `u32` (kv_cache.rs:695); no cast.
        self.n_seqs
    }

    fn seq_len(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<u32, crate::serve::multi_seq_kv::MultiSeqError> {
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // Per dossier §4 iter-2a step 2: full-attn cursors are
        // homogeneous across full_attn slots in production (every
        // full-attn layer advances together per token).  Reading from
        // `full_attn[0]` is the canonical source. The optional MTP cache has
        // an independent speculative cursor: ordinary verifier prefill does
        // not advance it, while proposal processing does. It must never be
        // included in the public verifier-length invariant. If `full_attn`
        // is empty (degenerate config — Qwen35 production always has at
        // least one full-attn layer), fall back to 0 to keep the trait total.
        if self.full_attn.is_empty() {
            return Ok(0);
        }
        let canonical = self.full_attn[0].current_len[slot.0 as usize];

        // iter-2.5 C4: defensive cursor-homogeneity check.  Production
        // wiring MUST keep `current_len[slot.0]` identical across all
        // `full_attn[i]` (and the MTP slot if present) because
        // `append_for_seq` bumps them in lockstep.  A desync
        // (checkpoint replay, partial rollback, kernel error) would
        // silently lie via this accessor — debug builds fail-fast so
        // the desync is caught in dev/CI; release builds trust the
        // invariant and return the canonical_0 reading (consistent
        // runtime behaviour, no panic, no Result-shape change).  If a
        // future incident reveals desync in prod, escalate to a
        // Result-return that includes the per-layer cursor vector.
        debug_assert!(
            self.full_attn
                .iter()
                .all(|s| s.current_len[slot.0 as usize] == canonical),
            "HybridKvCache::seq_len({:?}): current_len desynchronized across \
             full_attn layers; canonical=full_attn[0].current_len[{}]={} but \
             at least one slot disagrees",
            slot,
            slot.0,
            canonical
        );
        Ok(canonical)
    }

    fn append_for_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        n_tokens: u32,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds (iter-1.5 cfa-finding-F5 ordering).
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots is the only layout HybridKvCache supports
        //    — no LayoutNotSupported branch.
        // Metadata only: this acknowledges rows prepared by the caller. Actual
        // GPU/copy writers materialize before access and publish initialized_len.
        // Advancing this cursor alone never initializes or copies FA backing.
        //
        // ADR-040 Phase A2a scope: bump current_len across all full_attn
        // slots + the MTP slot.  Linear-attn cursor lift is DEFERRED to
        // Phase A2b — `LinearAttnStateSlot` has no logical cursor and the
        // `rollback_la_to` guard at kv_cache.rs:1567 explicitly rejects
        // n_seqs > 1 until the capture-buffer layout is re-derived.
        for slot_data in &mut self.full_attn {
            let cur = &mut slot_data.current_len[slot.0 as usize];
            *cur = cur.saturating_add(n_tokens);
        }
        if let Some(ref mut mtp) = self.mtp_slot {
            let cur = &mut mtp.current_len[slot.0 as usize];
            *cur = cur.saturating_add(n_tokens);
        }
        Ok(())
    }

    fn drop_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds (iter-1.5 cfa-finding-F5 ordering).
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only — no LayoutNotSupported.
        // 3. Budget: drop is a pure release; SlotOom is unreachable here
        //    (per trait doc-comment at multi_seq_kv.rs:396-399).
        //
        // ADR-040 Phase A2a scope: zero current_len[slot] across all
        // full_attn slots + MTP.  Do NOT zero recurrent state — that is
        // Phase A2b's responsibility, gated on the `rollback_la_to`
        // guard at kv_cache.rs:1567 being lifted.  The recurrent state
        // remains at its prior contents; the next forward pass that
        // touches `slot` will overwrite per the linear-attn kernel's
        // ping-pong protocol (recurrent ↔ recurrent_scratch).  This is
        // sound for Phase A2a's full-attn-only forward routing because
        // forward paths under multi-seq do not yet dispatch linear-attn
        // (see Phase B iter-3 + dossier §2.10 R2).
        for slot_data in &mut self.full_attn {
            slot_data.current_len[slot.0 as usize] = 0;
        }
        if let Some(ref mut mtp) = self.mtp_slot {
            mtp.current_len[slot.0 as usize] = 0;
        }
        // ADR-059: dropping a slot releases its graft region — the next
        // request on this slot is ungrafted until an explicit re-splice.
        self.graft_len[slot.0 as usize] = 0;
        self.advance_slot_state_generation(slot.0 as usize);
        Ok(())
    }
}
