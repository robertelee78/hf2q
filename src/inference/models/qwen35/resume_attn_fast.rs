//! Fast Qwen prefill attention on persisted TQ-only full-attention slots,
//! for cold or resumed chunks with more than 32 queries.
//!
//! Route (c) ([`super::gpu_full_attn::apply_flash_attn_prefill_seq_major_resume_via_tq_cache_for_slot`])
//! allocates eight fresh buffers per FA layer (the F32 K/V dequant temps,
//! BF16 Q/K/V/out and the F32 result, about 60 MiB at `cur_len` 2048 and 132
//! MiB at 8192 for 512 queries). `MlxDevice::alloc_buffer` zero-fills every
//! byte on the CPU and registers each buffer with the residency set, and the
//! route ends in a host wait, so all of that is serial with the GPU.
//!
//! With `HF2Q_QWEN_RESUME_ATTN_FAST` on (the default), the route keeps the
//! same per-tensor transforms and attention/output arithmetic:
//! - the BF16 Q and output buffers come from the prefill's
//!   [`FaPrefillArena`];
//! - two F32 token tiles (at most 2048 rows each) dequantize and inverse-rotate
//!   K/V before casting into unchanged full-history BF16 K/V roots;
//! - joint segments borrow one forward-owned output and history workspace;
//!   ordinary prefills lazily allocate their own [`ResumeTqScratch`];
//! - barriers order dequant, cast, staging reuse and the BF16 bridge in one
//!   command buffer, committed without a host wait.
//!   The layer's ops6-7 consumes the result in queue order and keeps its own
//!   wait.
//!
//! Every element the attention reads is written earlier in the same layer,
//! so reused storage gives the bytes of fresh storage: outputs are bitwise
//! identical. The scratch lives until the forward's terminal wait, so no
//! buffer an in-flight command buffer references is dropped (the iter58b
//! residency-rescission contract of [`FaPrefillArena`]).
//!
//! Outside `forward_gpu_impl` (no arena: MTP drafts, decode, the source
//! teacher, direct helpers) route (c) is unchanged, as it is everywhere with
//! the switch off.

use std::sync::LazyLock;

use anyhow::{anyhow, Context, Result};
use mlx_native::ops::elementwise::{cast, CastDirection};
use mlx_native::{CommandEncoder, KernelRegistry, MlxBuffer, MlxDevice};

use super::gpu_full_attn::{
    encode_flash_attn_prefill_seq_major_resume_prepared, validate_flash_attn_prefill_resume_shape,
    FaResumeBridgeBuffers,
};
use super::joint_step_options::parse_switch;
use super::kv_cache::FullAttnKvSlot;
use super::FaPrefillArena;
use crate::serve::multi_seq_kv::SlotId;

mod workspace;
pub(crate) use workspace::{ResumeTqScratch, ResumeTqWorkspace, RESUME_TQ_HISTORY_TILE_ROWS};


/// Kill switch, default on: unset, blank or `1`/`on`/`true` takes the fast
/// route; `0`/`off`/`false` keeps route (c) as it was.
pub(crate) const QWEN_RESUME_ATTN_FAST_ENV: &str = "HF2Q_QWEN_RESUME_ATTN_FAST";

/// Parse the switch; unset or blank is on, and an invalid value warns and
/// keeps the default (on).
pub(crate) fn parse_resume_attn_fast(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(_) => parse_switch(QWEN_RESUME_ATTN_FAST_ENV, raw).unwrap_or_else(|error| {
            tracing::warn!(
                error,
                fallback = true,
                "invalid Qwen resumed-prefill attention switch"
            );
            true
        }),
    }
}

static RESUME_ATTN_FAST: LazyLock<bool> = LazyLock::new(|| {
    parse_resume_attn_fast(std::env::var(QWEN_RESUME_ATTN_FAST_ENV).ok().as_deref())
});

/// Whether `HF2Q_QWEN_RESUME_ATTN_FAST` is on (read once per process). Test
/// builds honour a [`ForceResumeAttnRoute`] scope on the calling thread first.
pub(crate) fn resume_attn_fast_enabled() -> bool {
    *RESUME_ATTN_FAST
}

/// The arena's buffers for one TQ layer, allocating the
/// [`ResumeTqScratch`] on the prefill's first TQ FA layer. Every FA
/// layer of one prefill attends the same `(seq_len, kv_seq_len)`; a
/// different shape is a caller bug and errors.
fn arena_buffers<'a>(
    arena: &'a mut FaPrefillArena,
    device: &MlxDevice,
    seq_len: u32,
    kv_seq_len: u32,
) -> Result<(FaResumeBridgeBuffers<'a>, &'a MlxBuffer, &'a MlxBuffer)> {
    match &arena.resume_tq {
        Some(scratch) if scratch.seq_len != seq_len || scratch.kv_seq_len != kv_seq_len => {
            return Err(anyhow!(
                "resume scratch was allocated for seq_len {} / kv_seq_len {} in this \
                 prefill, but a layer attends seq_len {seq_len} / kv_seq_len {kv_seq_len}",
                scratch.seq_len,
                scratch.kv_seq_len
            ));
        }
        Some(_) => {}
        None => {
            // Cold history fits the existing head-major K/V roots. Reuse
            // them instead of allocating a second pair of BF16 buffers.
            let history_buffers = (kv_seq_len <= arena.seq_capacity)
                .then_some((&arena.k_bf16_hm, &arena.v_bf16_hm));
            arena.resume_tq = Some(ResumeTqScratch::new(
                device,
                seq_len,
                kv_seq_len,
                arena.n_heads,
                arena.n_kv_heads,
                arena.head_dim,
                arena.shared_resume.as_ref(),
                history_buffers,
            )?);
        }
    }
    let arena: &FaPrefillArena = arena;
    let scratch = arena
        .resume_tq
        .as_ref()
        .ok_or_else(|| anyhow!("resume scratch missing after allocation"))?;
    Ok((
        FaResumeBridgeBuffers {
            q_bf16_seq: &arena.q_bf16_seq,
            q_bf16_hm: &arena.q_bf16_hm,
            k_bf16: &scratch.k_bf16,
            v_bf16: &scratch.v_bf16,
            out_bf16_hm: &arena.out_bf16_hm,
            out_seq: &scratch.out_seq,
        },
        &scratch.k_f32_tile,
        &scratch.v_f32_tile,
    ))
}

/// Encode route (c) for one FA layer into `enc` on the arena's scratch,
/// without committing: the unrotated TQ dequant of K and V over `[0, L)`,
/// a barrier, then the BF16 bridge. Returns (a clone of) the F32
/// `[seq_len, n_heads, head_dim]` result.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_resume_via_tq_cache_fast(
    enc: &mut CommandEncoder,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    slot: &FullAttnKvSlot,
    q_seq_major: &MlxBuffer,
    seq_len: u32,
    cur_len: u32,
    kv_seq_len: u32,
    cache_capacity: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    slot_id: SlotId,
    arena: &mut FaPrefillArena,
) -> Result<MlxBuffer> {
    if slot.tq.is_none() {
        return Err(anyhow!(
            "apply_flash_attn_prefill_seq_major_resume_via_tq_cache_fast: slot.tq is None — \
             slot was not constructed in TQ-active mode. Caller routing bug."
        ));
    }
    // Route (c) attends tight temps: kv_capacity = kv_seq_len.
    validate_flash_attn_prefill_resume_shape(seq_len, cur_len, kv_seq_len, kv_seq_len, head_dim)?;
    arena.validate_fits(seq_len, n_heads, n_kv_heads, head_dim)?;
    let (bufs, k_tile, v_tile) = arena_buffers(arena, device, seq_len, kv_seq_len)?;

    // WAR against the preceding segment, including a carried concurrent
    // encoder. All roots remain owned until the forward's checked drain.
    enc.memory_barrier();
    for start_pos in (0..kv_seq_len).step_by(RESUME_TQ_HISTORY_TILE_ROWS as usize) {
        let n_tokens = (kv_seq_len - start_pos).min(RESUME_TQ_HISTORY_TILE_ROWS);
        for (is_k, tile) in [(true, k_tile), (false, v_tile)] {
            // Caller-owned roots, not allocating dequant helpers: pooled
            // allocations in this loop would all survive until the next reset.
            // The native dequant/FWHT params are immutable inline encoder bytes.
            slot.dequant_seq_into_f32_unrotated_for_slot(
                is_k,
                n_tokens,
                start_pos,
                cache_capacity,
                n_kv_heads,
                head_dim,
                slot_id,
                tile,
                enc,
                registry,
                device,
            )
            .with_context(|| {
                format!(
                    "dequant {} history tile at {start_pos} ({n_tokens} rows) → F32 unrotated",
                    if is_k { "K" } else { "V" }
                )
            })?;
        }
        enc.memory_barrier();
        let head_elems = n_tokens as usize * head_dim as usize;
        for (tile, destination) in [(k_tile, bufs.k_bf16), (v_tile, bufs.v_bf16)] {
            for head in 0..n_kv_heads as usize {
                // A short tail is packed tightly in the tile, while each
                // destination head keeps the full segment's history stride.
                let source = tile.slice_view((head * head_elems * 4) as u64, head_elems);
                let dst_offset = (head * kv_seq_len as usize + start_pos as usize)
                    * head_dim as usize * 2;
                let destination = destination.slice_view(dst_offset as u64, head_elems);
                cast(
                    enc,
                    registry,
                    device.metal_device(),
                    &source,
                    &destination,
                    head_elems,
                    CastDirection::F32ToBF16,
                )
                .context("cast resumed TQ history tile to BF16")?;
            }
        }
        // Both tiles' last readers are the casts above. Complete them before
        // the next range overwrites the same F32 storage; also publishes K/V
        // to the BF16 bridge after the final tile.
        enc.memory_barrier();
    }
    encode_flash_attn_prefill_seq_major_resume_prepared(
        enc,
        device,
        registry,
        q_seq_major,
        &bufs,
        seq_len,
        cur_len,
        kv_seq_len,
        /*kv_capacity=*/ kv_seq_len,
        n_heads,
        n_kv_heads,
        head_dim,
    )
    .context("apply_flash_attn_prefill_seq_major_resume (TQ-decoded fast path)")?;
    Ok(bufs.out_seq.clone())
}

/// Route (c) with `HF2Q_QWEN_RESUME_ATTN_FAST` on: [`encode_resume_via_tq_cache_fast`]
/// in one command buffer, committed without a host wait.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_flash_attn_prefill_seq_major_resume_via_tq_cache_fast(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    slot: &FullAttnKvSlot,
    q_seq_major: &MlxBuffer,
    seq_len: u32,
    cur_len: u32,
    kv_seq_len: u32,
    cache_capacity: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    slot_id: SlotId,
    arena: &mut FaPrefillArena,
) -> Result<MlxBuffer> {
    let mut enc = device
        .command_encoder()
        .map(crate::inference::native_observation::encoder)
        .context("resume attention fast path encoder")?;
    let out = encode_resume_via_tq_cache_fast(
        &mut enc,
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
        slot_id,
        arena,
    )?;
    enc.commit_labeled("layer.full_attn.tq_bridge_resume");
    // Hand the submitted encoder over: a pipelined forward keeps it for
    // its next host wait; otherwise it is released here, so the native
    // observer retains this command before the layer's next wait checks
    // the queue.
    super::encoder_stage::retain_submitted(enc, "layer.full_attn.tq_bridge_resume");
    Ok(out)
}
