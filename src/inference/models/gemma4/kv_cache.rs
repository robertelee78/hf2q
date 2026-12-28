//! Gemma 4 KV-cache buffer types and decode-regime control.
//!
//! Extracted from `src/serve/forward_mlx.rs` by ADR-038 Step 2.
//! Mirrors the `qwen35/kv_cache.rs` pattern.

#[path = "cache_scaffold_plan.rs"]
pub(crate) mod cache_scaffold_plan;
use cache_scaffold_plan::{Modes, Phase, SlotPlan};
#[path = "anchor_budget.rs"]
pub(crate) mod anchor_budget;
#[path = "slot_spill.rs"]
pub(crate) mod slot_spill;

use anyhow::{anyhow, Context, Result};
use mlx_native::{DType, MlxBuffer, MlxDevice};

/// Per-layer KV cache buffers for the mlx-native path (TurboQuant compressed).
///
/// ADR-007 Phase 1.2: KV cache is stored as 4-bit nibble-packed indices
/// with per-position F32 norms, replacing F16 dense buffers.  This halves
/// KV memory bandwidth during SDPA and enables 262K context.
pub struct MlxKvCache {
    /// K packed indices `[num_kv_heads, capacity, head_dim/2]` U8 (nibble-packed).
    pub k_packed: MlxBuffer,
    /// K per-position norms `[num_kv_heads, capacity]` F32.
    pub k_norms: MlxBuffer,
    /// V packed indices `[num_kv_heads, capacity, head_dim/2]` U8 (nibble-packed).
    pub v_packed: MlxBuffer,
    /// V per-position norms `[num_kv_heads, capacity]` F32.
    pub v_norms: MlxBuffer,
    /// Cache capacity (max_seq_len for global, sliding_window for sliding).
    pub capacity: usize,
    /// Whether this is a sliding window cache.
    pub is_sliding: bool,
    /// Current write position (next position to write).
    pub write_pos: usize,
    /// Number of valid positions in the cache.
    pub seq_len: usize,
}

impl MlxKvCache {
    /// ADR-028 iter-229 / ADR-028 §iter-227 work item D: ds4-style counter
    /// rollback for speculative decode infrastructure.
    ///
    /// Logically discards the most-recent `n_back` positions from the cache.
    /// Following ds4's pattern (`DS4_MTP_KEEP_ACCEPTED` macro, ds4.c:16246),
    /// no actual cache bytes are cleared — `seq_len` is decremented to make
    /// the trailing positions invisible to subsequent SDPA reads.  Future
    /// writes (via `write_pos`) will overwrite those slots naturally.
    ///
    /// Returns the new `seq_len` for caller assertion.
    ///
    /// # Semantics
    /// - **Linear cache** (`is_sliding=false`): `write_pos == seq_len`, both
    ///   decrement by `n_back`.  Subsequent writes resume at the new
    ///   `write_pos`.
    /// - **Sliding cache** (`is_sliding=true`): more complex — `write_pos`
    ///   wraps modulo `capacity`.  Implemented for the linear case here;
    ///   sliding-aware rollback requires position-tracking metadata and is
    ///   deferred until iter-227 work item C (SD state machine).
    ///
    /// # Errors
    /// Returns `Err` if `n_back > seq_len` or sliding cache (not yet supported).
    pub fn trim(&mut self, n_back: usize) -> Result<usize, &'static str> {
        if self.is_sliding {
            // Sliding cache rollback requires logical-position tracking
            // (the slot index ≠ logical position when wrapped).  For ds4-style
            // SD on gemma4, sliding layers may need a counter parallel to
            // `write_pos` that tracks logical end-position separately.
            // Deferred to iter-227 work item C.
            return Err("trim() not yet supported on sliding cache");
        }
        if n_back > self.seq_len {
            return Err("trim n_back exceeds seq_len");
        }
        // Linear cache: write_pos == seq_len. Both decrement.
        self.seq_len -= n_back;
        self.write_pos = self.seq_len;
        Ok(self.seq_len)
    }

    /// Returns the count of valid (visible) positions.  Equivalent to
    /// `seq_len` post-iter-229 but exposed as named API for the SD
    /// state machine (matches ds4's `s->graph.mtp_n_raw` semantic).
    #[inline]
    pub fn visible_len(&self) -> usize {
        self.seq_len
    }
}

/// Per-layer byte-packed higher-bit (5/6-bit) KV buffers (iter-21 Track B).
///
/// **Single-seq legacy shape** — every buffer is 3-D `[nkv, cap, hd]` (K/V
/// packed) or `[nkv, cap, norms_per_pos]` (norms).  The 3 production alloc
/// sites (`src/serve/forward_prefill.rs`, `src/serve/forward_prefill_batched.rs`,
/// `src/inference/models/gemma4/forward_gpu.rs`) construct this type via
/// inline struct literals at n_seqs=1 implicit; this struct stays unchanged
/// to keep those sites byte-for-byte compatible while the multi-seq lift
/// rolls in via the sibling [`MultiSeqHbKvBuffers`] (ADR-040 Phase A3a).
pub struct HbKvBuffers {
    /// Byte-packed K indices `[nkv_heads, capacity, head_dim]` U8.
    pub k_packed: MlxBuffer,
    /// K per-position norms (same layout as 4-bit: D=256 → 1/pos, D=512 → 2/pos).
    pub k_norms: MlxBuffer,
    /// Byte-packed V indices `[nkv_heads, capacity, head_dim]` U8.
    pub v_packed: MlxBuffer,
    /// V per-position norms.
    pub v_norms: MlxBuffer,
    /// Cache capacity in positions.
    pub capacity: usize,
    /// True if ring-buffer (sliding) semantics.
    pub is_sliding: bool,
    /// Norms per position (1 for D=256, 2 for D=512).
    #[allow(dead_code)]
    pub norms_per_pos: usize,
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A3a iter-3 — multi-seq variant of HbKvBuffers.
//
// Per dossier `docs/research/adr040-kv-cache-lift-dossier-2026-05-23.md`
// §2.2.4 + §4 iter-3, the Gemma 4 production-default KV variant
// (HbKvBuffers, TQ-active 8-bit per ADR-007) needs an n_seqs axis to
// support ADR-040's multi-seq scheduling.  This sibling struct ships
// the lift WITHOUT touching the 3 existing alloc sites (those keep
// allocating the legacy 3-D `HbKvBuffers` at implicit n_seqs=1 until
// Phase B4c re-routes them through `alloc_hb_kv_for_layer`).
//
// **Why a sibling struct, not a struct extension** (deviation from
// the dossier §4 iter-3 line 511 sketch):
//   * The brief explicitly forbids touching `forward_prefill.rs`,
//     `forward_prefill_batched.rs`, and `forward_gpu.rs` (constraint
//     #8).  Adding required fields to `HbKvBuffers` would break the
//     3 inline struct-literal alloc sites (Rust requires every public
//     field to be initialised in a `Struct { .. }` literal).  The
//     wrapper approach honours every brief constraint AND mirrors
//     Qwen35's pattern where `HybridKvCache` is the multi-seq
//     aggregate distinct from the per-layer buffer primitive.
//   * Sequencing: Phase B4c will refactor the 3 alloc sites to
//     emit `MultiSeqHbKvBuffers` via `alloc_hb_kv_for_layer`.  At
//     that point `HbKvBuffers` becomes pure legacy and the sites
//     simply produce the 4-D buffer through the unified helper.
//
// Scope (per dossier §4 iter-3):
//   * HbKvBuffers analogue with n_seqs as the OUTERMOST axis on
//     k_packed/v_packed (`[n_seqs, nkv, cap, hd]`) and k_norms/
//     v_norms (`[n_seqs, nkv, cap, norms_per_pos]`).
//   * Per-seq cursor `seq_lens: Vec<u32>` of length n_seqs.
//   * MultiSeqKvCache impl mirroring the Qwen35 A2a pattern at
//     `src/inference/models/qwen35/kv_cache.rs:2579-2780`.
//
// A3b SCOPE (this iter — graduated lift):
//   * HybridKvBuffers — FULL multi-seq lift via sibling struct
//     `MultiSeqHybridKvBuffers` + `alloc_multi_seq_hybrid_kv_for_layer`
//     helper.  Mirrors A3a's HbKvBuffers pattern verbatim.  Production
//     default since ADR-029 iter-13 (H10 falsification — see below).
//   * DenseKvBuffers — TYPED CLAMP (slot_count() == 1; slot > 0 returns
//     `MultiSeqError::SlotOutOfRange { max_slots, requested }`; in-bounds
//     unsupported mutations return `CapabilityUnsupported { capability }`
//     with an iter-A3b-2 grep label).  Full lift in iter-A3b-2.
//   * MlxKvCache — TYPED CLAMP (same shape; capability label names
//     iter-A3b-3 + "legacy 4-bit").  Full lift in iter-A3b-3.
//
// H10 STATUS: FALSIFIED at iter-A3a investigation.  `HF2Q_HYBRID_KV`
// defaults ON per `src/debug/investigation_env.rs:878` since ADR-029
// iter-13.  The dossier's "defer to A3b" framing for HybridKvBuffers
// stays intact (this IS the A3b iter), but the priority elevation is
// honoured: HybridKvBuffers gets the FULL lift in iter-1 of A3b, not
// a clamp.
//
// DEFERRED to A3c per dossier R5 (mirrors Qwen35 A2c):
//   * fork_seq cross-slot kernel dispatch (same-buffer cross-region
//     memcpy via `dispatch_kv_cache_copy_seq_*` between slot byte
//     offsets).  iter-A3a returns `CapabilityUnsupported` with a
//     label naming the deferred A3c arc — same shape as Qwen35's
//     iter-2.5 M1 closure.
//
// LayoutNotSupported is NEVER returned: MultiSeqHbKvBuffers only
// supports SeparateSlots, and Paged is an alternate construction
// that this type does not expose.  Bounds-first ordering per
// iter-1.5 cfa-finding-F5 is preserved across all four methods.
// ──────────────────────────────────────────────────────────────────────────

/// Multi-seq variant of [`HbKvBuffers`] — ADR-040 Phase A3a.
///
/// Outermost axis on every buffer is `n_seqs`.  Buffer layouts:
/// - K/V packed: `[n_seqs, nkv_heads, capacity, head_dim]` U8 (1 byte/elem)
/// - K/V norms:  `[n_seqs, nkv_heads, capacity, norms_per_pos]` F32
///
/// Per-seq cursor [`seq_lens`](Self::seq_lens) is `Vec<u32>` of length
/// `n_seqs` (parallel to Qwen35 `FullAttnKvSlot::current_len`).  A
/// per-slot byte offset for kernel writes is
/// `slot.0 * nkv * cap * hd` (packed) / `slot.0 * nkv * cap * norms_per_pos *
/// 4` (norms) — Phase B4c will thread this through the 3 existing
/// `dispatch_hadamard_quantize_kv_hb_*` callers via `MlxBuffer::slice_view`,
/// the same primitive Qwen35 B4a-cont uses.
///
/// Per dossier H7 verification (production Gemma 4 has mixed
/// `LayerType::Full` + `LayerType::Sliding` layers per
/// `src/inference/models/gemma4/model.rs:1250`), `is_sliding` is
/// recorded on this struct just like the legacy `HbKvBuffers`; the
/// per-slot ring-wrap math stays within each slot's region by
/// construction (n_seqs is outermost, so slot N's `capacity` window
/// is contiguous and disjoint from slot M's).
pub struct MultiSeqHbKvBuffers {
    /// Number of physical slots — the outermost axis on every buffer.
    /// Set at construction via [`alloc_hb_kv_for_layer`]; once set,
    /// cannot change without reallocation.
    pub n_seqs: u32,
    /// Byte-packed K indices `[n_seqs, nkv_heads, capacity, head_dim]` U8.
    pub k_packed: MlxBuffer,
    /// K per-position norms `[n_seqs, nkv_heads, capacity, norms_per_pos]` F32.
    pub k_norms: MlxBuffer,
    /// Byte-packed V indices `[n_seqs, nkv_heads, capacity, head_dim]` U8.
    pub v_packed: MlxBuffer,
    /// V per-position norms `[n_seqs, nkv_heads, capacity, norms_per_pos]` F32.
    pub v_norms: MlxBuffer,
    /// Cache capacity in positions (same as the legacy [`HbKvBuffers`]).
    pub capacity: usize,
    /// True if ring-buffer (sliding) semantics.
    pub is_sliding: bool,
    /// Norms per position (1 for D=256, 2 for D=512).
    #[allow(dead_code)]
    pub norms_per_pos: usize,
    /// Per-seq write cursor; `seq_lens[slot.0]` is the number of valid
    /// positions stored in slot `slot.0`.  `len() == n_seqs as usize`
    /// by construction (see [`alloc_hb_kv_for_layer`]).  Mirrors
    /// Qwen35's `FullAttnKvSlot::current_len` discipline.
    pub seq_lens: Vec<u32>,
}

/// ADR-040 Phase A3a iter-3 — unified [`MultiSeqHbKvBuffers`] allocator.
///
/// **Why this helper exists** (dossier H8):
/// The 3 production HbKvBuffers alloc sites
/// (`src/serve/forward_prefill.rs:843-882`,
/// `src/serve/forward_prefill_batched.rs:443-475`,
/// `src/inference/models/gemma4/forward_gpu.rs:443-459`) currently
/// duplicate the per-layer buffer shape formula inline.  Phase B4c
/// will refactor those 3 sites to call this helper; A3a ships the
/// helper now so the multi-seq buffer-allocation pattern lands in
/// a single place, eliminating drift risk per dossier H8.
///
/// Mirrors [`alloc_hybrid_kv_for_layer`] (same file, line 218) in
/// signature shape; the extra `n_seqs` parameter is the lift this
/// helper introduces.
///
/// At `n_seqs=1` the byte counts are identical to the 3 sites'
/// inline allocs (`nkv * cap * hd` packed + `nkv * cap *
/// norms_per_pos * 4` norms); the only observable shape difference
/// is the leading dimension on every buffer (`[1, nkv, cap, hd]` vs
/// `[nkv, cap, hd]`).  The H8 test pins this byte-equivalence.
///
/// # Errors
///
/// Returns `Err` for `n_seqs == 0`, `nkv == 0`, `hd == 0`, or
/// `cap == 0` — buffer alloc would otherwise underflow the kernel's
/// shape preconditions.  Mirrors `alloc_tq_full_attn_buffers`
/// (Qwen35 `kv_cache.rs:2399-2408`) defensive pre-flight.
pub fn alloc_hb_kv_for_layer(
    dev: &MlxDevice,
    layer_idx: usize,
    nkv: usize,
    hd: usize,
    cap: usize,
    is_ring: bool,
    n_seqs: u32,
) -> Result<MultiSeqHbKvBuffers> {
    let plan = SlotPlan::new(
        Phase::Hb,
        layer_idx,
        nkv,
        hd,
        cap,
        is_ring,
        n_seqs,
        Modes::plain(DType::F32),
        None,
    )?;
    alloc_hb_kv_for_layer_from_plan(dev, &plan)
}

pub(crate) fn alloc_hb_kv_for_layer_from_plan(
    dev: &MlxDevice,
    plan: &SlotPlan,
) -> Result<MultiSeqHbKvBuffers> {
    anyhow::ensure!(
        plan.phase == Phase::Hb,
        "Gemma scaffold allocator phase mismatch"
    );
    let mut buffers = plan
        .allocate_with(|descriptor| descriptor.allocate(dev))?
        .into_iter();
    let k_packed = buffers.next().expect("planned K packed");
    let k_norms = buffers.next().expect("planned K norms");
    let v_packed = buffers.next().expect("planned V packed");
    let v_norms = buffers.next().expect("planned V norms");
    debug_assert!(buffers.next().is_none());
    Ok(MultiSeqHbKvBuffers {
        k_packed,
        k_norms,
        v_packed,
        v_norms,
        n_seqs: plan.nseq,
        capacity: plan.cap,
        is_sliding: plan.ring,
        norms_per_pos: plan.norms,
        seq_lens: vec![0; plan.nseq as usize],
    })
}

/// **ADR-040 §3.5 iter-A5c (cfa-A5b MAJOR #3)** — pure mapping from a
/// Gemma 4 layer type to the `(is_ring, capacity)` pair that
/// [`alloc_hb_kv_for_layer`] (and the existing per-layer KV-cache
/// allocator at `src/inference/models/gemma4/model.rs:1247-1257`)
/// consumes.
///
/// This helper extracts the per-layer-type branch that was inlined at
/// `model.rs:1249-1257` so the cfa-iter-A5b MAJOR #3 mixed-layer test
/// can walk the SAME mapping the production allocator uses, instead of
/// asserting the boolean argument of `alloc_hb_kv_for_layer` is honoured
/// (the prior iter-A5b test only verified that the boolean is honoured —
/// it did NOT verify the production `LayerType::Full/Sliding` →
/// `(is_ring, capacity)` mapping).
///
/// **Mapping** (mirrors `gemma4/model.rs:1249-1257`):
///
/// | `LayerType` | `is_ring` | `capacity` |
/// |---|---:|---:|
/// | `Sliding` | `true` (ring) | `sliding_window` |
/// | `Full` | `false` (linear) | `max_position_embeddings` |
///
/// **Falsifier-by-design**: swapping the two arms in this helper makes
/// the regression test below fail. Future per-layer-type allocator
/// changes (e.g. ADR-040 Phase B4c slot-level reallocation) MUST route
/// through this helper so the test bank catches branch swaps before
/// they reach production.
pub fn layer_type_to_alloc_params(
    layer_type: crate::serve::config::LayerType,
    sliding_window: usize,
    max_position_embeddings: usize,
) -> (bool, usize) {
    use crate::serve::config::LayerType;
    match layer_type {
        LayerType::Sliding => (true, sliding_window),
        LayerType::Full => (false, max_position_embeddings),
    }
}

/// ADR-040 Phase F `iter-F-kvcap` — per-slot (continuous-batching) variant of
/// [`layer_type_to_alloc_params`].
///
/// The multi-seq (`SlotAware`) KV scaffold reserves a `max_slots × capacity`
/// virtual buffer per layer. Every slot receives the model's complete logical
/// context capacity. Untouched full-attention pages are left uncommitted by
/// the shared scaffold descriptor allocator, so logical addressability no longer implies
/// eager physical residency. Aggregate physical KV use is governed by the
/// serving admission policy, not by silently shrinking each slot.
///
/// Full-attention storage carries one non-addressable guard position beyond
/// the model context. On the M5 Max, Gemma's production shape at exactly
/// 262,144 positions makes each F16 K layer exactly 1 GiB; the slot-aware
/// Metal path produced divergent decode while otherwise identical capacities
/// 32K, 64K, 128K, 262,143, and 262,145 were coherent. Padding the physical
/// head stride by one position removes that exact-power boundary without
/// changing the advertised context or admitting token 262,145. This is storage
/// padding, not extra logical context.
///
/// **Sliding layers are unchanged** — they are ring buffers capped at
/// `sliding_window` (already per-slot-independent and small); dividing them
/// would corrupt the ring-window semantics.
///
/// `max_slots` is retained in the signature because it remains part of the
/// allocation-policy call site, but it does not alter logical capacity.
pub fn layer_type_to_alloc_params_per_slot(
    layer_type: crate::serve::config::LayerType,
    sliding_window: usize,
    max_position_embeddings: usize,
    max_slots: usize,
) -> (bool, usize) {
    use crate::serve::config::LayerType;
    match layer_type {
        LayerType::Sliding => (true, sliding_window),
        LayerType::Full => {
            let _ = max_slots;
            (false, max_position_embeddings.saturating_add(1))
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A3a iter-3 — MultiSeqKvCache impl for MultiSeqHbKvBuffers.
//
// Mirrors the Qwen35 A2a impl at `src/inference/models/qwen35/kv_cache.rs:
// 2579-2780` in structure (bounds-first per iter-1.5 cfa-finding-F5;
// fork_seq returns `CapabilityUnsupported` per iter-2.5 M1) and in
// invariants (per-slot cursor isolation; drop_seq does NOT zero the
// underlying buffer bytes — Phase B4c will reuse the slot's region on
// next admission; recurrent-content invariance is the per-slot
// analogue of Qwen35 M4).
//
// Phase A3a scope: per-slot CURSOR bookkeeping only.  GPU buffer
// content writes land via the 3 existing alloc sites' `dispatch_
// hadamard_quantize_kv_hb_*` callers at Phase B4c; iter-A3a's trait
// surface mutates `seq_lens[slot.0]` and validates bounds.  This
// matches the dossier R2 mitigation: the per-cache trait owns the
// cursor; the forward-path slot threading is a separate phase.
// ──────────────────────────────────────────────────────────────────────────

impl crate::serve::multi_seq_kv::MultiSeqKvCache for MultiSeqHbKvBuffers {
    fn layout(&self) -> crate::serve::multi_seq_kv::MultiSeqLayout {
        crate::serve::multi_seq_kv::MultiSeqLayout::SeparateSlots
    }

    fn slot_count(&self) -> u32 {
        // `MultiSeqHbKvBuffers::n_seqs` is already `u32` (see struct
        // definition above); no cast.
        self.n_seqs
    }

    fn seq_len(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<u32, crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST (iter-1.5 cfa-finding-F5 ordering).
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only — MultiSeqHbKvBuffers does
        //    not expose Paged.
        // 3. Return the per-seq cursor directly; `seq_lens.len() ==
        //    n_seqs` by construction (alloc_hb_kv_for_layer).  Unlike
        //    Qwen35's multi-layer canonical-from-`full_attn[0]` read,
        //    this is a per-layer struct — there is exactly one cursor
        //    per slot per buffer, no canonical-vs-per-layer
        //    homogeneity concern, no debug_assert needed.
        Ok(self.seq_lens[slot.0 as usize])
    }

    fn append_for_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        n_tokens: u32,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST (iter-1.5 cfa-finding-F5).
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only.
        // 3. Budget: SeparateSlots cannot SlotOom on append (buffers
        //    are pre-allocated at construction; cursor overflow is
        //    bounded by `capacity` and protected by `saturating_add`).
        //
        // ADR-040 Phase A3a scope: bump the per-seq cursor.  The
        // underlying k_packed / v_packed / norms bytes for slot
        // `slot.0` are written by the kernel dispatcher at Phase B4c
        // via `MlxBuffer::slice_view(byte_offset, n_elements)` (same
        // primitive Qwen35 B4a-cont uses).
        let cur = &mut self.seq_lens[slot.0 as usize];
        *cur = cur.saturating_add(n_tokens);
        Ok(())
    }

    fn drop_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only — no LayoutNotSupported.
        // 3. Budget: drop is a pure release; SlotOom unreachable.
        //
        // ADR-040 Phase A3a scope: cursor-only reset.  The underlying
        // K/V bytes are NOT zeroed; the next `append_for_seq` into
        // this slot will overwrite them via the kernel dispatcher at
        // Phase B4c.  This matches Qwen35 A2a's discipline (the
        // `qwen35_hybrid_kv_drop_does_not_zero_recurrent_buffer_a2a`
        // pin at `qwen35/kv_cache.rs:6949+` — recurrent-content
        // invariance under drop_seq).
        self.seq_lens[slot.0 as usize] = 0;
        Ok(())
    }
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 iter-B4c-kernel iter-1 — per-slot reset primitive for
// MultiSeqHbKvBuffers (Gemma 4 mirror of Qwen35's
// HybridKvCache::reset_for_slot per §6.1.27).
// ──────────────────────────────────────────────────────────────────────────

impl MultiSeqHbKvBuffers {
    /// **ADR-040 iter-B4c-kernel iter-1** (2026-05-30) — per-slot
    /// reset for the persistent multi-seq `MultiSeqHbKvBuffers` worker
    /// hot path.
    ///
    /// Cross-architecture mirror of Qwen35
    /// `HybridKvCache::reset_for_slot` (per §6.1.27 closure block).
    /// Used by `engine::generate_gemma4_once_slot_aware` to clear a
    /// slot's state at request entry + exit so the persistent per-layer
    /// `MultiSeqHbKvBuffers` is request-isolated within the slot — the
    /// next request to land on the same slot sees a zero-cursor cache.
    ///
    /// **Layout proof** (mirror of A2b §6.1.23 / iter-C2d-cont-kernel
    /// iter-1 §6.1.27 reset_for_slot discipline):
    /// - **seq_lens**: `Vec<u32>` of length `n_seqs`. Per-slot reset →
    ///   set `seq_lens[slot_idx] = 0`; other slots untouched.  This is
    ///   the load-bearing cursor that bounds the HB-packed K/V SDPA
    ///   read path.
    /// - **k_packed / v_packed (U8, `[n_seqs, nkv, capacity, head_dim]`
    ///   row-major)**: per-slot region size = `nkv * capacity *
    ///   head_dim` bytes.  **NOT zeroed** — same discipline as Qwen35
    ///   full_attn: the HB-SDPA read path masks against
    ///   `seq_lens[slot_idx]` (positions ≥ cursor are unreadable to
    ///   the kernel).  Stale bytes beyond the cursor are structurally
    ///   unreachable, matching the existing `drop_seq` invariant pinned
    ///   by `gemma4_hb_kv_drop_does_not_zero_k_packed_buffer`.
    /// - **k_norms / v_norms (F32, `[n_seqs, nkv, capacity,
    ///   norms_per_pos]`)**: same cursor-masked discipline — NOT
    ///   zeroed.  The norms read path is gated on the same
    ///   `seq_lens[slot_idx]` cursor that gates packed.
    ///
    /// # Errors
    ///
    /// - `slot.0 >= self.n_seqs` (bounds-first per A2b iter-1.5
    ///   cfa-finding-F5 ordering) — returns typed
    ///   [`crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange`].
    ///
    /// # Per-slot byte-equivalence pin
    ///
    /// At `slot = SlotId(0)` AND `n_seqs == 1` this is byte-equivalent
    /// to setting `seq_lens[0] = 0` directly (the existing `drop_seq`
    /// shape).  H80 pins this in the test module.
    ///
    /// # Why distinct from `drop_seq`
    ///
    /// `drop_seq` is the `MultiSeqKvCache` trait method called by the
    /// scheduler on per-slot release.  `reset_for_slot` is the
    /// orchestrator-level entry point called at iter-B4c-kernel iter-1's
    /// `generate_gemma4_once_slot_aware` entry + exit — the inherent
    /// method gives the engine.rs orchestrator a named API that mirrors
    /// Qwen35 iter-1's `HybridKvCache::reset_for_slot` 1:1 for
    /// cross-architecture grep-symmetry, without depending on the
    /// `MultiSeqKvCache` trait (which lives in a separate import
    /// surface).  Bodies are structurally identical today; if iter-B4c-
    /// kernel-iter-{2,3,4} ever lifts the K/V byte zeroing discipline
    /// (e.g. to defend against a future kernel-write-past-cursor bug),
    /// the two methods diverge — orchestrator-driven entry/exit
    /// resets honour the lift, scheduler-driven `drop_seq` does not.
    pub fn reset_for_slot(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // Bounds-first per A2b §6.1.23 iter-1.5 cfa-finding-F5.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // Reset the per-slot cursor.  K/V packed + norms bytes are NOT
        // zeroed (cursor-masked read path — see layout proof above;
        // matches `drop_seq` invariant).
        self.seq_lens[slot.0 as usize] = 0;
        Ok(())
    }
}

/// Per-layer dense F32/F16 KV buffers for dense attention path (ADR-009).
///
/// **Legacy single-seq variant.**  ADR-040 Phase A3b iter-2 shipped the
/// multi-seq sibling [`MultiSeqDenseKvBuffers`] +
/// [`alloc_multi_seq_dense_kv_for_layer`] for `HF2Q_USE_DENSE=1` paths
/// that need `n_seqs > 1`.  This struct remains the legacy single-seq
/// path used by the 3 inline production alloc sites
/// (`forward_prefill.rs:705`, `forward_prefill_batched.rs:367`,
/// `engine.rs:6836`) at implicit `n_seqs=1` byte-for-byte unchanged
/// until Phase B4c re-routes those sites through
/// `alloc_multi_seq_dense_kv_for_layer`.  The
/// `impl MultiSeqKvCache for DenseKvBuffers` below is a TYPED CLAMP
/// (`slot_count() == 1`; in-bounds slot 0 ops return
/// `CapabilityUnsupported` pointing at the multi-seq sibling).
pub struct DenseKvBuffers {
    pub k: MlxBuffer,
    pub v: MlxBuffer,
    /// Capacity (positions) in this layer's cache. Sliding layers use
    /// ring-buffer mode: capacity == sliding_window, writes wrap.
    /// Global layers use linear mode: capacity >= seq_len + max_tokens.
    pub capacity: usize,
    /// True if this is a sliding layer (ring-buffer semantics).
    pub is_sliding: bool,
    /// ADR-017 Phase E.a iter-3.5a (Codex round-1 LOW #4) — KV element
    /// dtype invariant. Today every engine in a process uses one
    /// `HF2Q_F16_KV` setting (parsed at LazyLock init), so all
    /// `DenseKvBuffers` in the live LcpRegistry necessarily share
    /// dtype. Recording it explicitly:
    ///
    ///   * makes the invariant a load-bearing struct field (not a
    ///     process-implicit assumption that could regress under any
    ///     future hot-reload / multi-engine path),
    ///   * lets the engine's `take_prefix` capacity-check site assert
    ///     `cached.dtype == model.kv_dtype` per layer alongside the
    ///     existing capacity + is_sliding checks, closing a class of
    ///     silent-corruption bugs at the type level.
    ///
    /// Populated at every construction site: `forward_prefill.rs` per-
    /// layer alloc, `forward_prefill_batched.rs` per-layer alloc, and
    /// `engine.rs::kv_restore_gemma` per-layer alloc.
    pub dtype: DType,
}

impl crate::serve::kv_persist::lcp_registry::ByteSized for DenseKvBuffers {
    /// Exact byte count of the K + V buffers for this layer.
    /// Uses `MlxBuffer::byte_len()` — the same API used at forward_mlx.rs:1167+
    /// and 5158+. No estimation.
    fn byte_len(&self) -> u64 {
        (self.k.byte_len() + self.v.byte_len()) as u64
    }
}

/// ADR-028 Phase 10 (iter-347): hybrid K storage — F16 K alongside TQ-HB-packed V.
///
/// Motivation (ADR-028 §iter-346 audit):
///   * Pure TQ-HB (today's default): 504 MB raw F32 → 128 MB packed (3.94× saving).
///   * Pure F16 K + F16 V (peer): 504 MB → 252 MB (2× saving).
///   * Hybrid (F16 K + TQ-HB V): 504 MB → 158 MB (3.19× saving — 81% of TQ-HB).
///
/// The structural decode-side gap vs the peer (1.81× per-dispatch wall on
/// our TQ-HB SDPA, formally measured iter-326..342) is owned by the K-side
/// scalar dequant loop inside `flash_attn_vec_tq_hb`: peer's K is F16 and consumed
/// by `simdgroup_matrix` matmul, ours is byte-packed and consumed by per-thread
/// scalar lookup against the codebook. Storing K as F16 (this struct) and using a
/// new `flash_attn_vec_hybrid_dk256` SDPA kernel (Phase 10d) brings the K-side
/// throughput up to peer-equivalent simdgroup math while the V-side stays in
/// 1-byte-per-element TQ-HB packing.
///
/// Field layout mirrors the union of `DenseKvBuffers` (K) and `HbKvBuffers` (V) so
/// existing snapshot / restore / KV-persist code that walks the K and V buffers
/// can pattern-match by field name without learning a new shape.
///
/// Allocation gate: env `HF2Q_HYBRID_KV` (parsed in `investigation_env.rs`).
/// Default OFF until parity + bench gates pass (Phase 10f/g). When ON, the
/// per-layer alloc site at `forward_decode` (currently building `HbKvBuffers`)
/// instead builds `HybridKvBuffers`, the K-encode dispatch is skipped, and the
/// SDPA dispatcher routes to the hybrid kernel.
pub struct HybridKvBuffers {
    /// Dense F16 K cache `[nkv_heads, capacity, head_dim]`. dtype is always
    /// `mlx_native::DType::F16` for this struct (the whole point — F16 K → peer
    /// SDPA-equivalent simdgroup matmul). No F32 variant: F32 K would erase the
    /// memory advantage of the hybrid design (158 MB → 284 MB at gemma4 32K
    /// context, defeating the purpose of mixing in TQ-HB on V at all).
    pub k: MlxBuffer,
    /// Byte-packed V indices `[nkv_heads, capacity, head_dim]` U8 — same layout
    /// and codec as `HbKvBuffers::v_packed`. The V-encode dispatch
    /// (`hadamard_quantize_kv_*`) writes here unchanged.
    pub v_packed: MlxBuffer,
    /// V per-position norms — same layout as `HbKvBuffers::v_norms`.
    /// (D=256 → 1/pos, D=512 → 2/pos.)
    pub v_norms: MlxBuffer,
    /// Cache capacity in positions (matches `DenseKvBuffers::capacity` and
    /// `HbKvBuffers::capacity` — populated identically at alloc site).
    pub capacity: usize,
    /// True if ring-buffer (sliding) semantics — same as the sibling structs.
    pub is_sliding: bool,
    /// Norms per position (1 for D=256, 2 for D=512). Mirrors
    /// `HbKvBuffers::norms_per_pos`.
    #[allow(dead_code)]
    pub norms_per_pos: usize,
    /// ADR-030 iter-96: BF16 K cache for DFlash spec-decode xlen verify
    /// path. Same layout `[nkv_heads, capacity, head_dim]` as `k` but BF16
    /// dtype. Populated from `pf_k_perm` BF16 (head_norm_rope's bf16 output)
    /// via `dispatch_kv_cache_copy_seq_bf16_to_bf16_head_major`. Used by
    /// xlen branch's SDPA to read BF16 K bit-identical to what Option C
    /// reads from pf_k_perm — avoids the F16-roundtrip precision drift
    /// root-caused at iter-92/93.  Lazy-alloc'd on first xlen-mode call.
    pub bf16_xlen_k: Option<MlxBuffer>,
    /// ADR-030 iter-96: BF16 V cache, same semantics as `bf16_xlen_k`.
    pub bf16_xlen_v: Option<MlxBuffer>,
}

impl crate::serve::kv_persist::lcp_registry::ByteSized for HybridKvBuffers {
    /// Exact byte count: F16 K + U8 V + F32 V-norms. Used by the LcpRegistry
    /// byte budget the same way `DenseKvBuffers::byte_len` is.
    fn byte_len(&self) -> u64 {
        (self.k.byte_len() + self.v_packed.byte_len() + self.v_norms.byte_len()) as u64
    }
}

/// ADR-017 Phase E.a sub-iter "gemma-hybrid-lcp" (2026-08-03) — per-layer
/// payload for Gemma 4's LCP partial-prefill registry across KV regimes.
///
/// Why this exists: the registry previously stored `Vec<Arc<DenseKvBuffers>>`
/// and the end-of-prefill snapshot was gated `kv_lcp_resume && use_dense` —
/// under the PRODUCTION hybrid regime (`HF2Q_HYBRID_KV` default-ON,
/// ADR-029 iter-13) no snapshot was ever taken, so Gemma 4 had NO LCP
/// prefix resume at all in production (safe but slow; every multi-turn
/// request re-prefilled the full conversation).
///
/// The dual-leg requirement comes from how prefill + decode consume the
/// caches: prefill attention reads the DENSE SDPA path
/// (`forward_prefill.rs` `flash_attn_vec` over `dense_kvs`), while decode
/// under the hybrid regime reads `hybrid_kv` (F16 K + TQ-HB V). An LCP
/// resume must therefore restore BOTH legs — dense for the resumed
/// prefill's attention over `[0..k)`, hybrid for the subsequent decode —
/// or the resumed request attends over zeroed bytes on the unrestored
/// leg (the same silent-corruption class ADR-027 sub-iter 23d-γ closed
/// for qwen35).
///
/// Regime matrix (process-fixed at startup):
///   * `use_dense=1` (legacy dense regime) → `Dense` (today's path,
///     unchanged).
///   * hybrid production (`hybrid_kv=1`) → `DenseAndHybrid`.
///   * HB-encoded opt-out (`hybrid_kv=0` without use_dense) → `Dense`
///     payload, but the engine gate keeps LCP auto-disabled there
///     (`effective_kv_lcp_resume` — packed-K restore is NOT covered by
///     this sub-iter; restoring only the dense leg would corrupt decode
///     on the packed leg).
pub enum GemmaLcpLayerKv {
    /// Dense-only payload (legacy dense regime; unchanged semantics).
    Dense(DenseKvBuffers),
    /// Production hybrid payload: dense leg (prefill SDPA) + hybrid leg
    /// (decode). Tuple order is (dense, hybrid) — the same order the
    /// install site mounts them (`weights.dense_kvs`, then
    /// `weights.hybrid_kv`).
    DenseAndHybrid(DenseKvBuffers, HybridKvBuffers),
}

/// Manual Debug (the leg types don't implement it — MlxBuffer fields).
/// Compact: variant + capacities only, no buffer contents.
impl std::fmt::Debug for GemmaLcpLayerKv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dense(d) => f
                .debug_struct("Dense")
                .field("capacity", &d.capacity)
                .field("is_sliding", &d.is_sliding)
                .field("dtype", &d.dtype)
                .finish(),
            Self::DenseAndHybrid(d, h) => f
                .debug_struct("DenseAndHybrid")
                .field("dense_capacity", &d.capacity)
                .field("hybrid_capacity", &h.capacity)
                .field("is_sliding", &d.is_sliding)
                .finish(),
        }
    }
}

impl GemmaLcpLayerKv {
    /// The dense leg, regardless of variant (always present).
    pub fn dense(&self) -> &DenseKvBuffers {
        match self {
            Self::Dense(d) => d,
            Self::DenseAndHybrid(d, _) => d,
        }
    }

    /// The hybrid leg when present.
    pub fn hybrid(&self) -> Option<&HybridKvBuffers> {
        match self {
            Self::Dense(_) => None,
            Self::DenseAndHybrid(_, h) => Some(h),
        }
    }
}

impl crate::serve::kv_persist::lcp_registry::ByteSized for GemmaLcpLayerKv {
    /// Exact byte count across both legs (hybrid variant) or the dense
    /// leg alone — no estimation, same discipline as the sibling impls.
    fn byte_len(&self) -> u64 {
        match self {
            Self::Dense(d) => crate::serve::kv_persist::lcp_registry::ByteSized::byte_len(d),
            Self::DenseAndHybrid(d, h) => {
                crate::serve::kv_persist::lcp_registry::ByteSized::byte_len(d)
                    + crate::serve::kv_persist::lcp_registry::ByteSized::byte_len(h)
            }
        }
    }
}

/// ADR-028 Phase 10c (iter-348): per-layer F16-K + TQ-HB-V buffer allocator.
///
/// Single-source-of-truth for the hybrid allocation shape — called from
/// 3 sites (decode lazy-alloc, per-token prefill alloc, batched-prefill
/// alloc) so all three stay in lockstep.
///
/// F16 K: 2 bytes/elem, shape `[nkv, cap, hd]`.
/// V layout identical to legacy `HbKvBuffers` V-side (1 byte/elem packed +
/// per-pos F32 norms with `norms_per_pos = max(1, hd / 256)`).
pub(crate) fn alloc_hybrid_kv_for_layer(
    dev: &MlxDevice,
    layer_idx: usize,
    nkv: usize,
    hd: usize,
    cap: usize,
    is_ring: bool,
) -> anyhow::Result<HybridKvBuffers> {
    let norms_per_pos = (hd / 256).max(1);
    let norms_n = nkv * cap * norms_per_pos;
    // F16 K: byte_count = elements * 2.
    let k = dev
        .alloc_buffer(nkv * cap * hd * 2, DType::F16, vec![nkv, cap, hd])
        .map_err(|e| anyhow!("hybrid F16 K L{layer_idx}: {e}"))?;
    // ADR-029 iter-20 H27: when HF2Q_FULL_F16_KV is set, V is F16 (2 bytes/elem)
    // and v_norms is a small dummy buffer (kernel ignores it when v_is_f16=1).
    // Otherwise: legacy TQ-HB packed V (1 byte/elem) + per-position F32 norms.
    let full_f16_v = std::env::var("HF2Q_FULL_F16_KV")
        .ok()
        .map(|v| matches!(v.as_str(), "1" | "true" | "on"))
        .unwrap_or(false);
    let (v_packed, v_norms) = if full_f16_v {
        let v_f16 = dev
            .alloc_buffer(nkv * cap * hd * 2, DType::F16, vec![nkv, cap, hd])
            .map_err(|e| anyhow!("hybrid F16 V L{layer_idx}: {e}"))?;
        // Dummy norms buffer (unused but kept for ABI compat with hybrid SDPA
        // signature; kernel's v_is_f16 FC=1 skips the read).
        let v_norms_dummy = dev
            .alloc_buffer(4, DType::F32, vec![1])
            .map_err(|e| anyhow!("hybrid V norms (dummy) L{layer_idx}: {e}"))?;
        (v_f16, v_norms_dummy)
    } else {
        let v_p = dev
            .alloc_buffer(nkv * cap * hd, DType::U8, vec![nkv, cap, hd])
            .map_err(|e| anyhow!("hybrid V packed L{layer_idx}: {e}"))?;
        let v_n = dev
            .alloc_buffer(
                norms_n * 4,
                DType::F32,
                if norms_per_pos == 1 {
                    vec![nkv, cap]
                } else {
                    vec![nkv, cap, norms_per_pos]
                },
            )
            .map_err(|e| anyhow!("hybrid V norms L{layer_idx}: {e}"))?;
        (v_p, v_n)
    };
    // ADR-030 iter-96: lazy-alloc the BF16 xlen cache only when env opted-in.
    // Saves ~55MB at gemma-4 when xlen mode disabled.
    let xlen_mode = std::env::var("HF2Q_DFLASH_XLEN_SDPA").as_deref() == Ok("1");
    let (bf16_xlen_k, bf16_xlen_v) = if xlen_mode {
        let bk = dev
            .alloc_buffer(nkv * cap * hd * 2, DType::BF16, vec![nkv, cap, hd])
            .map_err(|e| anyhow!("bf16 xlen K L{layer_idx}: {e}"))?;
        let bv = dev
            .alloc_buffer(nkv * cap * hd * 2, DType::BF16, vec![nkv, cap, hd])
            .map_err(|e| anyhow!("bf16 xlen V L{layer_idx}: {e}"))?;
        (Some(bk), Some(bv))
    } else {
        (None, None)
    };
    Ok(HybridKvBuffers {
        k,
        v_packed,
        v_norms,
        capacity: cap,
        is_sliding: is_ring,
        norms_per_pos,
        bf16_xlen_k,
        bf16_xlen_v,
    })
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A3b iter-1 — multi-seq variant of HybridKvBuffers.
//
// HybridKvBuffers is the PRODUCTION DEFAULT KV variant for Gemma 4
// since ADR-029 iter-13 (H10 falsification confirmed at A3a
// investigation — `HF2Q_HYBRID_KV` default-ON per
// `src/debug/investigation_env.rs:878`).  This sibling struct mirrors
// A3a's `MultiSeqHbKvBuffers` lift verbatim, adding an outermost
// `n_seqs` axis to every per-layer buffer + a per-seq cursor.
//
// Sibling-struct rationale (same as A3a — see A3a's block above):
//   * The brief forbids touching `forward_prefill.rs`,
//     `forward_prefill_batched.rs`, and `forward_gpu.rs` (constraint
//     #8).  Adding required fields to `HybridKvBuffers` would break
//     the 3 inline struct-literal alloc sites.  Sibling-struct
//     wraps the lift while keeping the legacy struct unchanged;
//     Phase B4c re-routes those sites through
//     `alloc_multi_seq_hybrid_kv_for_layer`.
//
// Scope (A3b iter-1):
//   * Per-buffer n_seqs OUTERMOST: K F16 `[n_seqs, nkv, cap, hd]`,
//     V packed U8 `[n_seqs, nkv, cap, hd]`, V norms F32
//     `[n_seqs, nkv, cap, norms_per_pos]`, optional BF16 xlen K/V
//     `[n_seqs, nkv, cap, hd]`.
//   * Per-seq cursor `seq_lens: Vec<u32>` of length n_seqs.
//   * MultiSeqKvCache impl mirroring A3a's MultiSeqHbKvBuffers.
//   * Honours both `HF2Q_FULL_F16_KV` (V also F16) and
//     `HF2Q_DFLASH_XLEN_SDPA` (extra BF16 K/V buffers) env gates,
//     read at alloc-time identically to the legacy
//     `alloc_hybrid_kv_for_layer`.
//
// DEFERRED to A3c (parallel to Qwen35 A2c per dossier R5):
//   * fork_seq cross-slot kernel dispatch.  iter-A3b-1 returns
//     `CapabilityUnsupported` per iter-2.5 M1 mantra-compliance —
//     same shape as A3a / Qwen35.
// ──────────────────────────────────────────────────────────────────────────

/// Multi-seq variant of [`HybridKvBuffers`] — ADR-040 Phase A3b iter-1.
///
/// Outermost axis on every buffer is `n_seqs`.  Buffer layouts:
/// - K (F16):              `[n_seqs, nkv_heads, capacity, head_dim]`
/// - V packed (U8 / F16):  `[n_seqs, nkv_heads, capacity, head_dim]`
/// - V norms (F32):        `[n_seqs, nkv_heads, capacity, norms_per_pos]`
///   (or 4-byte dummy when `HF2Q_FULL_F16_KV=1`; kernel reads are
///   gated on the v_is_f16 function constant — same as legacy)
/// - Optional BF16 xlen K/V (when `HF2Q_DFLASH_XLEN_SDPA=1`):
///   `[n_seqs, nkv_heads, capacity, head_dim]`
///
/// Per-seq cursor [`seq_lens`](Self::seq_lens) is `Vec<u32>` of length
/// `n_seqs` (parallel to A3a's `MultiSeqHbKvBuffers::seq_lens`).  A
/// per-slot byte offset for kernel writes is
/// `slot.0 * nkv * cap * hd * elem_bytes` (K/V packed) /
/// `slot.0 * nkv * cap * norms_per_pos * 4` (V norms) — Phase B4c
/// will thread this through the `alloc_hybrid_kv_for_layer` callers
/// via `MlxBuffer::slice_view`, same primitive Qwen35 B4a-cont uses.
///
/// Per dossier H7 verification, `is_sliding` is recorded on this
/// struct just like the legacy `HybridKvBuffers`; the per-slot
/// ring-wrap math stays within each slot's region by construction
/// (n_seqs is outermost, so slot N's `capacity` window is contiguous
/// and disjoint from slot M's).
pub struct MultiSeqHybridKvBuffers {
    /// Number of physical slots — the outermost axis on every buffer.
    /// Set at construction via [`alloc_multi_seq_hybrid_kv_for_layer`];
    /// once set, cannot change without reallocation.
    pub n_seqs: u32,
    /// Dense F16 K cache `[n_seqs, nkv_heads, capacity, head_dim]`.
    pub k: MlxBuffer,
    /// V packed indices `[n_seqs, nkv_heads, capacity, head_dim]` U8
    /// (or F16 when `HF2Q_FULL_F16_KV=1` was set at alloc-time).
    pub v_packed: MlxBuffer,
    /// V per-position norms `[n_seqs, nkv_heads, capacity, norms_per_pos]`
    /// F32 (or 4-byte dummy when `HF2Q_FULL_F16_KV=1`).
    pub v_norms: MlxBuffer,
    /// Cache capacity in positions (same as the legacy [`HybridKvBuffers`]).
    pub capacity: usize,
    /// True if ring-buffer (sliding) semantics.
    pub is_sliding: bool,
    /// Norms per position (1 for D=256, 2 for D=512).
    #[allow(dead_code)]
    pub norms_per_pos: usize,
    /// Optional BF16 K cache for DFlash xlen verify path (ADR-030
    /// iter-96).  Same layout as `k` but BF16 dtype; allocated only
    /// when `HF2Q_DFLASH_XLEN_SDPA=1` at construction time.
    pub bf16_xlen_k: Option<MlxBuffer>,
    /// Optional BF16 V cache, same semantics as `bf16_xlen_k`.
    pub bf16_xlen_v: Option<MlxBuffer>,
    /// Per-seq write cursor; `seq_lens[slot.0]` is the number of valid
    /// positions stored in slot `slot.0`.  `len() == n_seqs as usize`
    /// by construction (see [`alloc_multi_seq_hybrid_kv_for_layer`]).
    /// Mirrors A3a's `MultiSeqHbKvBuffers::seq_lens` discipline.
    pub seq_lens: Vec<u32>,
}


// ──────────────────────────────────────────────────────────────────────────
// ADR-059 — KV graft splice on the gemma4 hybrid KV leg (the
// `full_attn_kv` site, family increment 2). The production cache for
// gemma4 serving is `MultiSeqHybridKvBuffers`: dense F16 K + TQ-HB
// packed V. The splice writes the bank's K rows through the SAME
// production F32→F16 copy kernel prefill uses and encodes the bank's V
// rows through the SAME production Hadamard quantizer (identical
// codebook-bits and scale-factor resolution), so graft rows and prefill
// rows are indistinguishable to the read side. Sliding layers are not
// part of this site (their ring semantics are the staged
// `window_tail_kv` site); the bank must cover EVERY full-attention
// layer and no sliding layer.
// ──────────────────────────────────────────────────────────────────────────

/// ADR-059 — splice a graft bank into one physical slot's per-layer
/// hybrid KV buffers as fabricated history at positions `0..n_slots`.
/// Returns the graft length: the position offset every subsequent
/// write/read for this slot must apply (engine-side wiring).
///
/// Contract (fail-closed, mirroring the qwen35 splice):
/// - `bank.hook_point` must be `full_attn_kv` (bind re-asserted).
/// - A zero-slot canary bank is a no-op returning `0`.
/// - The slot must be fresh (`seq_lens[slot] == 0` on every layer).
/// - The bank must cover EVERY full-attention layer and NO sliding
///   layer (complete site coverage; partial coverage is not a defined
///   v1 artifact).
/// - Bank geometry must match the full-layer buffers (n_kv_heads,
///   head_dim).
/// - The `HF2Q_FULL_F16_KV=1` variant (F16 V instead of TQ-packed) is
///   refused by name — the Hadamard encoder requires the U8 packed
///   lane.
/// - Cursors land at `n_slots` on every covered layer.
pub fn splice_graft_into_hybrid_kv_for_slot(
    slot: crate::serve::multi_seq_kv::SlotId,
    buffers: &mut [MultiSeqHybridKvBuffers],
    bank: &crate::inference::graft::GraftBank,
    device: &MlxDevice,
) -> Result<u32> {
    use crate::inference::graft::GraftHookPoint;
    let slot_idx = slot.0 as usize;
    anyhow::ensure!(
        !buffers.is_empty(),
        "gemma4 graft splice: no KV buffers allocated"
    );
    anyhow::ensure!(
        bank.hook_point == GraftHookPoint::FullAttnKv,
        "gemma4 graft splice: site {:?} is not implemented",
        bank.hook_point.as_str()
    );
    let n_slots = bank.n_slots;
    if n_slots == 0 {
        return Ok(0);
    }
    let n_seqs = buffers[0].n_seqs as usize;
    anyhow::ensure!(
        slot_idx < n_seqs,
        "gemma4 graft splice: slot {} outside n_seqs={}",
        slot.0,
        n_seqs
    );
    for (layer_idx, buf) in buffers.iter().enumerate() {
        anyhow::ensure!(
            (buf.seq_lens.get(slot_idx).copied()).unwrap_or(u32::MAX) == 0,
            "gemma4 graft splice: layer {layer_idx} cursor for slot {} is {} \
             (not fresh); a graft occupies positions 0..{n_slots}",
            slot.0,
            buf.seq_lens.get(slot_idx).copied().unwrap_or(u32::MAX),
        );
        let _ = layer_idx;
    }

    // Complete site coverage: every full-attention layer covered, no
    // sliding layer in the bank.
    let full_layers: Vec<usize> = buffers
        .iter()
        .enumerate()
        .filter(|(_, b)| !b.is_sliding)
        .map(|(i, _)| i)
        .collect();
    anyhow::ensure!(
        !full_layers.is_empty(),
        "gemma4 graft splice: no full-attention layers in the buffer set"
    );
    let missing: Vec<String> = full_layers
        .iter()
        .filter(|l| !bank.layers.contains_key(&(**l as u32)))
        .map(|l| l.to_string())
        .collect();
    anyhow::ensure!(
        missing.is_empty(),
        "gemma4 graft splice: bank does not cover full-attention layer(s) \
         [{}] — complete coverage required",
        missing.join(", ")
    );
    let sliding_offenders: Vec<String> = bank
        .layers
        .keys()
        .filter(|l| {
            buffers
                .get(**l as usize)
                .is_some_and(|b| b.is_sliding)
        })
        .map(|l| l.to_string())
        .collect();
    anyhow::ensure!(
        sliding_offenders.is_empty(),
        "gemma4 graft splice: bank covers sliding layer(s) [{}] — the \
         full_attn_kv site never splices sliding (ring) layers",
        sliding_offenders.join(", ")
    );

    // Geometry from the first full layer's K buffer: [n_seqs, nkv, cap, hd].
    let probe = &buffers[full_layers[0]];
    let k_shape = probe.k.shape().to_vec();
    anyhow::ensure!(
        k_shape.len() == 4,
        "gemma4 graft splice: unexpected K buffer rank {:?}",
        k_shape
    );
    let nkv = k_shape[1];
    let cap = k_shape[2];
    let hd = k_shape[3];
    anyhow::ensure!(
        bank.n_kv_heads == nkv && bank.head_dim == hd,
        "gemma4 graft splice: bank geometry {}x{} != buffer {}x{}",
        bank.n_kv_heads,
        bank.head_dim,
        nkv,
        hd
    );
    anyhow::ensure!(
        n_slots as usize <= cap,
        "gemma4 graft splice: n_slots={n_slots} exceeds capacity={cap}"
    );
    anyhow::ensure!(
        probe.v_packed.dtype() == DType::U8,
        "gemma4 graft splice: the HF2Q_FULL_F16_KV=1 variant (F16 V lane) \
         is not graft-spliced; the Hadamard encoder requires the TQ \
         packed lane"
    );

    // Production TQ parameters — read identically to the prefill path
    // (batched_body.rs): graft V rows must quantize under the SAME
    // codebook and scale as this process's prefill rows.
    let tq_scale_factor_d512: f32 = match std::env::var("HF2Q_SCALE_FORMULA").as_deref() {
        Ok("sqrt256") => 16.0,
        Ok("sqrt512") => 512.0_f32.sqrt(),
        _ => 1.0,
    };
    let tq_codebook_bits =
        crate::serve::api::tq_packed_descriptor::effective_gemma_tq_codebook_bits();

    // Upload the bank rows (token-major [n_slots, nkv, hd] F32 — the
    // same src layout the batched prefill kernels consume).
    let rows = n_slots as usize * nkv * hd;
    let upload = |values: &[f32], label: &str| -> Result<MlxBuffer> {
        let mut buf = device
            .alloc_buffer(rows * 4, DType::F32, vec![n_slots as usize, nkv, hd])
            .with_context(|| format!("gemma4 graft splice {label} upload"))?;
        buf.as_mut_slice::<f32>()
            .with_context(|| format!("gemma4 graft splice {label} upload mapping"))?
            .copy_from_slice(values);
        Ok(buf)
    };
    let mut encoder = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .context("gemma4 graft splice: command encoder")?;
    let mut registry = mlx_native::KernelRegistry::new();
    // slot_ids [n_slots] all = slot; positions [n_slots] = 0..n_slots-1.
    let mut slot_ids = device
        .alloc_buffer(n_slots as usize * 4, DType::U32, vec![n_slots as usize])
        .context("gemma4 graft splice slot_ids alloc")?;
    slot_ids
        .as_mut_slice::<u32>()
        .context("gemma4 graft splice slot_ids mapping")?
        .fill(slot.0);
    let mut positions = device
        .alloc_buffer(n_slots as usize * 4, DType::U32, vec![n_slots as usize])
        .context("gemma4 graft splice positions alloc")?;
    positions
        .as_mut_slice::<u32>()
        .context("gemma4 graft splice positions mapping")?
        .copy_from_slice(&(0..n_slots).collect::<Vec<u32>>());

    for layer_idx in &full_layers {
        let layer_kv = bank
            .layers
            .get(&(*layer_idx as u32))
            .expect("coverage checked above");
        anyhow::ensure!(
            layer_kv.k.len() == rows && layer_kv.v.len() == rows,
            "gemma4 graft splice: layer {layer_idx} bank row count mismatch"
        );
        let k_src = upload(&layer_kv.k, "K")?;
        let v_src = upload(&layer_kv.v, "V")?;
        let buf = &mut buffers[*layer_idx];
        // The batched kernels are SLOT-AWARE: they take the FULL
        // [n_seqs, nkv, cap, hd] buffers plus the slot_id buffer and
        // apply the slot offset internally (the production prefill
        // call shape). No per-slot views here — a view would apply the
        // slot offset a second time and write out of the region.
        mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy_batch_f32_to_f16_batched(
            &mut encoder,
            &mut registry,
            device.metal_device(),
            &k_src,
            &buf.k,
            &slot_ids,
            &positions,
            n_slots,
            nkv as u32,
            hd as u32,
            cap as u32,
            false,
        )
        .with_context(|| format!("gemma4 graft splice K copy L{layer_idx}"))?;
        mlx_native::ops::hadamard_quantize_kv::dispatch_hadamard_quantize_kv_hb_batched(
            &mut encoder,
            &mut registry,
            device.metal_device(),
            &v_src,
            &buf.v_packed,
            &buf.v_norms,
            &slot_ids,
            &positions,
            n_slots,
            nkv as u32,
            hd as u32,
            cap as u32,
            false,
            tq_scale_factor_d512,
            tq_codebook_bits,
        )
        .with_context(|| format!("gemma4 graft splice V encode L{layer_idx}"))?;
        buf.seq_lens[slot_idx] = n_slots;
    }
    encoder
        .commit_and_wait()
        .context("gemma4 graft splice: commit and wait")?;
    Ok(n_slots)
}



/// ADR-059 — single-seq sibling of
/// [`splice_graft_into_hybrid_kv_for_slot`] for the SERIAL path's
/// model-held `Vec<HybridKvBuffers>` (no `n_seqs` axis; the batched
/// kernels address it correctly with an all-zero slot-id buffer).
/// Same fail-closed contract; returns the graft length (the position
/// offset the serial path must apply to every subsequent write/read).
pub fn splice_graft_into_hybrid_kv_single_seq(
    buffers: &mut [HybridKvBuffers],
    bank: &crate::inference::graft::GraftBank,
    device: &MlxDevice,
) -> Result<u32> {
    use crate::inference::graft::GraftHookPoint;
    anyhow::ensure!(
        !buffers.is_empty(),
        "gemma4 graft splice (single-seq): no KV buffers allocated"
    );
    anyhow::ensure!(
        bank.hook_point == GraftHookPoint::FullAttnKv,
        "gemma4 graft splice (single-seq): site {:?} is not implemented",
        bank.hook_point.as_str()
    );
    let n_slots = bank.n_slots;
    if n_slots == 0 {
        return Ok(0);
    }
    let full_layers: Vec<usize> = buffers
        .iter()
        .enumerate()
        .filter(|(_, b)| !b.is_sliding)
        .map(|(i, _)| i)
        .collect();
    anyhow::ensure!(
        !full_layers.is_empty(),
        "gemma4 graft splice (single-seq): no full-attention layers"
    );
    let missing: Vec<String> = full_layers
        .iter()
        .filter(|l| !bank.layers.contains_key(&(**l as u32)))
        .map(|l| l.to_string())
        .collect();
    anyhow::ensure!(
        missing.is_empty(),
        "gemma4 graft splice (single-seq): bank does not cover \
         full-attention layer(s) [{}]",
        missing.join(", ")
    );
    let sliding_offenders: Vec<String> = bank
        .layers
        .keys()
        .filter(|l| buffers.get(**l as usize).is_some_and(|b| b.is_sliding))
        .map(|l| l.to_string())
        .collect();
    anyhow::ensure!(
        sliding_offenders.is_empty(),
        "gemma4 graft splice (single-seq): bank covers sliding layer(s) \
         [{}] — the full_attn_kv site never splices sliding layers",
        sliding_offenders.join(", ")
    );
    let probe = &buffers[full_layers[0]];
    let k_shape = probe.k.shape().to_vec();
    anyhow::ensure!(
        k_shape.len() == 3,
        "gemma4 graft splice (single-seq): unexpected K buffer rank {:?}",
        k_shape
    );
    let nkv = k_shape[0];
    let cap = k_shape[1];
    let hd = k_shape[2];
    anyhow::ensure!(
        bank.n_kv_heads == nkv && bank.head_dim == hd,
        "gemma4 graft splice (single-seq): bank geometry {}x{} != buffer {}x{}",
        bank.n_kv_heads,
        bank.head_dim,
        nkv,
        hd
    );
    anyhow::ensure!(
        n_slots as usize <= cap,
        "gemma4 graft splice (single-seq): n_slots={n_slots} exceeds capacity={cap}"
    );
    anyhow::ensure!(
        probe.v_packed.dtype() == DType::U8,
        "gemma4 graft splice (single-seq): the HF2Q_FULL_F16_KV=1 variant \
         is not graft-spliced; the Hadamard encoder requires the TQ lane"
    );
    let tq_scale_factor_d512: f32 = match std::env::var("HF2Q_SCALE_FORMULA").as_deref() {
        Ok("sqrt256") => 16.0,
        Ok("sqrt512") => 512.0_f32.sqrt(),
        _ => 1.0,
    };
    let tq_codebook_bits =
        crate::serve::api::tq_packed_descriptor::effective_gemma_tq_codebook_bits();

    let rows = n_slots as usize * nkv * hd;
    let upload = |values: &[f32], label: &str| -> Result<MlxBuffer> {
        let mut buf = device
            .alloc_buffer(rows * 4, DType::F32, vec![n_slots as usize, nkv, hd])
            .with_context(|| format!("gemma4 graft splice (single-seq) {label} upload"))?;
        buf.as_mut_slice::<f32>()
            .with_context(|| format!("gemma4 graft splice (single-seq) {label} mapping"))?
            .copy_from_slice(values);
        Ok(buf)
    };
    let mut encoder = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .context("gemma4 graft splice (single-seq): encoder")?;
    let mut registry = mlx_native::KernelRegistry::new();
    // All-zero slot ids: the batched kernels apply slot_id*stride = 0,
    // addressing the single-seq [nkv, cap, hd] layout correctly.
    let mut slot_ids = device
        .alloc_buffer(n_slots as usize * 4, DType::U32, vec![n_slots as usize])
        .context("gemma4 graft splice (single-seq) slot_ids alloc")?;
    slot_ids
        .as_mut_slice::<u32>()
        .context("gemma4 graft splice (single-seq) slot_ids mapping")?
        .fill(0);
    let mut positions = device
        .alloc_buffer(n_slots as usize * 4, DType::U32, vec![n_slots as usize])
        .context("gemma4 graft splice (single-seq) positions alloc")?;
    positions
        .as_mut_slice::<u32>()
        .context("gemma4 graft splice (single-seq) positions mapping")?
        .copy_from_slice(&(0..n_slots).collect::<Vec<u32>>());

    for layer_idx in &full_layers {
        let layer_kv = bank
            .layers
            .get(&(*layer_idx as u32))
            .expect("coverage checked above");
        anyhow::ensure!(
            layer_kv.k.len() == rows && layer_kv.v.len() == rows,
            "gemma4 graft splice (single-seq): layer {layer_idx} row mismatch"
        );
        let k_src = upload(&layer_kv.k, "K")?;
        let v_src = upload(&layer_kv.v, "V")?;
        let buf = &mut buffers[*layer_idx];
        mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy_batch_f32_to_f16_batched(
            &mut encoder, &mut registry, device.metal_device(),
            &k_src, &buf.k, &slot_ids, &positions,
            n_slots, nkv as u32, hd as u32, cap as u32, false,
        )
        .with_context(|| format!("gemma4 graft splice (single-seq) K L{layer_idx}"))?;
        mlx_native::ops::hadamard_quantize_kv::dispatch_hadamard_quantize_kv_hb_batched(
            &mut encoder, &mut registry, device.metal_device(),
            &v_src, &buf.v_packed, &buf.v_norms, &slot_ids, &positions,
            n_slots, nkv as u32, hd as u32, cap as u32, false,
            tq_scale_factor_d512, tq_codebook_bits,
        )
        .with_context(|| format!("gemma4 graft splice (single-seq) V L{layer_idx}"))?;
    }
    encoder
        .commit_and_wait()
        .context("gemma4 graft splice (single-seq): commit")?;
    Ok(n_slots)
}


/// Prompt-boundary checkpoint for one Gemma agent slot.
///
/// Full-attention rows are append-only, so decoding after the prompt cannot
/// alter them. Sliding layers are rings: decode overwrites prompt rows after
/// wrap, so an exact retry with different generation policy must restore the
/// small fixed-size ring. This checkpoint therefore scales with
/// `sliding_window`, not with the model's 262K logical context.
pub struct GemmaHybridSlotAnchor {
    prompt_len: usize,
    layers: Vec<Option<GemmaHybridSlidingLayerAnchor>>,
    // Declared LAST: every payload Vec is recycled (`Drop`) or dropped before
    // the requested bytes refund.
    _reservation: Option<anchor_budget::Reservation>,
}

struct GemmaHybridSlidingLayerAnchor {
    k: Vec<u8>,
    v_packed: Vec<u8>,
    v_norms: Option<Vec<u8>>,
    bf16_xlen_k: Option<Vec<u8>>,
    bf16_xlen_v: Option<Vec<u8>>,
}

impl GemmaHybridSlotAnchor {
    pub fn prompt_len(&self) -> usize {
        self.prompt_len
    }

    pub fn total_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(|layer| {
                layer.k.len()
                    + layer.v_packed.len()
                    + layer.v_norms.as_ref().map_or(0, Vec::len)
                    + layer.bf16_xlen_k.as_ref().map_or(0, Vec::len)
                    + layer.bf16_xlen_v.as_ref().map_or(0, Vec::len)
            })
            .sum()
    }

    /// #727: an anchor parked in the reclaimed-slot spill store is charged
    /// to the spill budget, not to this worker's anchor quota (which plans
    /// at most two generations per live slot), so parking releases its lease.
    pub fn release_quota(&mut self) {
        self._reservation = None;
    }

    /// #727: re-acquire the anchor-quota lease for the slot a parked anchor
    /// is restored into. An anchor that still holds its lease keeps it.
    pub fn reacquire_quota(
        &mut self,
        scaffold: &[MultiSeqHybridKvBuffers],
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<()> {
        if self._reservation.is_none() {
            self._reservation = anchor_budget::reserve(scaffold, slot.0 as usize, self.prompt_len)?;
        }
        Ok(())
    }

}

impl Drop for GemmaHybridSlotAnchor {
    /// Host P3: a reserved anchor hands its ring buffers to the worker's
    /// payload pool for the next capture. Runs before the fields drop, so
    /// before `_reservation` refunds; unreserved anchors free as before.
    fn drop(&mut self) {
        let Some(lease) = self._reservation.as_ref() else {
            return;
        };
        for layer in std::mem::take(&mut self.layers).into_iter().flatten() {
            let GemmaHybridSlidingLayerAnchor {
                k,
                v_packed,
                v_norms,
                bf16_xlen_k,
                bf16_xlen_v,
            } = layer;
            for buf in [Some(k), Some(v_packed), v_norms, bf16_xlen_k, bf16_xlen_v]
                .into_iter()
                .flatten()
            {
                lease.recycle_payload(buf);
            }
        }
    }
}

/// One saved ring buffer of a slot anchor, named only for errors.
#[derive(Clone, Copy, Debug)]
struct AnchorRegion {
    layer: usize,
    part: &'static str,
}

impl std::fmt::Display for AnchorRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Gemma slot anchor L{} {}", self.layer, self.part)
    }
}

/// The slot's byte range of a slot-major `[n_seqs, ...]` buffer.
fn gemma4_slot_region(
    buf: &MlxBuffer,
    slot_idx: usize,
    n_seqs: usize,
    name: AnchorRegion,
) -> Result<&[u8]> {
    anyhow::ensure!(n_seqs > 0, "{name}: n_seqs must be positive");
    anyhow::ensure!(
        slot_idx < n_seqs,
        "{name}: slot {slot_idx} outside {n_seqs}"
    );
    let bytes = buf
        .as_slice::<u8>()
        .map_err(|e| anyhow!("{name}: as_slice<u8>: {e}"))?;
    anyhow::ensure!(
        bytes.len() % n_seqs == 0,
        "{name}: byte length {} not divisible by n_seqs={n_seqs}",
        bytes.len()
    );
    let per_slot = bytes.len() / n_seqs;
    let start = slot_idx * per_slot;
    Ok(&bytes[start..start + per_slot])
}

/// Copy every region into its own payload buffer, in region order.
///
/// Host P3: a buffer of the same length from the lease's worker pool is
/// overwritten in full instead of allocating (and page-faulting) a fresh one,
/// and the regions are copied on the rayon pool rather than one by one on
/// the worker thread. Each output holds exactly its source bytes either way.
/// `fallible` (activated worker) turns a fresh allocation failure into an
/// error instead of an abort.
fn gemma4_copy_anchor_regions(
    regions: &[(AnchorRegion, &[u8])],
    lease: Option<&anchor_budget::Reservation>,
    fallible: bool,
) -> Result<Vec<Vec<u8>>> {
    use rayon::prelude::*;
    let jobs: Vec<_> = regions
        .iter()
        .map(|&(name, src)| {
            (
                name,
                src,
                lease.and_then(|lease| lease.take_payload(src.len())),
            )
        })
        .collect();
    let copies: Vec<Result<Vec<u8>>> = jobs
        .into_par_iter()
        .map(|(name, src, reused)| match reused {
            Some(mut copy) => {
                copy.copy_from_slice(src);
                Ok(copy)
            }
            None if fallible => {
                let mut copy = Vec::new();
                copy.try_reserve_exact(src.len())
                    .map_err(|e| anyhow!("{name}: CPU anchor allocation: {e}"))?;
                copy.extend_from_slice(src);
                Ok(copy)
            }
            None => Ok(src.to_vec()),
        })
        .collect();
    copies.into_iter().collect()
}

fn gemma4_copy_slot_region_in(
    src: &[u8],
    dst: &mut MlxBuffer,
    slot_idx: usize,
    n_seqs: usize,
    name: &str,
) -> Result<()> {
    anyhow::ensure!(n_seqs > 0, "{name}: n_seqs must be positive");
    anyhow::ensure!(
        slot_idx < n_seqs,
        "{name}: slot {slot_idx} outside {n_seqs}"
    );
    let bytes = dst
        .as_mut_slice::<u8>()
        .map_err(|e| anyhow!("{name}: as_mut_slice<u8>: {e}"))?;
    anyhow::ensure!(
        bytes.len() % n_seqs == 0,
        "{name}: byte length {} not divisible by n_seqs={n_seqs}",
        bytes.len()
    );
    let per_slot = bytes.len() / n_seqs;
    anyhow::ensure!(
        src.len() == per_slot,
        "{name}: checkpoint bytes {} != slot bytes {per_slot}",
        src.len()
    );
    let start = slot_idx * per_slot;
    bytes[start..start + per_slot].copy_from_slice(src);
    Ok(())
}

/// Capture one slot immediately after prompt prefill and before decode.
pub fn snapshot_gemma_hybrid_slot_anchor(
    scaffold: &[MultiSeqHybridKvBuffers],
    slot: crate::serve::multi_seq_kv::SlotId,
    prompt_len: usize,
) -> Result<GemmaHybridSlotAnchor> {
    anyhow::ensure!(
        prompt_len > 0,
        "Gemma slot anchor requires a non-empty prompt"
    );
    // Reserve every planned payload/token-ledger/metadata byte before copies.
    // Local declaration order also drops partial copies before this lease.
    let reservation = anchor_budget::reserve(scaffold, slot.0 as usize, prompt_len)?;
    let slot_idx = slot.0 as usize;
    // Validate and locate every saved region first, then copy them together.
    // `present` marks V norms / xlen K / xlen V per sliding layer.
    let mut plans: Vec<Option<[bool; 3]>> = Vec::with_capacity(scaffold.len());
    let mut regions = Vec::new();
    for (layer_idx, buf) in scaffold.iter().enumerate() {
        let n_seqs = buf.n_seqs as usize;
        anyhow::ensure!(
            slot_idx < n_seqs,
            "Gemma slot anchor L{layer_idx}: slot {} outside n_seqs={n_seqs}",
            slot.0
        );
        if !buf.is_sliding {
            plans.push(None);
            continue;
        }
        let optional = [
            (
                "V norms",
                (buf.v_norms.byte_len() != 4).then_some(&buf.v_norms),
            ),
            ("xlen K", buf.bf16_xlen_k.as_ref()),
            ("xlen V", buf.bf16_xlen_v.as_ref()),
        ];
        let present = optional.map(|(_, buffer)| buffer.is_some());
        for (part, buffer) in [("K", Some(&buf.k)), ("V", Some(&buf.v_packed))]
            .into_iter()
            .chain(optional)
        {
            let Some(buffer) = buffer else { continue };
            let name = AnchorRegion {
                layer: layer_idx,
                part,
            };
            regions.push((name, gemma4_slot_region(buffer, slot_idx, n_seqs, name)?));
        }
        plans.push(Some(present));
    }
    let copies = gemma4_copy_anchor_regions(
        &regions,
        reservation.as_ref(),
        crate::debug::investigation_env::gemma_full_input::worker_active(),
    )?;
    let mut copies = copies.into_iter();
    let mut next = || copies.next().expect("one copy per planned anchor region");
    let layers = plans
        .into_iter()
        .map(|plan| {
            plan.map(|[v_norms, xlen_k, xlen_v]| GemmaHybridSlidingLayerAnchor {
                k: next(),
                v_packed: next(),
                v_norms: v_norms.then(&mut next),
                bf16_xlen_k: xlen_k.then(&mut next),
                bf16_xlen_v: xlen_v.then(&mut next),
            })
        })
        .collect();
    Ok(GemmaHybridSlotAnchor { prompt_len, layers, _reservation: reservation })
}

/// Restore one idle slot to a captured prompt boundary.
pub fn restore_gemma_hybrid_slot_anchor(
    scaffold: &mut [MultiSeqHybridKvBuffers],
    slot: crate::serve::multi_seq_kv::SlotId,
    anchor: &GemmaHybridSlotAnchor,
    resume_len: usize,
) -> Result<()> {
    anyhow::ensure!(
        resume_len <= anchor.prompt_len,
        "Gemma slot anchor resume length {resume_len} exceeds checkpoint {}",
        anchor.prompt_len
    );
    anyhow::ensure!(
        scaffold.len() == anchor.layers.len(),
        "Gemma slot anchor layer count mismatch: live={} saved={}",
        scaffold.len(),
        anchor.layers.len()
    );
    for (layer_idx, (buf, saved)) in scaffold.iter_mut().zip(&anchor.layers).enumerate() {
        let slot_idx = slot.0 as usize;
        let n_seqs = buf.n_seqs as usize;
        anyhow::ensure!(
            slot_idx < n_seqs,
            "Gemma slot anchor restore L{layer_idx}: slot {} outside n_seqs={n_seqs}",
            slot.0
        );
        match (buf.is_sliding, saved) {
            (false, None) => {}
            (true, Some(saved)) => {
                gemma4_copy_slot_region_in(
                    &saved.k,
                    &mut buf.k,
                    slot_idx,
                    n_seqs,
                    &format!("Gemma slot anchor restore L{layer_idx} K"),
                )?;
                gemma4_copy_slot_region_in(
                    &saved.v_packed,
                    &mut buf.v_packed,
                    slot_idx,
                    n_seqs,
                    &format!("Gemma slot anchor restore L{layer_idx} V"),
                )?;
                match (&saved.v_norms, buf.v_norms.byte_len() == 4) {
                    (Some(bytes), false) => gemma4_copy_slot_region_in(
                        bytes,
                        &mut buf.v_norms,
                        slot_idx,
                        n_seqs,
                        &format!("Gemma slot anchor restore L{layer_idx} V norms"),
                    )?,
                    (None, true) => {}
                    _ => anyhow::bail!(
                        "Gemma slot anchor restore L{layer_idx}: V-norm layout changed"
                    ),
                }
                match (&saved.bf16_xlen_k, buf.bf16_xlen_k.as_mut()) {
                    (Some(bytes), Some(dst)) => gemma4_copy_slot_region_in(
                        bytes,
                        dst,
                        slot_idx,
                        n_seqs,
                        &format!("Gemma slot anchor restore L{layer_idx} xlen K"),
                    )?,
                    (None, None) => {}
                    _ => anyhow::bail!(
                        "Gemma slot anchor restore L{layer_idx}: xlen K layout changed"
                    ),
                }
                match (&saved.bf16_xlen_v, buf.bf16_xlen_v.as_mut()) {
                    (Some(bytes), Some(dst)) => gemma4_copy_slot_region_in(
                        bytes,
                        dst,
                        slot_idx,
                        n_seqs,
                        &format!("Gemma slot anchor restore L{layer_idx} xlen V"),
                    )?,
                    (None, None) => {}
                    _ => anyhow::bail!(
                        "Gemma slot anchor restore L{layer_idx}: xlen V layout changed"
                    ),
                }
            }
            _ => {
                anyhow::bail!("Gemma slot anchor restore L{layer_idx}: sliding/full layout changed")
            }
        }
        // A later native chat turn can rewrite the prompt's trailing
        // generation cue.  The restored ring is still exact through the LCP;
        // rewind the logical cursor so suffix prefill overwrites the changed
        // cue instead of treating checkpoint-tail rows as live future KV.
        buf.seq_lens[slot_idx] = resume_len.min(u32::MAX as usize) as u32;
    }
    Ok(())
}

impl crate::serve::kv_persist::lcp_registry::ByteSized for MultiSeqHybridKvBuffers {
    /// Exact byte count: F16/F32 K + (U8|F16) V + (F32|dummy) V-norms +
    /// optional BF16 xlen K + optional BF16 xlen V.  Used by the
    /// LcpRegistry byte budget identically to `HybridKvBuffers::byte_len`
    /// — the lift to N slots scales every buffer by N at alloc-time, so
    /// `byte_len()` automatically reports the per-slot totals × N.
    fn byte_len(&self) -> u64 {
        let mut sum =
            (self.k.byte_len() + self.v_packed.byte_len() + self.v_norms.byte_len()) as u64;
        if let Some(ref bk) = self.bf16_xlen_k {
            sum += bk.byte_len() as u64;
        }
        if let Some(ref bv) = self.bf16_xlen_v {
            sum += bv.byte_len() as u64;
        }
        sum
    }
}

/// ADR-040 Phase A3b iter-1 — unified [`MultiSeqHybridKvBuffers`] allocator.
///
/// Mirrors [`alloc_hybrid_kv_for_layer`] (same file, line 649) in
/// signature shape; the extra `n_seqs` parameter is the lift this
/// helper introduces.  Honours the SAME env gates the legacy helper
/// does (`HF2Q_FULL_F16_KV`, `HF2Q_DFLASH_XLEN_SDPA`) so an A3b lift
/// of the 3 alloc-site callers at Phase B4c is purely a "drop-in
/// substitution + n_seqs argument added" diff — no behavioural change
/// per-slot.
///
/// At `n_seqs=1` the byte counts are byte-equivalent to the legacy
/// allocator's output (H11 hypothesis); the only observable shape
/// difference is the leading `1` dimension on every buffer.
///
/// # Errors
///
/// Returns `Err` for `n_seqs == 0`, `nkv == 0`, `hd == 0`, or `cap == 0`
/// — buffer alloc would otherwise underflow the kernel's shape
/// preconditions.  Mirrors A3a's `alloc_hb_kv_for_layer` pre-flight.
pub fn alloc_multi_seq_hybrid_kv_for_layer(
    dev: &MlxDevice,
    layer_idx: usize,
    nkv: usize,
    hd: usize,
    cap: usize,
    is_ring: bool,
    n_seqs: u32,
) -> Result<MultiSeqHybridKvBuffers> {
    let plan = SlotPlan::new(
        Phase::Hybrid,
        layer_idx,
        nkv,
        hd,
        cap,
        is_ring,
        n_seqs,
        Modes::hybrid_invocation(),
        None,
    )?;
    alloc_multi_seq_hybrid_kv_for_layer_from_plan(dev, &plan)
}

pub(crate) fn alloc_multi_seq_hybrid_kv_for_layer_from_plan(
    dev: &MlxDevice,
    plan: &SlotPlan,
) -> Result<MultiSeqHybridKvBuffers> {
    anyhow::ensure!(
        plan.phase == Phase::Hybrid,
        "Gemma scaffold allocator phase mismatch"
    );
    let mut buffers = plan
        .allocate_with(|descriptor| descriptor.allocate(dev))?
        .into_iter();
    let k = buffers.next().expect("planned K");
    let v_packed = buffers.next().expect("planned V");
    let v_norms = buffers.next().expect("planned V norms");
    let (bf16_xlen_k, bf16_xlen_v) = if plan.xlen {
        (
            Some(buffers.next().expect("planned xlen K")),
            Some(buffers.next().expect("planned xlen V")),
        )
    } else {
        (None, None)
    };
    debug_assert!(buffers.next().is_none());
    Ok(MultiSeqHybridKvBuffers {
        k,
        v_packed,
        v_norms,
        bf16_xlen_k,
        bf16_xlen_v,
        n_seqs: plan.nseq,
        capacity: plan.cap,
        is_sliding: plan.ring,
        norms_per_pos: plan.norms,
        seq_lens: vec![0; plan.nseq as usize],
    })
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A3b iter-1 — MultiSeqKvCache impl for MultiSeqHybridKvBuffers.
//
// Mirrors A3a's MultiSeqHbKvBuffers impl in structure (bounds-first
// per iter-1.5 cfa-finding-F5; fork_seq returns
// `CapabilityUnsupported` per iter-2.5 M1) and in invariants
// (per-slot cursor isolation; drop_seq does NOT zero the underlying
// buffer bytes — Phase B4c reuses the slot's region on next admission).
//
// Phase A3b iter-1 scope: per-slot CURSOR bookkeeping only.  GPU
// buffer content writes land via the `alloc_hybrid_kv_for_layer`
// callers + `dispatch_hadamard_quantize_kv_*` dispatchers at Phase B4c.
// ──────────────────────────────────────────────────────────────────────────

impl crate::serve::multi_seq_kv::MultiSeqKvCache for MultiSeqHybridKvBuffers {
    fn layout(&self) -> crate::serve::multi_seq_kv::MultiSeqLayout {
        crate::serve::multi_seq_kv::MultiSeqLayout::SeparateSlots
    }

    fn slot_count(&self) -> u32 {
        // `MultiSeqHybridKvBuffers::n_seqs` is already `u32`; no cast.
        self.n_seqs
    }

    fn seq_len(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<u32, crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST (iter-1.5 cfa-finding-F5 ordering).
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only — MultiSeqHybridKvBuffers
        //    does not expose Paged.
        // 3. Return the per-seq cursor directly; `seq_lens.len() ==
        //    n_seqs` by construction.  Mirrors A3a's
        //    MultiSeqHbKvBuffers: per-layer struct, single cursor per
        //    slot per buffer.
        Ok(self.seq_lens[slot.0 as usize])
    }

    fn append_for_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        n_tokens: u32,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only.
        // 3. Budget: SeparateSlots cannot SlotOom on append (buffers
        //    pre-allocated; cursor protected by saturating_add).
        //
        // ADR-040 Phase A3b iter-1 scope: bump the per-seq cursor.
        // The underlying K / V packed / norms (and optional xlen
        // bf16) bytes for slot `slot.0` are written by the kernel
        // dispatcher at Phase B4c via `MlxBuffer::slice_view(...)`,
        // identically to the A3a MultiSeqHbKvBuffers pattern.
        let cur = &mut self.seq_lens[slot.0 as usize];
        *cur = cur.saturating_add(n_tokens);
        Ok(())
    }

    fn drop_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only — no LayoutNotSupported.
        // 3. Budget: drop is a pure release; SlotOom unreachable.
        //
        // Cursor-only reset.  The underlying K / V (packed | F16) /
        // norms / optional xlen bytes are NOT zeroed; the next
        // `append_for_seq` into this slot overwrites them via the
        // kernel dispatcher at Phase B4c.  Matches A3a's discipline
        // (gemma4_hb_kv_drop_does_not_zero_k_packed_buffer pin above).
        self.seq_lens[slot.0 as usize] = 0;
        Ok(())
    }
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 iter-B4c-kernel iter-1 — per-slot reset primitive for
// MultiSeqHybridKvBuffers (Gemma 4 hybrid variant; mirrors A3a sibling).
// ──────────────────────────────────────────────────────────────────────────

impl MultiSeqHybridKvBuffers {
    /// **ADR-040 iter-B4c-kernel iter-1** (2026-05-30) — per-slot
    /// reset for the persistent multi-seq `MultiSeqHybridKvBuffers`
    /// (Gemma 4 hybrid K-F16 + TQ-HB-V variant).
    ///
    /// Sibling of [`MultiSeqHbKvBuffers::reset_for_slot`] for the
    /// `HF2Q_FULL_F16_KV=1` / `HF2Q_DFLASH_XLEN_SDPA=1` codepath that
    /// engages `MultiSeqHybridKvBuffers`.  Used by
    /// `engine::generate_gemma4_once_slot_aware` to clear a slot's
    /// state at request entry + exit so the persistent per-layer
    /// `MultiSeqHybridKvBuffers` is request-isolated within the slot.
    ///
    /// **Layout proof**:
    /// - **seq_lens**: `Vec<u32>` of length `n_seqs`. Per-slot reset →
    ///   set `seq_lens[slot_idx] = 0`; other slots untouched.  Same
    ///   load-bearing cursor as the A3a sibling.
    /// - **k (F16, `[n_seqs, nkv, capacity, head_dim]`)**: NOT zeroed
    ///   — same cursor-masked discipline as A3a.
    /// - **v_packed / v_norms**: NOT zeroed; cursor-masked.
    /// - **bf16_xlen_k / bf16_xlen_v (optional BF16)**: NOT zeroed —
    ///   the xlen verify path reads only up to `seq_lens[slot_idx]`
    ///   positions per ADR-030 iter-96, matching the F16 K + packed V
    ///   discipline.
    ///
    /// # Errors
    ///
    /// - `slot.0 >= self.n_seqs` (bounds-first per A2b iter-1.5
    ///   cfa-finding-F5 ordering).
    ///
    /// # Per-slot byte-equivalence pin
    ///
    /// At `slot = SlotId(0)` AND `n_seqs == 1` this is byte-equivalent
    /// to setting `seq_lens[0] = 0` directly (the existing `drop_seq`
    /// shape).  Sibling pin to the A3a per-slot byte-equivalence.
    pub fn reset_for_slot(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // Bounds-first per A2b §6.1.23 iter-1.5 cfa-finding-F5.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // Reset the per-slot cursor.  K (F16) / V (packed | F16) / V
        // norms (F32 | dummy) / optional xlen bf16 K/V bytes are NOT
        // zeroed (cursor-masked read path — see layout proof above;
        // matches `drop_seq` invariant).
        self.seq_lens[slot.0 as usize] = 0;
        Ok(())
    }
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A3b iter-2 — multi-seq variant of DenseKvBuffers.
//
// DenseKvBuffers is the DEV/DEBUG KV variant for Gemma 4 reachable via
// `HF2Q_USE_DENSE=1` (off-default; the production-default path is
// HybridKvBuffers since ADR-029 iter-13 per H10 falsification).  This
// sibling struct mirrors A3b iter-1's `MultiSeqHybridKvBuffers` lift
// verbatim, adding an outermost `n_seqs` axis to the K and V buffers
// + a per-seq cursor — the same shape A3a's HbKvBuffers and A3b iter-1's
// HybridKvBuffers use.
//
// Sibling-struct rationale (same as A3a / A3b iter-1):
//   * The legacy `DenseKvBuffers` struct is used by 3 production
//     alloc sites (`forward_prefill.rs:705`,
//     `forward_prefill_batched.rs:367`, `engine.rs:6836`) at implicit
//     `n_seqs=1` via struct-literal init.  Adding required fields
//     would break those sites; sibling-struct keeps the legacy
//     unchanged + adds the multi-seq shape additively.  Phase B4c
//     re-routes the alloc sites through
//     `alloc_multi_seq_dense_kv_for_layer` when the kernel-side
//     slot-offset wiring lands.
//
// Scope (A3b iter-2):
//   * Per-buffer n_seqs OUTERMOST: K `[n_seqs, nkv, cap, hd]`,
//     V `[n_seqs, nkv, cap, hd]` — dtype is per-call (F32 default,
//     F16 when `HF2Q_F16_KV=1`).
//   * Per-seq cursor `seq_lens: Vec<u32>` of length n_seqs.
//   * MultiSeqKvCache impl mirroring A3b iter-1's MultiSeqHybridKvBuffers
//     (bounds-first per iter-1.5 cfa-finding-F5; fork cross-slot →
//     CapabilityUnsupported A3c deferral).
//   * `reset_for_slot` inherent method mirroring the A3a/A3b iter-1
//     siblings for the iter-B4c-kernel iter-1 reset-on-entry/exit
//     discipline.
//
// At n_seqs=1 the byte counts are byte-equivalent to the legacy
// `DenseKvBuffers` per-layer K + V allocs (H148 hypothesis).  The
// only observable shape difference is the leading `1` dimension on
// every buffer.
//
// DEFERRED to A3c (parallel to Qwen35 A2c per dossier R5):
//   * fork_seq cross-slot kernel dispatch.  iter-A3b-2 returns
//     `CapabilityUnsupported` per iter-2.5 M1 mantra-compliance —
//     same shape as A3a / A3b iter-1 / Qwen35.
// ──────────────────────────────────────────────────────────────────────────

/// Multi-seq variant of [`DenseKvBuffers`] — ADR-040 Phase A3b iter-2.
///
/// Outermost axis on every buffer is `n_seqs`.  Buffer layouts:
/// - K: `[n_seqs, nkv_heads, capacity, head_dim]` of [`Self::dtype`]
///   (F32 default, F16 when `HF2Q_F16_KV=1` was set at alloc-time).
/// - V: `[n_seqs, nkv_heads, capacity, head_dim]` of [`Self::dtype`]
///   (same dtype as K — ADR-017 Phase E.a iter-3.5a invariant).
///
/// Per-seq cursor [`seq_lens`](Self::seq_lens) is `Vec<u32>` of length
/// `n_seqs` (parallel to A3b iter-1's `MultiSeqHybridKvBuffers::seq_lens`).
/// A per-slot byte offset for kernel writes is
/// `slot.0 * nkv * cap * hd * dtype.size_of()` (K) / `slot.0 * nkv *
/// cap * hd * dtype.size_of()` (V) — Phase B4c will thread this
/// through the `alloc_multi_seq_dense_kv_for_layer` callers via
/// `MlxBuffer::slice_view`, same primitive Qwen35 B4a-cont uses.
///
/// `is_sliding` is recorded on this struct just like the legacy
/// `DenseKvBuffers`; the per-slot ring-wrap math stays within each
/// slot's region by construction (n_seqs is outermost, so slot N's
/// `capacity` window is contiguous and disjoint from slot M's).
pub struct MultiSeqDenseKvBuffers {
    /// Number of physical slots — the outermost axis on every buffer.
    /// Set at construction via [`alloc_multi_seq_dense_kv_for_layer`];
    /// once set, cannot change without reallocation.
    pub n_seqs: u32,
    /// Dense K cache `[n_seqs, nkv_heads, capacity, head_dim]` of
    /// [`Self::dtype`].
    pub k: MlxBuffer,
    /// Dense V cache `[n_seqs, nkv_heads, capacity, head_dim]` of
    /// [`Self::dtype`] (same dtype as K per ADR-017 Phase E.a
    /// iter-3.5a invariant).
    pub v: MlxBuffer,
    /// Cache capacity in positions (same as the legacy [`DenseKvBuffers`]).
    pub capacity: usize,
    /// True if ring-buffer (sliding) semantics.
    pub is_sliding: bool,
    /// KV element dtype.  Mirrors `DenseKvBuffers::dtype` (ADR-017
    /// Phase E.a iter-3.5a invariant); same dtype applies to both K
    /// and V (no mixed-dtype layout).
    pub dtype: DType,
    /// Per-seq write cursor; `seq_lens[slot.0]` is the number of valid
    /// positions stored in slot `slot.0`.  `len() == n_seqs as usize`
    /// by construction (see [`alloc_multi_seq_dense_kv_for_layer`]).
    /// Mirrors A3b iter-1's `MultiSeqHybridKvBuffers::seq_lens` discipline.
    pub seq_lens: Vec<u32>,
}

impl crate::serve::kv_persist::lcp_registry::ByteSized for MultiSeqDenseKvBuffers {
    /// Exact byte count: K + V.  Used by the LcpRegistry byte budget
    /// identically to `DenseKvBuffers::byte_len` — the lift to N slots
    /// scales every buffer by N at alloc-time, so `byte_len()`
    /// automatically reports the per-slot totals × N.
    fn byte_len(&self) -> u64 {
        (self.k.byte_len() + self.v.byte_len()) as u64
    }
}

/// ADR-040 Phase A3b iter-2 — unified [`MultiSeqDenseKvBuffers`] allocator.
///
/// Mirrors A3b iter-1's [`alloc_multi_seq_hybrid_kv_for_layer`]
/// (same file) in signature shape; the `dtype` parameter is the
/// per-call invariant the legacy 3 production sites carry inline
/// (`forward_prefill.rs:701-703` passes `kv_dtype` from
/// `INVESTIGATION_ENV.f16_kv`).
///
/// At `n_seqs=1` the byte counts are byte-equivalent to the legacy
/// inline-alloc sites' K + V allocs (H148 hypothesis); the only
/// observable shape difference is the leading `1` dimension on every
/// buffer.
///
/// # Errors
///
/// Returns `Err` for `n_seqs == 0`, `nkv == 0`, `hd == 0`, or
/// `cap == 0` — buffer alloc would otherwise underflow the kernel's
/// shape preconditions.  Mirrors A3a / A3b iter-1 pre-flight.
pub fn alloc_multi_seq_dense_kv_for_layer(
    dev: &MlxDevice,
    layer_idx: usize,
    nkv: usize,
    hd: usize,
    cap: usize,
    is_ring: bool,
    dtype: DType,
    n_seqs: u32,
) -> Result<MultiSeqDenseKvBuffers> {
    let plan = SlotPlan::new(
        Phase::Dense,
        layer_idx,
        nkv,
        hd,
        cap,
        is_ring,
        n_seqs,
        Modes::plain(dtype),
        None,
    )?;
    alloc_multi_seq_dense_kv_for_layer_from_plan(dev, &plan)
}

pub(crate) fn alloc_multi_seq_dense_kv_for_layer_from_plan(
    dev: &MlxDevice,
    plan: &SlotPlan,
) -> Result<MultiSeqDenseKvBuffers> {
    anyhow::ensure!(
        plan.phase == Phase::Dense,
        "Gemma scaffold allocator phase mismatch"
    );
    let mut buffers = plan
        .allocate_with(|descriptor| descriptor.allocate(dev))?
        .into_iter();
    let k = buffers.next().expect("planned K");
    let v = buffers.next().expect("planned V");
    debug_assert!(buffers.next().is_none());
    Ok(MultiSeqDenseKvBuffers {
        k,
        v,
        n_seqs: plan.nseq,
        capacity: plan.cap,
        is_sliding: plan.ring,
        dtype: plan.dense_dtype,
        seq_lens: vec![0; plan.nseq as usize],
    })
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A3b iter-2 — MultiSeqKvCache impl for MultiSeqDenseKvBuffers.
//
// Mirrors A3b iter-1's MultiSeqHybridKvBuffers impl in structure
// (bounds-first per iter-1.5 cfa-finding-F5; fork_seq returns
// `CapabilityUnsupported` per iter-2.5 M1) and in invariants (per-slot
// cursor isolation; drop_seq does NOT zero the underlying K/V buffer
// bytes — Phase B4c reuses the slot's region on next admission).
//
// Phase A3b iter-2 scope: per-slot CURSOR bookkeeping only.  GPU
// buffer content writes land via the `alloc_multi_seq_dense_kv_for_layer`
// callers + the dense-attention dispatchers at Phase B4c.
// ──────────────────────────────────────────────────────────────────────────

impl crate::serve::multi_seq_kv::MultiSeqKvCache for MultiSeqDenseKvBuffers {
    fn layout(&self) -> crate::serve::multi_seq_kv::MultiSeqLayout {
        crate::serve::multi_seq_kv::MultiSeqLayout::SeparateSlots
    }

    fn slot_count(&self) -> u32 {
        // `MultiSeqDenseKvBuffers::n_seqs` is already `u32`; no cast.
        self.n_seqs
    }

    fn seq_len(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<u32, crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST (iter-1.5 cfa-finding-F5 ordering).
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only — MultiSeqDenseKvBuffers
        //    does not expose Paged.
        // 3. Return the per-seq cursor directly; `seq_lens.len() ==
        //    n_seqs` by construction (alloc_multi_seq_dense_kv_for_layer).
        Ok(self.seq_lens[slot.0 as usize])
    }

    fn append_for_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        n_tokens: u32,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only.
        // 3. Budget: SeparateSlots cannot SlotOom on append (buffers
        //    pre-allocated; cursor protected by saturating_add).
        //
        // ADR-040 Phase A3b iter-2 scope: bump the per-seq cursor.
        // The underlying K / V bytes for slot `slot.0` are written by
        // the dense-attention kernel dispatcher at Phase B4c via
        // `MlxBuffer::slice_view(...)`, identically to the A3b iter-1
        // MultiSeqHybridKvBuffers pattern.
        let cur = &mut self.seq_lens[slot.0 as usize];
        *cur = cur.saturating_add(n_tokens);
        Ok(())
    }

    fn drop_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only — no LayoutNotSupported.
        // 3. Budget: drop is a pure release; SlotOom unreachable.
        //
        // Cursor-only reset.  The underlying K / V bytes are NOT
        // zeroed; the next `append_for_seq` into this slot overwrites
        // them via the dense-attention dispatcher at Phase B4c.
        // Matches A3a / A3b iter-1 discipline (cursor-masked read).
        self.seq_lens[slot.0 as usize] = 0;
        Ok(())
    }
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 iter-B4c-kernel iter-1 — per-slot reset primitive for
// MultiSeqDenseKvBuffers (Gemma 4 dense variant; mirrors A3a/A3b iter-1
// siblings).
// ──────────────────────────────────────────────────────────────────────────

impl MultiSeqDenseKvBuffers {
    /// **ADR-040 iter-B4c-kernel iter-1** (shipped on this iter
    /// A3b iter-2) — per-slot reset for the persistent multi-seq
    /// `MultiSeqDenseKvBuffers` (Gemma 4 dense F32/F16 KV variant).
    ///
    /// Sibling of [`MultiSeqHbKvBuffers::reset_for_slot`] +
    /// [`MultiSeqHybridKvBuffers::reset_for_slot`] for the
    /// `HF2Q_USE_DENSE=1` codepath that engages `MultiSeqDenseKvBuffers`.
    /// When the Gemma 4 SlotAware worker arms are wired through the
    /// dense scaffold at Phase B4c, this primitive will be called at
    /// request entry + exit so the persistent per-layer cache is
    /// request-isolated within the slot.
    ///
    /// **Layout proof**:
    /// - **seq_lens**: `Vec<u32>` of length `n_seqs`. Per-slot reset →
    ///   set `seq_lens[slot_idx] = 0`; other slots untouched.  Same
    ///   load-bearing cursor as the A3a / A3b iter-1 siblings.
    /// - **k / v (dense `[n_seqs, nkv, capacity, head_dim]`)**: NOT
    ///   zeroed — cursor-masked discipline; the next
    ///   `append_for_seq`-then-kernel-write sequence overwrites the
    ///   per-slot K/V region from the dense-attention dispatcher.
    ///
    /// # Errors
    ///
    /// - `slot.0 >= self.n_seqs` (bounds-first per A2b iter-1.5
    ///   cfa-finding-F5 ordering).
    ///
    /// # Per-slot byte-equivalence pin
    ///
    /// At `slot = SlotId(0)` AND `n_seqs == 1` this is byte-equivalent
    /// to setting `seq_lens[0] = 0` directly (the existing `drop_seq`
    /// shape).  Sibling pin to the A3a / A3b iter-1 per-slot
    /// byte-equivalence (see H150).
    pub fn reset_for_slot(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // Bounds-first per A2b §6.1.23 iter-1.5 cfa-finding-F5.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // Reset the per-slot cursor.  K / V bytes are NOT zeroed
        // (cursor-masked read path — see layout proof above; matches
        // `drop_seq` invariant).
        self.seq_lens[slot.0 as usize] = 0;
        Ok(())
    }
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A3b iter-3 — FULL multi-seq lift for MlxKvCache (LEGACY
// 4-bit nibble-packed path; off-default since ADR-007 default-on TQ 8-bit).
//
// Direct mirror of A3b iter-2's `MultiSeqDenseKvBuffers` (§6.1.41) — NEW
// sibling struct `MultiSeqMlxKvCache` carries the lift with `n_seqs`
// outermost on every buffer + per-seq `seq_lens: Vec<u32>` cursor; the
// LEGACY `MlxKvCache` (lines 14-31) retains its typed clamp until Phase
// B4c re-routes the single production alloc site at
// `gemma4/model.rs:1277-1290` through the NEW
// `alloc_multi_seq_mlx_kv_for_layer` helper.
//
// Sibling-struct pattern (chain of 3 prior iters):
//   * A3a (§6.1.11)        — MultiSeqHbKvBuffers       (HbKvBuffers       lift)
//   * A3b iter-1 (§6.1.19) — MultiSeqHybridKvBuffers   (HybridKvBuffers   lift)
//   * A3b iter-2 (§6.1.41) — MultiSeqDenseKvBuffers    (DenseKvBuffers    lift)
//   * A3b iter-3 (THIS)    — MultiSeqMlxKvCache        (MlxKvCache        lift)
//
// Buffer shape table (per-slot bytes scale by `n_seqs` outermost):
//   * k_packed: U8  [n_seqs, nkv, capacity, hd/2]
//   * k_norms : F32 [n_seqs, nkv, capacity]                     (norms_per_pos=1)
//             or F32 [n_seqs, nkv, capacity, norms_per_pos]      (norms_per_pos>1)
//   * v_packed: U8  [n_seqs, nkv, capacity, hd/2]
//   * v_norms : F32 [n_seqs, nkv, capacity] / [n_seqs, nkv, capacity, norms_per_pos]
//
// Per-slot byte-offset formulas (Phase B4c will thread these through
// `MlxBuffer::slice_view` exactly as Qwen35 B4a-cont and Gemma 4
// iter-B4c-kernel iter-2B do):
//   * k_packed / v_packed slot.0 offset = slot.0 * (nkv * cap * (hd/2))
//   * k_norms  / v_norms  slot.0 offset = slot.0 * (nkv * cap * norms_per_pos * 4)
//
// `seq_len: usize` + `write_pos: usize` on the legacy struct are
// replaced by a single `seq_lens: Vec<u32>` of length `n_seqs` — the
// legacy invariant `write_pos == seq_len` (linear cache only;
// `trim()` line 56 enforces this) folds into the per-seq cursor
// since both fields advanced together on the linear path.
// ──────────────────────────────────────────────────────────────────────────

/// **ADR-040 Phase A3b iter-3** (this iter) — full multi-seq sibling of
/// the legacy [`MlxKvCache`].  Mirrors A3b iter-2's
/// [`MultiSeqDenseKvBuffers`] (LEGACY 4-bit nibble-packed flavour) and
/// A3b iter-1's [`MultiSeqHybridKvBuffers`] (production-default
/// hybrid flavour) sibling-struct patterns verbatim.
///
/// Outermost axis on every buffer is `n_seqs`.  Buffer layouts:
/// - K packed: `[n_seqs, nkv_heads, capacity, head_dim/2]` U8
///   (4-bit nibble-packed indices).
/// - K norms : `[n_seqs, nkv_heads, capacity]` F32 (norms_per_pos=1)
///   OR `[n_seqs, nkv_heads, capacity, norms_per_pos]` F32
///   (norms_per_pos > 1; per AmesianX iter-15 per-block norm at D=512).
/// - V packed: same shape + dtype as K packed.
/// - V norms : same shape + dtype as K norms.
///
/// Per-seq cursor [`seq_lens`](Self::seq_lens) is `Vec<u32>` of length
/// `n_seqs` (parallel to A3b iter-2's `MultiSeqDenseKvBuffers::seq_lens`).
/// Replaces the legacy [`MlxKvCache::seq_len`] + [`MlxKvCache::write_pos`]
/// pair — both advanced together on the linear path (`trim()` line 68:
/// `self.seq_len -= n_back; self.write_pos = self.seq_len;`), so a
/// single per-seq cursor preserves the invariant.
///
/// `is_sliding` is recorded on this struct just like the legacy
/// `MlxKvCache`; the per-slot ring-wrap math stays within each slot's
/// region by construction (`n_seqs` is outermost, so slot N's
/// `capacity` window is contiguous and disjoint from slot M's).
pub struct MultiSeqMlxKvCache {
    /// Number of physical slots — the outermost axis on every buffer.
    /// Set at construction via [`alloc_multi_seq_mlx_kv_for_layer`];
    /// once set, cannot change without reallocation.
    pub n_seqs: u32,
    /// K packed indices `[n_seqs, nkv_heads, capacity, head_dim/2]`
    /// U8 (nibble-packed).
    pub k_packed: MlxBuffer,
    /// K per-position norms.  Shape is
    /// `[n_seqs, nkv_heads, capacity]` when `norms_per_pos == 1` (D=256
    /// layers) and `[n_seqs, nkv_heads, capacity, norms_per_pos]` when
    /// `norms_per_pos > 1` (D=512 layers — per-block norm per
    /// AmesianX iter-15).  Dtype is F32.
    pub k_norms: MlxBuffer,
    /// V packed indices `[n_seqs, nkv_heads, capacity, head_dim/2]`
    /// U8 (nibble-packed).
    pub v_packed: MlxBuffer,
    /// V per-position norms — same shape + dtype as `k_norms`.
    pub v_norms: MlxBuffer,
    /// Cache capacity in positions (same as the legacy [`MlxKvCache`];
    /// max_seq_len for global, sliding_window for sliding).
    pub capacity: usize,
    /// True if ring-buffer (sliding window) semantics.
    pub is_sliding: bool,
    /// Norms shape selector — `1` for D=256 layers, `2` for D=512
    /// layers (per `gemma4/model.rs:1273` `(hd / 256).max(1)` formula).
    /// Pinned on the struct so the per-slot byte-offset formula
    /// `slot.0 * (nkv * cap * norms_per_pos * 4)` is reconstructable
    /// at the Phase B4c slot-view call site without reading the
    /// `MlxBuffer::shape()` len.
    pub norms_per_pos: usize,
    /// Per-seq write cursor; `seq_lens[slot.0]` is the number of valid
    /// positions stored in slot `slot.0` (this is the per-seq
    /// equivalent of the legacy `MlxKvCache::seq_len` field — and,
    /// since `trim()` keeps `write_pos == seq_len` on the linear path,
    /// also of `MlxKvCache::write_pos`).  `len() == n_seqs as usize`
    /// by construction (see [`alloc_multi_seq_mlx_kv_for_layer`]).
    /// Mirrors A3b iter-2's `MultiSeqDenseKvBuffers::seq_lens` discipline.
    pub seq_lens: Vec<u32>,
}

impl crate::serve::kv_persist::lcp_registry::ByteSized for MultiSeqMlxKvCache {
    /// Exact byte count: `k_packed + k_norms + v_packed + v_norms`.
    /// Used by the LcpRegistry byte budget; the lift to N slots scales
    /// every buffer by N at alloc-time, so `byte_len()` automatically
    /// reports the per-slot totals × N (parallel to A3b iter-2's
    /// `MultiSeqDenseKvBuffers::byte_len`).
    fn byte_len(&self) -> u64 {
        (self.k_packed.byte_len()
            + self.k_norms.byte_len()
            + self.v_packed.byte_len()
            + self.v_norms.byte_len()) as u64
    }
}

/// ADR-040 Phase A3b iter-3 — unified [`MultiSeqMlxKvCache`] allocator.
///
/// Mirrors A3b iter-2's [`alloc_multi_seq_dense_kv_for_layer`] in
/// signature shape; the `norms_per_pos` parameter is the per-layer
/// invariant the legacy single-seq production site carries inline
/// (`gemma4/model.rs:1273` computes `(hd / 256).max(1)` and threads
/// it into both `k_norms` and `v_norms` shape vectors).
///
/// At `n_seqs=1` the byte counts are byte-equivalent to the legacy
/// inline-alloc site's K + V packed + K + V norms allocs (H155
/// hypothesis); the only observable shape difference is the leading
/// `1` dimension on every buffer.
///
/// # Errors
///
/// Returns `Err` for `n_seqs == 0`, `nkv == 0`, `hd == 0`, `cap == 0`,
/// or `norms_per_pos == 0`, OR for an odd `hd` (4-bit nibble-packing
/// requires `hd` to be even so `hd/2` is exact — buffer alloc would
/// otherwise round-down silently and corrupt the per-position stride).
/// Mirrors A3a / A3b iter-{1,2} pre-flight + adds the iter-3-specific
/// `hd` evenness check the legacy path implicitly relies on at
/// `gemma4/model.rs:1272` (`nkv * capacity * (hd / 2)`).
pub fn alloc_multi_seq_mlx_kv_for_layer(
    dev: &MlxDevice,
    layer_idx: usize,
    nkv: usize,
    hd: usize,
    cap: usize,
    is_ring: bool,
    norms_per_pos: usize,
    n_seqs: u32,
) -> Result<MultiSeqMlxKvCache> {
    let plan = SlotPlan::new(
        Phase::Nibble,
        layer_idx,
        nkv,
        hd,
        cap,
        is_ring,
        n_seqs,
        Modes::plain(DType::F32),
        Some(norms_per_pos),
    )?;
    alloc_multi_seq_mlx_kv_for_layer_from_plan(dev, &plan)
}

pub(crate) fn alloc_multi_seq_mlx_kv_for_layer_from_plan(
    dev: &MlxDevice,
    plan: &SlotPlan,
) -> Result<MultiSeqMlxKvCache> {
    anyhow::ensure!(
        plan.phase == Phase::Nibble,
        "Gemma scaffold allocator phase mismatch"
    );
    let mut buffers = plan
        .allocate_with(|descriptor| descriptor.allocate(dev))?
        .into_iter();
    let k_packed = buffers.next().expect("planned K packed");
    let k_norms = buffers.next().expect("planned K norms");
    let v_packed = buffers.next().expect("planned V packed");
    let v_norms = buffers.next().expect("planned V norms");
    debug_assert!(buffers.next().is_none());
    Ok(MultiSeqMlxKvCache {
        k_packed,
        k_norms,
        v_packed,
        v_norms,
        n_seqs: plan.nseq,
        capacity: plan.cap,
        is_sliding: plan.ring,
        norms_per_pos: plan.norms,
        seq_lens: vec![0; plan.nseq as usize],
    })
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A3b iter-3 — MultiSeqKvCache impl for MultiSeqMlxKvCache.
//
// Mirrors A3b iter-2's MultiSeqDenseKvBuffers impl in structure
// (bounds-first per iter-1.5 cfa-finding-F5; fork_seq returns
// `CapabilityUnsupported` per iter-2.5 M1) and in invariants (per-slot
// cursor isolation; drop_seq does NOT zero the underlying K/V byte
// buffers — Phase B4c reuses the slot's region on next admission via
// cursor-masked read).
//
// Phase A3b iter-3 scope: per-slot CURSOR bookkeeping only.  GPU
// buffer content writes land via the `alloc_multi_seq_mlx_kv_for_layer`
// callers + the TQ-active SDPA kernel dispatchers at Phase B4c.
// ──────────────────────────────────────────────────────────────────────────

impl crate::serve::multi_seq_kv::MultiSeqKvCache for MultiSeqMlxKvCache {
    fn layout(&self) -> crate::serve::multi_seq_kv::MultiSeqLayout {
        crate::serve::multi_seq_kv::MultiSeqLayout::SeparateSlots
    }

    fn slot_count(&self) -> u32 {
        // `MultiSeqMlxKvCache::n_seqs` is already `u32`; no cast.
        self.n_seqs
    }

    fn seq_len(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<u32, crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST (iter-1.5 cfa-finding-F5 ordering).
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only — MultiSeqMlxKvCache does not
        //    expose Paged.
        // 3. Return the per-seq cursor directly; `seq_lens.len() ==
        //    n_seqs` by construction (alloc_multi_seq_mlx_kv_for_layer).
        Ok(self.seq_lens[slot.0 as usize])
    }

    fn append_for_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        n_tokens: u32,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only.
        // 3. Budget: SeparateSlots cannot SlotOom on append (buffers
        //    pre-allocated; cursor protected by saturating_add).
        //
        // ADR-040 Phase A3b iter-3 scope: bump the per-seq cursor.
        // The underlying K packed / K norms / V packed / V norms bytes
        // for slot `slot.0` are written by the TQ-active SDPA kernel
        // dispatcher at Phase B4c via `MlxBuffer::slice_view(...)`,
        // identically to the A3b iter-{1,2} sibling patterns.
        let cur = &mut self.seq_lens[slot.0 as usize];
        *cur = cur.saturating_add(n_tokens);
        Ok(())
    }

    fn drop_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only — no LayoutNotSupported.
        // 3. Budget: drop is a pure release; SlotOom unreachable.
        //
        // Cursor-only reset.  The underlying K packed / K norms / V
        // packed / V norms bytes are NOT zeroed; the next
        // `append_for_seq` into this slot overwrites them via the
        // TQ-active SDPA dispatcher at Phase B4c.  Matches A3a / A3b
        // iter-{1,2} discipline (cursor-masked read).
        self.seq_lens[slot.0 as usize] = 0;
        Ok(())
    }
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 iter-B4c-kernel iter-1 — per-slot reset primitive for
// MultiSeqMlxKvCache (Gemma 4 legacy 4-bit nibble-packed variant;
// mirrors A3a / A3b iter-{1,2} siblings).
// ──────────────────────────────────────────────────────────────────────────

impl MultiSeqMlxKvCache {
    /// **ADR-040 iter-B4c-kernel iter-1** (shipped on this iter
    /// A3b iter-3) — per-slot reset for the persistent multi-seq
    /// `MultiSeqMlxKvCache` (Gemma 4 LEGACY 4-bit nibble-packed KV
    /// variant; off-default since ADR-007 default-on TQ 8-bit).
    ///
    /// Sibling of [`MultiSeqHbKvBuffers::reset_for_slot`] +
    /// [`MultiSeqHybridKvBuffers::reset_for_slot`] +
    /// [`MultiSeqDenseKvBuffers::reset_for_slot`] for the legacy
    /// 4-bit codepath that engages `MultiSeqMlxKvCache`.  When the
    /// Gemma 4 SlotAware worker arms are wired through the legacy
    /// 4-bit scaffold at Phase B4c, this primitive will be called at
    /// request entry + exit so the persistent per-layer cache is
    /// request-isolated within the slot.
    ///
    /// **Layout proof**:
    /// - **seq_lens**: `Vec<u32>` of length `n_seqs`. Per-slot reset →
    ///   set `seq_lens[slot_idx] = 0`; other slots untouched.  Same
    ///   load-bearing cursor as the A3a / A3b iter-{1,2} siblings.
    /// - **k_packed / v_packed / k_norms / v_norms** (4-D, `n_seqs`
    ///   OUTERMOST): NOT zeroed — cursor-masked discipline; the next
    ///   `append_for_seq`-then-kernel-write sequence overwrites the
    ///   per-slot K packed / K norms / V packed / V norms region from
    ///   the TQ-active SDPA dispatcher.
    ///
    /// # Errors
    ///
    /// - `slot.0 >= self.n_seqs` (bounds-first per A2b iter-1.5
    ///   cfa-finding-F5 ordering).
    ///
    /// # Per-slot byte-equivalence pin
    ///
    /// At `slot = SlotId(0)` AND `n_seqs == 1` this is byte-equivalent
    /// to setting `seq_lens[0] = 0` directly (the existing `drop_seq`
    /// shape).  Sibling pin to the A3a / A3b iter-{1,2} per-slot
    /// byte-equivalence (see H157).
    pub fn reset_for_slot(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        // Bounds-first per A2b §6.1.23 iter-1.5 cfa-finding-F5.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // Reset the per-slot cursor.  K packed / K norms / V packed /
        // V norms bytes are NOT zeroed (cursor-masked read path — see
        // layout proof above; matches `drop_seq` invariant).
        self.seq_lens[slot.0 as usize] = 0;
        Ok(())
    }
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A3b iter-1 — TYPED CLAMP impls for DenseKvBuffers + MlxKvCache.
//
// Both variants are NON-DEFAULT today:
//   * DenseKvBuffers: reachable via `HF2Q_USE_DENSE=1` (off-default).
//     The MULTI-SEQ SIBLING `MultiSeqDenseKvBuffers` SHIPPED in
//     iter-A3b-2 (see §6.1.41 closure block in ADR-040) provides the
//     full lift; the LEGACY `DenseKvBuffers` retains its typed clamp
//     until Phase B4c re-routes the 3 production alloc sites
//     (`forward_prefill.rs:705`, `forward_prefill_batched.rs:367`,
//     `engine.rs:6836`) through `alloc_multi_seq_dense_kv_for_layer`.
//   * MlxKvCache: legacy 4-bit nibble-packed path (off-default since
//     ADR-007 default-on TQ 8-bit).
//     The MULTI-SEQ SIBLING `MultiSeqMlxKvCache` SHIPPED in
//     iter-A3b-3 (see §6.1.42 closure block in ADR-040) provides the
//     full lift; the LEGACY `MlxKvCache` retains its typed clamp
//     until Phase B4c re-routes the single production alloc site
//     (`gemma4/model.rs:1277-1290`) through
//     `alloc_multi_seq_mlx_kv_for_layer`.
//
// Per dossier R3 mitigation, each clamp:
//   * Returns `slot_count() == 1` (single-seq by construction).
//   * `seq_len(SlotId(0))` returns `Ok(internal_cursor as u32)`.
//   * Any operation on `slot.0 > 0` returns
//     `MultiSeqError::SlotOutOfRange { max_slots: 1, requested }`
//     (out-of-range discriminant, matching the canonical contract).
//   * In-bounds mutating operations that are NOT yet implemented
//     (append/drop/rollback at slot 0) return
//     `MultiSeqError::CapabilityUnsupported { capability }` with an
//     operator-grep'able label naming the deferred iter — so the
//     discriminant distinguishes "bad slot index" from "staged
//     capability" rather than collapsing both into one error.
//
// FULL LIFT status:
//   * iter-A3b-2 — DenseKvBuffers full multi-seq via sibling
//     `MultiSeqDenseKvBuffers` + `alloc_multi_seq_dense_kv_for_layer`
//     SHIPPED on this iter; Phase B4c re-routes the 3 production
//     alloc sites for kernel-side engagement.
//   * iter-A3b-3 — MlxKvCache full multi-seq via sibling
//     `MultiSeqMlxKvCache` + `alloc_multi_seq_mlx_kv_for_layer`
//     SHIPPED on this iter; Phase B4c re-routes the single legacy
//     production alloc site at `gemma4/model.rs:1277-1290` for
//     kernel-side engagement.  Legacy 4-bit path is off-default since
//     ADR-007 default-on TQ 8-bit; remains low-priority for the
//     production cutover.
//
// The clamps are non-vaporware (production paths that flip the
// env gate get an honest typed error pointing at the next iter)
// AND mantra-aligned (no stub, no fallback — every method has a
// real impl returning a real error with operator-grep'able context).
// ──────────────────────────────────────────────────────────────────────────

impl crate::serve::multi_seq_kv::MultiSeqKvCache for DenseKvBuffers {
    fn layout(&self) -> crate::serve::multi_seq_kv::MultiSeqLayout {
        crate::serve::multi_seq_kv::MultiSeqLayout::SeparateSlots
    }

    fn slot_count(&self) -> u32 {
        // Clamp: single-seq by construction.  Iter-A3b-2 lifts to N.
        1
    }

    fn seq_len(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<u32, crate::serve::multi_seq_kv::MultiSeqError> {
        if slot.0 >= 1 {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: 1,
            });
        }
        // DenseKvBuffers carries no internal cursor — seq_len is
        // tracked externally by the caller (the `MlxModelWeights`
        // owner) for this variant.  The single-seq clamp reports
        // `0` as a sentinel meaning "external cursor; consult the
        // owner".  Iter-A3b-2 adds the per-seq Vec<u32> cursor.
        Ok(0)
    }

    fn append_for_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        _n_tokens: u32,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        if slot.0 >= 1 {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: 1,
            });
        }
        // Single-seq clamp: external cursor.  Iter-A3b-2 SHIPPED
        // the multi-seq sibling `MultiSeqDenseKvBuffers` +
        // `alloc_multi_seq_dense_kv_for_layer`; this LEGACY struct
        // retains the typed clamp because the 3 production alloc
        // sites still emit `DenseKvBuffers` until Phase B4c re-routes
        // them through the multi-seq allocator.  Returning Ok(())
        // here would let a scheduler-side accountant proceed against
        // an unaware backing buffer; we honour the clamp by returning
        // a typed `CapabilityUnsupported` even at slot 0 — the label
        // points to the multi-seq sibling as the production path.
        Err(
            crate::serve::multi_seq_kv::MultiSeqError::CapabilityUnsupported {
                capability: "DenseKvBuffers::append_for_seq (legacy single-seq path; full multi-seq lift shipped in ADR-040 Phase A3b iter-2 — use MultiSeqDenseKvBuffers via alloc_multi_seq_dense_kv_for_layer)",
            },
        )
    }

    fn drop_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        if slot.0 >= 1 {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: 1,
            });
        }
        // Single-seq clamp: cursor lives outside this struct.
        // Iter-A3b-2 SHIPPED the multi-seq sibling
        // `MultiSeqDenseKvBuffers` with the real cursor reset; the
        // LEGACY struct retains the typed clamp until Phase B4c
        // re-routes the 3 production alloc sites.
        Err(
            crate::serve::multi_seq_kv::MultiSeqError::CapabilityUnsupported {
                capability: "DenseKvBuffers::drop_seq (legacy single-seq path; full multi-seq lift shipped in ADR-040 Phase A3b iter-2 — use MultiSeqDenseKvBuffers via alloc_multi_seq_dense_kv_for_layer)",
            },
        )
    }
}

impl crate::serve::multi_seq_kv::MultiSeqKvCache for MlxKvCache {
    fn layout(&self) -> crate::serve::multi_seq_kv::MultiSeqLayout {
        crate::serve::multi_seq_kv::MultiSeqLayout::SeparateSlots
    }

    fn slot_count(&self) -> u32 {
        // Clamp: single-seq by construction.  Iter-A3b-3 lifts to N.
        1
    }

    fn seq_len(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<u32, crate::serve::multi_seq_kv::MultiSeqError> {
        if slot.0 >= 1 {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: 1,
            });
        }
        // MlxKvCache carries `seq_len: usize` internally (legacy
        // single-seq cursor).  Report it via the trait surface for
        // diagnostic parity; clamp to u32::MAX defensively.
        Ok(u32::try_from(self.seq_len).unwrap_or(u32::MAX))
    }

    fn append_for_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
        _n_tokens: u32,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        if slot.0 >= 1 {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: 1,
            });
        }
        // Single-seq clamp: legacy path mutates `seq_len`/`write_pos`
        // via direct field access at production callsites (the trait
        // surface is not the canonical mutation path for the legacy
        // single-seq route).  Iter-A3b-3 SHIPPED the multi-seq sibling
        // `MultiSeqMlxKvCache` + `alloc_multi_seq_mlx_kv_for_layer`;
        // this LEGACY struct retains the typed clamp because the
        // single production alloc site at `gemma4/model.rs:1277-1290`
        // still emits `MlxKvCache` until Phase B4c re-routes it
        // through the multi-seq allocator.  Returning Ok(()) here
        // would let a scheduler-side accountant proceed against an
        // unaware backing buffer; we honour the clamp by returning a
        // typed `CapabilityUnsupported` even at slot 0 — the label
        // points to the multi-seq sibling as the production path.
        Err(
            crate::serve::multi_seq_kv::MultiSeqError::CapabilityUnsupported {
                capability: "MlxKvCache::append_for_seq (legacy 4-bit single-seq path; full multi-seq lift shipped in ADR-040 Phase A3b iter-3 — use MultiSeqMlxKvCache via alloc_multi_seq_mlx_kv_for_layer)",
            },
        )
    }

    fn drop_seq(
        &mut self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<(), crate::serve::multi_seq_kv::MultiSeqError> {
        if slot.0 >= 1 {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: 1,
            });
        }
        // Single-seq clamp: cursor lives outside this struct.
        // Iter-A3b-3 SHIPPED the multi-seq sibling `MultiSeqMlxKvCache`
        // with the real cursor reset; the LEGACY struct retains the
        // typed clamp until Phase B4c re-routes the single legacy
        // production alloc site (`gemma4/model.rs:1277-1290`).
        Err(
            crate::serve::multi_seq_kv::MultiSeqError::CapabilityUnsupported {
                capability: "MlxKvCache::drop_seq (legacy 4-bit single-seq path; full multi-seq lift shipped in ADR-040 Phase A3b iter-3 — use MultiSeqMlxKvCache via alloc_multi_seq_mlx_kv_for_layer)",
            },
        )
    }
}

/// Per-call decode regime override for ADR-007 Gate H two-regime-one-process
/// runs (W12 iter-108a blocker #3).
///
/// Set on `MlxModelWeights` before each prefill+decode trajectory via
/// [`crate::inference::models::gemma4::MlxModelWeights::set_decode_regime`].
/// Consulted at the SDPA-mode gate inside `forward_decode` (the
/// `use_dense_sdpa` check); the four codebook-bits gates stay env-var-driven
/// because the codebook width is consistent across both regimes.
///
/// - `Default` (the zero value): preserve today's env-var behavior.
/// - `ForceTq`: ignore env, behave as if `HF2Q_USE_DENSE` were unset and
///   `HF2Q_LAYER_POLICY=tq_all` — TQ-active SDPA on every layer.
/// - `ForceDense`: ignore env, behave as if `HF2Q_USE_DENSE=1` were set —
///   dense-active SDPA on every layer.
///
/// Gate H uses one `MlxModelWeights` instance and runs (a)
/// `set_decode_regime(ForceDense)` → fresh prefill + decode loop → capture
/// tokens + per-token NLL + SDPA-output dumps; then (b)
/// `set_decode_regime(ForceTq)` → fresh prefill + decode loop with the same
/// prompt → cosine the SDPA outputs and PPL the NLLs. The per-instance step
/// counter is reset by `set_decode_regime` so each regime's stderr lines
/// start at `step=0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecodeRegime {
    /// Honor `HF2Q_USE_DENSE` / `HF2Q_LAYER_POLICY` env vars (today's path).
    #[default]
    Default,
    /// Force TQ-active SDPA regardless of env.
    /// (Wired by iter-108b's release-check.sh Gate 5 harness; no in-tree
    /// caller as of iter-108a.)
    #[allow(dead_code)]
    ForceTq,
    /// Force dense-active SDPA regardless of env.
    /// (Wired by iter-108b's release-check.sh Gate 5 harness.)
    #[allow(dead_code)]
    ForceDense,
}
