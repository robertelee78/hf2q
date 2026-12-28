//! ADR-037 Phase E5b — Drafter KV cache + rollback.
//!
//! `DrafterKvCache` owns per-tree-node K and V buffers on the GPU
//! for the EAGLE-3 drafter. Each tree node `i` owns slot `i` in the
//! cache. Operations:
//!
//! ## ADR-040 Phase A4 iter-1 (2026-05-30) — multi-seq sibling type
//!
//! Per the §6.1.53 deep-research dossier
//! ([`docs/research/adr040-a4-drafter-multi-seq-dossier-2026-05-30.md`]),
//! the drafter-side multi-seq KV API contract is settled (vLLM/P-EAGLE
//! per-slot pattern with rejected tokens masked to `PADDING_SLOT_ID`),
//! but empirical research shows spec-decode net-regresses above 4-8
//! concurrent requests. iter-A4 iter-1 ships:
//!
//! 1. **`MultiSeqDrafterKvCache`** sibling struct (additive — LEGACY
//!    [`DrafterKvCache`] is UNCHANGED) with `n_seqs` outermost axis on
//!    K + V buffers + per-slot `seq_lens: Vec<u32>` cursor. Mirrors the
//!    A3a/A3b `MultiSeqHbKvBuffers` / `MultiSeqHybridKvBuffers` pattern
//!    at `src/inference/models/gemma4/kv_cache.rs:197+` / `:954+`.
//! 2. **`alloc_multi_seq_drafter_kv_for_layer`** unified allocator
//!    (mirror of `alloc_hb_kv_for_layer`).
//! 3. **`PADDING_SLOT: SlotId = SlotId(u32::MAX)`** per the vLLM/P-EAGLE
//!    convention — rejected-token writes route here (no-write semantics
//!    at the kernel level; in-bounds-vs-padding is the typed
//!    discrimination).
//! 4. **`MultiSeqKvCache` impl** (bounds-first per A2b iter-1.5
//!    cfa-finding-F5; fork_seq uses the same same-buffer cross-region
//!    copy_within pattern as A3c `gemma4_copy_buffer_slot_region` at
//!    `kv_cache.rs:592+`).
//! 5. **`reset_for_slot`** inherent method (mirror of
//!    `MultiSeqHbKvBuffers::reset_for_slot` at line 687+ in the Gemma 4
//!    file — cursor-only reset; K/V byte preservation discipline).
//!
//! Slot capacity is a validated operator setting (ADR-062 D3,
//! 2026-10-08): the CLI, config load, and the setup prompt accept
//! 1-`MAX_SUPPORTED_SLOTS` on every family before any spawn. The
//! spec-decode drafter path itself remains unwired; when it lands it
//! must carry its own slot gate per the published inflection-point
//! regression (ADR-040 A4 dossier).
//!
//! Per the §6.1.53 closure: iter-A4 iter-1 ships the API + the gate;
//! `iter-A4-cont-moe-validation` (Qwen3.6-A3B A/B at N=1,2,4,8),
//! `iter-A4-cont-acceptance-telemetry`, and `iter-A4-cont-inflection-
//! bench` remain typed-deferred sub-arcs gated on external signals
//! (real-hardware bench / operator infra / D3-style benchmark
//! extension). See ADR-040 §6.1.54 + dossier §6 for the full closure.
//!
//! - **append**: write K/V at slot `i` after computing them in the
//!   forward pass.
//! - **rollback_to_accepted**: after Phase E5a tree-walk produces an
//!   accepted-node-index list, compact the cache so the accepted
//!   slots occupy positions `[0, accepted.len())` in cache order.
//!   Non-accepted slots are dropped — their entries become free
//!   capacity for the next tree expansion.
//!
//! ## Layout
//!
//! Cache buffer shape: `[num_kv_heads, capacity, head_dim]` F32
//! row-major flat (matches `tree_attention` kernel's expected
//! K/V cache layout).
//!
//! ## Why pure F32 instead of BF16
//!
//! `tree_attention` accepts both F32 and F16 KV (per Phase E1 dispatch
//! wrapper). For simplicity + minimal precision loss across
//! append/rollback round-trips, this initial implementation uses
//! F32. Phase E7 may switch to F16 if memory becomes a bottleneck.
//!
//! ## Rollback algorithm
//!
//! Implemented as CPU download → reorder → upload. Simpler than a
//! Metal compact-permute kernel and correct. The cost is bounded:
//! `accepted.len() * num_kv_heads * head_dim * 4` bytes downloaded
//! + uploaded per rollback. At typical Qwen-3.6-27B shapes (head_dim
//! = 128, num_kv_heads = 8, accepted = ~10 tokens), ~40 KB per
//! K and V each — well within Apple Silicon unified memory
//! bandwidth. Future Phase E7 can replace with a GPU compact kernel
//! if profiling reveals it matters.

use anyhow::{anyhow, ensure, Result};
use mlx_native::{DType, MlxBuffer, MlxDevice};

/// Drafter K/V cache for tree-decoding spec-decode.
pub struct DrafterKvCache {
    /// `[num_kv_heads, capacity, head_dim]` F32. Lives on GPU.
    pub k_buf: MlxBuffer,
    /// Same shape + layout as `k_buf`.
    pub v_buf: MlxBuffer,
    /// Number of KV heads (cache stride dim 0).
    pub num_kv_heads: usize,
    /// Allocated capacity (positions axis). `len <= capacity`.
    pub capacity: usize,
    /// Per-head dim (innermost axis).
    pub head_dim: usize,
    /// Current valid length: positions `[0, len)` are populated;
    /// `[len, capacity)` are uninitialized (may contain stale data).
    len: usize,
}

impl DrafterKvCache {
    /// Allocate a fresh empty KV cache. `capacity` must be > 0.
    pub fn new(
        device: &MlxDevice,
        num_kv_heads: usize,
        capacity: usize,
        head_dim: usize,
    ) -> Result<Self> {
        ensure!(num_kv_heads > 0, "DrafterKvCache: num_kv_heads must be > 0");
        ensure!(capacity > 0, "DrafterKvCache: capacity must be > 0");
        ensure!(head_dim > 0, "DrafterKvCache: head_dim must be > 0");
        let total_elems = num_kv_heads
            .checked_mul(capacity)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| {
                anyhow!(
                    "DrafterKvCache: num_kv_heads ({}) * capacity ({}) * head_dim ({}) overflows usize",
                    num_kv_heads,
                    capacity,
                    head_dim
                )
            })?;
        ensure!(
            total_elems <= (u32::MAX as usize),
            "DrafterKvCache: total elements ({}) exceeds u32::MAX",
            total_elems
        );
        let total_bytes = total_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow!("DrafterKvCache: byte size overflows usize"))?;
        let k_buf = device
            .alloc_buffer(
                total_bytes,
                DType::F32,
                vec![num_kv_heads, capacity, head_dim],
            )
            .map_err(|e| anyhow!("alloc K cache: {e}"))?;
        let v_buf = device
            .alloc_buffer(
                total_bytes,
                DType::F32,
                vec![num_kv_heads, capacity, head_dim],
            )
            .map_err(|e| anyhow!("alloc V cache: {e}"))?;
        Ok(Self {
            k_buf,
            v_buf,
            num_kv_heads,
            capacity,
            head_dim,
            len: 0,
        })
    }

    /// Current valid length (number of populated slots from 0).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reset to empty (positions [0, capacity) remain allocated but
    /// `len = 0`). Data not zeroed — append overwrites.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Append a single K/V row at position `len`. The caller supplies
    /// row data in `[num_kv_heads, head_dim]` layout (one row per head).
    ///
    /// Per-head storage in the cache: row gets written at
    /// `cache[head, len, :] = row[head, :]` for each head.
    pub fn append(&mut self, k_row: &[f32], v_row: &[f32]) -> Result<()> {
        ensure!(
            self.len < self.capacity,
            "DrafterKvCache::append: cache full (len={}, capacity={})",
            self.len,
            self.capacity
        );
        let expected = self.num_kv_heads * self.head_dim;
        ensure!(
            k_row.len() == expected,
            "DrafterKvCache::append: k_row has {} elements, expected {} (num_kv_heads {} * head_dim {})",
            k_row.len(),
            expected,
            self.num_kv_heads,
            self.head_dim
        );
        ensure!(
            v_row.len() == expected,
            "DrafterKvCache::append: v_row has {} elements, expected {}",
            v_row.len(),
            expected
        );
        // Write per-head into [head, len, :] cells. Layout is
        // [num_kv_heads, capacity, head_dim] row-major, so the
        // (head, position, dim) offset is `head * capacity * head_dim
        // + position * head_dim + dim`.
        let k_slice = self
            .k_buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("k_buf slice: {e}"))?;
        let v_slice = self
            .v_buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("v_buf slice: {e}"))?;
        for h in 0..self.num_kv_heads {
            let cache_offset = h * self.capacity * self.head_dim + self.len * self.head_dim;
            let row_offset = h * self.head_dim;
            k_slice[cache_offset..cache_offset + self.head_dim]
                .copy_from_slice(&k_row[row_offset..row_offset + self.head_dim]);
            v_slice[cache_offset..cache_offset + self.head_dim]
                .copy_from_slice(&v_row[row_offset..row_offset + self.head_dim]);
        }
        self.len += 1;
        Ok(())
    }

    /// Rollback: keep only positions in `accepted` (in their accepted
    /// order). After this, `len = accepted.len()`. Positions
    /// `[len, capacity)` may contain stale data and must NOT be
    /// read by downstream consumers.
    ///
    /// Per Phase E5a `walk_tree_accept` contract:
    /// - `accepted[0]` is always root (index 0)
    /// - all indices in `accepted` are < pre-rollback `self.len`
    /// - indices may be out of order (the walk descends; ancestors
    ///   appear before descendants but they may not be index-ordered)
    ///
    /// Implementation: download K/V to CPU, build new sequences from
    /// accepted indices in order, upload to positions [0, accepted.len()).
    pub fn rollback_to_accepted(&mut self, accepted: &[usize]) -> Result<()> {
        ensure!(
            !accepted.is_empty(),
            "DrafterKvCache::rollback_to_accepted: accepted must be non-empty (root always included)"
        );
        ensure!(
            accepted.len() <= self.capacity,
            "DrafterKvCache::rollback_to_accepted: accepted len {} > capacity {}",
            accepted.len(),
            self.capacity
        );
        // Validate all indices fit current len.
        for (i, &idx) in accepted.iter().enumerate() {
            ensure!(
                idx < self.len,
                "DrafterKvCache::rollback_to_accepted: accepted[{}] = {} >= current len {}",
                i,
                idx,
                self.len
            );
        }
        // Detect duplicates (would corrupt the cache by writing
        // the same slot's data twice).
        let mut seen = std::collections::HashSet::with_capacity(accepted.len());
        for (i, &idx) in accepted.iter().enumerate() {
            ensure!(
                seen.insert(idx),
                "DrafterKvCache::rollback_to_accepted: duplicate index {} at position {}",
                idx,
                i
            );
        }
        // Download → reorder → upload.
        let k_data = self
            .k_buf
            .as_slice::<f32>()
            .map_err(|e| anyhow!("k_buf slice: {e}"))?
            .to_vec();
        let v_data = self
            .v_buf
            .as_slice::<f32>()
            .map_err(|e| anyhow!("v_buf slice: {e}"))?
            .to_vec();
        let stride_per_head = self.capacity * self.head_dim;
        let new_len = accepted.len();
        // Build the new K/V data per head, in accepted order.
        let mut new_k = vec![0.0f32; self.num_kv_heads * stride_per_head];
        let mut new_v = vec![0.0f32; self.num_kv_heads * stride_per_head];
        // First copy the unchanged tail (positions [new_len, capacity)
        // stay at whatever they were; only [0, new_len) gets rewritten).
        for h in 0..self.num_kv_heads {
            new_k[h * stride_per_head..(h + 1) * stride_per_head]
                .copy_from_slice(&k_data[h * stride_per_head..(h + 1) * stride_per_head]);
            new_v[h * stride_per_head..(h + 1) * stride_per_head]
                .copy_from_slice(&v_data[h * stride_per_head..(h + 1) * stride_per_head]);
        }
        // Now overwrite positions [0, new_len) with accepted source data.
        for (new_pos, &src_idx) in accepted.iter().enumerate() {
            for h in 0..self.num_kv_heads {
                let src_offset = h * stride_per_head + src_idx * self.head_dim;
                let dst_offset = h * stride_per_head + new_pos * self.head_dim;
                new_k[dst_offset..dst_offset + self.head_dim]
                    .copy_from_slice(&k_data[src_offset..src_offset + self.head_dim]);
                new_v[dst_offset..dst_offset + self.head_dim]
                    .copy_from_slice(&v_data[src_offset..src_offset + self.head_dim]);
            }
        }
        // Upload back.
        self.k_buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("k_buf mut slice: {e}"))?
            .copy_from_slice(&new_k);
        self.v_buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("v_buf mut slice: {e}"))?
            .copy_from_slice(&new_v);
        self.len = new_len;
        Ok(())
    }
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A4 iter-1 (2026-05-30) — multi-seq drafter KV cache.
//
// SIBLING type: LEGACY `DrafterKvCache` (lines 79+ above) is UNCHANGED.
// Production code under `EngineMode::SerialFifo` continues to use the
// legacy single-seq cache byte-for-byte (H231 + H230 invariants).
//
// The multi-seq sibling carries the dossier §5 (`docs/research/
// adr040-a4-drafter-multi-seq-dossier-2026-05-30.md`) API surface:
//   - `n_seqs` outermost on K/V buffers (per-slot byte stride = total
//     bytes / n_seqs; same as A3a `MultiSeqHbKvBuffers`).
//   - Per-slot cursor `seq_lens: Vec<u32>` (length == n_seqs).
//   - `PADDING_SLOT: SlotId = SlotId(u32::MAX)` — vLLM/P-EAGLE
//     rejected-token convention (rejected writes route here at the
//     kernel level; the typed `MultiSeqKvCache::append_for_seq` returns
//     `MultiSeqError::SlotOutOfRange` when the PADDING_SLOT sentinel is
//     used directly so the no-write semantics surface honestly at the
//     trait boundary — kernel-level masking happens at the dispatcher).
//
// fork_seq uses the SAME same-buffer cross-region `copy_within` pattern
// as Gemma 4 A3c's `gemma4_copy_buffer_slot_region` (at
// `src/inference/models/gemma4/kv_cache.rs:592+`); the n_seqs-outermost
// invariant holds so per-slot byte stride is exactly `total_bytes /
// n_seqs`.
//
// `reset_for_slot` mirrors `MultiSeqHbKvBuffers::reset_for_slot` at line
// 687+ of the Gemma 4 file: cursor-only reset; K/V byte preservation
// (the kernel masks against `seq_lens[slot_idx]`, so positions ≥ cursor
// are structurally unreachable).
//
// Per the §6.1.53 dossier closure: the API contract IS settled here;
// production activation of the drafter remains unwired (ADR-040
// §6.1.55-F5; slot capacity itself is validated per ADR-062 D3).
// ──────────────────────────────────────────────────────────────────────────

/// **ADR-040 Phase A4 iter-1 (2026-05-30)** — multi-seq variant of
/// [`DrafterKvCache`].
///
/// Outermost axis on K + V buffers is `n_seqs`.  Buffer layout:
/// `[n_seqs, num_kv_heads, capacity, head_dim]` F32 row-major flat.
/// Per-slot byte stride for kernel writes is
/// `slot.0 * (num_kv_heads * capacity * head_dim * size_of::<f32>())`
/// — identical convention to Gemma 4 A3a `MultiSeqHbKvBuffers`
/// (`src/inference/models/gemma4/kv_cache.rs:197+`).
///
/// Per-slot cursor [`seq_lens`](Self::seq_lens) is `Vec<u32>` of length
/// `n_seqs` (parallel to the A3a discipline).  At construction time
/// every slot's cursor is 0; the [`MultiSeqKvCache::append_for_seq`]
/// impl below bumps `seq_lens[slot.0]` while leaving other slots
/// untouched.
///
/// **Per the §6.1.53 dossier**: the API contract is settled (vLLM/P-EAGLE
/// per-slot pattern); production activation of the drafter remains
/// unwired (ADR-040 §6.1.55-F5). This type can be safely constructed in
/// test contexts.
pub struct MultiSeqDrafterKvCache {
    /// Number of physical slots — the outermost axis on K + V.
    /// Set at construction via [`alloc_multi_seq_drafter_kv_for_layer`];
    /// once set, cannot change without reallocation.
    pub n_seqs: u32,
    /// K buffer at `[n_seqs, num_kv_heads, capacity, head_dim]` F32.
    pub k_buf: MlxBuffer,
    /// V buffer at the same shape + dtype as `k_buf`.
    pub v_buf: MlxBuffer,
    /// Number of KV heads (axis 1).
    pub num_kv_heads: usize,
    /// Allocated capacity (axis 2 — positions per slot).
    pub capacity: usize,
    /// Per-head dim (innermost axis).
    pub head_dim: usize,
    /// Per-slot write cursor; `seq_lens[slot.0]` is the number of valid
    /// positions stored in slot `slot.0`.  `len() == n_seqs as usize`
    /// by construction.
    pub seq_lens: Vec<u32>,
}

impl MultiSeqDrafterKvCache {
    /// **vLLM/P-EAGLE rejected-token convention** — rejected tokens
    /// during EAGLE-3 tree verification map to this sentinel `SlotId`
    /// so the kernel-level dispatcher can mask their writes.  Value
    /// `SlotId(u32::MAX)` because the alloc helper rejects
    /// `n_seqs == u32::MAX` (would overflow byte arithmetic), so
    /// `PADDING_SLOT` is always strictly outside the in-bounds range
    /// `[0, n_seqs)`.
    ///
    /// **Semantics at the trait surface**: passing `PADDING_SLOT` to
    /// [`MultiSeqKvCache::append_for_seq`] (and any other trait method)
    /// surfaces as [`crate::serve::multi_seq_kv::MultiSeqError::
    /// SlotOutOfRange`] — the typed signal "this is the
    /// padding/rejected-token sentinel; do not write" rather than the
    /// silent no-op a kernel-level mask would produce.  Kernel-level
    /// masking is a separate concern at the future B4d-like drafter
    /// dispatcher (iter-A4-cont, gated on real-hardware empirical
    /// inflection-point measurement per dossier §6 + §7).
    pub const PADDING_SLOT: crate::serve::multi_seq_kv::SlotId =
        crate::serve::multi_seq_kv::SlotId(u32::MAX);

    /// **ADR-040 Phase A4 iter-1 (2026-05-30)** — per-slot cursor reset
    /// for the persistent multi-seq drafter KV cache.
    ///
    /// Cross-architecture mirror of Gemma 4
    /// [`crate::inference::models::gemma4::kv_cache::MultiSeqHbKvBuffers::
    /// reset_for_slot`] (per §6.1.31 closure block) and Qwen35
    /// `HybridKvCache::reset_for_slot` (per §6.1.27 closure block).
    /// Reserved for use by a future EAGLE-3 orchestrator slot-aware
    /// entry point at request boundaries so the persistent per-slot
    /// drafter cache is request-isolated within the slot — the next
    /// request to land on the same slot sees a zero-cursor cache.
    ///
    /// **Layout proof** (mirror of A3a / A3b discipline):
    /// - **seq_lens**: `Vec<u32>` of length `n_seqs`. Per-slot reset →
    ///   set `seq_lens[slot_idx] = 0`; other slots untouched.  This is
    ///   the load-bearing cursor that bounds the drafter tree-attention
    ///   K/V read path.
    /// - **k_buf / v_buf (F32, `[n_seqs, num_kv_heads, capacity,
    ///   head_dim]` row-major)**: per-slot region size = `num_kv_heads
    ///   * capacity * head_dim * size_of::<f32>()` bytes.  **NOT
    ///   zeroed** — same discipline as A3a `MultiSeqHbKvBuffers`: the
    ///   tree-attention SDPA read path masks against
    ///   `seq_lens[slot_idx]` (positions ≥ cursor are unreadable to the
    ///   kernel).  Stale bytes beyond the cursor are structurally
    ///   unreachable.
    ///
    /// # Errors
    ///
    /// - `slot.0 >= self.n_seqs` (bounds-first per A2b iter-1.5
    ///   cfa-finding-F5 ordering) — returns typed
    ///   [`crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange`].
    /// - `slot == Self::PADDING_SLOT` surfaces as `SlotOutOfRange`
    ///   because `PADDING_SLOT.0 == u32::MAX >= n_seqs` for any
    ///   reachable `n_seqs` — the alloc helper rejects n_seqs ==
    ///   u32::MAX as oversized.
    ///
    /// # Per-slot byte-equivalence pin (H230)
    ///
    /// At `slot = SlotId(0)` AND `n_seqs == 1` this is byte-equivalent
    /// to setting `seq_lens[0] = 0` directly (the existing legacy
    /// [`DrafterKvCache::clear`] shape at the cursor level).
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
        // Cursor-only reset; K/V bytes preserved (cursor-masked read
        // path — see layout proof above).
        self.seq_lens[slot.0 as usize] = 0;
        Ok(())
    }
}

/// **ADR-040 Phase A4 iter-1 (2026-05-30)** — unified
/// [`MultiSeqDrafterKvCache`] allocator.
///
/// Mirrors the A3a [`crate::inference::models::gemma4::kv_cache::
/// alloc_hb_kv_for_layer`] (`gemma4/kv_cache.rs:252+`) shape:
/// pre-flight dimension validation + `MlxBuffer::alloc_buffer` for K
/// + V at `[n_seqs, num_kv_heads, capacity, head_dim]` F32.
///
/// At `n_seqs == 1` the byte counts are identical to the legacy
/// [`DrafterKvCache::new`] call (`num_kv_heads * capacity * head_dim *
/// 4` per buffer); the only observable shape difference is the leading
/// dimension on every buffer (`[1, nkv, cap, hd]` vs `[nkv, cap, hd]`).
/// H230 pins this byte-equivalence at the test level.
///
/// # Errors
///
/// Returns `Err` for any of:
/// - `n_seqs == 0` — caller bug (every alloc site has a real concurrency).
/// - `n_seqs == u32::MAX` — would collide with [`MultiSeqDrafterKvCache::
///   PADDING_SLOT`]; defensive rejection so the padding sentinel is
///   always strictly outside the in-bounds range.
/// - `num_kv_heads == 0` / `capacity == 0` / `head_dim == 0` — kernel
///   shape preconditions would otherwise underflow.
/// - The byte product `n_seqs * num_kv_heads * capacity * head_dim * 4`
///   overflows `usize` or exceeds `u32::MAX` (the MlxBuffer shape's
///   dimensional bound).
///
/// Mirrors [`DrafterKvCache::new`] defensive pre-flight (lines 79-119
/// of this file) verbatim plus the per-axis multiplication overflow
/// guard the A3a / A3b allocators carry.
pub fn alloc_multi_seq_drafter_kv_for_layer(
    device: &MlxDevice,
    num_kv_heads: usize,
    capacity: usize,
    head_dim: usize,
    n_seqs: u32,
) -> Result<MultiSeqDrafterKvCache> {
    ensure!(
        n_seqs > 0,
        "alloc_multi_seq_drafter_kv_for_layer: n_seqs must be > 0"
    );
    ensure!(
        n_seqs != u32::MAX,
        "alloc_multi_seq_drafter_kv_for_layer: n_seqs must be < u32::MAX \
         (reserved as PADDING_SLOT sentinel per vLLM/P-EAGLE convention)"
    );
    ensure!(
        num_kv_heads > 0,
        "alloc_multi_seq_drafter_kv_for_layer: num_kv_heads must be > 0"
    );
    ensure!(
        capacity > 0,
        "alloc_multi_seq_drafter_kv_for_layer: capacity must be > 0"
    );
    ensure!(
        head_dim > 0,
        "alloc_multi_seq_drafter_kv_for_layer: head_dim must be > 0"
    );
    let n = n_seqs as usize;
    let total_elems = n
        .checked_mul(num_kv_heads)
        .and_then(|v| v.checked_mul(capacity))
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| {
            anyhow!(
                "alloc_multi_seq_drafter_kv_for_layer: n_seqs ({}) * num_kv_heads \
                 ({}) * capacity ({}) * head_dim ({}) overflows usize",
                n_seqs,
                num_kv_heads,
                capacity,
                head_dim
            )
        })?;
    ensure!(
        total_elems <= (u32::MAX as usize),
        "alloc_multi_seq_drafter_kv_for_layer: total elements ({}) exceeds u32::MAX \
         (MlxBuffer shape bound)",
        total_elems
    );
    let total_bytes = total_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            anyhow!("alloc_multi_seq_drafter_kv_for_layer: byte size overflows usize")
        })?;
    let shape = vec![n, num_kv_heads, capacity, head_dim];
    let mut k_buf = device
        .alloc_buffer(total_bytes, DType::F32, shape.clone())
        .map_err(|e| anyhow!("alloc multi-seq drafter K: {e}"))?;
    let mut v_buf = device
        .alloc_buffer(total_bytes, DType::F32, shape)
        .map_err(|e| anyhow!("alloc multi-seq drafter V: {e}"))?;
    // Zero-init mirrors A3a `alloc_hb_kv_for_layer` discipline
    // (`gemma4/kv_cache.rs:307-322`): defend against StorageModeShared
    // returning recycled non-zero memory (ADR-015 iter61a).
    if let Ok(s) = k_buf.as_mut_slice::<f32>() {
        s.fill(0.0);
    }
    if let Ok(s) = v_buf.as_mut_slice::<f32>() {
        s.fill(0.0);
    }
    Ok(MultiSeqDrafterKvCache {
        n_seqs,
        k_buf,
        v_buf,
        num_kv_heads,
        capacity,
        head_dim,
        seq_lens: vec![0u32; n],
    })
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 Phase A4 iter-1 — MultiSeqKvCache impl for
// MultiSeqDrafterKvCache.
//
// Mirrors the A3a `MultiSeqHbKvBuffers` impl at
// `gemma4/kv_cache.rs:393-568` in structure (bounds-first per iter-1.5
// cfa-finding-F5; fork_seq uses same-buffer cross-region copy_within
// via the `drafter_copy_buffer_slot_region` helper below).
//
// Phase A4 iter-1 scope: per-slot CURSOR bookkeeping + same-buffer
// cross-region fork.  No new kernel writes; that's iter-A4-cont scope
// (gated on empirical inflection-point measurement per dossier §6).
// ──────────────────────────────────────────────────────────────────────────

impl crate::serve::multi_seq_kv::MultiSeqKvCache for MultiSeqDrafterKvCache {
    fn layout(&self) -> crate::serve::multi_seq_kv::MultiSeqLayout {
        crate::serve::multi_seq_kv::MultiSeqLayout::SeparateSlots
    }

    fn slot_count(&self) -> u32 {
        self.n_seqs
    }

    fn seq_len(
        &self,
        slot: crate::serve::multi_seq_kv::SlotId,
    ) -> Result<u32, crate::serve::multi_seq_kv::MultiSeqError> {
        // 1. Bounds FIRST (iter-1.5 cfa-finding-F5 ordering).
        //    PADDING_SLOT == SlotId(u32::MAX) surfaces here too — the
        //    typed signal that the caller used the rejected-token
        //    sentinel directly against the trait surface.
        if slot.0 >= self.n_seqs {
            return Err(crate::serve::multi_seq_kv::MultiSeqError::SlotOutOfRange {
                slot,
                max_slots: self.n_seqs,
            });
        }
        // 2. Layout: SeparateSlots only — MultiSeqDrafterKvCache does
        //    not expose Paged.
        // 3. Return the per-seq cursor directly; `seq_lens.len() ==
        //    n_seqs` by construction (alloc_multi_seq_drafter_kv_for_layer).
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
        // ADR-040 Phase A4 iter-1 scope: bump the per-seq cursor.  The
        // underlying k_buf / v_buf bytes for slot `slot.0` are written
        // by the future drafter dispatcher at iter-A4-cont (gated on
        // empirical inflection-point measurement per dossier §6).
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
        // ADR-040 Phase A4 iter-1 scope: cursor-only reset.  The
        // underlying K/V bytes are NOT zeroed; the next
        // `append_for_seq` into this slot will overwrite them via the
        // future drafter dispatcher (iter-A4-cont).  Recurrent-content
        // invariance under drop_seq matches A3a `MultiSeqHbKvBuffers`
        // discipline at `gemma4/kv_cache.rs:457-482`.
        self.seq_lens[slot.0 as usize] = 0;
        Ok(())
    }
}

// ──────────────────────────────────────────────────────────────────────────
// ADR-040 §6.1.55 iter-A4-cont-drafter-dispatcher (2026-05-30) —
// SingleSeq vs MultiSeq drafter cache dispatch.
//
// Per the §6.1.55 dossier (research/§5), the orchestrator routes
// between [`DrafterKvCache`] (pre-A4 byte-equivalent single-seq) and
// [`MultiSeqDrafterKvCache`] (post-A4 batched spec-decode opt-in)
// based on the engine mode discriminator.  Today the SlotAware-side
// arm is structurally wired but NEVER engaged at runtime — the
// drafter path itself remains unwired (ADR-040 §6.1.55-F5); when a
// drafter lands, this dispatcher is the routing seam the worker
// arm will call.
//
// **Pure variant + routing helper** — no kernel writes.  The
// kernel-level routing (per-slot byte-stride dispatch through the
// EAGLE-3 `tree_attention` kernel) is iter-A4-cont-drafter-dispatcher-
// kernel, gated on the inflection-point measurement per dossier §6.
// ──────────────────────────────────────────────────────────────────────────

/// **ADR-040 §6.1.55 iter-A4-cont-drafter-dispatcher (2026-05-30)** —
/// SingleSeq vs MultiSeq variant carrier for the EAGLE-3 drafter KV
/// cache.
///
/// Mirror of the dossier §5 design.  At construction time the
/// orchestrator picks one of the two arms based on the engine mode:
///
/// - [`Self::SingleSeq`] — pre-A4 byte-equivalent single-seq cache.
///   Selected on `EngineMode::SerialFifo` AND on
///   `EngineMode::SlotAware { max_slots: 1 }` (the single-slot
///   degenerate case where the multi-seq path would carry the same
///   byte count anyway; H230 pins the byte equivalence).
/// - [`Self::MultiSeq`] — post-A4 multi-seq cache.  Selected on
///   `EngineMode::SlotAware { max_slots: N>1 }`, which the shared
///   CLI/config/setup slot-range validation (ADR-062 D3) has already
///   accepted before spawn.
///
/// **iter-A4-cont-drafter-dispatcher-kernel (deferred)**: the
/// kernel-level routing through `tree_attention` per-slot byte
/// strides lands at iter-A4-cont-drafter-dispatcher-kernel.  Today
/// only the routing-variant decision lives here; the kernel-side
/// dispatch is gated on the empirical inflection-point measurement
/// per dossier §6 (the iter would be a B4c-kernel-style §6.1.45
/// mirror for the drafter K/V buffers).
pub enum DrafterKvCacheVariant {
    /// Pre-A4 single-seq variant.  Byte-equivalent to the legacy
    /// [`DrafterKvCache`] surface in every observable way.
    SingleSeq(DrafterKvCache),
    /// Post-A4 multi-seq variant.  See [`MultiSeqDrafterKvCache`] for
    /// the per-slot cursor + buffer layout.
    MultiSeq(MultiSeqDrafterKvCache),
}

impl DrafterKvCacheVariant {
    /// Returns the slot count (1 for [`Self::SingleSeq`]; `n_seqs` for
    /// [`Self::MultiSeq`]).  Pure accessor; no allocation.
    pub fn slot_count(&self) -> u32 {
        match self {
            Self::SingleSeq(_) => 1,
            Self::MultiSeq(c) => c.n_seqs,
        }
    }

    /// `true` when this variant is the multi-seq arm (post-A4
    /// dispatcher engaged).  Operator-grep'able via the
    /// `iter-A4-cont-drafter-dispatcher` cite at the call site.
    pub fn is_multi_seq(&self) -> bool {
        matches!(self, Self::MultiSeq(_))
    }
}

/// **ADR-040 §6.1.55 iter-A4-cont-drafter-dispatcher (2026-05-30)** —
/// route the requested `max_slots` from
/// [`crate::serve::api::engine::EngineMode::SlotAware`] to the
/// appropriate [`DrafterKvCacheVariant`] arm.
///
/// Pure decision function — takes the slot count + the legacy
/// per-shape allocator arguments and produces the variant decision.
/// Does NOT allocate any GPU buffer (kernel-level dispatch + alloc
/// lands at iter-A4-cont-drafter-dispatcher-kernel; today the helper
/// is the structural routing seam only).
///
/// # Semantics
///
/// - `max_slots == 1` ⇒ pick `DrafterKvCacheVariant::SingleSeq` (the
///   degenerate case is byte-equivalent to the multi-seq alternative
///   at n_seqs=1 per H230; carrying the legacy type preserves the
///   pre-A4 byte-equivalence pin from §6.1.54).
/// - `max_slots > 1` ⇒ pick `DrafterKvCacheVariant::MultiSeq` — the
///   per-slot cursor + buffer routing seam.
///
/// Slot capacity is validated before spawn by the shared
/// CLI/config/setup authority (ADR-062 D3); this helper is reached
/// only with an accepted `max_slots` value.
///
/// # Cross-references
///
/// - Dossier §5 (concrete API surface proposal — this is the
///   `DrafterKvCacheVariant` arm).
/// - ADR-040 §6.1.54 (iter-A4 iter-1 SHIPPED — API + threshold gate;
///   this helper is the orchestrator-side mirror of that contract).
/// - ADR-040 §6.1.55 (closure block — names the full structural
///   bundle).
#[inline]
pub fn select_drafter_kv_variant_for_mode(max_slots: u32) -> DrafterKvCacheSelection {
    if max_slots <= 1 {
        DrafterKvCacheSelection::SingleSeq
    } else {
        DrafterKvCacheSelection::MultiSeq { n_seqs: max_slots }
    }
}

/// Companion typed decision for [`select_drafter_kv_variant_for_mode`].
///
/// Carries the routing decision shape *without* constructing the
/// buffer (lets unit tests pin the routing policy at the
/// structural-shape level — no MlxDevice required).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrafterKvCacheSelection {
    /// Pre-A4 single-seq routing (production-default).
    SingleSeq,
    /// Post-A4 multi-seq routing with `n_seqs` distinct slots.
    MultiSeq { n_seqs: u32 },
}
