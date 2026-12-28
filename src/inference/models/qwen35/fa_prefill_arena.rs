//! Caller-owned scratch arena for the FA prefill bridge across all FA
//! layers in a single prefill.
//!
//! # Lifetime contract
//!
//! The arena is allocated ONCE at the top of `forward_gpu_impl` (after
//! `ensure_gpu_cache_primed`, before the per-layer loop) when `seq_len > 1`
//! AND the model has at least one `FullAttn` layer. It is reused across all
//! FA layers in the loop, then dropped at the end of `forward_gpu_impl`
//! AFTER the final encoder `commit_and_wait_labeled` at the output-head.
//!
//! **Why this prevents the iter58b residency-rescission failure mode:**
//! The arena buffers are owned by `forward_gpu_impl` for the entire prefill.
//! They do NOT drop at wrapper return. Therefore:
//!
//! 1. The wrapper's `enc.commit()` returns immediately; the wrapper returns
//!    immediately.
//! 2. Nothing inside the wrapper drops a `device.alloc_buffer` `MlxBuffer`
//!    that is still referenced by an in-flight command buffer.
//! 3. No deferred `removeAllocation:` is staged on the residency set when
//!    the wrapper returns.
//! 4. The next encoder's `commit*` does NOT flush a stale
//!    residency-rescission for buffers still referenced by the wrapper's CB.
//! 5. The iter58b failure mode — where a wrapper-local buffer drop staged a
//!    `removeAllocation:` that was flushed mid-flight by the next CB's
//!    `commit*`, demoting still-referenced pages and producing garbage values
//!    — is structurally unreachable.
//!
//! Caller-owned arena outlives all encoders that reference it; the iter58b
//! residency-rescission failure mode cannot fire because no `MlxBuffer::Drop`
//! runs in the wrapper frame.
//!
//! See ADR-013 P21 Stage 1 for full rationale.

use anyhow::{anyhow, Result};
use mlx_native::{MlxBuffer, MlxDevice};

pub(crate) mod plan;
use plan::FaPrefillPlan;

/// Caller-owned scratch arena for the FA prefill bridge (ops1-4 + ops6-7)
/// across all FA layers in a single prefill.
///
/// Contains seven logical BF16 scratch views backed by five allocations.
/// Q/K/V sequence-major staging shares the Q-sized root: each permutation
/// finishes reading it before the next cast overwrites it. Head-major Q/K/V
/// remain separate. All views retain their roots through the full prefill
/// (no residency-set rescission race — see module-level doc).
///
/// Joint segments also share the F32 attention result. Its consumer finishes
/// before the next queue-ordered segment overwrites it; ordinary callers retain
/// independently allocated results.
pub struct FaPrefillArena {
    /// `[seq, nh, d]` BF16 — shared Q/K/V sequence-major staging root.
    pub q_bf16_seq: MlxBuffer,
    /// `[1, nh, seq, d]` BF16 — Q in head-major layout.
    pub q_bf16_hm: MlxBuffer,
    /// `[seq, nkv, d]` BF16 — tight view of Q staging, after Q permutation.
    pub k_bf16_seq: MlxBuffer,
    /// `[1, nkv, seq, d]` BF16 — K in head-major layout.
    pub k_bf16_hm: MlxBuffer,
    /// `[seq, nkv, d]` BF16 — tight view of Q staging, after K permutation.
    pub v_bf16_seq: MlxBuffer,
    /// `[1, nkv, seq, d]` BF16 — V in head-major layout.
    pub v_bf16_hm: MlxBuffer,
    /// `[1, nh, seq, d]` BF16 — attention output in head-major layout.
    pub out_bf16_hm: MlxBuffer,

    // ── Capacity bookkeeping ─────────────────────────────────────────────
    // The arena is sized for the actual prefill seq_len. Per-layer calls
    // may have the same or shorter seq_len; validate_fits() guards against
    // accidental overrun.
    /// The `seq_capacity` value the arena was allocated for.
    pub seq_capacity: u32,
    /// The `n_heads` value the arena was allocated for.
    pub n_heads: u32,
    /// The `n_kv_heads` value the arena was allocated for.
    pub n_kv_heads: u32,
    /// The `head_dim` value the arena was allocated for.
    pub head_dim: u32,

    /// Route (c) scratch for `HF2Q_QWEN_RESUME_ATTN_FAST`: the TQ-dequant
    /// K/V temps, their BF16 casts and the F32 output, sized for the
    /// prefill's `(seq_len, kv_seq_len)`. Allocated by the first TQ FA
    /// layer and shared by the rest, so it lives through the forward's
    /// terminal wait like the buffers above. Cold history reuses arena K/V.
    pub(crate) resume_tq: Option<super::resume_attn_fast::ResumeTqScratch>,
    /// Joint segments share these roots, never their immutable shapes.
    pub(crate) shared_resume: Option<super::resume_attn_fast::ResumeTqWorkspace>,
    /// Queue-ordered joint result, shaped tightly for this segment.
    pub(crate) shared_output: Option<MlxBuffer>,
}

impl FaPrefillArena {
    /// Allocate five BF16 roots and seven logical views for one prefill.
    ///
    /// # Errors
    ///
    /// Returns `Err` if:
    /// - Any dimension is zero (`seq_capacity`, `n_heads`, `n_kv_heads`, or
    ///   `head_dim` equals 0).
    /// - `n_heads % n_kv_heads != 0` (GQA divisibility violated).
    /// - Shape, byte-count, or aggregate requested-payload arithmetic overflows.
    /// - Any `device.alloc_buffer` call fails (out of GPU memory).
    pub fn new(
        device: &MlxDevice,
        seq_capacity: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
    ) -> Result<Self> {
        let [q_bf16_seq, q_bf16_hm, k_bf16_seq, k_bf16_hm, v_bf16_seq, v_bf16_hm, out_bf16_hm] =
            FaPrefillPlan::new(seq_capacity, n_heads, n_kv_heads, head_dim)?.into_buffers();
        let q_bf16_seq = q_bf16_seq.allocate(device)?;
        let q_bf16_hm = q_bf16_hm.allocate(device)?;
        let k_bf16_seq = q_bf16_seq
            .slice_view(0, k_bf16_seq.requested_bytes / k_bf16_seq.dtype.size_of())
            .with_shape(k_bf16_seq.shape)
            .map_err(|e| anyhow!("FaPrefillArena K staging view: {e}"))?;
        let k_bf16_hm = k_bf16_hm.allocate(device)?;
        let v_bf16_seq = q_bf16_seq
            .slice_view(0, v_bf16_seq.requested_bytes / v_bf16_seq.dtype.size_of())
            .with_shape(v_bf16_seq.shape)
            .map_err(|e| anyhow!("FaPrefillArena V staging view: {e}"))?;
        let v_bf16_hm = v_bf16_hm.allocate(device)?;
        let out_bf16_hm = out_bf16_hm.allocate(device)?;

        Ok(Self {
            q_bf16_seq,
            q_bf16_hm,
            k_bf16_seq,
            k_bf16_hm,
            v_bf16_seq,
            v_bf16_hm,
            out_bf16_hm,
            seq_capacity,
            n_heads,
            n_kv_heads,
            head_dim,
            resume_tq: None,
            shared_resume: None,
            shared_output: None,
        })
    }

    /// Tight views of one forward-owned workspace for a queue-ordered segment.
    /// Every previous reader must finish before the next segment overwrites it.
    /// The views retain the backing allocations through the terminal drain.
    pub(crate) fn shared_rows(&self, rows: u32) -> Result<Self> {
        self.validate_fits(rows, self.n_heads, self.n_kv_heads, self.head_dim)?;
        let [q_seq, q_hm, k_seq, k_hm, v_seq, v_hm, out_hm] =
            FaPrefillPlan::new(rows, self.n_heads, self.n_kv_heads, self.head_dim)?.into_buffers();
        let view = |buffer: &MlxBuffer, plan: plan::FaBufferPlan| {
            buffer
                .slice_view(0, plan.requested_bytes / plan.dtype.size_of())
                .with_shape(plan.shape)
                .map_err(|e| anyhow!("shared FA workspace {}: {e}", plan.label))
        };
        let shared_output = self.shared_output.as_ref().map(|buffer| {
            buffer
                .slice_view(0, rows as usize * self.n_heads as usize * self.head_dim as usize)
                .with_shape(vec![rows as usize, self.n_heads as usize, self.head_dim as usize])
                .map_err(|e| anyhow!("shared FA output: {e}"))
        }).transpose()?;
        Ok(Self {
            q_bf16_seq: view(&self.q_bf16_seq, q_seq)?,
            q_bf16_hm: view(&self.q_bf16_hm, q_hm)?,
            k_bf16_seq: view(&self.k_bf16_seq, k_seq)?,
            k_bf16_hm: view(&self.k_bf16_hm, k_hm)?,
            v_bf16_seq: view(&self.v_bf16_seq, v_seq)?,
            v_bf16_hm: view(&self.v_bf16_hm, v_hm)?,
            out_bf16_hm: view(&self.out_bf16_hm, out_hm)?,
            seq_capacity: rows,
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            resume_tq: None,
            shared_resume: self.shared_resume.clone(),
            shared_output,
        })
    }

    /// Validate that a per-layer call's shape fits inside the arena's
    /// capacity. The arena is typically sized for the actual prefill
    /// `seq_len`, so equality is the common case.
    ///
    /// # Errors
    ///
    /// Returns `Err` if:
    /// - `seq_len > self.seq_capacity` (would overrun the allocated buffer).
    /// - `n_heads`, `n_kv_heads`, or `head_dim` differ from the recorded
    ///   values (buffers were sized for a different shape).
    pub fn validate_fits(
        &self,
        seq_len: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        if seq_len > self.seq_capacity {
            return Err(anyhow!(
                "FaPrefillArena::validate_fits: seq_len {} exceeds capacity {}",
                seq_len,
                self.seq_capacity
            ));
        }
        if n_heads != self.n_heads || n_kv_heads != self.n_kv_heads || head_dim != self.head_dim {
            return Err(anyhow!(
                "FaPrefillArena::validate_fits: shape mismatch — \
                 arena (n_heads={}, n_kv_heads={}, head_dim={}) vs \
                 call (n_heads={}, n_kv_heads={}, head_dim={})",
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                n_heads,
                n_kv_heads,
                head_dim,
            ));
        }
        Ok(())
    }
}
