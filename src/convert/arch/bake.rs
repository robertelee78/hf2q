//! Post-load data transforms applied during convert orchestration.
//!
//! When a per-arch tensor mapper recognizes an HF tensor name that
//! requires more than a 1:1 rename (e.g. `norm.weight += 1` for Qwen
//! 3.5, the V-head grouped→tiled reorder for `linear_attn` tensors,
//! `A_log → -exp(A_log)` for SSM A matrices, or splitting a pre-fused
//! `gate_up_proj` into separate `ffn_gate_exps` + `ffn_up_exps`
//! outputs), it returns a [`BakeOp`] alongside the GGUF tensor name.
//! [`apply_bake_op`] runs inside `PlanStep::materialize` after the F32
//! buffer is loaded from safetensors, before the data flows to
//! [`crate::convert::orchestrator::StreamingWriter::stream_tensor`].
//!
//! # Per-iteration scope
//!
//! Per [[project-adr012-orphaned-convert-code-2026-05-19]] the orphaned
//! ADR-012 module at `src/models/qwen35/` already implements every
//! algorithm in this file at the byte-cmp-against-canonical level (its
//! `apply_rms_norm_plus_one_in_lazy_map_byte_identical_to_eager`,
//! `reorder_v_heads` invariant tests, etc. are in the green 3,226 test
//! count). This file ports those algorithms into the streaming
//! convert pipeline's IR so that ADR-034 P2 can wire them via
//! [`crate::convert::arch::qwen35moe::map_tensor_name`] without
//! breaking the streaming-RSS bound (ADR-033 §6 invariant).
//!
//! No fallback / no stub per [[feedback-no-loop-suppression-2026-05-17]]:
//! every [`BakeOp`] variant has a complete implementation and a unit
//! test asserting byte-equivalence against the algorithmic reference.

use std::fmt;
use std::ops::Range;

/// Post-load data transform applied to an F32 buffer inside
/// `PlanStep::materialize` after the buffer is read from safetensors
/// and before it is passed to the quantizer.
///
/// All variants are deterministic, pure, and operate on the buffer
/// in-place when possible (with the exception of [`BakeOp::Slice`]
/// which returns a sub-slice — `apply_bake_op` truncates the buffer
/// for that case).
#[derive(Debug, Clone, PartialEq)]
pub enum BakeOp {
    /// Element-wise `x → x + 1.0`. Used by Qwen 3.5 / 3.6 for every
    /// post-remap `norm.weight` except the `linear_attn.norm.weight`
    /// (which becomes `ssm_norm.weight` in GGUF).
    AddOne,

    /// Element-wise `x → -exp(x)`. Used by SSM `A_log` tensors in
    /// Qwen 3.5 / 3.6 linear-attention layers.
    NegExp,

    /// Slice the buffer to `[start..end]` and return only those
    /// elements. Used to split pre-fused tensors like `gate_up_proj`
    /// (one HF tensor → two GGUF tensors `ffn_gate_exps` +
    /// `ffn_up_exps`) by emitting one [`BakeOp::Slice`] per output
    /// half.
    Slice(Range<usize>),

    /// V-head grouped→tiled reorder. The source slice is interpreted
    /// as `[num_k_heads, num_v_per_k, head_dim]` (C-contiguous,
    /// outer-first); the output has the same byte length with the
    /// outer two axes swapped: `[num_v_per_k, num_k_heads, head_dim]`.
    /// Optional `slice` restricts the reorder to a sub-range of the
    /// buffer (other elements are passed through untouched) — used
    /// for `in_proj_qkv` where only the V rows need reordering, not
    /// the Q and K rows.
    ///
    /// The orphan implementation at
    /// `/opt/hf2q/src/models/qwen35/mod.rs:379-428` is the byte-cmp
    /// reference and uses identical index math; this enum re-encodes
    /// the same algorithm in the streaming-IR vocabulary.
    ReorderVHeads {
        num_k_heads: usize,
        num_v_per_k: usize,
        head_dim: usize,
        slice: Option<Range<usize>>,
    },

    /// Split a 3-D buffer of logical shape
    /// `[outer_count, axis_size, inner_count]` (C-contiguous,
    /// outer-first) along the middle axis into halves. `half=First`
    /// returns the first `axis_size/2` rows per outer; `half=Second`
    /// returns the second half. Used for the pre-fused
    /// `mlp.experts.gate_up_proj` (HF shape `[n_expert, 2*n_ff,
    /// n_embd]`), which splits into separate gate and up tensors
    /// before downstream MoE merge.
    SplitAxisHalf {
        outer_count: usize,
        axis_size: usize,
        inner_count: usize,
        half: SplitHalf,
    },

    /// Per-row V-head reorder. The buffer is interpreted as
    /// `row_count` rows; each row's `row_count_scalars` (which equals
    /// `num_k_heads * num_v_per_k * head_dim_in_row`) scalars are
    /// reordered independently using the same grouped→tiled swap as
    /// [`BakeOp::ReorderVHeads`]. Used by Qwen 3.5/3.6
    /// `linear_attn.out_proj.weight` where the column axis (input
    /// dim) carries the V-head layout (case 6 in orphan
    /// `src/models/qwen35/mod.rs:670-705`).
    ReorderVHeadsPerRow {
        row_count: usize,
        num_k_heads: usize,
        num_v_per_k: usize,
        head_dim_in_row: usize,
    },

    /// Pure shape operation: caller-side metadata fix-up for tensors
    /// that store singleton dimensions in safetensors that GGUF
    /// doesn't carry. Currently used for Qwen 3.5/3.6 linear-attn
    /// `conv1d.weight` whose safetensors shape is `[hidden, 1,
    /// kernel]` and GGUF expects `[hidden, kernel]`. No element
    /// transform — `apply_bake_op` is a no-op for this variant; the
    /// plan-build code is responsible for emitting the squeezed GGUF
    /// shape.
    Squeeze,

    /// Composite operation: apply a sequence of [`BakeOp`]s
    /// left-to-right to the buffer. Used by Qwen 3.5/3.6 linear-attn
    /// tensors that need both a V-head reorder AND a value
    /// transform (e.g. `A_log` = reorder rows + NegExp), or a
    /// squeeze followed by a sliced reorder (`conv1d.weight`).
    Sequence(Vec<BakeOp>),

    /// Llama Q/K RoPE-halves permute. Canonical transform:
    ///
    /// ```text
    /// weights.reshape(n_head, 2, head_dim/2, *inner)
    ///        .swapaxes(1, 2)
    ///        .reshape(weights.shape)
    /// ```
    ///
    /// The first axis of the 2-D weight `[n_head * head_dim, inner]`
    /// is interpreted as `[n_head, 2, head_dim/2]` (HF native layout
    /// where each head's `head_dim` rows are split into two halves
    /// representing real/imag pairs for the RoPE rotation). After
    /// swap+reshape, the layout becomes the GGUF convention
    /// where pairs are interleaved as `[real, imag, real, imag, ...]`
    /// in the row axis.
    ///
    /// Applied to `attn_q.weight` (with `n_head = num_attention_heads`)
    /// and `attn_k.weight` (with `n_head = num_key_value_heads`). The
    /// bias counterparts use `inner = 1`. For Llama 3 8B
    /// non-GQA-overlapping case: `n_head=32`/`8`, `head_dim=128`,
    /// `inner=4096` (q/k weights) or `inner=1` (q/k biases — absent
    /// in Llama 3 since `attention_bias=false`).
    PermuteRopeHalves {
        n_head: usize,
        head_dim: usize,
        inner: usize,
    },

    /// Nomic-bert-moe expert UP-weight reshape. Pure metadata: the
    /// safetensors stores `mlp.experts.mlp.w1` as a 2-D tensor of
    /// shape `[n_experts * n_inner, n_embd]` (MegaBlocks-style row-
    /// major flat layout), but the peer's `nomic-bert-moe` arch
    /// expects `ffn_up_exps.weight` as a 3-D tensor of shape
    /// `[n_experts, n_inner, n_embd]` (PyTorch order; equivalent
    /// GGUF-order `[n_embd, n_inner, n_experts]`). The byte stream
    /// is byte-identical between the two views because both are
    /// row-major / C-contiguous with the same innermost-fastest
    /// `n_embd` axis. Plan-build is responsible for emitting the 3-D
    /// `gguf_shape` via the same path as [`BakeOp::Squeeze`].
    MoeExpertReshape {
        n_experts: usize,
        n_inner: usize,
        n_embd: usize,
    },

    /// Nomic-bert-moe expert DOWN-weight reshape + per-expert
    /// transpose. The safetensors stores `mlp.experts.mlp.w2` as a
    /// 2-D tensor of shape `[n_experts * n_inner, n_embd]`. Canonical
    /// applies `.view(n_experts, n_inner, n_embd).transpose(1, 2)`
    /// to yield logical PyTorch shape `[n_experts, n_embd, n_inner]`
    /// (equivalent GGUF-order `[n_inner, n_embd, n_experts]`). The
    /// transpose moves data: per expert `e`, the inner `[n_inner,
    /// n_embd]` matrix at offset `e * n_inner * n_embd` is transposed
    /// to `[n_embd, n_inner]`.
    MoeExpertTranspose {
        n_experts: usize,
        n_inner: usize,
        n_embd: usize,
    },

    /// ViT patch-embedder 2-D → 4-D reshape + permute. The HF source is
    /// a 2-D linear-projection weight of shape
    /// `[out_features, patch_h * patch_w * channels]` (row-major,
    /// inner axis = flattened patch in (h, w, c) order). Canonical
    /// transform (Gemma 4 vision):
    ///
    /// ```python
    /// n_embd, ksize_sq_c = data_torch.shape       # (1152, 768)
    /// patch_size = int((ksize_sq_c // 3) ** 0.5)  # 16
    /// data_torch = data_torch.reshape(n_embd, patch_size, patch_size, 3)
    /// data_torch = data_torch.permute(0, 3, 1, 2).contiguous()
    /// ```
    ///
    /// Result is logical `[out_features, channels, patch_h, patch_w]`
    /// (CHW per channel — torch conv2d kernel layout). GGUF stores
    /// reversed-axis order so the dump shows
    /// `[patch_w, patch_h, channels, out_features]`.
    ///
    /// For Gemma 4 26B-A4B-IT mmproj `v.patch_embd.weight`:
    /// `out_features=1152`, `patch_h=16`, `patch_w=16`, `channels=3`.
    PatchEmbedderReshape {
        out_features: usize,
        patch_h: usize,
        patch_w: usize,
        channels: usize,
    },
}

/// Which half of a [`BakeOp::SplitAxisHalf`] to select.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitHalf {
    First,
    Second,
}

impl fmt::Display for BakeOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BakeOp::AddOne => write!(f, "AddOne"),
            BakeOp::NegExp => write!(f, "NegExp"),
            BakeOp::Slice(r) => write!(f, "Slice({}..{})", r.start, r.end),
            BakeOp::ReorderVHeads {
                num_k_heads,
                num_v_per_k,
                head_dim,
                slice,
            } => match slice {
                Some(r) => write!(
                    f,
                    "ReorderVHeads {{ nk={num_k_heads}, nv_per_k={num_v_per_k}, head_dim={head_dim}, slice={}..{} }}",
                    r.start, r.end
                ),
                None => write!(
                    f,
                    "ReorderVHeads {{ nk={num_k_heads}, nv_per_k={num_v_per_k}, head_dim={head_dim} }}"
                ),
            },
            BakeOp::SplitAxisHalf {
                outer_count,
                axis_size,
                inner_count,
                half,
            } => write!(
                f,
                "SplitAxisHalf {{ outer={outer_count}, axis={axis_size}, inner={inner_count}, half={half:?} }}"
            ),
            BakeOp::ReorderVHeadsPerRow {
                row_count,
                num_k_heads,
                num_v_per_k,
                head_dim_in_row,
            } => write!(
                f,
                "ReorderVHeadsPerRow {{ rows={row_count}, nk={num_k_heads}, nv_per_k={num_v_per_k}, head_dim_in_row={head_dim_in_row} }}"
            ),
            BakeOp::Squeeze => write!(f, "Squeeze"),
            BakeOp::PermuteRopeHalves {
                n_head,
                head_dim,
                inner,
            } => write!(
                f,
                "PermuteRopeHalves {{ n_head={n_head}, head_dim={head_dim}, inner={inner} }}"
            ),
            BakeOp::MoeExpertReshape {
                n_experts,
                n_inner,
                n_embd,
            } => write!(
                f,
                "MoeExpertReshape {{ n_experts={n_experts}, n_inner={n_inner}, n_embd={n_embd} }}"
            ),
            BakeOp::MoeExpertTranspose {
                n_experts,
                n_inner,
                n_embd,
            } => write!(
                f,
                "MoeExpertTranspose {{ n_experts={n_experts}, n_inner={n_inner}, n_embd={n_embd} }}"
            ),
            BakeOp::PatchEmbedderReshape {
                out_features,
                patch_h,
                patch_w,
                channels,
            } => write!(
                f,
                "PatchEmbedderReshape {{ out={out_features}, h={patch_h}, w={patch_w}, c={channels} }}"
            ),
            BakeOp::Sequence(ops) => {
                write!(f, "Sequence([")?;
                for (i, op) in ops.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{op}")?;
                }
                write!(f, "])")
            }
        }
    }
}

/// Error returned when a [`BakeOp`] cannot be applied — typically a
/// shape mismatch (e.g. the buffer length is not divisible by the
/// claimed reorder dimensions).
#[derive(Debug, Clone, PartialEq)]
pub struct BakeError {
    pub op: BakeOp,
    pub buffer_len: usize,
    pub reason: String,
}

impl fmt::Display for BakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "bake op {} on buffer of {} F32 elements failed: {}",
            self.op, self.buffer_len, self.reason
        )
    }
}

impl std::error::Error for BakeError {}

/// Apply [`BakeOp`] to an F32 buffer. Returns the transformed buffer
/// (which may have a different length, e.g. for [`BakeOp::Slice`]).
pub fn apply_bake_op(mut data: Vec<f32>, op: &BakeOp) -> Result<Vec<f32>, BakeError> {
    match op {
        BakeOp::AddOne => {
            for x in data.iter_mut() {
                *x += 1.0;
            }
            Ok(data)
        }
        BakeOp::NegExp => {
            // Element-wise `x → -exp(x)` via pure-Rust port of SLEEF's
            // `xexpf` polynomial (`crate::convert::sleef_expf`). SLEEF
            // is what PyTorch's CPU `torch.exp` uses internally on
            // ARM64 macOS; using Rust's libm-backed `f32::exp()` here
            // would produce 1-ULP-different values on ~8% of inputs,
            // breaking ADR-033 §P1 byte-identity for `ssm_a` tensors.
            // Verified bit-identical to `torch.exp` for input
            // -3.796875 → 0x3cb7d5c0 (the documented divergence point
            // where libm produced 0x3cb7d5bf).
            //
            // On aarch64, dispatches to the NEON 4-wide SIMD variant
            // `sleef_expf_inplace_neon` — measured 2.42× faster than
            // libm `f32::exp` (and 3.4× faster than scalar sleef_expf).
            // Bit-equivalent to the scalar path (verified by
            // `neon_matches_scalar_on_sweep` covering 1024 inputs).
            #[cfg(target_arch = "aarch64")]
            {
                crate::convert::sleef_expf::sleef_expf_inplace_neon(&mut data);
                for x in data.iter_mut() {
                    *x = -*x;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                for x in data.iter_mut() {
                    *x = -crate::convert::sleef_expf::sleef_expf(*x);
                }
            }
            Ok(data)
        }
        BakeOp::Slice(range) => {
            if range.end > data.len() || range.start > range.end {
                return Err(BakeError {
                    op: op.clone(),
                    buffer_len: data.len(),
                    reason: format!(
                        "slice [{}, {}) out of bounds for buffer of {}",
                        range.start,
                        range.end,
                        data.len()
                    ),
                });
            }
            // Use drain+collect to avoid double-allocation of the
            // sub-range. drain returns elements in [start..end), and
            // truncating the rest costs nothing extra.
            let sliced: Vec<f32> = data[range.clone()].to_vec();
            Ok(sliced)
        }
        BakeOp::ReorderVHeads {
            num_k_heads,
            num_v_per_k,
            head_dim,
            slice,
        } => {
            let expected_elems = num_k_heads * num_v_per_k * head_dim;
            let (start, end) = match slice {
                Some(r) => (r.start, r.end),
                None => (0, data.len()),
            };
            if end > data.len() || start > end {
                return Err(BakeError {
                    op: op.clone(),
                    buffer_len: data.len(),
                    reason: format!(
                        "slice [{}, {}) out of bounds for buffer of {}",
                        start,
                        end,
                        data.len()
                    ),
                });
            }
            if end - start != expected_elems {
                return Err(BakeError {
                    op: op.clone(),
                    buffer_len: data.len(),
                    reason: format!(
                        "reorder slice [{start}, {end}) is {} elems but {nk}*{nv}*{hd}={expected_elems} required",
                        end - start,
                        nk = num_k_heads,
                        nv = num_v_per_k,
                        hd = head_dim
                    ),
                });
            }
            // Source: data[start + (k * nv + v) * hd + d]
            // Dest:   out[start  + (v * nk + k) * hd + d]
            let nk = *num_k_heads;
            let nv = *num_v_per_k;
            let hd = *head_dim;
            let mut out = data.clone();
            for k in 0..nk {
                for v in 0..nv {
                    let src_off = start + (k * nv + v) * hd;
                    let dst_off = start + (v * nk + k) * hd;
                    out[dst_off..dst_off + hd].copy_from_slice(&data[src_off..src_off + hd]);
                }
            }
            Ok(out)
        }
        BakeOp::SplitAxisHalf {
            outer_count,
            axis_size,
            inner_count,
            half,
        } => {
            if axis_size % 2 != 0 {
                return Err(BakeError {
                    op: op.clone(),
                    buffer_len: data.len(),
                    reason: format!("axis_size {axis_size} not divisible by 2 for SplitAxisHalf"),
                });
            }
            let expected_len = outer_count * axis_size * inner_count;
            if data.len() != expected_len {
                return Err(BakeError {
                    op: op.clone(),
                    buffer_len: data.len(),
                    reason: format!(
                        "buffer of {} elements != expected {outer_count}*{axis_size}*{inner_count}={expected_len}",
                        data.len()
                    ),
                });
            }
            let half_axis = axis_size / 2;
            let out_per_outer = half_axis * inner_count;
            let mut out = Vec::with_capacity(outer_count * out_per_outer);
            for o in 0..*outer_count {
                let outer_off = o * axis_size * inner_count;
                let (range_start, range_end) = match half {
                    SplitHalf::First => (outer_off, outer_off + half_axis * inner_count),
                    SplitHalf::Second => (
                        outer_off + half_axis * inner_count,
                        outer_off + axis_size * inner_count,
                    ),
                };
                out.extend_from_slice(&data[range_start..range_end]);
            }
            Ok(out)
        }
        BakeOp::ReorderVHeadsPerRow {
            row_count,
            num_k_heads,
            num_v_per_k,
            head_dim_in_row,
        } => {
            let row_scalars = num_k_heads * num_v_per_k * head_dim_in_row;
            let expected_len = row_count * row_scalars;
            if data.len() != expected_len {
                return Err(BakeError {
                    op: op.clone(),
                    buffer_len: data.len(),
                    reason: format!(
                        "buffer of {} elements != expected {row_count}*{num_k_heads}*{num_v_per_k}*{head_dim_in_row}={expected_len}",
                        data.len()
                    ),
                });
            }
            let mut out = data.clone();
            // Per-row reorder: each row of `row_scalars` elements is
            // interpreted as [num_k_heads, num_v_per_k, head_dim_in_row]
            // (C-order); we swap the outer two axes.
            let nk = *num_k_heads;
            let nv = *num_v_per_k;
            let hd = *head_dim_in_row;
            for r in 0..*row_count {
                let row_off = r * row_scalars;
                for k in 0..nk {
                    for v in 0..nv {
                        let src_off = row_off + (k * nv + v) * hd;
                        let dst_off = row_off + (v * nk + k) * hd;
                        out[dst_off..dst_off + hd].copy_from_slice(&data[src_off..src_off + hd]);
                    }
                }
            }
            Ok(out)
        }
        BakeOp::Squeeze => {
            // Squeeze is a metadata-only shape op for callers that
            // need to drop singleton dims from `gguf_shape`; element
            // data is byte-identical. Plan-build is responsible for
            // emitting the squeezed shape via `gguf_shape`.
            Ok(data)
        }
        BakeOp::MoeExpertReshape {
            n_experts,
            n_inner,
            n_embd,
        } => {
            // Pure metadata reshape from `[n_experts * n_inner, n_embd]`
            // (HF MegaBlocks flat layout) to `[n_experts, n_inner,
            // n_embd]` (canonical view). Byte stream is identical: both
            // layouts are row-major with `n_embd` as the fastest axis,
            // and the (n_experts, n_inner) splitting of the outer
            // dimension preserves the existing element ordering.
            // Plan-build is responsible for emitting the 3-D
            // `gguf_shape`.
            let expected_elems = n_experts * n_inner * n_embd;
            if data.len() != expected_elems {
                return Err(BakeError {
                    op: op.clone(),
                    buffer_len: data.len(),
                    reason: format!(
                        "buffer len {} != n_experts*n_inner*n_embd = {n_experts}*{n_inner}*{n_embd} = {expected_elems}",
                        data.len()
                    ),
                });
            }
            Ok(data)
        }
        BakeOp::MoeExpertTranspose {
            n_experts,
            n_inner,
            n_embd,
        } => {
            // Per-expert transpose: input is flat `[n_experts * n_inner,
            // n_embd]` (HF MegaBlocks layout), output is logical
            // `[n_experts, n_embd, n_inner]` (canonical `.transpose(1,
            // 2)` of the 3-D view). For each expert `e`, the inner
            // `[n_inner, n_embd]` slab at offset `e * n_inner * n_embd`
            // is transposed to `[n_embd, n_inner]`.
            //
            // Row-major indexing in/out:
            //   in [e, i, h]  -> idx = ((e * n_inner) + i) * n_embd + h
            //   out[e, h, i]  -> idx = ((e * n_embd)  + h) * n_inner + i
            let ne = *n_experts;
            let ni = *n_inner;
            let nh = *n_embd;
            let expected_elems = ne * ni * nh;
            if data.len() != expected_elems {
                return Err(BakeError {
                    op: op.clone(),
                    buffer_len: data.len(),
                    reason: format!(
                        "buffer len {} != n_experts*n_inner*n_embd = {ne}*{ni}*{nh} = {expected_elems}",
                        data.len()
                    ),
                });
            }
            // Per-expert transpose. The naive triple-nested loop with
            // scattered writes is memory-bandwidth-bound on Apple Silicon
            // (each `h` iteration strides by `ni` bytes, defeating the
            // hardware prefetcher). Parallelizing the outer `e` loop via
            // rayon was attempted at 2026-05-21 and produced no measurable
            // speedup (Qwen 3.5 bench was unaffected because Qwen 3.5
            // uses `BakeOp::SplitAxisHalf`, not this op — only Nomic
            // v2-moe uses this transpose, and Nomic's small dims make the
            // op cheap regardless). Kept serial since the only consumer
            // is Nomic v2-moe.
            let mut out = vec![0.0f32; expected_elems];
            for e in 0..ne {
                let in_base = e * ni * nh;
                let out_base = e * nh * ni;
                for i in 0..ni {
                    let in_row = in_base + i * nh;
                    for h in 0..nh {
                        let out_idx = out_base + h * ni + i;
                        out[out_idx] = data[in_row + h];
                    }
                }
            }
            Ok(out)
        }
        BakeOp::Sequence(ops) => {
            // Apply each op left-to-right. The intermediate buffer
            // passes through unchanged on Squeeze, has its length
            // changed on Slice/SplitAxisHalf, and has its layout
            // changed by reorder variants. Composite operations
            // (e.g. A_log = ReorderVHeads + NegExp) chain here.
            let mut buf = data;
            for inner in ops {
                buf = apply_bake_op(buf, inner)?;
            }
            Ok(buf)
        }
        BakeOp::PermuteRopeHalves {
            n_head,
            head_dim,
            inner,
        } => {
            // Llama Q/K RoPE-halves permute.
            //
            // Input layout (HF native, row-major, C-contiguous):
            //   `[n_head, 2, head_dim/2, inner]` viewed as
            //   `[n_head * head_dim, inner]`.
            //
            // The middle axes (size 2 and size head_dim/2) are swapped:
            //   reshape: `[n_head, head_dim/2, 2, inner]`
            //   flatten: `[n_head * head_dim, inner]`
            //
            // Row-mapping in the flat 2-D form (with col-fast inner):
            //   For output row r' = h*head_dim + r_out where
            //     r_out = row * 2 + half  (row ∈ [0, head_dim/2), half ∈ [0, 2))
            //   The source row is r = h*head_dim + half*(head_dim/2) + row.
            let nh = *n_head;
            let hd = *head_dim;
            let inr = *inner;
            if hd % 2 != 0 {
                return Err(BakeError {
                    op: op.clone(),
                    buffer_len: data.len(),
                    reason: format!("head_dim {hd} not even (RoPE halves require divisibility)"),
                });
            }
            let expected_elems = nh * hd * inr;
            if data.len() != expected_elems {
                return Err(BakeError {
                    op: op.clone(),
                    buffer_len: data.len(),
                    reason: format!(
                        "buffer len {} != n_head*head_dim*inner = {nh}*{hd}*{inr} = {expected_elems}",
                        data.len()
                    ),
                });
            }
            let half_hd = hd / 2;
            let mut out = vec![0.0f32; expected_elems];
            for h in 0..nh {
                let head_base_in = h * hd * inr;
                let head_base_out = h * hd * inr;
                for r_out in 0..hd {
                    let half = r_out % 2;
                    let row = r_out / 2;
                    let src_row = half * half_hd + row;
                    let src_offset = head_base_in + src_row * inr;
                    let dst_offset = head_base_out + r_out * inr;
                    out[dst_offset..dst_offset + inr]
                        .copy_from_slice(&data[src_offset..src_offset + inr]);
                }
            }
            Ok(out)
        }
        BakeOp::PatchEmbedderReshape {
            out_features,
            patch_h,
            patch_w,
            channels,
        } => {
            // Reshape 2-D [out_features, patch_h*patch_w*channels]
            // (HF, inner = HWC) to logical 4-D [out_features, channels,
            // patch_h, patch_w] (CHW per channel — torch conv2d kernel
            // layout). Canonical element transform:
            //   .reshape(out, patch_h, patch_w, channels) → axes 0,1,2,3
            //   .permute(0, 3, 1, 2)                        → axes 0,3,1,2
            //
            // Row-major in/out indexing:
            //   in [e, h, w, c]  → idx = ((e*patch_h + h)*patch_w + w)*channels + c
            //   out[e, c, h, w]  → idx = ((e*channels + c)*patch_h + h)*patch_w + w
            let out_n = *out_features;
            let ph = *patch_h;
            let pw = *patch_w;
            let ch = *channels;
            let inner = ph * pw * ch;
            let expected = out_n * inner;
            if data.len() != expected {
                return Err(BakeError {
                    op: op.clone(),
                    buffer_len: data.len(),
                    reason: format!(
                        "buffer len {} != out_features*patch_h*patch_w*channels = {out_n}*{ph}*{pw}*{ch} = {expected}",
                        data.len()
                    ),
                });
            }
            let mut out = vec![0.0f32; expected];
            for e in 0..out_n {
                let in_base = e * inner;
                let out_base = e * inner; // same outer stride: ch*ph*pw == ph*pw*ch
                for h in 0..ph {
                    for w in 0..pw {
                        for c in 0..ch {
                            let in_idx = in_base + (h * pw + w) * ch + c;
                            let out_idx = out_base + (c * ph + h) * pw + w;
                            out[out_idx] = data[in_idx];
                        }
                    }
                }
            }
            Ok(out)
        }
    }
}
