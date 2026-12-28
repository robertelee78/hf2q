//! Qwen3.5 gated full-attention forward pass (ADR-013 Decision 9).
//!
//! Op order (verbatim from the peer's spec, with
//! Qwen3.5's GGUF layout where `wq` and `w_gate` are stored as separate
//! tensors rather than fused):
//!
//! ```text
//!  1. x_norm = RMSNorm(x, attn_norm_w, eps)
//!  2. Q  = x_norm @ wq          → [seq, n_head * head_dim]
//!  3. K  = x_norm @ wk          → [seq, n_kv   * head_dim]
//!  4. V  = x_norm @ wv          → [seq, n_kv   * head_dim]
//!  5. G  = x_norm @ w_gate      → [seq, n_head * head_dim]
//!  6. Q  = reshape(Q, [seq, n_head, head_dim])
//!     K  = reshape(K, [seq, n_kv,   head_dim])
//!     V  = reshape(V, [seq, n_kv,   head_dim])
//!  7. Q  = RMSNorm_per_head(Q, attn_q_norm_w, eps)    // norm over head_dim
//!     K  = RMSNorm_per_head(K, attn_k_norm_w, eps)    // norm over head_dim
//!  8. Q  = IMROPE(Q, positions, sections=[11,11,10,0], n_rot=rotary_dim)
//!     K  = IMROPE(K, positions, sections,              n_rot=rotary_dim)
//!  9. attn_out = SDPA(Q, K, V, kq_scale = 1/sqrt(head_dim), causal mask,
//!                     GQA repeat = n_head / n_kv)
//!                → [seq, n_head, head_dim]
//! 10. G_sig = sigmoid(G)                                // [seq, n_head*head_dim]
//! 11. cur   = reshape(attn_out, [seq, n_head*head_dim]) * G_sig   (elementwise)
//! 12. cur   = cur @ wo          → [seq, hidden_size]
//! 13. x_residual = x + cur     (caller adds residual)
//! ```
//!
//! Sigmoid (not swish) is the authoritative tiebreaker — ADR-013 Decision 9
//! citing HF `modeling_qwen3_5.py:689` and vLLM `qwen3_next.py:312-314`.
//!
//! # Scalar CPU reference
//!
//! This module provides [`gated_full_attention_cpu_ref`] — a pure-Rust f32
//! implementation of the spec. Used as the correctness oracle for the GPU
//! builder ([`build_gated_attn_layer`], next iter). Never runs in production.

use crate::inference::models::qwen35::Qwen35Config;

/// Weights for a single Qwen3.5 full-attention layer.
///
/// All tensors stored as flat f32 row-major buffers with explicit shapes.
/// GGUF-native layout is also row-major, so the loader can `copy_from_slice`
/// without reshape once types are resolved.
#[derive(Debug, Clone)]
pub struct FullAttnLayerWeights {
    /// Pre-attention RMSNorm weight: `[hidden_size]`.
    pub attn_norm: Vec<f32>,
    /// Post-attention RMSNorm applied between attention residual and FFN:
    /// `[hidden_size]`.  Stored as `blk.{i}.post_attention_norm.weight` in GGUF.
    /// Applied as: `hidden = RMSNorm(hidden, post_attn_norm)` before the FFN.
    /// Omitting this causes hidden-state blow-up → uniform logits → constant token.
    pub post_attn_norm: Vec<f32>,
    /// Q projection: `[n_head * head_dim, hidden_size]`.
    pub wq: Vec<f32>,
    /// K projection: `[n_kv * head_dim, hidden_size]`.
    pub wk: Vec<f32>,
    /// V projection: `[n_kv * head_dim, hidden_size]`.
    pub wv: Vec<f32>,
    /// Output-gate projection: `[n_head * head_dim, hidden_size]`.
    pub w_gate: Vec<f32>,
    /// Per-head Q RMSNorm: `[head_dim]`.
    pub attn_q_norm: Vec<f32>,
    /// Per-head K RMSNorm: `[head_dim]`.
    pub attn_k_norm: Vec<f32>,
    /// Output projection: `[hidden_size, n_head * head_dim]`.
    pub wo: Vec<f32>,
}

/// Shape parameters derived from [`Qwen35Config`] that govern the forward
/// pass. Kept separate so tests can construct synthetic cases without
/// building a full Qwen35Config.
#[derive(Debug, Clone, Copy)]
pub struct FullAttnShape {
    pub hidden_size: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub rope_theta: f32,
    pub mrope_section: [u32; 4],
    pub rms_norm_eps: f32,
}

impl FullAttnShape {
    /// Derive shape parameters from a full [`Qwen35Config`].
    pub fn from_config(cfg: &Qwen35Config) -> Self {
        Self {
            hidden_size: cfg.hidden_size,
            n_head: cfg.num_attention_heads,
            n_kv: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rotary_dim: cfg.rotary_dim,
            rope_theta: cfg.rope_theta as f32,
            mrope_section: cfg.mrope_section,
            rms_norm_eps: cfg.rms_norm_eps,
        }
    }
}

// ================================================================
// Scalar helpers
// ================================================================

fn rms_norm_row(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    let inv = (sum_sq / n + eps).sqrt().recip();
    x.iter()
        .zip(weight.iter())
        .map(|(xi, wi)| xi * inv * wi)
        .collect()
}

/// Matrix multiply: `out[i, j] = sum_k lhs[i, k] * rhs[j, k]`.
///
/// `rhs` is stored row-major as `[out_dim, in_dim]` (i.e. transposed relative
/// to `out = lhs @ rhs_t`), matching the GGUF weight convention where the
/// output dim is the first ("contiguous") axis.
///
/// Shapes:
///   lhs: `[m, k]`
///   rhs: `[n, k]`  (so each row is an output-feature's weights)
///   out: `[m, n]`
fn matmul_a_by_bt(lhs: &[f32], rhs: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += lhs[i * k + kk] * rhs[j * k + kk];
            }
            out[i * n + j] = acc;
        }
    }
    out
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Apply IMROPE (interleaved multi-section rope) to a single `[n_head, head_dim]`
/// slice in place. Sections cycle through axes; for text-only Qwen3.5 all
/// position axes equal the token position, so IMROPE degenerates to plain
/// NeoX RoPE — we implement the full spec anyway for future multimodal.
///
/// NeoX pairing inside the rotated block: pair `p < rotary_dim/2` is
/// `(x[p], x[p + rotary_dim/2])`; dims `[rotary_dim, head_dim)` pass
/// through unchanged. For Qwen3.5/3.6 (256/64) that is `(p, p + 32)`,
/// matching the reference implementation and mlx-native's `rope_multi`
/// from 0.15.18 on.
pub(super) fn imrope_inplace(
    data: &mut [f32],
    n_head: u32,
    head_dim: u32,
    rotary_dim: u32,
    theta: f32,
    positions: [i32; 4],
    sections: [u32; 4],
) {
    let head_dim = head_dim as usize;
    let rotary_dim = rotary_dim as usize;
    let half_rope = rotary_dim / 2;
    let sect_dims = sections.iter().sum::<u32>().max(1);

    // IMROPE axis picker.
    let pick_axis = |sector: u32| -> usize {
        if sector % 3 == 0 && sector < 3 * sections[0] {
            0
        } else if sector % 3 == 1 && sector < 3 * sections[1] {
            1
        } else if sector % 3 == 2 && sector < 3 * sections[2] {
            2
        } else {
            3
        }
    };

    for h in 0..n_head as usize {
        let base = h * head_dim;
        for pair in 0..half_rope {
            let sector = (pair as u32) % sect_dims;
            let axis = pick_axis(sector);
            let pos = positions[axis] as f32;

            let dim_ratio = 2.0 * pair as f32 / rotary_dim as f32;
            let freq = 1.0 / theta.powf(dim_ratio);
            let angle = pos * freq;
            let (ca, sa) = (angle.cos(), angle.sin());

            let x0 = data[base + pair];
            let x1 = data[base + pair + half_rope];
            data[base + pair] = x0 * ca - x1 * sa;
            data[base + pair + half_rope] = x0 * sa + x1 * ca;
        }
    }
}

// ================================================================
// Scalar CPU reference — the authoritative spec + test oracle
// ================================================================

/// Pure-Rust f32 reference implementation of the Qwen3.5 gated full-attention
/// forward pass for a single layer, single sequence, prefill (no KV cache —
/// Q attends to the full seq via explicit causal mask).
///
/// Implements ADR-013 Decision 9 op order verbatim.
///
/// Inputs:
/// - `x`: residual stream, shape `[seq_len, hidden_size]`, row-major.
/// - `positions`: per-token axis positions, shape `[seq_len, 4]` row-major
///   (`positions[t][a]` is the axis-a coordinate for token t).
///   Text-only Qwen3.5 uses identical coords across all 4 axes.
/// - `weights`: layer weights.
/// - `shape`: derived shape parameters.
///
/// Returns:
/// - `output`: residual CONTRIBUTION (not yet added to `x`), shape
///   `[seq_len, hidden_size]`. Caller computes `x + output` for the
///   post-layer residual stream.
pub fn gated_full_attention_cpu_ref(
    x: &[f32],
    positions: &[[i32; 4]],
    weights: &FullAttnLayerWeights,
    shape: FullAttnShape,
) -> Vec<f32> {
    let seq_len = positions.len();
    let h = shape.hidden_size as usize;
    let nh = shape.n_head as usize;
    let nkv = shape.n_kv as usize;
    let d = shape.head_dim as usize;
    let q_total = nh * d;
    let kv_total = nkv * d;

    assert_eq!(x.len(), seq_len * h, "x shape mismatch");
    assert_eq!(weights.attn_norm.len(), h);
    assert_eq!(weights.wq.len(), q_total * h);
    assert_eq!(weights.wk.len(), kv_total * h);
    assert_eq!(weights.wv.len(), kv_total * h);
    assert_eq!(weights.w_gate.len(), q_total * h);
    assert_eq!(weights.attn_q_norm.len(), d);
    assert_eq!(weights.attn_k_norm.len(), d);
    assert_eq!(weights.wo.len(), h * q_total);
    assert!(nh % nkv == 0, "n_head must be a multiple of n_kv (GQA)");
    let gqa_group = nh / nkv;

    // 1. Pre-attention RMSNorm.
    let mut x_norm = vec![0.0f32; seq_len * h];
    for t in 0..seq_len {
        let row = &x[t * h..(t + 1) * h];
        let normed = rms_norm_row(row, &weights.attn_norm, shape.rms_norm_eps);
        x_norm[t * h..(t + 1) * h].copy_from_slice(&normed);
    }

    // 2. Q / K / V / gate projections.
    let q_flat = matmul_a_by_bt(&x_norm, &weights.wq, seq_len, h, q_total);
    let k_flat = matmul_a_by_bt(&x_norm, &weights.wk, seq_len, h, kv_total);
    let v_flat = matmul_a_by_bt(&x_norm, &weights.wv, seq_len, h, kv_total);
    let gate = matmul_a_by_bt(&x_norm, &weights.w_gate, seq_len, h, q_total);

    // 3. Per-head RMSNorm + IMROPE for Q.
    //    Q layout after reshape: [seq, n_head, head_dim]. Row-major per (t, h).
    let mut q = q_flat;
    for t in 0..seq_len {
        for hd in 0..nh {
            let base = (t * nh + hd) * d;
            let row = &q[base..base + d];
            let normed = rms_norm_row(row, &weights.attn_q_norm, shape.rms_norm_eps);
            q[base..base + d].copy_from_slice(&normed);
        }
        // IMROPE on the t-th token's Q heads.
        let tok_start = t * nh * d;
        imrope_inplace(
            &mut q[tok_start..tok_start + nh * d],
            shape.n_head,
            shape.head_dim,
            shape.rotary_dim,
            shape.rope_theta,
            positions[t],
            shape.mrope_section,
        );
    }

    // 4. Per-head RMSNorm + IMROPE for K.
    let mut k = k_flat;
    for t in 0..seq_len {
        for kh in 0..nkv {
            let base = (t * nkv + kh) * d;
            let row = &k[base..base + d];
            let normed = rms_norm_row(row, &weights.attn_k_norm, shape.rms_norm_eps);
            k[base..base + d].copy_from_slice(&normed);
        }
        let tok_start = t * nkv * d;
        imrope_inplace(
            &mut k[tok_start..tok_start + nkv * d],
            shape.n_kv,
            shape.head_dim,
            shape.rotary_dim,
            shape.rope_theta,
            positions[t],
            shape.mrope_section,
        );
    }

    // 5. SDPA with GQA: for each query head `hq`, the corresponding KV head
    //    is `hq / gqa_group`. Scale by 1/sqrt(head_dim). Causal mask: query
    //    t_q can only attend to keys t_k with t_k <= t_q.
    let scale = 1.0 / (d as f32).sqrt();
    let mut attn_out = vec![0.0f32; seq_len * nh * d]; // [seq, n_head, head_dim]
    for t_q in 0..seq_len {
        for hq in 0..nh {
            let hkv = hq / gqa_group;
            // Scores over all previous positions t_k <= t_q.
            let n_keys = t_q + 1;
            let mut logits = vec![0.0f32; n_keys];
            for t_k in 0..n_keys {
                let q_vec = &q[(t_q * nh + hq) * d..(t_q * nh + hq) * d + d];
                let k_vec = &k[(t_k * nkv + hkv) * d..(t_k * nkv + hkv) * d + d];
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += q_vec[i] * k_vec[i];
                }
                logits[t_k] = dot * scale;
            }
            // Numerically stable softmax.
            let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for l in logits.iter_mut() {
                *l = (*l - max_logit).exp();
                sum += *l;
            }
            for l in logits.iter_mut() {
                *l /= sum;
            }
            // Weighted sum of V.
            for t_k in 0..n_keys {
                let v_vec = &v_flat[(t_k * nkv + hkv) * d..(t_k * nkv + hkv) * d + d];
                let w = logits[t_k];
                let out_off = (t_q * nh + hq) * d;
                for i in 0..d {
                    attn_out[out_off + i] += w * v_vec[i];
                }
            }
        }
    }

    // 6. Apply sigmoid-gated output. attn_out reshaped to [seq, q_total];
    //    gate already at that shape. Elementwise multiply.
    for i in 0..attn_out.len() {
        attn_out[i] *= sigmoid(gate[i]);
    }

    // 7. Output projection.
    let out = matmul_a_by_bt(&attn_out, &weights.wo, seq_len, q_total, h);
    out
}
