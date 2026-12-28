//! Qwen3.5 FFN forward pass — scalar CPU references.
//!
//! Two variants:
//!
//! * [`dense_swiglu_cpu_ref`] — standard SwiGLU (dense variant, ADR-013
//!   Decision 14). `y = down @ (silu(gate @ x) * (up @ x))`.
//!
//! * [`moe_ffn_cpu_ref`] — top-k expert routing with a sigmoid-gated shared
//!   expert (MoE variant, ADR-013 Decision 13).
//!
//! Both are the authoritative f32 specs — used as oracles for the forthcoming
//! GPU builders (`build_dense_ffn_layer` / `build_moe_ffn_layer` in P11).
//!
//! Shapes throughout: flat f32 row-major Vecs. GGUF weight convention is
//! `[out_dim, in_dim]` — weight row `i` holds the coefficients that produce
//! output feature `i`. Matmul uses [`crate::inference::models::qwen35::full_attn`]
//! 's existing pattern: `matmul_a_by_bt(x, w) = x @ w_t`.

// ================================================================
// Shared helpers (copy of full_attn::matmul_a_by_bt; kept local here
// so this module doesn't depend on full_attn's implementation details).
// ================================================================

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `out[i, j] = sum_k lhs[i, k] * rhs[j, k]` — GGUF-style (rhs transposed).
///
/// Shapes:
///   lhs: `[m, k]`
///   rhs: `[n, k]`  (row-major `[out_dim, in_dim]`)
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

// ================================================================
// Dense SwiGLU
// ================================================================

/// Weights for a single dense SwiGLU FFN layer.
#[derive(Debug, Clone)]
pub struct DenseFfnWeights {
    /// `[intermediate_size, hidden_size]` — gate_proj.
    pub gate: Vec<f32>,
    /// `[intermediate_size, hidden_size]` — up_proj.
    pub up: Vec<f32>,
    /// `[hidden_size, intermediate_size]` — down_proj.
    pub down: Vec<f32>,
}

/// Shape parameters for a dense SwiGLU FFN.
#[derive(Debug, Clone, Copy)]
pub struct DenseFfnShape {
    pub hidden_size: u32,
    pub intermediate_size: u32,
}

/// Pure-Rust dense SwiGLU FFN forward (ADR-013 Decision 14).
///
/// Spec:
///
/// ```text
/// a = gate @ x          // [seq, intermediate]
/// b = up @ x            // [seq, intermediate]
/// c = silu(a) * b       // elementwise
/// y = down @ c          // [seq, hidden]
/// ```
///
/// Inputs:
/// * `x`: residual stream, shape `[seq_len, hidden_size]`.
/// * `weights`: FFN weights.
/// * `shape`: derived shape parameters.
///
/// Returns: residual CONTRIBUTION, `[seq_len, hidden_size]`. Caller adds to x.
pub fn dense_swiglu_cpu_ref(
    x: &[f32],
    weights: &DenseFfnWeights,
    shape: DenseFfnShape,
) -> Vec<f32> {
    let h = shape.hidden_size as usize;
    let m = shape.intermediate_size as usize;
    let seq_len = x.len() / h;

    assert_eq!(x.len(), seq_len * h, "x shape mismatch");
    assert_eq!(weights.gate.len(), m * h, "gate weight shape");
    assert_eq!(weights.up.len(), m * h, "up weight shape");
    assert_eq!(weights.down.len(), h * m, "down weight shape");

    let a = matmul_a_by_bt(x, &weights.gate, seq_len, h, m);
    let b = matmul_a_by_bt(x, &weights.up, seq_len, h, m);
    let mut c = vec![0.0f32; seq_len * m];
    for i in 0..(seq_len * m) {
        c[i] = silu(a[i]) * b[i];
    }
    matmul_a_by_bt(&c, &weights.down, seq_len, m, h)
}

// ================================================================
// MoE (with gated shared expert)
// ================================================================

/// Weights for a single Qwen3.5-MoE FFN layer.
#[derive(Debug, Clone)]
pub struct MoeFfnWeights {
    /// Router logits: `[num_experts, hidden_size]`.
    pub router: Vec<f32>,
    /// Expert gate_proj stacked: `[num_experts * moe_intermediate_size, hidden_size]`.
    pub expert_gate: Vec<f32>,
    /// Expert up_proj stacked: `[num_experts * moe_intermediate_size, hidden_size]`.
    pub expert_up: Vec<f32>,
    /// Expert down_proj stacked: `[num_experts * hidden_size, moe_intermediate_size]`.
    pub expert_down: Vec<f32>,
    /// Shared-expert gate projection: `[hidden_size]` (output scalar per token
    /// before sigmoid — treat as a `[1, hidden_size]` matrix).
    pub shared_gate_logit: Vec<f32>,
    /// Shared-expert SwiGLU weights.
    pub shared_gate: Vec<f32>, // [shared_intermediate, hidden_size]
    pub shared_up: Vec<f32>,   // [shared_intermediate, hidden_size]
    pub shared_down: Vec<f32>, // [hidden_size, shared_intermediate]
}

/// Shape parameters for a Qwen3.5-MoE FFN.
#[derive(Debug, Clone, Copy)]
pub struct MoeFfnShape {
    pub hidden_size: u32,
    pub num_experts: u32,
    pub num_experts_per_tok: u32, // top-k, typically 8
    pub moe_intermediate_size: u32,
    pub shared_intermediate_size: u32,
}

/// Pure-Rust MoE FFN forward (ADR-013 Decision 13).
///
/// Spec (per token):
///
/// ```text
/// // Router
/// logits  = router @ x                   // [num_experts]
/// probs   = softmax(logits)              // [num_experts]
/// (topk_idx, topk_w) = top_k(probs, k=num_experts_per_tok)
/// topk_w  = topk_w / sum(topk_w)         // renormalize after top-k slice
///
/// // Routed experts — SwiGLU applied per selected expert, weighted sum.
/// moe_out = 0
/// for (e_idx, w) in zip(topk_idx, topk_w):
///     a = expert_gate[e_idx] @ x
///     b = expert_up[e_idx] @ x
///     c = silu(a) * b
///     y = expert_down[e_idx] @ c
///     moe_out += w * y
///
/// // Shared expert — gated by a sigmoid logit. Per ADR-013 Decision 13:
/// // "Gated shared expert: project via ffn_gate_inp_shexp → sigmoid →
/// //  multiply shared-expert FFN output → add to routed MoE output"
/// shared_gate_logit = shared_gate_logit_w @ x    // scalar
/// shared_gate_val   = sigmoid(shared_gate_logit)
/// a_s = shared_gate @ x
/// b_s = shared_up   @ x
/// c_s = silu(a_s) * b_s
/// y_s = shared_down @ c_s
/// output = moe_out + shared_gate_val * y_s
/// ```
pub fn moe_ffn_cpu_ref(x: &[f32], weights: &MoeFfnWeights, shape: MoeFfnShape) -> Vec<f32> {
    let h = shape.hidden_size as usize;
    let ne = shape.num_experts as usize;
    let topk = shape.num_experts_per_tok as usize;
    let m_moe = shape.moe_intermediate_size as usize;
    let m_sh = shape.shared_intermediate_size as usize;
    let seq_len = x.len() / h;

    assert_eq!(x.len(), seq_len * h);
    assert_eq!(weights.router.len(), ne * h);
    assert_eq!(weights.expert_gate.len(), ne * m_moe * h);
    assert_eq!(weights.expert_up.len(), ne * m_moe * h);
    assert_eq!(weights.expert_down.len(), ne * h * m_moe);
    assert_eq!(weights.shared_gate_logit.len(), h);
    assert_eq!(weights.shared_gate.len(), m_sh * h);
    assert_eq!(weights.shared_up.len(), m_sh * h);
    assert_eq!(weights.shared_down.len(), h * m_sh);
    assert!(topk <= ne, "top-k cannot exceed num_experts");
    assert!(topk > 0, "top-k must be positive");

    let mut output = vec![0.0f32; seq_len * h];

    for t in 0..seq_len {
        let x_t = &x[t * h..(t + 1) * h];

        // Router: logits = router @ x_t, shape [num_experts].
        let mut logits = vec![0.0f32; ne];
        for e in 0..ne {
            let w_row = &weights.router[e * h..(e + 1) * h];
            let mut acc = 0.0f32;
            for i in 0..h {
                acc += w_row[i] * x_t[i];
            }
            logits[e] = acc;
        }

        // Softmax.
        let max_l = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut exp = vec![0.0f32; ne];
        let mut denom = 0.0f32;
        for e in 0..ne {
            exp[e] = (logits[e] - max_l).exp();
            denom += exp[e];
        }
        let probs: Vec<f32> = exp.iter().map(|v| v / denom).collect();

        // Top-k selection by probability.
        let mut idx_sorted: Vec<usize> = (0..ne).collect();
        idx_sorted.sort_by(|a, b| {
            probs[*b]
                .partial_cmp(&probs[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let topk_idx: Vec<usize> = idx_sorted[..topk].to_vec();
        let topk_probs: Vec<f32> = topk_idx.iter().map(|&i| probs[i]).collect();

        // Renormalize.
        let renorm_sum: f32 = topk_probs.iter().sum();
        let topk_w: Vec<f32> = if renorm_sum > 1e-20 {
            topk_probs.iter().map(|p| p / renorm_sum).collect()
        } else {
            // Degenerate; fall back to uniform.
            vec![1.0 / topk as f32; topk]
        };

        // Per-expert SwiGLU, weighted sum into `moe_out`.
        let mut moe_out = vec![0.0f32; h];
        for (w_i, &e_idx) in topk_w.iter().zip(topk_idx.iter()) {
            // Expert e_idx's gate/up/down weights.
            let g_off = e_idx * m_moe * h;
            let u_off = e_idx * m_moe * h;
            let d_off = e_idx * h * m_moe;
            let gate_w = &weights.expert_gate[g_off..g_off + m_moe * h];
            let up_w = &weights.expert_up[u_off..u_off + m_moe * h];
            let down_w = &weights.expert_down[d_off..d_off + h * m_moe];

            // a = gate @ x_t, shape [m_moe]
            let mut a = vec![0.0f32; m_moe];
            for i in 0..m_moe {
                let mut acc = 0.0f32;
                for j in 0..h {
                    acc += gate_w[i * h + j] * x_t[j];
                }
                a[i] = acc;
            }
            // b = up @ x_t
            let mut b = vec![0.0f32; m_moe];
            for i in 0..m_moe {
                let mut acc = 0.0f32;
                for j in 0..h {
                    acc += up_w[i * h + j] * x_t[j];
                }
                b[i] = acc;
            }
            // c = silu(a) * b
            for i in 0..m_moe {
                a[i] = silu(a[i]) * b[i];
            }
            // y = down @ c
            let mut y = vec![0.0f32; h];
            for i in 0..h {
                let mut acc = 0.0f32;
                for j in 0..m_moe {
                    acc += down_w[i * m_moe + j] * a[j];
                }
                y[i] = acc;
            }
            for i in 0..h {
                moe_out[i] += w_i * y[i];
            }
        }

        // Shared expert (sigmoid-gated).
        let shared_logit: f32 = weights
            .shared_gate_logit
            .iter()
            .zip(x_t.iter())
            .map(|(w, x)| w * x)
            .sum();
        let shared_gate_val = sigmoid(shared_logit);

        let mut a_s = vec![0.0f32; m_sh];
        for i in 0..m_sh {
            let mut acc = 0.0f32;
            for j in 0..h {
                acc += weights.shared_gate[i * h + j] * x_t[j];
            }
            a_s[i] = acc;
        }
        let mut b_s = vec![0.0f32; m_sh];
        for i in 0..m_sh {
            let mut acc = 0.0f32;
            for j in 0..h {
                acc += weights.shared_up[i * h + j] * x_t[j];
            }
            b_s[i] = acc;
        }
        for i in 0..m_sh {
            a_s[i] = silu(a_s[i]) * b_s[i];
        }
        let mut y_s = vec![0.0f32; h];
        for i in 0..h {
            let mut acc = 0.0f32;
            for j in 0..m_sh {
                acc += weights.shared_down[i * m_sh + j] * a_s[j];
            }
            y_s[i] = acc;
        }

        for i in 0..h {
            output[t * h + i] = moe_out[i] + shared_gate_val * y_s[i];
        }
    }

    output
}
