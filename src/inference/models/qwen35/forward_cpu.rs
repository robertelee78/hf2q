//! Integrated CPU-reference forward pass for `Qwen35Model`.
//!
//! Composes:
//! * [`super::io_heads::embed_tokens`] — token → hidden.
//! * [`super::full_attn::gated_full_attention_cpu_ref`] — full-attention layers.
//! * [`super::delta_net::delta_net_layer_cpu_ref`] — linear-attention layers.
//! * [`super::ffn::dense_swiglu_cpu_ref`] / `moe_ffn_cpu_ref` — FFN per variant.
//! * [`super::io_heads::apply_output_head`] — final norm + lm_head.
//!
//! The post-attention norm (applied between attention and FFN — `pre_ffw`
//! in some references, `post_attention_norm` in apex GGUF) is a no-op in
//! this reference because:
//!
//! 1. The apex GGUF embeds it in every layer AS `post_attention_norm.weight`,
//!    but the forward order in both full-attn and DeltaNet CPU refs already
//!    produces the post-attention residual stream. The post-attention norm
//!    is applied to that stream BEFORE feeding into the FFN.
//! 2. For the CPU reference, we inline it here as a pre-FFN RMSNorm using
//!    whichever per-layer norm weight the caller provides.
//!
//! The `Qwen35Model::forward_cpu` entrypoint sets `state_in` / `conv_state`
//! to zeros for a fresh forward pass (prefill regime). Decode regime with
//! a pre-populated hybrid KV cache is a future extension.

use anyhow::{anyhow, Result};

use super::delta_net::{delta_net_layer_cpu_ref, DeltaNetLayerShape};
use super::ffn::{dense_swiglu_cpu_ref, moe_ffn_cpu_ref, DenseFfnShape, MoeFfnShape};
use super::full_attn::{gated_full_attention_cpu_ref, FullAttnShape};
use super::io_heads::{apply_output_head, embed_tokens};
use super::model::{Qwen35FfnWeights, Qwen35LayerWeights, Qwen35Model};

/// RMSNorm over the last axis (row-wise).
fn rms_norm_rows(x: &mut [f32], weight: &[f32], hidden: usize, eps: f32) {
    assert_eq!(weight.len(), hidden);
    let seq = x.len() / hidden;
    for t in 0..seq {
        let row = &mut x[t * hidden..(t + 1) * hidden];
        let sum_sq: f32 = row.iter().map(|v| v * v).sum();
        let inv = ((sum_sq / (hidden as f32)) + eps).sqrt().recip();
        for (j, v) in row.iter_mut().enumerate() {
            *v = *v * inv * weight[j];
        }
    }
}

/// In-place residual add: `dst[i] += src[i]`.
fn residual_add(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

impl Qwen35Model {
    /// Pure-Rust f32 forward pass (prefill regime, no incremental KV cache).
    ///
    /// # Arguments
    ///
    /// * `tokens`: input token IDs, length = seq_len.
    /// * `positions`: per-token axis positions `[[t_pos, h_pos, w_pos, e_pos]; seq_len]`.
    ///   For text-only Qwen3.5, replicate the token index across all 4 axes.
    ///
    /// # Returns
    ///
    /// `[seq_len, vocab_size]` row-major logits.
    ///
    /// # Tests
    ///
    /// Validated end-to-end with a tiny synthetic config (2 layers, 1 full + 1
    /// linear, small dims) — verifies no shape or NaN bugs and that the
    /// composition matches per-stage references.
    pub fn forward_cpu(&self, tokens: &[u32], positions: &[[i32; 4]]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(anyhow!("forward_cpu: tokens must be non-empty"));
        }
        if tokens.len() != positions.len() {
            return Err(anyhow!(
                "forward_cpu: tokens.len() = {} != positions.len() = {}",
                tokens.len(),
                positions.len()
            ));
        }
        if self.layers.iter().any(|layer| {
            matches!(
                layer,
                Qwen35LayerWeights::NativeFullAttn { .. }
                    | Qwen35LayerWeights::NativeLinearAttn { .. }
            )
        }) {
            return Err(anyhow!(
                "forward_cpu is unavailable for a native-GGUF Qwen model; use the GPU inference path instead of dequantizing production weights"
            ));
        }

        let _seq = tokens.len();
        let h = self.cfg.hidden_size as usize;
        let eps = self.cfg.rms_norm_eps;

        // 1. Embedding lookup → hidden[0].
        let mut hidden = embed_tokens(
            tokens,
            &self.token_embd,
            self.cfg.vocab_size,
            self.cfg.hidden_size,
        );

        // 2. Per-layer forward pass.
        for layer in &self.layers {
            // Attention contribution.
            let attn_out = match layer {
                Qwen35LayerWeights::FullAttn { attn, .. } => {
                    let shape = FullAttnShape::from_config(&self.cfg);
                    gated_full_attention_cpu_ref(&hidden, positions, attn, shape)
                }
                Qwen35LayerWeights::LinearAttn { attn, .. } => {
                    let shape = DeltaNetLayerShape::from_config(&self.cfg);
                    let state_in = vec![
                        0.0f32;
                        (self.cfg.linear_key_head_dim
                            * self.cfg.linear_value_head_dim
                            * self.cfg.linear_num_value_heads)
                            as usize
                    ];
                    let km1 = (self.cfg.linear_conv_kernel_dim - 1) as usize;
                    let qkv_channels =
                        (2 * self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim
                            + self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim)
                            as usize;
                    let conv_state = vec![0.0f32; km1 * qkv_channels];
                    let (out, _new_state, _new_conv) =
                        delta_net_layer_cpu_ref(&hidden, attn, shape, &state_in, &conv_state);
                    out
                }
                Qwen35LayerWeights::NativeFullAttn { .. }
                | Qwen35LayerWeights::NativeLinearAttn { .. } => {
                    unreachable!("native layers were rejected before the CPU forward loop")
                }
            };

            // Residual after attention.
            residual_add(&mut hidden, &attn_out);

            // Post-attention RMSNorm: the normed value is the FFN *input* only.
            // The FFN output is added back to `ffn_residual` (the pre-norm value),
            // matching the peer:
            // The FFN output is added back to `ffn_residual` (the pre-norm value):
            //   ffn_residual = cur;               // after attn residual, BEFORE norm
            //   attn_post_norm = build_norm(cur); // norm for FFN input
            //   cur = build_layer_ffn(attn_post_norm);
            //   cur = ggml_add(cur, ffn_residual);// FFN residual is pre-norm
            let ffn_residual = hidden.clone();
            let mut ffn_input = hidden.clone();
            let post_norm_w = match layer {
                Qwen35LayerWeights::FullAttn { attn, .. } => &attn.post_attn_norm,
                Qwen35LayerWeights::LinearAttn { attn, .. } => &attn.post_attn_norm,
                Qwen35LayerWeights::NativeFullAttn { .. }
                | Qwen35LayerWeights::NativeLinearAttn { .. } => {
                    unreachable!("native layers were rejected before the CPU forward loop")
                }
            };
            rms_norm_rows(&mut ffn_input, post_norm_w, h, eps);

            // FFN contribution (takes normed input, not pre-norm residual).
            let ffn_out = match &layer.ffn() {
                Qwen35FfnWeights::Dense(w) => {
                    let m = self
                        .cfg
                        .intermediate_size
                        .ok_or_else(|| anyhow!("dense variant missing intermediate_size"))?;
                    let shape = DenseFfnShape {
                        hidden_size: self.cfg.hidden_size,
                        intermediate_size: m,
                    };
                    dense_swiglu_cpu_ref(&ffn_input, w, shape)
                }
                Qwen35FfnWeights::Moe(w) => {
                    let moe = self
                        .cfg
                        .moe
                        .as_ref()
                        .ok_or_else(|| anyhow!("moe variant missing moe config"))?;
                    let shape = MoeFfnShape {
                        hidden_size: self.cfg.hidden_size,
                        num_experts: moe.num_experts,
                        num_experts_per_tok: moe.num_experts_per_tok,
                        moe_intermediate_size: moe.moe_intermediate_size,
                        shared_intermediate_size: moe.shared_expert_intermediate_size,
                    };
                    moe_ffn_cpu_ref(&ffn_input, w, shape)
                }
                // DenseQ and MoeQ are GGUF-loaded quantized variants; forward_cpu
                // does not support them (projection weights are Metal buffers, not
                // f32 vecs). CPU-only inference is not needed for the production path.
                Qwen35FfnWeights::DenseQ(_) => {
                    return Err(anyhow!(
                        "forward_cpu does not support DenseQ (quantized dense FFN weights \
                         loaded from GGUF); use forward_gpu instead"
                    ));
                }
                Qwen35FfnWeights::MoeQ(_) => {
                    return Err(anyhow!(
                        "forward_cpu does not support MoeQ (quantized expert weights \
                         loaded from GGUF); use forward_gpu instead"
                    ));
                }
            };

            // Residual after FFN: add to pre-norm value (ffn_residual), not normed.
            // This matches the peer's `cur = ggml_add(cur, ffn_residual)`.
            // Residual after FFN: add to pre-norm value, not the normalized input.
            hidden = ffn_residual;
            residual_add(&mut hidden, &ffn_out);
        }

        // 3. Final RMSNorm (absorbed into apply_output_head) + LM head.
        let logits = apply_output_head(
            &hidden,
            &self.output_norm,
            &self.output_weight,
            self.cfg.hidden_size,
            self.cfg.vocab_size,
            eps,
        );
        let _ = h; // shape var kept for doc clarity
        Ok(logits)
    }
}

// Re-export a helper for tests to easily construct text-convention positions.
pub fn text_positions(seq_len: u32) -> Vec<[i32; 4]> {
    (0..seq_len as i32).map(|i| [i, i, i, i]).collect()
}
