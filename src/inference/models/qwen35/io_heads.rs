//! Token-embedding lookup and LM-head output projection — the non-layer
//! parts of the Qwen3.5 forward pass.
//!
//! Together with the per-layer references in [`super::full_attn`],
//! [`super::delta_net`], and [`super::ffn`], these complete a full-stack
//! CPU reference forward pass:
//!
//! ```text
//! tokens → embed_tokens  → hidden[0]
//!                        → for each layer: hidden[l+1] = hidden[l] + layer(hidden[l])
//!                        → apply_output_head(hidden[L]) → logits
//! ```
//!
//! Embedding and output head are standalone because they're shape-agnostic
//! (just table lookup + final norm + matmul); no Qwen3.5-specific quirks.
//! They're verified here so the integrated forward pass (P11) has nothing
//! left to debug at this layer.

/// Look up per-token embeddings.
///
/// * `tokens`: input token IDs of length `seq_len`.
/// * `token_embd`: embedding table of shape `[vocab_size, hidden_size]`
///   (row-major; row `i` is the embedding for token ID `i`).
/// * `vocab_size` + `hidden_size` — shape metadata.
///
/// Returns `[seq_len, hidden_size]` row-major.
pub fn embed_tokens(
    tokens: &[u32],
    token_embd: &[f32],
    vocab_size: u32,
    hidden_size: u32,
) -> Vec<f32> {
    let h = hidden_size as usize;
    let vocab = vocab_size as usize;
    assert_eq!(
        token_embd.len(),
        vocab * h,
        "token_embd: {} != vocab({}) * hidden({})",
        token_embd.len(),
        vocab,
        h
    );

    let seq = tokens.len();
    let mut out = vec![0.0f32; seq * h];
    for (t, &tok) in tokens.iter().enumerate() {
        let tok_idx = tok as usize;
        assert!(
            tok_idx < vocab,
            "token id {} out of range (vocab_size = {})",
            tok,
            vocab
        );
        let src = &token_embd[tok_idx * h..(tok_idx + 1) * h];
        out[t * h..(t + 1) * h].copy_from_slice(src);
    }
    out
}

/// Apply the final output head: RMSNorm then LM-head projection.
///
/// Given the residual stream at the top of the stack, produces per-token
/// logits over the vocabulary.
///
/// * `hidden`: `[seq_len, hidden_size]` — residual stream after the last layer.
/// * `output_norm_w`: `[hidden_size]` — final RMSNorm weight.
/// * `output_weight`: `[hidden_size, vocab_size]` — LM head (GGUF row-major
///   `[out_dim, in_dim]` convention, so row `i` is the logit weights that
///   produce vocab position `i`).
/// * `rms_norm_eps`: RMSNorm epsilon.
///
/// Returns `[seq_len, vocab_size]` row-major logits.
pub fn apply_output_head(
    hidden: &[f32],
    output_norm_w: &[f32],
    output_weight: &[f32],
    hidden_size: u32,
    vocab_size: u32,
    rms_norm_eps: f32,
) -> Vec<f32> {
    let h = hidden_size as usize;
    let v = vocab_size as usize;
    let seq = hidden.len() / h;

    assert_eq!(hidden.len(), seq * h);
    assert_eq!(output_norm_w.len(), h);
    assert_eq!(output_weight.len(), v * h);

    // 1. Final RMSNorm per-token over hidden dim.
    let mut normed = vec![0.0f32; seq * h];
    for t in 0..seq {
        let row = &hidden[t * h..(t + 1) * h];
        let sum_sq: f32 = row.iter().map(|x| x * x).sum();
        let inv = ((sum_sq / (h as f32)) + rms_norm_eps).sqrt().recip();
        for j in 0..h {
            normed[t * h + j] = row[j] * inv * output_norm_w[j];
        }
    }

    // 2. LM head projection: logits[t, i] = sum_j output_weight[i, j] * normed[t, j].
    //    output_weight row i has length h.
    let mut logits = vec![0.0f32; seq * v];
    for t in 0..seq {
        for i in 0..v {
            let mut acc = 0.0f32;
            for j in 0..h {
                acc += output_weight[i * h + j] * normed[t * h + j];
            }
            logits[t * v + i] = acc;
        }
    }
    logits
}

/// Greedy argmax over the last token's logits.
///
/// Convenience helper for inference loops where `temperature == 0`.
pub fn greedy_argmax_last_token(logits: &[f32], vocab_size: u32) -> u32 {
    let v = vocab_size as usize;
    assert!(logits.len() >= v);
    let last = &logits[logits.len() - v..];
    let (max_idx, _) =
        last.iter()
            .enumerate()
            .fold((0u32, f32::NEG_INFINITY), |(best_i, best_v), (i, &v)| {
                if v > best_v {
                    (i as u32, v)
                } else {
                    (best_i, best_v)
                }
            });
    max_idx
}
