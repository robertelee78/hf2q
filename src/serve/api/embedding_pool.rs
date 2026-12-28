//! Embedding pooling — pure-Rust reference implementations and strategy
//! dispatch rules (ADR-005 Phase 2b, T1.9 wave-2).
//!
//! # Background
//!
//! An embedding model's forward pass produces a `[seq_len, hidden]` matrix of
//! per-token hidden states. A *pooling strategy* reduces this to a single
//! `[hidden]` vector that represents the entire input sequence — this is the
//! vector returned by `POST /v1/embeddings`.
//!
//! # Strategy → Model dispatch rules
//!
//! | Strategy          | Representative models                                     | GGUF `pooling_type` |
//! |-------------------|-----------------------------------------------------------|---------------------|
//! | [`Mean`]          | nomic-embed-text-v1.5, BGE-M3 dense head, mxbai-embed    | `1`                 |
//! | [`ClsToken`]      | bge-small-en-v1.5, classic BERT-base                      | `2`                 |
//! | [`EosLastToken`]  | Qwen3-Embedding, E5-mistral-7b-instruct (causal decoders) | `3` (`Last`)        |
//!
//! **`EosLastToken` semantics:** for causal decoder models used as embedders
//! (Qwen3-Embedding, E5-mistral), the special EOS token is appended to the
//! input and the hidden state of that last real token (position
//! `valid_token_count - 1`) is taken as the pooled representation.
//! Mathematically this is identical to `Last` pooling when applied with
//! `valid_token_count` rather than padded `seq_len`.  These models carry
//! `pooling_type = 3` in their GGUF metadata; the GPU forward pass in
//! [`crate::inference::models::bert::bert_gpu::apply_bert_full_forward_gpu`]
//! and
//! [`crate::inference::models::nomic_bert::apply_nomic_bert_full_forward_gpu`]
//! dispatch this automatically via
//! [`crate::inference::models::bert::config::PoolingType::Last`] →
//! [`crate::inference::models::bert::bert_gpu::BertPoolKind::Last`].
//!
//! # CPU reference implementations
//!
//! [`pool_mean`] and [`pool_eos_last_token`] are pure-Rust, GPU-free
//! implementations of the two most common strategies.  They serve two
//! purposes:
//!   1. **Unit-testable documentation** — the semantics are verified without a
//!      Metal device or kernel registry.
//!   2. **Parity reference** — new GPU kernels can be validated against these
//!      before shipping.
//!
//! Production embeddings run through the GPU path (Metal kernels via
//! mlx-native).  The CPU path is never invoked in the hot path.

use crate::inference::models::bert::config::PoolingType;

/// Pooling strategy for reducing `[seq_len, hidden]` → `[hidden]`.
///
/// Determined from the model's GGUF metadata (`{arch}.pooling_type` key).
/// See the module-level doc for the dispatch rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingStrategy {
    /// Average all non-padding token hidden states.
    ///
    /// `out[d] = sum_{i=0}^{valid-1} h[i,d] / valid`
    ///
    /// Used by: nomic-embed-text-v1.5, BGE-M3 dense, mxbai-embed-large.
    Mean,

    /// Take the hidden state of the CLS token (position 0).
    ///
    /// `out[d] = h[0, d]`
    ///
    /// Used by: bge-small-en-v1.5, classic BERT-base.
    ClsToken,

    /// Take the hidden state of the last non-padding token
    /// (position `valid_token_count - 1`).
    ///
    /// For causal-decoder embedding models (Qwen3-Embedding,
    /// E5-mistral-7b-instruct) the input is constructed so that the EOS
    /// token falls at this position, giving the name "EOS-last-token".
    ///
    /// Used by: Qwen3-Embedding family, E5-mistral-7b-instruct.
    EosLastToken,
}

impl PoolingStrategy {
    /// Convert from the GGUF `pooling_type` numeric value.
    ///
    /// Mapping mirrors the peer's pooling-type enum:
    /// - `1` → [`Mean`](PoolingStrategy::Mean)
    /// - `2` → [`ClsToken`](PoolingStrategy::ClsToken)
    /// - `3` → [`EosLastToken`](PoolingStrategy::EosLastToken) (the peer's `Last`)
    ///
    /// Returns `None` for unrecognised values (e.g. `0` = None,
    /// `4` = Rank — both unsupported by `/v1/embeddings`).
    pub fn from_pooling_type(pt: PoolingType) -> Option<Self> {
        match pt {
            PoolingType::Mean => Some(Self::Mean),
            PoolingType::Cls => Some(Self::ClsToken),
            PoolingType::Last => Some(Self::EosLastToken),
            PoolingType::None | PoolingType::Rank => None,
        }
    }

    /// Human-readable name — stable for logging / ADR doc references.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::ClsToken => "cls",
            Self::EosLastToken => "eos_last_token",
        }
    }
}

// ---------------------------------------------------------------------------
// CPU reference pooling functions
// ---------------------------------------------------------------------------

/// Mean-pool a `[seq_len × hidden]` row-major buffer over the first
/// `valid_token_count` rows.
///
/// Returns a `Vec<f32>` of length `hidden`.
///
/// # Panics
/// - `valid_token_count == 0`
/// - `valid_token_count > seq_len`
/// - `hidden_states.len() != seq_len * hidden`
/// - `hidden == 0`
pub fn pool_mean(
    hidden_states: &[f32],
    seq_len: usize,
    hidden: usize,
    valid_token_count: usize,
) -> Vec<f32> {
    assert!(hidden > 0, "pool_mean: hidden must be > 0");
    assert!(
        valid_token_count > 0,
        "pool_mean: valid_token_count must be > 0"
    );
    assert!(
        valid_token_count <= seq_len,
        "pool_mean: valid_token_count ({}) > seq_len ({})",
        valid_token_count,
        seq_len
    );
    assert_eq!(
        hidden_states.len(),
        seq_len * hidden,
        "pool_mean: hidden_states length {} != seq_len {} × hidden {}",
        hidden_states.len(),
        seq_len,
        hidden
    );

    let mut out = vec![0.0f32; hidden];
    for row in 0..valid_token_count {
        let base = row * hidden;
        for (d, v) in out.iter_mut().enumerate() {
            *v += hidden_states[base + d];
        }
    }
    let inv = 1.0 / valid_token_count as f32;
    for v in &mut out {
        *v *= inv;
    }
    out
}

/// EOS-last-token pool: take the hidden state of row `valid_token_count - 1`.
///
/// For causal decoder-based embedding models (Qwen3-Embedding,
/// E5-mistral-7b-instruct), the EOS token is placed at this position, making
/// its hidden state a function of the entire preceding context.
///
/// Returns a `Vec<f32>` of length `hidden`.
///
/// # Panics
/// - `valid_token_count == 0`
/// - `valid_token_count > seq_len`
/// - `hidden_states.len() != seq_len * hidden`
/// - `hidden == 0`
pub fn pool_eos_last_token(
    hidden_states: &[f32],
    seq_len: usize,
    hidden: usize,
    valid_token_count: usize,
) -> Vec<f32> {
    assert!(hidden > 0, "pool_eos_last_token: hidden must be > 0");
    assert!(
        valid_token_count > 0,
        "pool_eos_last_token: valid_token_count must be > 0"
    );
    assert!(
        valid_token_count <= seq_len,
        "pool_eos_last_token: valid_token_count ({}) > seq_len ({})",
        valid_token_count,
        seq_len
    );
    assert_eq!(
        hidden_states.len(),
        seq_len * hidden,
        "pool_eos_last_token: hidden_states length {} != seq_len {} × hidden {}",
        hidden_states.len(),
        seq_len,
        hidden
    );

    let last_row = valid_token_count - 1;
    let base = last_row * hidden;
    hidden_states[base..base + hidden].to_vec()
}

/// L2-normalize a vector in-place: `v[i] /= sqrt(sum(v[i]^2) + eps)`.
///
/// Used as the final step of the embedding pipeline (after pooling) to produce
/// unit-norm vectors suitable for cosine-similarity search.
///
/// `eps` prevents division by zero on all-zero inputs; standard value is
/// `1e-12` (matches the peer + sentence-transformers).
pub fn l2_normalize(v: &mut [f32], eps: f32) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    let inv_norm = 1.0 / (norm_sq + eps).sqrt();
    for x in v.iter_mut() {
        *x *= inv_norm;
    }
}
