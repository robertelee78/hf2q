//! Verifier API contract for ADR-029 Phase 2.
//!
//! This module defines the *contract* the multi-token verify forward
//! must satisfy. Phase 2 (forward_decode_verify implementation) lands
//! the GPU-backed `Verifier` impl that runs the model on K+1 tokens
//! in one batched forward and returns per-position logits.
//!
//! Phase 1 (this iter, iter-114) ships only the trait + the
//! `accept_prefix` decision logic + a mock-verifier integration test.
//! No production wire-up.
//!
//! # Spec-decode loop (target shape, lands in Phase 3)
//!
//! ```text
//! loop {
//!     drafts = ngram_proposer::propose(generated, &cfg);
//!     if drafts.is_empty() {
//!         // No proposal — fall back to single-token decode.
//!         t = forward_decode(generated.last(), seq_pos);
//!         generated.push(t);
//!         seq_pos += 1;
//!     } else {
//!         // Multi-token verify: model runs on
//!         // [generated.last(), draft_1..draft_K] = K+1 inputs.
//!         logits_per_pos = verifier.verify(&[last] ++ drafts)?;
//!         (accept_count, model_token) = accept_prefix(&drafts, &logits_per_pos);
//!         generated.extend_from_slice(&drafts[..accept_count]);
//!         generated.push(model_token);
//!         seq_pos += accept_count + 1;
//!         verifier.rollback_kv_to(seq_pos)?;  // truncate rejected
//!     }
//! }
//! ```
//!
//! # Falsifier gate (ADR-029 Phase 2 acceptance)
//!
//! At `cfg.k == 0` the proposer always returns empty, so the loop
//! degrades to default `forward_decode` — output MUST be byte-identical
//! to non-spec-decode generation. Phase 2's `forward_decode_verify`
//! impl must clear this gate via `scripts/sourdough_gate.sh` before
//! Phase 3 production wire-up.

/// ADR-028 iter-140 Path A Phase 2 GPU step 4/7 — argmax-capture mode.
///
/// Selects whether `forward_prefill_batched`-class entrypoints emit a
/// single argmax (last-row only — the existing prefill semantics) or a
/// per-position argmax for each input token (Shape B verify mode).
///
/// Used by `forward_decode_verify_batched` (iter-139 delegation, future
/// iter-141+ batched body) to request per-position emission. Default
/// production callers (cmd_generate_qwen35) use `Last`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgmaxCapture {
    /// Emit only the last-row argmax. Matches pre-iter-140
    /// forward_prefill_batched semantics. Returns Vec<u32> of length 1.
    Last,
    /// Emit per-position argmax — one entry for each input token.
    /// Returns Vec<u32> of length tokens.len().
    All,
}

/// Errors a verifier can produce.
#[derive(Debug, thiserror::Error)]
pub enum VerifierError {
    #[error("verifier: empty input — at least 1 token required")]
    EmptyInput,
    #[error("verifier: too many tokens for verify pass (got {got}, max {max})")]
    TooManyTokens { got: usize, max: usize },
    #[error("verifier: model error: {0}")]
    Model(#[from] anyhow::Error),
}

/// Per-position logits returned by a verify pass.
///
/// Shape: `[k+1][vocab_size]`. Position 0 corresponds to the model's
/// continuation of the existing context (i.e. argmax replaces the
/// drafter's output for position 0 if it disagrees). Positions 1..=K
/// correspond to the model's predictions GIVEN the K speculative
/// tokens — argmax at position `i` tells us what the model would emit
/// if the previous `i` drafts were all accepted.
pub type VerifyLogits = Vec<Vec<f32>>;

/// Multi-token verifier contract.
///
/// Implementations:
/// - **Phase 2** (pending): GPU-backed `MlxVerifier` that calls a
///   batched `forward_decode_verify` returning per-position logits in
///   one forward pass. KV cache snapshot + rollback live here.
/// - **Tests**: `MockVerifier` (this module) returns operator-supplied
///   logits, used to exercise `accept_prefix` + the proposer→verify
///   loop without a model load.
pub trait Verifier {
    /// Verify K+1 input tokens and return per-position logits.
    ///
    /// `tokens[0]` is the current verified position; `tokens[1..]` are
    /// the K speculative draft tokens. Returns `[K+1][vocab]` logits.
    fn verify(&mut self, tokens: &[u32]) -> Result<VerifyLogits, VerifierError>;

    /// Roll back the KV cache so the next call starts from `seq_pos`.
    ///
    /// Called after the spec-decode loop computes `accept_count`. The
    /// implementation must truncate any KV state past `seq_pos` so the
    /// subsequent verify pass sees the same KV state as if only
    /// `accept_count + 1` of the K+1 tokens had been processed.
    fn rollback_kv_to(&mut self, seq_pos: usize) -> Result<(), VerifierError>;
}

/// Decide how many of the proposed `drafts` to accept based on the
/// verifier's per-position logits.
///
/// Returns `(accept_count, model_token)` where:
/// - `accept_count` is the number of leading drafts whose argmax
///   matches the model's prediction (0..=drafts.len()).
/// - `model_token` is the model's argmax at position `accept_count` —
///   this is the "free" extra token gained from the verify pass.
///
/// # Greedy accept-walk contract (scoped to the verifier providing
/// `logits_per_pos`)
///
/// At temperature=0 (greedy), `accept_prefix` accepts drafts that
/// match the verifier's argmax at each position. The "free"
/// `model_token` is the verifier's argmax at `accept_count`. So the
/// committed sequence is byte-identical to what THE SAME VERIFIER
/// would emit when called single-token at each position with the
/// same KV state.
///
/// **Important kernel-scope note**: this contract is byte-identical
/// to single-token decode IFF the verifier providing `logits_per_pos`
/// uses the same kernel as single-token decode. In real models this
/// is NOT the case — the batched-prefill verifier (F16/BF16) differs
/// from single-token decode (F32 `flash_attn_vec`); argmax flips on
/// close logits compound across rounds. See ADR-034 G3 row at line
/// 1501 + §3.5b empirical caveat at line 1654. The synthetic
/// `GroundTruthVerifier` test below uses a deterministic CPU oracle
/// so within that test the contract holds by construction; the
/// contract does NOT extend to real models.
///
/// Stochastic sampling (temperature>0) requires a more involved
/// acceptance distribution per Leviathan et al. (2023); this function
/// is the greedy variant and matches vLLM's
/// `RejectionSampler.greedy_match` semantics.
pub fn accept_prefix(drafts: &[u32], logits_per_pos: &VerifyLogits) -> (usize, u32) {
    if logits_per_pos.is_empty() {
        return (0, 0);
    }

    // Position 0 corresponds to the FIRST draft slot's prediction.
    // Iterate K positions checking draft[i] == argmax(logits[i]).
    let mut accept_count = 0;
    for i in 0..drafts.len() {
        if i >= logits_per_pos.len() {
            break;
        }
        let argmax = argmax_u32(&logits_per_pos[i]);
        if argmax == drafts[i] {
            accept_count += 1;
        } else {
            // First mismatch — model_token is the model's argmax here.
            return (accept_count, argmax);
        }
    }

    // All drafts accepted — model_token comes from the K+1th logits row
    // (one past the last accepted draft).
    if accept_count < logits_per_pos.len() {
        let model_token = argmax_u32(&logits_per_pos[accept_count]);
        (accept_count, model_token)
    } else {
        // Edge case: logits_per_pos.len() == drafts.len() (no extra
        // position for model_token). Fall back to last argmax.
        let model_token = argmax_u32(logits_per_pos.last().unwrap());
        (accept_count, model_token)
    }
}

fn argmax_u32(logits: &[f32]) -> u32 {
    let mut best_idx = 0u32;
    let mut best_val = f32::MIN;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i as u32;
        }
    }
    best_idx
}

/// Greedy variant of `accept_prefix` that takes per-position argmaxes
/// (Vec<u32>) instead of full logits. ADR-028 iter-123 Shape S.
///
/// Used by `forward_decode_verify_serial`: forward_decode already
/// returns argmax (no need to materialize full logits and re-argmax).
///
/// Returns `(accept_count, model_token)` matching `accept_prefix` semantics:
/// - `accept_count` = leading `drafts[i] == model_argmaxes[i]` matches.
/// - `model_token` = `model_argmaxes[accept_count]` (the "free" extra token).
///
/// Contract identical to `accept_prefix(drafts, &one_hot_at_each(argmaxes))`
/// but skips the O(K × vocab) one-hot allocation.
pub fn accept_prefix_argmax(drafts: &[u32], model_argmaxes: &[u32]) -> (usize, u32) {
    if model_argmaxes.is_empty() {
        return (0, 0);
    }
    let mut accept_count = 0;
    for i in 0..drafts.len() {
        if i >= model_argmaxes.len() {
            break;
        }
        if model_argmaxes[i] == drafts[i] {
            accept_count += 1;
        } else {
            return (accept_count, model_argmaxes[i]);
        }
    }
    if accept_count < model_argmaxes.len() {
        (accept_count, model_argmaxes[accept_count])
    } else {
        (accept_count, *model_argmaxes.last().unwrap())
    }
}

/// Pure KV-rollback math. ADR-028 iter-123 Shape S contract.
///
/// Given a per-layer KV-cache cursor `(write_pos, seq_len)` with
/// `capacity` slots and `is_sliding` mode, compute the new cursor
/// after rolling back `trim` writes.
///
/// - **Full attention** (`is_sliding=false`): `write_pos` is monotonic
///   from 0; rollback subtracts. `seq_len` decreases by the same amount.
/// - **Sliding window** (`is_sliding=true`): `write_pos` is modulo
///   `capacity`; rollback steps back with wrap-around. `seq_len` still
///   decreases monotonically (caller invariant: `seq_len ≤ capacity`).
///
/// `trim` is clamped to `seq_len` — over-rollback is a no-op past 0.
pub fn rollback_kv_state(
    write_pos: usize,
    seq_len: usize,
    capacity: usize,
    is_sliding: bool,
    trim: usize,
) -> (usize, usize) {
    let trim = trim.min(seq_len);
    let new_seq_len = seq_len - trim;
    let new_write_pos = if is_sliding {
        if capacity == 0 {
            0
        } else {
            // Wrap with: new = (old - trim mod cap + cap) mod cap.
            (write_pos + capacity - (trim % capacity)) % capacity
        }
    } else {
        write_pos.saturating_sub(trim)
    };
    (new_write_pos, new_seq_len)
}
