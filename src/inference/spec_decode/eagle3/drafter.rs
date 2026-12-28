//! ADR-037 Phase E4a — Drafter abstraction for dynamic tree expansion.
//!
//! Defines the `Drafter` trait that `dynamic_tree::expand_dynamic_tree`
//! consumes. The trait is intentionally minimal:
//!
//! ```text
//! given a parent tree-node-idx and a top-K budget,
//! return Vec<(token, log_prob)> for the K most-likely next tokens.
//! ```
//!
//! The trait makes the tree-expansion algorithm independently testable
//! without a GPU drafter forward (Phase E4b). The real GPU drafter
//! will implement this trait once Phase E4b ships.
//!
//! ## Why parent_node_idx and not a token path
//!
//! EAGLE-3 drafters maintain their OWN KV cache (separate from the
//! target's). The cache is keyed by tree-node-idx so the drafter can
//! efficiently reuse the cached state along the parent chain rather
//! than re-running the full path on every call. The trait API
//! reflects this — the drafter implementation knows how to look up
//! the cached state for `parent_node_idx`.
//!
//! ## Numerical contract
//!
//! - Returned `log_prob` values MUST be finite (no NaN, no +/-inf).
//!   Drafter implementations should clamp at the boundary (e.g.
//!   replace -inf with `LOG_PROB_FLOOR`). The expansion algorithm
//!   uses these as keys in a priority queue; NaN would corrupt the
//!   heap invariant.
//! - Returned tokens MUST be unique within a single `predict_topk` call.
//!   Duplicates within the top-K would create incoherent tree branches.

use anyhow::{ensure, Result};

/// One candidate next-token prediction from the drafter.
///
/// `log_prob` is the natural log of the drafter's posterior P(token |
/// path), NOT the raw logit. Must be finite (asserted at use sites).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftCandidate {
    pub token: u32,
    pub log_prob: f32,
}

/// Minimum log-prob floor — any drafter implementation that would emit
/// `log_prob == -inf` (e.g. from `log(0)`) must clamp at this value.
/// `f32::MIN / 2` is finite, deeply negative, and survives downstream
/// `f64` accumulation without overflow.
pub const LOG_PROB_FLOOR: f32 = f32::MIN / 2.0;

/// Borrowed view of the tree-so-far, passed to the drafter.
///
/// Codex /cfa E4a Major (2026-05-22): the drafter needs to know the
/// PATH from root to the node it's expanding (so it can compute the
/// correct hidden state via its own KV cache). Passing parent_node_idx
/// alone is insufficient — the drafter would need an out-of-band
/// way to know which token was assigned to which tree-node-idx. This
/// view bundles the info the drafter needs to walk the parent chain.
#[derive(Debug, Clone, Copy)]
pub struct TreeContextView<'a> {
    /// Token id at each committed tree-node-idx, in commit order.
    /// `tokens[0]` is the root token.
    pub tokens: &'a [u32],
    /// Parent tree-node-idx for each committed node; `None` for root.
    pub parents: &'a [Option<usize>],
}

impl<'a> TreeContextView<'a> {
    /// Walk from `node_idx` up to root, returning tokens along the
    /// path (root first, then walk down to `node_idx`).
    pub fn path_tokens(&self, node_idx: usize) -> Vec<u32> {
        let mut rev: Vec<u32> = Vec::new();
        let mut cur = Some(node_idx);
        while let Some(i) = cur {
            rev.push(self.tokens[i]);
            cur = self.parents[i];
        }
        rev.reverse();
        rev
    }
}

/// Drafter abstraction consumed by dynamic-tree expansion.
///
/// `&mut self` so implementations can maintain a per-call KV cache.
pub trait Drafter {
    /// Predict the top-K next tokens that would follow `node_to_expand`
    /// in the current tree.
    ///
    /// `tree` provides the committed tree-so-far (tokens + parents) so
    /// the drafter can walk the parent chain to determine the
    /// conditioning context. `node_to_expand` is the node whose
    /// CHILDREN we want to predict.
    ///
    /// For the ROOT call (`node_to_expand == 0`, depth 0), the drafter
    /// conditions on the target model's hidden state at the
    /// most-recently-generated token (tokens[0]).
    ///
    /// Returns up to `top_k` candidates ordered by `log_prob`
    /// descending. May return fewer than `top_k` if the drafter's
    /// effective vocabulary is smaller (rare in practice).
    fn predict_topk(
        &mut self,
        tree: TreeContextView<'_>,
        node_to_expand: usize,
        top_k: usize,
    ) -> Result<Vec<DraftCandidate>>;
}

/// ADR-037 Phase E4b.10a (2026-05-22) — CPU-side top-K extraction
/// from F32 logits. Used by GPU drafter implementations after
/// downloading the lm_head output to convert logits → top-K
/// DraftCandidates conforming to the Phase E4a contract.
///
/// Algorithm:
/// 1. Compute log_softmax for numerical-stable log probabilities:
///        max_logit = max(logits)
///        log_sumexp = max_logit + log(sum(exp(logits - max_logit)))
///        log_prob[i] = logits[i] - log_sumexp
/// 2. Partial sort by log_prob descending via BinaryHeap of size K.
/// 3. Clamp any extreme log_probs at `LOG_PROB_FLOOR` so the
///    expansion algorithm's finite-check (per `validate_candidates`)
///    passes even at deep-tail tokens with log_prob ≈ -inf.
///
/// Complexity: O(V log K) where V = vocab_size, K = top_k.
///
/// # Errors
/// Returns `Err` if:
/// - `row_logits` is empty
/// - `top_k` is 0
/// - any logit is non-finite (NaN/inf — drafter contract requires
///   finite inputs; the lm_head GEMM should not produce these on
///   sane weights)
///
/// # Returns
/// Up to `top_k` candidates ordered by log_prob descending,
/// passing `validate_candidates`. May return fewer than `top_k`
/// if `row_logits.len() < top_k`.
pub fn extract_top_k_from_row_logits(
    row_logits: &[f32],
    top_k: usize,
) -> Result<Vec<DraftCandidate>> {
    ensure!(!row_logits.is_empty(), "extract_top_k: row_logits is empty");
    ensure!(top_k > 0, "extract_top_k: top_k must be > 0");

    // Validate finite logits (drafter contract).
    for (i, &v) in row_logits.iter().enumerate() {
        ensure!(
            v.is_finite(),
            "extract_top_k: row_logits[{}] = {} is not finite",
            i,
            v
        );
    }

    // Reject vocab sizes that don't fit in u32 (DraftCandidate.token is u32).
    ensure!(
        row_logits.len() <= (u32::MAX as usize),
        "extract_top_k: row_logits.len() ({}) exceeds u32::MAX",
        row_logits.len()
    );

    let effective_k = top_k.min(row_logits.len());

    // Compute log_sumexp in f64 for stability.
    let max_logit: f32 = row_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp: f64 = 0.0;
    for &v in row_logits.iter() {
        sum_exp += ((v - max_logit) as f64).exp();
    }
    // sum_exp >= 1 (since e^0 = 1 contributed by max_logit).
    let log_sumexp = (max_logit as f64) + sum_exp.ln();

    // Partial sort via min-heap of size K: pop smallest each iteration
    // when heap is full and new item is larger. `BinaryHeap` is a
    // max-heap by default; wrap in `Reverse` to make it a min-heap.
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    // Codex /cfa E4b.10a Major (2026-05-22): select using UNCLAMPED
    // f64 log-probs; clamp only at materialization. Pre-selection
    // clamping was collapsing distinct tail log_probs to LOG_PROB_FLOOR,
    // causing tie-break to pick smaller-token instead of mathematically
    // higher logit (e.g. logits=[0.0, -3e38, -2e38], top_k=2 should
    // keep tokens 0 and 2; pre-clamp clamped both -3e38 and -2e38 to
    // floor → tie-break picked 1 instead of 2).
    //
    // Tie-break: smaller token wins on log_prob equality
    // (deterministic, matches typical argmax behavior). Ord
    // implemented via partial_cmp; the f64 inputs are guaranteed
    // finite by the log_sumexp computation above (max_logit and
    // sum_exp >= 1 ensure log_sumexp is finite, so log_prob =
    // logit - log_sumexp is finite).
    #[derive(Debug, Clone, Copy)]
    struct LogProbTokenF64 {
        log_prob: f64,
        token: u32,
    }
    impl PartialEq for LogProbTokenF64 {
        fn eq(&self, other: &Self) -> bool {
            self.log_prob == other.log_prob && self.token == other.token
        }
    }
    impl Eq for LogProbTokenF64 {}
    impl Ord for LogProbTokenF64 {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.log_prob
                .partial_cmp(&other.log_prob)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| other.token.cmp(&self.token))
        }
    }
    impl PartialOrd for LogProbTokenF64 {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut heap: BinaryHeap<Reverse<LogProbTokenF64>> = BinaryHeap::with_capacity(effective_k + 1);
    for (i, &v) in row_logits.iter().enumerate() {
        let log_prob = (v as f64) - log_sumexp;
        let candidate = LogProbTokenF64 {
            log_prob,
            token: i as u32,
        };
        if heap.len() < effective_k {
            heap.push(Reverse(candidate));
        } else if let Some(Reverse(min)) = heap.peek() {
            if candidate > *min {
                heap.pop();
                heap.push(Reverse(candidate));
            }
        }
    }

    // Drain heap → sort descending by log_prob, then clamp at floor
    // when materializing DraftCandidate (so the Phase E4a finite
    // contract is satisfied without losing ordering information).
    let mut out: Vec<DraftCandidate> = heap
        .into_iter()
        .map(|Reverse(lpt)| {
            // Clamp at floor; for valid finite f64 in the typical
            // log-softmax range this is a no-op.
            let lp = if lpt.log_prob.is_finite() {
                (lpt.log_prob as f32).max(LOG_PROB_FLOOR)
            } else {
                LOG_PROB_FLOOR
            };
            DraftCandidate {
                token: lpt.token,
                log_prob: lp,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        b.log_prob
            .partial_cmp(&a.log_prob)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.token.cmp(&b.token))
    });
    Ok(out)
}

/// Validate a `predict_topk` result. Used by the expansion algorithm
/// at every drafter call site so a buggy drafter implementation
/// fails fast with a clear diagnostic rather than corrupting the
/// priority queue.
pub fn validate_candidates(candidates: &[DraftCandidate], top_k: usize) -> Result<()> {
    ensure!(
        candidates.len() <= top_k,
        "drafter returned {} candidates, exceeds top_k {}",
        candidates.len(),
        top_k
    );
    // Finite-log-prob contract.
    for (i, c) in candidates.iter().enumerate() {
        ensure!(
            c.log_prob.is_finite(),
            "candidate[{}].log_prob = {} is not finite",
            i,
            c.log_prob
        );
    }
    // Unique tokens.
    let mut seen = std::collections::HashSet::with_capacity(candidates.len());
    for (i, c) in candidates.iter().enumerate() {
        ensure!(
            seen.insert(c.token),
            "candidate[{}].token = {} duplicated in top-K",
            i,
            c.token
        );
    }
    // Sorted descending by log_prob (drafter contract — required so
    // best-first expansion can short-circuit on budget exhaustion).
    for w in candidates.windows(2) {
        ensure!(
            w[0].log_prob >= w[1].log_prob,
            "candidates must be sorted descending by log_prob, got {} then {}",
            w[0].log_prob,
            w[1].log_prob
        );
    }
    Ok(())
}

/// Deterministic mock drafter for tree-expansion algorithm tests.
///
/// Behavior: at node `i`, returns top-K candidates with tokens
/// `((i * 1000 + j) % vocab_size, base_log_prob - j * 0.5)` for j in
/// 0..top_k. The slope `-0.5` makes deeper paths exponentially less
/// likely, exercising the priority queue's ordering. The token
/// formula gives unique tokens per node.
///
/// To create biased trees (where some paths cumulatively score higher
/// than others), use [`BiasedMockDrafter`] instead.
#[derive(Debug, Clone)]
pub struct MockDrafter {
    pub vocab_size: u32,
    pub base_log_prob: f32,
    pub log_prob_slope: f32,
}

impl Default for MockDrafter {
    fn default() -> Self {
        Self {
            vocab_size: 32_000,
            base_log_prob: -0.5,
            log_prob_slope: -0.5,
        }
    }
}

impl Drafter for MockDrafter {
    fn predict_topk(
        &mut self,
        _tree: TreeContextView<'_>,
        node_to_expand: usize,
        top_k: usize,
    ) -> Result<Vec<DraftCandidate>> {
        let mut out = Vec::with_capacity(top_k);
        for j in 0..top_k {
            let token = ((node_to_expand * 1000 + j) as u32) % self.vocab_size;
            let log_prob = self.base_log_prob + (j as f32) * self.log_prob_slope;
            out.push(DraftCandidate { token, log_prob });
        }
        Ok(out)
    }
}

/// Biased mock drafter — produces non-uniform `log_prob` so the
/// priority queue's ordering is empirically exercised.
///
/// At node `i`, candidate `j` gets:
///   `log_prob = if i in bias_nodes then -0.1 else (base_log_prob + j * slope)`
///
/// So `bias_nodes` get a SHALLOW slope and quickly accumulate higher
/// cumulative log-prob, while non-biased nodes follow the normal
/// steep slope. This makes the dynamic tree EXPAND deeper down the
/// biased subtree (the EAGLE-2 intuition).
#[derive(Debug, Clone)]
pub struct BiasedMockDrafter {
    pub vocab_size: u32,
    pub base_log_prob: f32,
    pub log_prob_slope: f32,
    pub bias_nodes: std::collections::HashSet<usize>,
}

impl Drafter for BiasedMockDrafter {
    fn predict_topk(
        &mut self,
        _tree: TreeContextView<'_>,
        node_to_expand: usize,
        top_k: usize,
    ) -> Result<Vec<DraftCandidate>> {
        let mut out = Vec::with_capacity(top_k);
        let is_biased = self.bias_nodes.contains(&node_to_expand);
        for j in 0..top_k {
            let token = ((node_to_expand * 1000 + j + 7) as u32) % self.vocab_size;
            let log_prob = if is_biased {
                -0.1 + (j as f32) * (-0.05)
            } else {
                self.base_log_prob + (j as f32) * self.log_prob_slope
            };
            out.push(DraftCandidate { token, log_prob });
        }
        Ok(out)
    }
}
