//! ADR-037 Phase E4a — Dynamic tree expansion (EAGLE-2 lineage).
//!
//! Best-first tree expansion: maintain a max-heap of tree nodes
//! ordered by cumulative log-probability from the root; repeatedly
//! pop the highest-scoring node, ask the drafter for its top-K
//! children, push them onto the heap. Stop when the total tree size
//! reaches `budget` or every reachable node has been explored.
//!
//! ## Algorithm rationale
//!
//! Per the EAGLE-2 paper (Li et al. 2024b), a FIXED-shape tree wastes
//! verification budget on low-confidence branches. The dynamic
//! variant reallocates budget from low-confidence subtrees to
//! high-confidence ones. At long context — where confidence
//! distribution is skewed — this recovers accept rate that static
//! Medusa-style trees lose.
//!
//! Best-first expansion (this implementation) is one of two common
//! variants; the other is "expand-all-then-prune". Both produce the
//! same tree shape for non-pathological drafters. Best-first is
//! cheaper because it never builds nodes that will be pruned.
//!
//! ## Output contract (matches Phase E1 tree_attention kernel)
//!
//! `ExpandedTree`:
//! - `tokens[i]` = u32 token id at tree node i. Root (i=0) is the
//!   most-recently-generated target token.
//! - `parents[i]` = `Some(parent_idx)` for non-root, `None` for root.
//! - `depths[i]` = depth from root (root = 0).
//! - `cum_log_probs[i]` = sum of edge log-probs from root to node i.
//!   Root's cum_log_prob is 0.0.
//!
//! `build_tree_mask(prefix_len)` produces the [q_seq_len, mask_stride]
//! buffer the Phase E1 tree_attention kernel consumes (matches the
//! `build_tree_mask_from_parents` test helper at
//! `mlx-native/tests/test_tree_attention_e1_1_parity.rs`).

use super::drafter::{validate_candidates, Drafter, TreeContextView};
use anyhow::{anyhow, ensure, Result};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Configuration for [`expand_dynamic_tree`].
#[derive(Debug, Clone, Copy)]
pub struct DynamicTreeConfig {
    /// Maximum total tree nodes (including root). Default 64 per
    /// ADR-037 §4 "default 64 nodes". Must be >= 1.
    pub budget: usize,
    /// Maximum tree depth. The root is depth 0. A node at
    /// `depth == max_depth` is not expanded further. Default 8.
    pub max_depth: usize,
    /// Number of children proposed by the drafter per expansion.
    /// Default 10. Real EAGLE-3 drafters use 10-12.
    pub top_k: usize,
}

impl Default for DynamicTreeConfig {
    fn default() -> Self {
        Self {
            budget: 64,
            max_depth: 8,
            top_k: 10,
        }
    }
}

impl DynamicTreeConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.budget >= 1, "budget must be >= 1");
        ensure!(self.max_depth >= 1, "max_depth must be >= 1");
        ensure!(self.top_k >= 1, "top_k must be >= 1");
        ensure!(
            self.budget <= 8192,
            "budget {} exceeds sane upper bound 8192",
            self.budget
        );
        Ok(())
    }
}

/// Output of [`expand_dynamic_tree`].
///
/// Codex /cfa E4a Critical (2026-05-22): `cum_log_probs` is `Vec<f64>`,
/// not `Vec<f32>`. f32 accumulation at extreme depths × extreme
/// log_probs (even with `LOG_PROB_FLOOR`) can yield `f64` -> `f32`
/// cast underflow to `-inf`, which would later fail downstream
/// finite-checks despite valid input. f64 internally + at the public
/// surface is the simpler invariant to maintain.
#[derive(Debug, Clone)]
pub struct ExpandedTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<Option<usize>>,
    pub depths: Vec<usize>,
    pub cum_log_probs: Vec<f64>,
}

impl ExpandedTree {
    /// Number of nodes in the tree (>= 1; root always present).
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Build the tree-attention mask buffer.
    ///
    /// Layout matches `tree_attention.metal` contract:
    ///   `mask[(iq1 * mask_stride) + k_pos]` ∈
    ///   `{TREE_MASK_ATTENDED (0.0), TREE_MASK_MASKED (-65504.0)}`.
    ///
    /// For each tree node `i`:
    /// - Cells `[0, prefix_len)` are ATTENDED (prefix tokens are
    ///   always visible).
    /// - Cell `prefix_len + j` is ATTENDED iff `j` is the index of
    ///   node `i` or any ancestor in the tree.
    ///
    /// `mask_stride = prefix_len + tree.len()`. The buffer is sized
    /// `tree.len() * mask_stride` floats.
    ///
    /// Codex /cfa E4a Major (2026-05-22): returns `Result<Vec<f32>>`
    /// with checked arithmetic. Large prefix_len could overflow the
    /// total size on extreme shapes; previously this would panic on
    /// debug or wrap on release. Now an explicit error is returned.
    pub fn build_tree_mask(&self, prefix_len: usize) -> Result<Vec<f32>> {
        const ATTENDED: f32 = 0.0;
        const MASKED: f32 = -65504.0;
        let q = self.len();
        let mask_stride = prefix_len.checked_add(q).ok_or_else(|| {
            anyhow!(
                "build_tree_mask: prefix_len ({}) + tree.len ({}) overflows usize",
                prefix_len,
                q
            )
        })?;
        let total = q.checked_mul(mask_stride).ok_or_else(|| {
            anyhow!(
                "build_tree_mask: tree.len ({}) * mask_stride ({}) overflows usize",
                q,
                mask_stride
            )
        })?;
        let mut mask = vec![MASKED; total];
        for iq1 in 0..q {
            let row_base = iq1 * mask_stride;
            // Prefix always attended.
            for k in 0..prefix_len {
                mask[row_base + k] = ATTENDED;
            }
            // Self + ancestors. Walk parent chain.
            let mut cur = Some(iq1);
            while let Some(node) = cur {
                mask[row_base + prefix_len + node] = ATTENDED;
                cur = self.parents[node];
            }
        }
        Ok(mask)
    }

    /// Verify internal consistency (debug/test aid). Checks:
    /// - len() consistent across vecs
    /// - exactly one root (parents[i] == None for exactly one i)
    /// - root is at index 0
    /// - parent[i] < i for i > 0 (topological order)
    /// - depth[i] == depth[parent[i]] + 1
    /// - cum_log_probs are finite
    pub fn validate(&self) -> Result<()> {
        let n = self.len();
        ensure!(n >= 1, "tree is empty");
        ensure!(
            self.parents.len() == n && self.depths.len() == n && self.cum_log_probs.len() == n,
            "tree vec lengths inconsistent"
        );
        ensure!(
            self.parents[0].is_none(),
            "root (index 0) must have no parent"
        );
        ensure!(self.depths[0] == 0, "root depth must be 0");
        ensure!(
            self.cum_log_probs[0] == 0.0_f64,
            "root cum_log_prob must be exactly 0.0"
        );
        for i in 1..n {
            let p =
                self.parents[i].ok_or_else(|| anyhow!("non-root node {} must have a parent", i))?;
            ensure!(
                p < i,
                "parents[{}] = {} violates topological order (parent must precede child)",
                i,
                p
            );
            ensure!(
                self.depths[i] == self.depths[p] + 1,
                "depths[{}] = {} but depths[parent={}] + 1 = {}",
                i,
                self.depths[i],
                p,
                self.depths[p] + 1
            );
            ensure!(
                self.cum_log_probs[i].is_finite(),
                "cum_log_probs[{}] is not finite",
                i
            );
        }
        Ok(())
    }
}

/// Pending-admission heap entry. Codex /cfa E4a Critical 1 fix
/// (2026-05-22): the algorithm uses a "pending candidate" heap, NOT a
/// "committed node" heap. Each heap entry is a CANDIDATE we MIGHT
/// admit — the heap orders candidates by their `would-be` cumulative
/// log-prob from root, so admission is GLOBALLY best-first (not just
/// locally best-first within each parent's batch).
///
/// Without this, batch-committing a parent's top-K children before
/// considering grandchildren of a higher-prob sibling-of-the-parent
/// would admit lower-prob nodes ahead of higher-prob ones — violating
/// EAGLE-2's published "best-first" admission guarantee.
#[derive(Debug, Clone, Copy)]
struct PendingCandidate {
    parent_idx: usize,
    token: u32,
    cum_log_prob: f64,
    /// Insertion sequence number for deterministic tiebreaks. Earlier
    /// insertions win ties so test fixtures are reproducible.
    seq: usize,
}

impl PartialEq for PendingCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cum_log_prob == other.cum_log_prob && self.seq == other.seq
    }
}
impl Eq for PendingCandidate {}
impl Ord for PendingCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is max-heap. Highest cum_log_prob wins. Tiebreak:
        // SMALLER seq wins (insert-order, deterministic).
        self.cum_log_prob
            .partial_cmp(&other.cum_log_prob)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}
impl PartialOrd for PendingCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Expand a dynamic tree starting from `root_token`.
///
/// Algorithm: GLOBALLY best-first expansion via a pending-candidate
/// heap ordered by cumulative log-prob from root.
///
/// 1. Push root, expand it once to seed the heap with its top-K children.
/// 2. Loop until budget reached or heap empty:
///    a. Pop the globally-best pending candidate.
///    b. ADMIT it as a new tree node (with proper parent / depth /
///       cum_log_prob).
///    c. If the new node is below max_depth, query the drafter for ITS
///       top-K children and push them onto the heap as new pending
///       candidates.
///
/// This guarantees that every admitted non-root node has the highest
/// cumulative log-prob of any node that COULD be admitted next — the
/// global best-first invariant from the EAGLE-2 paper.
pub fn expand_dynamic_tree<D: Drafter>(
    root_token: u32,
    drafter: &mut D,
    cfg: &DynamicTreeConfig,
) -> Result<ExpandedTree> {
    cfg.validate()?;

    let mut tokens: Vec<u32> = Vec::with_capacity(cfg.budget);
    let mut parents: Vec<Option<usize>> = Vec::with_capacity(cfg.budget);
    let mut depths: Vec<usize> = Vec::with_capacity(cfg.budget);
    let mut cum: Vec<f64> = Vec::with_capacity(cfg.budget);

    // Root.
    tokens.push(root_token);
    parents.push(None);
    depths.push(0);
    cum.push(0.0);

    let mut heap = BinaryHeap::<PendingCandidate>::new();
    let mut seq_counter: usize = 0;

    // Seed the heap by expanding the root once (if budget > 1 AND max_depth >= 1).
    if cfg.budget > 1 && cfg.max_depth >= 1 {
        let view = TreeContextView {
            tokens: &tokens,
            parents: &parents,
        };
        let candidates = drafter.predict_topk(view, 0, cfg.top_k)?;
        validate_candidates(&candidates, cfg.top_k)?;
        for cand in candidates {
            let child_cum = cand.log_prob as f64;
            ensure!(
                child_cum.is_finite(),
                "seed cum_log_prob not finite: {}",
                child_cum
            );
            heap.push(PendingCandidate {
                parent_idx: 0,
                token: cand.token,
                cum_log_prob: child_cum,
                seq: seq_counter,
            });
            seq_counter += 1;
        }
    }

    // Globally best-first admission loop.
    while tokens.len() < cfg.budget {
        let Some(pending) = heap.pop() else {
            break; // queue exhausted
        };
        // Admit this candidate as a new tree node.
        let parent_idx = pending.parent_idx;
        let child_idx = tokens.len();
        let new_depth = depths[parent_idx] + 1;
        tokens.push(pending.token);
        parents.push(Some(parent_idx));
        depths.push(new_depth);
        cum.push(pending.cum_log_prob);

        // Only expand if we'll potentially admit more children. When
        // tokens.len() == cfg.budget after the admit above, the next
        // loop iter exits anyway; calling the drafter to produce
        // candidates we'll never admit is wasted work AND lets buggy
        // tests with under-specified scripts crash unnecessarily.
        if tokens.len() < cfg.budget && new_depth < cfg.max_depth {
            let view = TreeContextView {
                tokens: &tokens,
                parents: &parents,
            };
            let candidates = drafter.predict_topk(view, child_idx, cfg.top_k)?;
            validate_candidates(&candidates, cfg.top_k)?;
            let parent_cum = cum[child_idx];
            for cand in candidates {
                let child_cum = parent_cum + (cand.log_prob as f64);
                ensure!(
                    child_cum.is_finite(),
                    "cumulative log_prob overflowed at depth {} (parent_cum={}, edge={})",
                    new_depth + 1,
                    parent_cum,
                    cand.log_prob
                );
                heap.push(PendingCandidate {
                    parent_idx: child_idx,
                    token: cand.token,
                    cum_log_prob: child_cum,
                    seq: seq_counter,
                });
                seq_counter += 1;
            }
        }
    }

    let out = ExpandedTree {
        tokens,
        parents,
        depths,
        cum_log_probs: cum,
    };
    out.validate()
        .map_err(|e| anyhow!("expand_dynamic_tree produced invalid tree: {}", e))?;
    Ok(out)
}

// ----------------------------------------------------------------
// Phase E6 (2026-05-22) — cache-aware orchestrator (tree-mask design).
// ----------------------------------------------------------------
//
// `expand_dynamic_tree_with_cache` extends best-first dynamic tree
// expansion to drive a drafter KV cache. The cache grows monotonically
// throughout expansion — never rolled back during the tree walk. Each
// predict_topk uses a tree-aware attention mask that selects only the
// ancestor chain of the expanding node (the drafter implementation
// computes this mask from its own tree-node→cache-slot mapping).
//
// ## Why monotonic growth (not rollback)
//
// An earlier (buggy) iteration rolled back the cache when expansion
// moved between branches. The bug: rolling back to expand sibling A2
// drops A1's K/V; later admissions of A1's descendants (B1, B2, ...)
// then have NO ANCESTOR K/V to attend to. The tree-mask design avoids
// this by keeping ALL admitted nodes in cache; per-call mask selects
// the relevant ancestors.

/// Trait abstracting the cache-control surface that
/// `expand_dynamic_tree_with_cache` needs.
pub trait CacheControlDrafter: Drafter {
    /// Returns current cache length. `0` when no cache is attached.
    fn cache_len(&self) -> usize;
    /// Reset cache to empty.
    fn clear_cache(&mut self);
}

/// Cache-aware dynamic tree expansion (tree-mask design).
///
/// Best-first algorithm identical to `expand_dynamic_tree`; the only
/// addition is calling `drafter.clear_cache()` at entry. The drafter
/// implementation maintains the tree-node→cache-slot mapping and
/// builds tree-aware masks inside its `predict_topk` — the
/// orchestrator does not see the cache directly.
///
/// # Cache state contract
///
/// At entry: drafter cache is cleared. At exit: cache holds K/V for
/// EVERY admitted-and-expanded node (cache.len() == count of internal
/// tree nodes). Caller should rollback to keep only the accepted path
/// after tree-walk-accept.
pub fn expand_dynamic_tree_with_cache<D: CacheControlDrafter>(
    root_token: u32,
    drafter: &mut D,
    cfg: &DynamicTreeConfig,
) -> Result<ExpandedTree> {
    cfg.validate()?;

    // Cache must start clean.
    drafter.clear_cache();

    let mut tokens: Vec<u32> = Vec::with_capacity(cfg.budget);
    let mut parents: Vec<Option<usize>> = Vec::with_capacity(cfg.budget);
    let mut depths: Vec<usize> = Vec::with_capacity(cfg.budget);
    let mut cum: Vec<f64> = Vec::with_capacity(cfg.budget);

    // Root.
    tokens.push(root_token);
    parents.push(None);
    depths.push(0);
    cum.push(0.0);

    let mut heap = BinaryHeap::<PendingCandidate>::new();
    let mut seq_counter: usize = 0;

    // Seed by expanding the root. Drafter records root's cache slot.
    if cfg.budget > 1 && cfg.max_depth >= 1 {
        let view = TreeContextView {
            tokens: &tokens,
            parents: &parents,
        };
        let candidates = drafter.predict_topk(view, 0, cfg.top_k)?;
        validate_candidates(&candidates, cfg.top_k)?;
        debug_assert_eq!(drafter.cache_len(), 1);

        for cand in candidates {
            let child_cum = cand.log_prob as f64;
            ensure!(
                child_cum.is_finite(),
                "seed cum_log_prob not finite: {}",
                child_cum
            );
            heap.push(PendingCandidate {
                parent_idx: 0,
                token: cand.token,
                cum_log_prob: child_cum,
                seq: seq_counter,
            });
            seq_counter += 1;
        }
    }

    while tokens.len() < cfg.budget {
        let Some(pending) = heap.pop() else {
            break;
        };
        let parent_idx = pending.parent_idx;
        let child_idx = tokens.len();
        let new_depth = depths[parent_idx] + 1;
        tokens.push(pending.token);
        parents.push(Some(parent_idx));
        depths.push(new_depth);
        cum.push(pending.cum_log_prob);

        // Only expand if we'll potentially admit more children.
        if tokens.len() < cfg.budget && new_depth < cfg.max_depth {
            // Tree-mask design: cache grows monotonically; no rollback.
            // Drafter's predict_topk builds the tree-aware mask
            // internally from its tree_node_cache_slot mapping.
            let view = TreeContextView {
                tokens: &tokens,
                parents: &parents,
            };
            let candidates = drafter.predict_topk(view, child_idx, cfg.top_k)?;
            validate_candidates(&candidates, cfg.top_k)?;

            let parent_cum = cum[child_idx];
            for cand in candidates {
                let child_cum = parent_cum + (cand.log_prob as f64);
                ensure!(
                    child_cum.is_finite(),
                    "cumulative log_prob overflowed at depth {} (parent_cum={}, edge={})",
                    new_depth + 1,
                    parent_cum,
                    cand.log_prob
                );
                heap.push(PendingCandidate {
                    parent_idx: child_idx,
                    token: cand.token,
                    cum_log_prob: child_cum,
                    seq: seq_counter,
                });
                seq_counter += 1;
            }
        }
    }

    let out = ExpandedTree {
        tokens,
        parents,
        depths,
        cum_log_probs: cum,
    };
    out.validate().map_err(|e| {
        anyhow!(
            "expand_dynamic_tree_with_cache produced invalid tree: {}",
            e
        )
    })?;
    Ok(out)
}
