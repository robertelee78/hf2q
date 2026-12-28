//! ADR-037 Phase E5a — Tree-walk-accept algorithm.
//!
//! Given an `ExpandedTree` (from Phase E4a `expand_dynamic_tree`) and
//! the verifier's per-tree-node argmaxes (greedy next-token from each
//! node's context), find the LONGEST matching path from the root.
//!
//! ## Algorithm
//!
//! ```text
//! accepted = [0]                  // root always accepted
//! current = 0
//! loop:
//!     target = verifier_argmax[current]
//!     // find unique child c of current where tree.tokens[c] == target
//!     match tree.children_of(current).find(|c| tokens[c] == target):
//!         None: break             // verifier rejected — walk ends
//!         Some(c):
//!             accepted.push(c)
//!             current = c
//! return accepted
//! ```
//!
//! ## Semantics
//!
//! - `verifier_argmax[i]` is the token the verifier picks GREEDILY
//!   as the next token after position `i`. For tree decoding, the
//!   verifier runs once over all tree-node positions and emits one
//!   argmax per node.
//! - `tree.tokens[i]` for non-root `i` is the token the DRAFTER
//!   proposed at this tree node (as a candidate next-token from
//!   parent[i]).
//! - Acceptance: a draft node `i` is "accepted" iff
//!   `tree.tokens[i] == verifier_argmax[parent[i]]` — i.e. the
//!   drafter's proposal matches what the verifier would have
//!   greedy-decoded next from the parent.
//! - The walk takes the longest matching chain starting from the
//!   root. Branches that don't match are skipped (no fall-back to
//!   siblings).
//!
//! ## Edge cases
//!
//! - **Empty accept**: verifier rejects root's first-step prediction
//!   → walk returns `[0]` (just root).
//! - **Full chain**: every step matches → walk reaches a leaf.
//! - **Multiple children with same token**: per Phase E4a contract,
//!   `expand_dynamic_tree` produces unique tokens per `predict_topk`
//!   call (each top-K must have distinct tokens). At each parent
//!   the children's tokens ARE unique. The `find` is therefore
//!   unambiguous.

use super::dynamic_tree::ExpandedTree;
use anyhow::{ensure, Result};

/// Walk the tree and return the accepted node indices in order from root.
///
/// # Arguments
/// * `tree`: from `expand_dynamic_tree` (Phase E4a).
/// * `verifier_argmax`: greedy argmax tokens per tree-node position.
///   Length must equal `tree.len()`.
///
/// # Returns
/// `Vec<usize>` of accepted tree-node indices in walk order. Always
/// starts with `[0]` (root). May contain only `[0]` (empty accept
/// past root) or up to `tree.len()` elements (full accept).
///
/// # Errors
/// - `verifier_argmax.len() != tree.len()`: shape mismatch.
/// - `tree.validate()` fails: corrupt input.
pub fn walk_tree_accept(tree: &ExpandedTree, verifier_argmax: &[u32]) -> Result<Vec<usize>> {
    tree.validate()?;
    ensure!(
        verifier_argmax.len() == tree.len(),
        "walk_tree_accept: verifier_argmax len {} != tree.len() {}",
        verifier_argmax.len(),
        tree.len()
    );
    let mut accepted: Vec<usize> = Vec::with_capacity(tree.len());
    accepted.push(0); // root
    let mut current: usize = 0;
    loop {
        let target = verifier_argmax[current];
        // Find unique child of `current` whose drafted token matches.
        // Per Phase E4a contract, tokens are unique per top-K, so
        // children of any given parent have distinct tokens.
        let next: Option<usize> = (current + 1..tree.len())
            .find(|&c| tree.parents[c] == Some(current) && tree.tokens[c] == target);
        match next {
            None => break,
            Some(c) => {
                accepted.push(c);
                current = c;
            }
        }
    }
    Ok(accepted)
}

/// Result-like summary of an accept-walk. Wraps the indices with
/// convenience accessors.
///
/// Fields are private to prevent constructing invalid summaries
/// (codex /cfa E5a Minor 2026-05-22: public fields let callers
/// build `AcceptWalk { accepted: vec![999], tree: &t }` where 999
/// > t.len() — accessors would then panic on out-of-range indices).
/// Use [`walk_and_summarize`] to construct.
#[derive(Debug, Clone)]
pub struct AcceptWalk<'tree> {
    accepted: Vec<usize>,
    tree: &'tree ExpandedTree,
}

impl<'tree> AcceptWalk<'tree> {
    /// Borrow the accepted indices.
    pub fn accepted(&self) -> &[usize] {
        &self.accepted
    }
    /// Borrow the backing tree.
    pub fn tree(&self) -> &ExpandedTree {
        self.tree
    }
    /// Number of accepted nodes including root. Always >= 1 since
    /// `walk_tree_accept` always includes root.
    pub fn len(&self) -> usize {
        self.accepted.len()
    }
    /// Always `false` for any `AcceptWalk` constructed via
    /// `walk_and_summarize` (root is always present). Retained for
    /// API completeness.
    pub fn is_empty(&self) -> bool {
        self.accepted.is_empty()
    }
    /// Number of DRAFTED tokens accepted (excludes root, which is the
    /// target's last-generated token, not a draft).
    pub fn drafted_accepted(&self) -> usize {
        self.accepted.len().saturating_sub(1)
    }
    /// Token sequence along the accept path (root first).
    pub fn tokens(&self) -> Vec<u32> {
        self.accepted.iter().map(|&i| self.tree.tokens[i]).collect()
    }
    /// Depth of the deepest accepted node (root depth = 0).
    pub fn max_depth(&self) -> usize {
        self.accepted
            .iter()
            .map(|&i| self.tree.depths[i])
            .max()
            .unwrap_or(0)
    }
}

/// Convenience: walk + wrap in `AcceptWalk`.
pub fn walk_and_summarize<'a>(
    tree: &'a ExpandedTree,
    verifier_argmax: &[u32],
) -> Result<AcceptWalk<'a>> {
    let accepted = walk_tree_accept(tree, verifier_argmax)?;
    Ok(AcceptWalk { accepted, tree })
}
