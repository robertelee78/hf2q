//! N-gram speculative decode proposer (ADR-029 Phase 1).
//!
//! Pure CPU KMP-style longest-prefix-suffix matching. Proposes K
//! draft tokens by:
//! 1. Reversing the token sequence (suffix-match becomes prefix-match).
//! 2. KMP scan to find the longest prefix-of-tokens that is also a
//!    suffix at some earlier position in the reversed view.
//! 3. The K tokens immediately following that earlier occurrence in
//!    the original sequence are the draft.
//!
//! Bit-faithful Rust port of
//! `/opt/vllm/vllm/v1/spec_decode/ngram_proposer.py`
//! `_find_longest_matched_ngram_and_propose_tokens` (lines 198-285,
//! commit-pinned 2026-05-09).
//!
//! No proposal is committed without target verification. The legacy KMP
//! proposer remains available to CLI speculative decode; the OpenAI Qwen
//! server uses the request-owned [`HistoryLookupIndex`] under
//! `HF2Q_QWEN_SPECULATION=auto`, with an independent measured cost gate.

use std::collections::HashMap;

/// Configuration for the n-gram proposer.
#[derive(Debug, Clone, Copy)]
pub struct NgramConfig {
    /// Minimum n-gram length to match (inclusive).
    pub min_ngram: usize,
    /// Maximum n-gram length to match (inclusive). Caps the LPS table size.
    pub max_ngram: usize,
    /// Number of draft tokens to propose after the matched n-gram.
    pub k: usize,
    /// Maximum model context length (drafts truncated so we never propose
    /// past `max_model_len`).
    pub max_model_len: usize,
}

/// Request-history lookup configuration for long-context assistant traffic.
///
/// This is deliberately separate from [`NgramConfig`].  The legacy proposer
/// above reproduces vLLM's short n-gram algorithm, including its historical
/// tie-breaking.  Lookup drafting has a different contract: match a longer
/// suffix and copy the continuation from its *most recent* prior occurrence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HistoryLookupConfig {
    /// Shortest suffix considered useful enough to draft from.
    pub min_match: usize,
    /// Longest suffix examined. Longer matches win.
    pub max_match: usize,
    /// Maximum continuation length returned to the verifier.
    pub max_draft_tokens: usize,
    /// Maximum model context length.
    pub max_model_len: usize,
}

impl HistoryLookupConfig {
    /// Conservative Apple-Silicon starting point.
    ///
    /// The 6..=12 match range follows the useful long-context lookup regime.
    /// Three is the qualified fixed MTP depth and starting verifier-width
    /// ceiling. Any larger width requires a matched local correctness and
    /// throughput benchmark.
    pub fn default_for_decode(max_model_len: usize) -> Self {
        Self {
            min_match: 6,
            max_match: 12,
            max_draft_tokens: 3,
            max_model_len,
        }
    }
}

impl NgramConfig {
    /// Default per ADR-028 iter-99 vLLM/dflash literature (K=3 optimal,
    /// n-grams 1..3 covering most natural-language repetitions).
    pub fn default_for_decode(max_model_len: usize) -> Self {
        Self {
            min_ngram: 1,
            max_ngram: 3,
            k: 3,
            max_model_len,
        }
    }
}

/// Propose up to K draft tokens by finding the longest n-gram in
/// `[min_ngram, max_ngram]` that matches the suffix of `tokens` and
/// returning the K tokens that followed an earlier occurrence.
///
/// Returns an empty `Vec` when no valid n-gram exists or when the
/// sequence is at the model-length limit.
///
/// # Algorithm
///
/// Reverses `tokens` so suffix-matching becomes prefix-matching.
/// Then runs KMP's failure-function build to compute, for each
/// position `i`, the longest prefix of `reversed[..max_ngram]` that
/// is also a suffix of `reversed[..=i]`. The match with the largest
/// `prev_lps ≥ min_ngram` at the latest position in the reversed
/// view (== earliest position in the original view) wins.
///
/// # Complexity
///
/// `O(n)` time, `O(max_ngram)` memory for the LPS table.
pub fn propose(tokens: &[u32], cfg: &NgramConfig) -> Vec<u32> {
    let total = tokens.len();
    if total < cfg.min_ngram {
        return Vec::new();
    }

    // Cap K so we never propose past max_model_len.
    let k_room = cfg.max_model_len.saturating_sub(total);
    let k_capped = cfg.k.min(k_room);
    if k_capped == 0 {
        return Vec::new();
    }

    if cfg.max_ngram == 0 || cfg.min_ngram > cfg.max_ngram {
        return Vec::new();
    }

    // Work on the reversed sequence — suffix match becomes prefix match.
    // We don't materialize a reversed Vec; index from the right via
    // `rev_idx(i) = total - 1 - i`.
    let rev = |i: usize| -> u32 { tokens[total - 1 - i] };

    // LPS table: lps[i] = length of the longest proper prefix of
    // reversed[..max_ngram] that is also a suffix of reversed[..=i].
    // Capped at max_ngram entries — we only need the prefix tracking
    // up to max_ngram length.
    let lps_len = cfg.max_ngram;
    let mut lps = vec![0u32; lps_len];

    let mut longest_ngram: usize = 0;
    let mut position: usize = 0;
    let mut prev_lps: usize = 0;

    // lps[0] is always 0; iterate from i = 1.
    let mut i: usize = 1;
    while i < total {
        if rev(prev_lps) == rev(i) {
            // Token match: extend the current match.
            prev_lps += 1;
            // Update best-match record. `>=` (not `>`) so we keep the
            // EARLIEST occurrence in the original sequence (== latest
            // position in the reversed view), matching vLLM line 253.
            if prev_lps >= longest_ngram {
                longest_ngram = prev_lps;
                position = i;
            }
            if i < lps_len {
                lps[i] = prev_lps as u32;
            }
            if prev_lps == cfg.max_ngram {
                // Cap at max_ngram by jumping back via lps[max_ngram - 1].
                prev_lps = lps[cfg.max_ngram - 1] as usize;
            }
            i += 1;
        } else if prev_lps != 0 {
            // Mismatch: try second-longest prefix-suffix.
            prev_lps = lps[prev_lps - 1] as usize;
        } else {
            // No prefix matches — advance.
            i += 1;
        }
    }

    if longest_ngram < cfg.min_ngram {
        return Vec::new();
    }

    // Map back from the reversed view to the original sequence:
    //   the matched n-gram in original_tokens spans
    //   [total - 1 - position, total - 1 - position + longest_ngram)
    //   so drafts start at total - 1 - position + longest_ngram.
    let start = total - 1 - position + longest_ngram;
    let drafts_room = total.saturating_sub(start);
    let n = k_capped.min(drafts_room);
    if n == 0 {
        return Vec::new();
    }
    tokens[start..start + n].to_vec()
}

/// Copy a continuation from the most recent prior occurrence of the longest
/// matching request-history suffix.
///
/// The proposal is only a candidate.  The target model must verify every
/// returned token before it is committed to output or KV/recurrent state.
/// Consequently this helper cannot change model quality by itself.
///
/// Search order is part of the contract:
///
/// 1. longest suffix first (`max_match` down to `min_match`);
/// 2. for equal-length matches, newest prior occurrence first;
/// 3. copy at most `max_draft_tokens`, bounded by available history and model
///    context room.
///
/// This stateless implementation is allocation-free on a miss and performs
/// exact token comparison, so hash collisions cannot corrupt proposals.  A
/// persistent index may replace the scan after profiling, provided it
/// preserves the same ordering and exact-comparison contract.
pub fn propose_recent(tokens: &[u32], cfg: &HistoryLookupConfig) -> Vec<u32> {
    let total = tokens.len();
    if cfg.min_match == 0
        || cfg.max_match < cfg.min_match
        || cfg.max_draft_tokens == 0
        || total < cfg.min_match
    {
        return Vec::new();
    }

    let draft_room = cfg
        .max_draft_tokens
        .min(cfg.max_model_len.saturating_sub(total));
    if draft_room == 0 {
        return Vec::new();
    }

    let max_match = cfg.max_match.min(total);
    for match_len in (cfg.min_match..=max_match).rev() {
        let suffix_start = total - match_len;
        if suffix_start == 0 {
            continue;
        }
        let suffix = &tokens[suffix_start..];

        // Starts are visited newest-first.  `start < suffix_start` excludes
        // the suffix itself while still allowing overlapping repetitions.
        for start in (0..suffix_start).rev() {
            let end = start + match_len;
            if end > total || &tokens[start..end] != suffix {
                continue;
            }
            let available = total.saturating_sub(end);
            let n = draft_room.min(available);
            if n > 0 {
                return tokens[end..end + n].to_vec();
            }
        }
    }

    Vec::new()
}

/// Incremental request-owned index for [`propose_recent`] semantics.
///
/// The index records every position for each token ID.  A lookup starts from
/// occurrences of the suffix's final token, newest first, and then performs
/// an exact slice comparison.  That reduces the common miss from a complete
/// history scan to a handful of candidate positions without introducing a
/// collision-sensitive hash as a correctness dependency.
///
/// Only target-verified tokens may be appended.  Draft tokens must remain
/// outside this state until the verifier commits them; resetting at request
/// admission or cache invalidation makes the conversation boundary explicit.
#[derive(Debug, Clone)]
pub struct HistoryLookupIndex {
    cfg: HistoryLookupConfig,
    tokens: Vec<u32>,
    positions: HashMap<u32, Vec<usize>>,
}

impl HistoryLookupIndex {
    pub fn new(cfg: HistoryLookupConfig) -> Self {
        Self {
            cfg,
            tokens: Vec::new(),
            positions: HashMap::new(),
        }
    }

    /// Replace the complete verified request history.
    pub fn reset(&mut self, tokens: &[u32]) {
        self.tokens.clear();
        self.positions.clear();
        self.tokens.reserve(tokens.len());
        for &token in tokens {
            self.push_verified(token);
        }
    }

    /// Append target-verified tokens after a successful commit.
    pub fn extend_verified(&mut self, tokens: &[u32]) {
        self.tokens.reserve(tokens.len());
        for &token in tokens {
            self.push_verified(token);
        }
    }

    pub fn verified_len(&self) -> usize {
        self.tokens.len()
    }

    /// Return the same proposal ordering as [`propose_recent`] without a full
    /// request-history scan on ordinary misses.
    pub fn propose(&self) -> Vec<u32> {
        let total = self.tokens.len();
        if self.cfg.min_match == 0
            || self.cfg.max_match < self.cfg.min_match
            || self.cfg.max_draft_tokens == 0
            || total < self.cfg.min_match
        {
            return Vec::new();
        }

        let draft_room = self
            .cfg
            .max_draft_tokens
            .min(self.cfg.max_model_len.saturating_sub(total));
        if draft_room == 0 {
            return Vec::new();
        }

        let Some(candidate_ends) = self.positions.get(&self.tokens[total - 1]) else {
            return Vec::new();
        };
        let max_match = self.cfg.max_match.min(total);
        for match_len in (self.cfg.min_match..=max_match).rev() {
            let suffix_start = total - match_len;
            if suffix_start == 0 {
                continue;
            }
            let suffix = &self.tokens[suffix_start..];
            for &end in candidate_ends.iter().rev() {
                // Skip the suffix's own final token and candidates too short
                // to contain this match length.
                if end >= total - 1 || end + 1 < match_len {
                    continue;
                }
                let start = end + 1 - match_len;
                if start >= suffix_start || &self.tokens[start..=end] != suffix {
                    continue;
                }
                let continuation = end + 1;
                let n = draft_room.min(total - continuation);
                if n > 0 {
                    return self.tokens[continuation..continuation + n].to_vec();
                }
            }
        }
        Vec::new()
    }

    fn push_verified(&mut self, token: u32) {
        let position = self.tokens.len();
        self.tokens.push(token);
        self.positions.entry(token).or_default().push(position);
    }
}
