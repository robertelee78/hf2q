//! Pure-Rust token sampling: temperature, top-k, top-p, repetition penalty.
//!
//! ADR-008 Phase 3: operates on `&[f32]` / `&mut [f32]` logit slices with zero
//! candle dependency.  Drop-in replacement for `sampler.rs` on the mlx-native
//! decode path.

use std::cell::RefCell;
use std::collections::HashSet;

// 2026-05-03 — thread-local scratch for `sample_token`'s indexed-pair Vec.
//
// Without this each call to the sampling chain mallocs a fresh
// `Vec<(usize, f32)>` of capacity = vocab_size (~248K for Qwen3.6 →
// ~3 MB per step, ~600 MB churn over a 200-token generation). The Vec is
// fully overwritten each call and dropped at function exit; pre-allocating
// per-thread amortizes the malloc + first-touch cost across all decode
// steps. The scratch buffer is opaque to callers (no API change) and
// monotonically grows to the high-water vocab size; `clear()` keeps the
// allocation alive across calls.
thread_local! {
    static SAMPLE_INDEXED_SCRATCH: RefCell<Vec<(usize, f32)>> =
        RefCell::new(Vec::new());
}

// ---------------------------------------------------------------------------
// Sampling parameters (identical to sampler.rs — no candle deps)
// ---------------------------------------------------------------------------

/// Sampling parameters for a generation request.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub min_p: f64,
    pub repetition_penalty: f64,
    pub max_tokens: usize,
    /// Optional request seed. A supplied value yields the same random draw at
    /// each decode step for identical request state; `None` retains the
    /// process-local entropy stream.
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 50,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 2048,
            seed: None,
        }
    }
}

pub const SAMPLING_EPS: f64 = 1e-5;

// ---------------------------------------------------------------------------
// Greedy argmax
// ---------------------------------------------------------------------------

/// Return the index of the maximum value in `logits`.
///
/// Returns `0` for an empty slice.  NaN values are treated as less-than any
/// finite value (consistent with `f32::max`).
///
/// The result is that of the strict first-wins scan
/// `best = logits[0]; for i in 1.. { if logits[i] > best { best = logits[i]; idx = i } }`,
/// computed in two passes that vectorize (about 5x faster over a 248K vocab,
/// which every CPU-sampled decode step pays per row):
/// - a NaN `logits[0]` is never exceeded, so the scan returns 0;
/// - otherwise the scan ends at the largest non-NaN value `M` (NaN never
///   compares greater and `f32::max` ignores NaN), first reached at the
///   lowest index holding a value equal to `M`: `>` keeps the earlier of
///   equal values, and `-0.0 == 0.0` there as here.
pub fn sample_greedy(logits: &[f32]) -> u32 {
    let Some(&first) = logits.first() else {
        return 0;
    };
    if first.is_nan() {
        return 0;
    }
    const LANES: usize = 16;
    let mut lanes = [first; LANES];
    let chunks = logits.chunks_exact(LANES);
    let tail = chunks.remainder();
    for chunk in chunks {
        for (lane, &value) in lanes.iter_mut().zip(chunk) {
            *lane = lane.max(value);
        }
    }
    let max = tail.iter().chain(&lanes).fold(first, |max, &value| max.max(value));
    const BLOCK: usize = 512;
    for (block_index, block) in logits.chunks(BLOCK).enumerate() {
        if block.iter().fold(false, |hit, &value| hit | (value == max)) {
            let offset = block
                .iter()
                .position(|&value| value == max)
                .expect("the block holds the maximum");
            return (block_index * BLOCK + offset) as u32;
        }
    }
    unreachable!("the maximum is one of the logits")
}

// ---------------------------------------------------------------------------
// Main sampling entry-point
// ---------------------------------------------------------------------------

/// Sample a single token from a mutable logit slice.
///
/// The caller hands us an owned `&mut [f32]` so we can modify logits in-place
/// (repetition penalty, temperature scaling, softmax).  This avoids any
/// allocation for the common greedy fast-path and keeps allocation minimal for
/// the non-greedy path (one `Vec<(usize, f32)>` for sort + top-k/p).
pub fn sample_token(logits: &mut [f32], params: &SamplingParams, previous_tokens: &[u32]) -> u32 {
    // ------------------------------------------------------------------
    // Repetition penalty (in-place on raw logits).
    // ------------------------------------------------------------------
    if params.repetition_penalty != 1.0 && !previous_tokens.is_empty() {
        apply_repetition_penalty(logits, previous_tokens, params.repetition_penalty);
    }

    // ------------------------------------------------------------------
    // Greedy fast-path. Bypasses the entire chain at temp=0.
    // ------------------------------------------------------------------
    if params.temperature < SAMPLING_EPS {
        return sample_greedy(logits);
    }

    // ------------------------------------------------------------------
    // Build sorted (index, LOGIT) pairs. The pair value is the LOGIT
    // throughout the chain — never a probability — so top-p, min-p, and
    // temperature each see the original logit space. This mirrors
    // the peer's sampler, where the token-data pair carries both
    // `.logit` and `.p` and only the dist sampler reads `.p`.
    // temperature each see the original logit space. Only the final
    // distribution sampler consumes probabilities.
    // ------------------------------------------------------------------
    // Build the indexed-pair Vec in the thread-local scratch buffer.
    // Drop the per-step is_finite() filter from the build path: NaNs are
    // exceedingly rare on a healthy logit distribution and the downstream
    // sort-by/select-by comparators already fall back to `Equal` via
    // `partial_cmp().unwrap_or(Equal)`, which keeps NaN entries from
    // distorting the top-k. Drop branches save ~250µs/step on Qwen3.6's
    // 248K vocab; the rare NaN case is still handled deterministically.
    let result = SAMPLE_INDEXED_SCRATCH.with(|cell| -> Option<u32> {
        let mut indexed = cell.borrow_mut();
        indexed.clear();
        indexed.reserve(logits.len());
        for (i, &l) in logits.iter().enumerate() {
            indexed.push((i, l));
        }
        if indexed.is_empty() {
            return Some(sample_greedy(logits));
        }
        sample_token_indexed(&mut indexed, params, previous_tokens.len())
    });
    if let Some(out) = result {
        return out;
    }
    sample_greedy(logits)
}

/// Materialize the exact probability distribution used by [`sample_token`].
///
/// This is the transaction boundary for speculative decoding: both the draft
/// proposal distribution `q` and the target distribution `p` must be derived
/// from raw logits with the same request parameters and the same token
/// history. The transform order is shared with [`sample_token_indexed`]:
/// repetition penalty, greedy degeneration or top-k, top-p, min-p,
/// temperature, then softmax.
///
/// The returned vector has `logits.len()` entries. Candidates removed by a
/// truncation stage have probability zero. At greedy temperature the result is
/// one-hot at the repetition-penalized argmax.
pub fn sampling_distribution(
    logits: &[f32],
    params: &SamplingParams,
    previous_tokens: &[u32],
) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }

    let mut adjusted = logits.to_vec();
    if params.repetition_penalty != 1.0 && !previous_tokens.is_empty() {
        apply_repetition_penalty(&mut adjusted, previous_tokens, params.repetition_penalty);
    }

    if params.temperature < SAMPLING_EPS {
        let mut probabilities = vec![0.0; adjusted.len()];
        probabilities[sample_greedy(&adjusted) as usize] = 1.0;
        return probabilities;
    }

    let mut indexed: Vec<(usize, f32)> = adjusted.into_iter().enumerate().collect();
    prepare_sampling_candidates(&mut indexed, params);
    let candidate_probs = softmax_logits_to_probs(&indexed);
    let mut probabilities = vec![0.0; logits.len()];
    for ((token, _), probability) in indexed.into_iter().zip(candidate_probs) {
        probabilities[token] = probability;
    }
    probabilities
}

/// ADR-020 AC#7 — sample a token AND return its log-probability under
/// the model's *raw* distribution (computed BEFORE the in-place
/// rep-penalty / temperature transforms applied by [`sample_token`]).
///
/// `log_softmax(logits)[chosen]` is the standard "model confidence"
/// signal that AC#7's boundary harness compares between
/// vanilla-vs-overlay serves: when DWQ training has recovered from
/// quantization noise, the overlay's logprob on the chosen token
/// should be *less* negative (i.e. higher confidence).
///
/// Caller contract:
/// - `logits` is mutably borrowed for the duration; on return the
///   slice carries whatever in-place mutations [`sample_token`]
///   applied (rep penalty / temperature / softmax).  Callers that
///   need the raw logits must clone before calling.
/// - Returned `(token, logprob)` pair: the logprob is in nats and is
///   negative (since `log_softmax` ≤ 0).  For numerical stability the
///   log-sum-exp uses the standard `max + log(Σ exp(x - max))` form.
///
/// Allocates a `Vec<f32>` of size `logits.len()` for the precomputed
/// log_softmax.  At Gemma 4's `vocab_size=262144` this is ~1 MB per
/// call — non-trivial but small relative to the 50ms-class decode
/// step, and only paid when the caller explicitly opts in via this
/// entry point (the existing [`sample_token`] is unchanged).
pub fn sample_token_with_logprob(
    logits: &mut [f32],
    params: &SamplingParams,
    previous_tokens: &[u32],
) -> (u32, f32) {
    let (token, logprob, _top) =
        sample_token_with_logprob_topk(logits, params, previous_tokens, 0);
    (token, logprob)
}

/// Sample a token and report its raw-softmax logprob plus the top-K
/// alternatives at this position.
///
/// Returns `(token, logprob, topk)` where `topk` is a descending-sorted list
/// of `(token_id, logprob)` under the model's RAW (pre-temperature /
/// pre-rep-penalty) softmax — the same distribution the scalar `logprob` is
/// read from. `topk` has up to `top_k` entries. `top_k == 0` yields an empty
/// `topk` (identical cost to `sample_token_with_logprob`).
pub fn sample_token_with_logprob_topk(
    logits: &mut [f32],
    params: &SamplingParams,
    previous_tokens: &[u32],
    top_k: u32,
) -> (u32, f32, Vec<(u32, f32)>) {
    // log_softmax(x)[i] = x[i] - (max + log(Σ exp(x - max)))
    let max_logit = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, |acc, v| if v > acc { v } else { acc });
    if !max_logit.is_finite() {
        // Degenerate input (all -inf or NaN-only) — fall back to greedy
        // and report neg-inf logprob so callers can detect the case.
        let token = sample_greedy(logits);
        return (token, f32::NEG_INFINITY, Vec::new());
    }
    let mut sum_exp = 0.0f32;
    for &v in logits.iter() {
        sum_exp += (v - max_logit).exp();
    }
    let log_z = max_logit + sum_exp.ln();
    let raw_logprobs: Vec<f32> = logits.iter().map(|&v| v - log_z).collect();

    // Top-K alternatives from the raw distribution (skip -inf/masked).
    // Sort then truncate: correct, and K is small (<=20) in practice.
    let topk = if top_k == 0 {
        Vec::new()
    } else {
        let mut indexed: Vec<(u32, f32)> = raw_logprobs
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, lp)| lp.is_finite())
            .map(|(i, lp)| (i as u32, lp))
            .collect();
        indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        indexed.truncate(top_k as usize);
        indexed
    };

    let token = sample_token(logits, params, previous_tokens);
    let logprob = raw_logprobs
        .get(token as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    (token, logprob, topk)
}

/// Sample a single token from a pre-extracted top-K (indices, values) pair.
///
/// ADR-005 iter-25. Same peer-shape sampling chain as
/// ADR-005 iter-25. Same canonical sampling chain as
/// [`sample_token`] (top_p truncate → min_p truncate → temperature
/// scale → softmax → multinomial sample), but starts from a small
/// top-K subset rather than rebuilding `Vec<(usize, f32)>` over the
/// full vocab. Skips the dominant CPU-side `select_nth_unstable_by`
/// over Qwen3.6's 248K vocab — the bottleneck behind sampling decode
/// 117 t/s vs greedy 130 t/s on qwen3.6-35B-A3B-dwq48.
///
/// # Caller contract
///
/// * `top_indices` / `top_values` must be parallel slices of equal
///   length. Length 0 returns `0`.
/// * `top_values` are LOGITS in their original logit space (NOT
///   softmaxed) — the sampling chain reads them as logits throughout,
///   matching `sample_token`.
/// * Output order is NOT required to be sorted; this function sorts
///   the (≤128-entry) top-K subset descending before running the
///   chain.
/// * `params.repetition_penalty` is NOT honoured here — the GPU top-K
///   was extracted before any repetition penalty could be applied.
///   Callers MUST gate routing on `repetition_penalty == 1.0` and
///   stay on the full-vocab `sample_token` path otherwise. In debug
///   builds we panic on `repetition_penalty != 1.0`; in release we
///   fall back to greedy on the supplied top-K (the safest available
///   answer with the data on hand).
/// * Greedy fast-path: when `params.temperature < SAMPLING_EPS`
///   returns `top_indices[i]` where `top_values[i]` is max (NaN
///   never wins, matching `sample_greedy`).
pub fn sample_token_from_topk(
    top_indices: &[u32],
    top_values: &[f32],
    params: &SamplingParams,
) -> u32 {
    sample_token_from_topk_at_step(top_indices, top_values, params, 0)
}

/// Step-indexed variant of [`sample_token_from_topk`]. Seeded generation
/// loops must pass the current decode step so each token consumes a distinct
/// deterministic draw. The compatibility wrapper above represents a single
/// standalone draw at step zero.
pub fn sample_token_from_topk_at_step(
    top_indices: &[u32],
    top_values: &[f32],
    params: &SamplingParams,
    sample_index: usize,
) -> u32 {
    debug_assert_eq!(
        top_indices.len(),
        top_values.len(),
        "sample_token_from_topk: top_indices.len()={} != top_values.len()={}",
        top_indices.len(),
        top_values.len(),
    );
    if top_indices.is_empty() {
        return 0;
    }
    // Repetition penalty cannot be honoured on a pre-extracted top-K (the
    // penalty mutates the FULL logit vector and may demote a hot token off
    // the top-K subset). Caller is responsible for not routing here when
    // rep_penalty is engaged; debug-assert ensures regressions are loud.
    debug_assert!(
        (params.repetition_penalty - 1.0).abs() < 1e-9,
        "sample_token_from_topk: repetition_penalty={} != 1.0 — caller must \
         route through the full-vocab sample_token path when rep_penalty is \
         engaged",
        params.repetition_penalty
    );
    if (params.repetition_penalty - 1.0).abs() >= 1e-9 {
        // Release-mode safety: the safest answer with what we have on hand
        // is the greedy pick over the supplied top-K (caller's chain is
        // misconfigured, but we must not return out-of-distribution noise).
        let mut best_i = 0usize;
        let mut best_v = top_values[0];
        for (i, &v) in top_values.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return top_indices[best_i];
    }

    // Greedy fast-path: temp at or below the deterministic floor.
    if params.temperature < SAMPLING_EPS {
        let mut best_i = 0usize;
        let mut best_v = top_values[0];
        for (i, &v) in top_values.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return top_indices[best_i];
    }

    // Build (idx, logit) pairs from the top-K subset. K <= 128, so this
    // alloc is trivial — no thread-local scratch needed.
    //
    // `sample_token_indexed` runs the full peer-parity sampling chain on
    // `sample_token_indexed` runs the full canonical sampling chain on
    // the supplied pairs:
    //   1. If `params.top_k > 0 && params.top_k < indexed.len()`:
    //      `select_nth_unstable_by` partition + sort the top_k subset.
    //      Otherwise: full sort (cheap at K <= 128).
    //   2. top_p truncate → min_p truncate → temperature scale → softmax
    //      → multinomial sample.
    // Either branch yields a descending-sorted top slice before the
    // top_p prefix-sum, so passing the kernel's unsorted output is fine.
    let mut indexed: Vec<(usize, f32)> = top_indices
        .iter()
        .zip(top_values.iter())
        .map(|(&i, &l)| (i as usize, l))
        .collect();

    match sample_token_indexed(&mut indexed, params, sample_index) {
        Some(tok) => tok,
        None => {
            // Fallback to top-1 of the GPU subset (the indexed Vec may
            // have been emptied by a degenerate chain). top_values may
            // be unsorted, so re-scan.
            let mut best_i = 0usize;
            let mut best_v = top_values[0];
            for (i, &v) in top_values.iter().enumerate().skip(1) {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            top_indices[best_i]
        }
    }
}

/// Whether only temperature shapes the distribution, so no order is needed.
pub(crate) fn temperature_only(params: &SamplingParams, vocab: usize) -> bool {
    (params.top_k == 0 || params.top_k >= vocab) && params.top_p >= 1.0 && params.min_p <= 0.0
}

/// Turn raw logits into scores whose maximum is a draw from their softmax.
/// One pass replaces the full vocabulary sort of [`sample_token`].
pub(crate) fn perturb(logits: &mut [f32], temperature: f64, noise: &[f32]) {
    let scale = 1.0 / temperature as f32;
    for (logit, noise) in logits.iter_mut().zip(noise) {
        *logit = *logit * scale + noise;
    }
}

/// The same draw after the canonical top-k, top-p and min-p truncation.
pub(crate) fn sample_truncated(logits: &[f32], params: &SamplingParams, noise: &[f32]) -> u32 {
    let mut indexed: Vec<_> = logits.iter().copied().enumerate().collect();
    prepare_sampling_candidates(&mut indexed, params);
    indexed
        .iter()
        .map(|&(id, logit)| (id, logit + noise[id]))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(0, |(id, _)| id as u32)
}

/// The `n` largest finite logits, best first, lower index first among equals.
pub(crate) fn best(logits: &[f32], n: usize) -> Vec<(usize, f32)> {
    let order = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    let mut best = Vec::with_capacity(2 * n + 64);
    // What is below the worst of `n` earlier ones cannot be among the best.
    let mut least = f32::NEG_INFINITY;
    for (at, chunk) in logits.chunks(64).enumerate() {
        if !chunk.iter().fold(false, |any, &l| any | (l >= least)) {
            continue;
        }
        let tokens = chunk.iter().enumerate().map(|(i, &l)| (64 * at + i, l));
        best.extend(tokens.filter(|&(_, l)| l >= least && l.is_finite()));
        if best.len() > 2 * n {
            best.select_nth_unstable_by(n - 1, order);
            best.truncate(n);
            least = best[n - 1].1;
        }
    }
    best.sort_unstable_by(order);
    best.truncate(n);
    best
}

/// [`sample_token`] for the tokens that top-k has picked, best first.
pub(crate) fn sample_best(
    mut best: Vec<(usize, f32)>,
    params: &SamplingParams,
    sample_index: usize,
) -> Option<u32> {
    sample_token_indexed(&mut best, params, sample_index)
}

fn sample_token_indexed(
    indexed: &mut Vec<(usize, f32)>,
    params: &SamplingParams,
    sample_index: usize,
) -> Option<u32> {
    prepare_sampling_candidates(indexed, params);

    // ------------------------------------------------------------------
    // Final softmax + multinomial sample.
    // ------------------------------------------------------------------
    let probs = softmax_logits_to_probs(indexed);
    let sum: f32 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return Some(indexed.first().map(|&(idx, _)| idx as u32).unwrap_or(0));
    }

    let mut rng_val = rand_f32(params.seed, sample_index);
    for (i, &p) in probs.iter().enumerate() {
        let normalized = p / sum;
        if rng_val < normalized {
            return Some(indexed[i].0 as u32);
        }
        rng_val -= normalized;
    }

    Some(indexed.last().map(|&(idx, _)| idx as u32).unwrap_or(0))
}

/// Apply the canonical non-greedy sampling transforms to indexed raw logits.
/// Kept separate so ordinary sampling and speculative `p`/`q` construction
/// cannot drift in transform order.
fn prepare_sampling_candidates(indexed: &mut Vec<(usize, f32)>, params: &SamplingParams) {
    // ------------------------------------------------------------------
    // Top-k truncation on raw logits.
    //
    // 2026-05-03 — perf: previously this section did a full O(V log V)
    // descending sort of all ~248K vocab entries before truncating to
    // top_k=40. With Qwen3.6's 248044-entry vocab that's ~4.5M f32
    // comparisons and was the dominant per-step cost on the sampling
    // path (default --temperature=0.8 → ~74 tok/s vs greedy 122 tok/s
    // on qwen3.6-35B-A3B-dwq48). When `top_k > 0 && top_k < V`, use
    // `select_nth_unstable_by` (O(V) average partition) followed by an
    // O(K log K) sort of the small top-k subset. Mirrors the peer's
    // top-k sampler, which uses `std::nth_element` for the
    // same reason. The full-sort fallback only fires when top_k is
    // O(K log K) sort of the small top-k subset. The full-sort fallback only
    // fires when top_k is
    // disabled or covers the whole vocab — in which case the downstream
    // top_p loop genuinely needs all logits sorted.
    // ------------------------------------------------------------------
    let cmp_desc = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    };
    if params.top_k > 0 && params.top_k < indexed.len() {
        let top_k = params.top_k;
        indexed.select_nth_unstable_by(top_k - 1, cmp_desc);
        indexed.truncate(top_k);
        indexed.sort_by(cmp_desc);
    } else {
        indexed.sort_by(cmp_desc);
    }

    // ------------------------------------------------------------------
    // Top-p (nucleus) truncation. Mirrors the peer — softmax
    // the logits into a side prob buffer, cumsum until p threshold, truncate
    // the (idx, logit) array. The .logit pairs are NOT mutated.
    // ------------------------------------------------------------------
    if params.top_p < 1.0 && indexed.len() > 1 {
        let probs = softmax_logits_to_probs(&indexed);
        let mut cumsum = 0.0f32;
        let mut cutoff = indexed.len();
        for (i, &p) in probs.iter().enumerate() {
            cumsum += p;
            if cumsum >= params.top_p as f32 {
                cutoff = i + 1;
                break;
            }
        }
        indexed.truncate(cutoff);
    }

    // ------------------------------------------------------------------
    // Min-p truncation on raw logits. The logit
    // threshold equivalent of `p_i >= min_p * p_max` is
    // `logit_i >= max_logit + ln(min_p)`. No softmax needed.
    // ------------------------------------------------------------------
    if params.min_p > 0.0 && indexed.len() > 1 {
        let max_logit = indexed[0].1;
        let min_logit_threshold = max_logit + (params.min_p as f32).ln();
        // Always keep at least the top token (the peer's min_keep semantics).
        // Always keep at least the top token (`min_keep = 1`).
        let mut cutoff = 1;
        for (i, &(_, l)) in indexed.iter().enumerate().skip(1) {
            if l >= min_logit_threshold {
                cutoff = i + 1;
            } else {
                break;
            }
        }
        indexed.truncate(cutoff);
    }

    // ------------------------------------------------------------------
    // Temperature scale of logits before softmax.
    // ------------------------------------------------------------------
    let inv_temp = 1.0 / params.temperature as f32;
    for (_, l) in indexed.iter_mut() {
        *l *= inv_temp;
    }
}

/// Compute softmax probabilities from `(idx, logit)` pairs without mutating
/// the pair values. Returns a parallel `Vec<f32>` of probabilities summing to
/// ~1.0. Mirrors the peer's softmax sampler.
/// ~1.0.
fn softmax_logits_to_probs(indexed: &[(usize, f32)]) -> Vec<f32> {
    if indexed.is_empty() {
        return Vec::new();
    }
    let max = indexed
        .iter()
        .map(|&(_, l)| l)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = indexed.iter().map(|&(_, l)| (l - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for p in probs.iter_mut() {
            *p *= inv;
        }
    }
    probs
}

// ---------------------------------------------------------------------------
// Repetition penalty
// ---------------------------------------------------------------------------

/// Apply repetition penalty in-place to logits for previously generated tokens.
///
/// For each unique token in `previous_tokens` whose ID is within bounds:
/// - If `logits[id] >= 0.0`: multiply by `1.0 / penalty`  (reduce probability)
/// - If `logits[id] < 0.0`:  multiply by `penalty`         (reduce probability)
///
/// This matches the candle-based implementation exactly.
pub fn apply_repetition_penalty(logits: &mut [f32], previous_tokens: &[u32], penalty: f64) {
    let vocab = logits.len();
    let penalty_f = penalty as f32;
    let inv_penalty = 1.0f32 / penalty_f;

    let mut seen = HashSet::new();
    for &id in previous_tokens {
        let idx = id as usize;
        if idx < vocab && seen.insert(id) {
            if logits[idx] >= 0.0 {
                logits[idx] *= inv_penalty;
            } else {
                logits[idx] *= penalty_f;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Softmax
// ---------------------------------------------------------------------------

/// In-place softmax over a float slice: `probs[i] = exp(probs[i] - max) / sum`.
fn softmax_in_place(probs: &mut [f32]) {
    let max = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for p in probs.iter_mut() {
        *p = (*p - max).exp();
        sum += *p;
    }
    if sum > 0.0 {
        let inv_sum = 1.0 / sum;
        for p in probs.iter_mut() {
            *p *= inv_sum;
        }
    }
}

fn softmax_pairs_in_place(indexed: &mut [(usize, f32)]) {
    let max = indexed
        .iter()
        .map(|&(_, v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (_, v) in indexed.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv_sum = 1.0 / sum;
        for (_, v) in indexed.iter_mut() {
            *v *= inv_sum;
        }
    }
}

// ---------------------------------------------------------------------------
// PRNG — xorshift64* (verbatim copy from sampler.rs)
// ---------------------------------------------------------------------------

/// Draw one value from the request seed or the thread-local entropy stream.
///
/// Seeded requests use SplitMix64 as a counter-based generator: the draw is a
/// pure function of `(seed, decode_step)`, so request scheduling and worker
/// thread assignment cannot perturb reproducibility. Unseeded requests keep
/// the existing xorshift64* stream.
fn rand_f32(seed: Option<u64>, sample_index: usize) -> f32 {
    if let Some(seed) = seed {
        let mut z = seed.wrapping_add(
            0x9e3779b97f4a7c15u64.wrapping_mul((sample_index as u64).wrapping_add(1)),
        );
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        let upper = (z >> 32) as u32;
        return upper as f32 / (u32::MAX as f32 + 1.0);
    }

    use std::time::SystemTime;

    thread_local! {
        static STATE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static SEEDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    SEEDED.with(|seeded| {
        if !seeded.get() {
            let t = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64;
            let tid = {
                use std::collections::hash_map::DefaultHasher;
                use std::hash::{Hash, Hasher};
                let mut h = DefaultHasher::new();
                std::thread::current().id().hash(&mut h);
                h.finish()
            };
            let mut seed = t ^ tid;
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            seed = (seed ^ (seed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            seed = (seed ^ (seed >> 27)).wrapping_mul(0x94d049bb133111eb);
            seed ^= seed >> 31;
            STATE.with(|s| s.set(if seed == 0 { 0x1234567890abcdef } else { seed }));
            seeded.set(true);
        }
    });

    STATE.with(|s| {
        let mut x = s.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.set(x);
        let u = x.wrapping_mul(0x2545f4914f6cdd1d) >> 32;
        u as f32 / (u32::MAX as f32 + 1.0)
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand-computed analytic verification: with logits [2, 1, 0, -1, -2]
    /// and all-pass params (temp=1, top_p=1, top_k=0, min_p=0), the final
    /// distribution must equal softmax of the raw logits.
    fn raw_softmax(logits: &[f32]) -> Vec<f64> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut p: Vec<f64> = logits.iter().map(|l| ((*l as f64) - max).exp()).collect();
        let s: f64 = p.iter().sum();
        for v in p.iter_mut() {
            *v /= s;
        }
        p
    }

    /// Drive the sampler `n` times and return frequency-of-each-index.
    fn sample_frequencies(base_logits: &[f32], params: &SamplingParams, n: usize) -> Vec<f64> {
        let mut counts = vec![0usize; base_logits.len()];
        for _ in 0..n {
            let mut buf = base_logits.to_vec();
            let tok = sample_token(&mut buf, params, &[]);
            counts[tok as usize] += 1;
        }
        counts.iter().map(|&c| c as f64 / n as f64).collect()
    }

    fn seeded_sequence(seed: u64, steps: usize) -> Vec<u32> {
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: steps,
            seed: Some(seed),
        };
        let base_logits = vec![0.0_f32; 257];
        let mut previous = Vec::with_capacity(steps);
        for _ in 0..steps {
            let mut logits = base_logits.clone();
            let token = sample_token(&mut logits, &params, &previous);
            previous.push(token);
        }
        previous
    }

    #[test]
    fn sampling_distribution_reuses_canonical_candidate_chain() {
        let params = SamplingParams {
            temperature: 0.73,
            top_p: 0.82,
            top_k: 5,
            min_p: 0.08,
            repetition_penalty: 1.35,
            max_tokens: 1,
            seed: Some(0x5eed_cafe),
        };
        let history = [1, 4, 1];
        let raw_logits = [0.2_f32, 2.4, 0.7, 1.8, 2.1, -0.4, 1.0, 0.1];

        let probabilities = sampling_distribution(&raw_logits, &params, &history);
        let sum: f32 = probabilities.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "distribution sum={sum}");
        assert!(
            probabilities.iter().filter(|&&p| p > 0.0).count() <= params.top_k,
            "top-k support must be preserved"
        );

        let support: Vec<usize> = probabilities
            .iter()
            .enumerate()
            .filter_map(|(token, &probability)| (probability > 0.0).then_some(token))
            .collect();
        assert_eq!(support, vec![1, 3, 4, 6]);

        // The probability ratio pins temperature scaling after the shared
        // repetition/top-k/top-p/min-p stages. Token 3 retains logit 1.8;
        // repeated token 1 is first penalized to 2.4 / 1.35.
        let expected_ratio = ((1.8_f32 - (2.4_f32 / 1.35)) / 0.73).exp();
        let actual_ratio = probabilities[3] / probabilities[1];
        assert!((actual_ratio - expected_ratio).abs() < 1e-5);

        // Ordinary sampling may consume the uniform draw in sorted-candidate
        // order while speculative rejection sampling stores dense token-id
        // order. Both must remain inside the exact same support.
        let mut logits = raw_logits;
        let sampled = sample_token(&mut logits, &params, &history) as usize;
        assert!(support.contains(&sampled));
    }

    #[test]
    fn sampling_distribution_greedy_matches_repetition_penalized_sampler() {
        let params = SamplingParams {
            temperature: 0.0,
            top_p: 0.2,
            top_k: 1,
            min_p: 0.9,
            repetition_penalty: 2.0,
            max_tokens: 1,
            seed: Some(7),
        };
        let history = [0];
        let raw_logits = [4.0_f32, 3.0, 1.0];
        let probabilities = sampling_distribution(&raw_logits, &params, &history);
        assert_eq!(probabilities, vec![0.0, 1.0, 0.0]);

        let mut logits = raw_logits;
        assert_eq!(sample_token(&mut logits, &params, &history), 1);
    }

    #[test]
    fn same_seed_replays_identical_sequence() {
        assert_eq!(seeded_sequence(0x5eed, 32), seeded_sequence(0x5eed, 32));
    }

    #[test]
    fn same_seed_is_independent_of_worker_thread() {
        let expected = seeded_sequence(0xdecafbad, 32);
        let actual = std::thread::spawn(|| seeded_sequence(0xdecafbad, 32))
            .join()
            .expect("seeded sampler worker must not panic");
        assert_eq!(actual, expected);
    }

    #[test]
    fn different_seeds_produce_different_sequences() {
        assert_ne!(seeded_sequence(1, 32), seeded_sequence(2, 32));
    }

    #[test]
    fn zero_seed_is_valid_and_deterministic() {
        let first = seeded_sequence(0, 32);
        assert_eq!(first.len(), 32);
        assert_eq!(first, seeded_sequence(0, 32));
    }

    #[test]
    fn seeded_logprob_entry_point_selects_same_token() {
        let params = SamplingParams {
            temperature: 0.83,
            top_p: 0.94,
            top_k: 7,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: Some(8675309),
        };
        let previous = [3, 1, 4, 1, 5];
        let base_logits = [0.2_f32, -0.1, 0.7, 1.1, 0.0, 0.5, -0.4, 0.9];
        let mut plain_logits = base_logits;
        let mut logprob_logits = base_logits;
        let plain = sample_token(&mut plain_logits, &params, &previous);
        let (with_logprob, logprob) =
            sample_token_with_logprob(&mut logprob_logits, &params, &previous);
        assert_eq!(with_logprob, plain);
        assert!(logprob.is_finite());
    }

    #[test]
    fn sampler_all_pass_matches_raw_softmax() {
        // With temp=1, no truncation, the empirical distribution must match
        // softmax(logits) within sampling noise on a moderate sample size.
        let logits = vec![2.0_f32, 1.0, 0.0, -1.0, -2.0];
        let expected = raw_softmax(&logits);
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        let freq = sample_frequencies(&logits, &params, 20_000);
        for i in 0..logits.len() {
            let diff = (freq[i] - expected[i]).abs();
            assert!(
                diff < 0.02,
                "all-pass sampler diverges from softmax at idx {i}: \
                 expected={:.4} got={:.4} diff={:.4}",
                expected[i],
                freq[i],
                diff,
            );
        }
    }

    #[test]
    fn sampler_temperature_concentrates_winner() {
        // Pin the temperature semantics: lowering temp must INCREASE the
        // winner-pick rate. Buggy chain (temp on probs not logits) compresses
        // this effect.
        let logits = vec![3.0_f32, 2.0, 1.0, 0.0];
        let cold = SamplingParams {
            temperature: 0.3,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        let hot = SamplingParams {
            temperature: 2.0,
            ..cold.clone()
        };
        let cold_freq = sample_frequencies(&logits, &cold, 10_000);
        let hot_freq = sample_frequencies(&logits, &hot, 10_000);
        // Cold winner-rate must be substantially higher than hot.
        assert!(
            cold_freq[0] - hot_freq[0] > 0.20,
            "temperature does not concentrate winner: cold={:.3} hot={:.3} \
             diff={:.3}",
            cold_freq[0],
            hot_freq[0],
            cold_freq[0] - hot_freq[0],
        );
        // Cold winner-rate at temp=0.3 should be ≥ 0.85 (analytic ~0.96).
        assert!(
            cold_freq[0] > 0.80,
            "cold winner-rate too low: {:.3} (expected > 0.80)",
            cold_freq[0],
        );
    }

    #[test]
    fn sampler_min_p_filters_distant_tokens() {
        // With one dominant logit and a long tail of small logits, min_p=0.05
        // (logit threshold = max + ln(0.05) ≈ max - 3.0) must filter out
        // anything below that threshold.
        let mut logits = vec![0.5_f32; 100];
        logits[7] = 10.0; // winner: max_logit = 10.0; threshold = 7.0
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.05,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        let freq = sample_frequencies(&logits, &params, 5_000);
        // Only index 7 passes the min-p logit threshold; sampler must always
        // return it.
        assert!(
            freq[7] > 0.99,
            "min-p failed to isolate dominant token: freq[7]={:.4}",
            freq[7],
        );
    }

    #[test]
    fn sampler_top_k_truncates_to_k_candidates() {
        // With top_k=2 and three distinct logits, only the top two should
        // ever be sampled.
        let logits = vec![1.0_f32, 2.0, 3.0, 0.0, -1.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 2,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        let freq = sample_frequencies(&logits, &params, 5_000);
        // idx 2 (logit=3.0) and idx 1 (logit=2.0) are the top 2.
        assert_eq!(freq[3], 0.0, "top-k=2 leaked to idx 3 (logit=0.0)");
        assert_eq!(freq[4], 0.0, "top-k=2 leaked to idx 4 (logit=-1.0)");
        assert_eq!(freq[0], 0.0, "top-k=2 leaked to idx 0 (logit=1.0)");
    }

    #[test]
    fn sampler_default_chain_preserves_dominant_winner() {
        // Pin the regression: default chain (temp=0.8 top_p=0.95 top_k=40
        // min_p=0.05) on logits with a moderately dominant winner must pick
        // it >70% of the time. Pre-fix the chain returned ~uniform on the
        // top-k=40 set.
        let mut logits = vec![0.0_f32; 50];
        logits[7] = 5.0; // winner well above the long-tail
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.05,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        let freq = sample_frequencies(&logits, &params, 5_000);
        assert!(
            freq[7] > 0.70,
            "regression: dominant-winner pick rate too low under default \
             chain: freq[7]={:.4} (pre-fix bug returned ~0.025)",
            freq[7],
        );
    }

    #[test]
    fn greedy_path_unchanged_at_temp_zero() {
        let mut logits = vec![0.0_f32, 5.0, 3.0, 1.0];
        let params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        assert_eq!(sample_token(&mut logits, &params, &[]), 1);
    }

    // ----------------------------------------------------------------
    // ADR-005 iter-25: sample_token_from_topk tests
    // ----------------------------------------------------------------

    #[test]
    fn topk_with_k1_returns_single_index_regardless_of_temperature() {
        let top_indices = vec![42u32];
        let top_values = vec![3.7_f32];
        for &temp in &[0.0_f64, 0.5, 0.8, 1.5, 5.0] {
            for &top_p in &[0.0_f64, 0.5, 0.95, 1.0] {
                let params = SamplingParams {
                    temperature: temp,
                    top_p,
                    top_k: 0,
                    min_p: 0.0,
                    repetition_penalty: 1.0,
                    max_tokens: 1,
                    seed: None,
                };
                assert_eq!(
                    sample_token_from_topk(&top_indices, &top_values, &params),
                    42,
                    "K=1 must always return the single index (temp={}, top_p={})",
                    temp,
                    top_p,
                );
            }
        }
    }

    #[test]
    fn topk_empty_returns_zero() {
        let params = SamplingParams::default();
        assert_eq!(sample_token_from_topk(&[], &[], &params), 0);
    }

    #[test]
    fn topk_temp_zero_returns_max_value_index() {
        // Unsorted top-K (matches kernel output convention).
        let top_indices = vec![100u32, 200, 300, 400];
        let top_values = vec![1.0_f32, 5.0, 3.0, 2.0];
        let params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        // Max value 5.0 is at index 1 in the top_values array → top_indices[1] = 200.
        assert_eq!(
            sample_token_from_topk(&top_indices, &top_values, &params),
            200,
        );
    }

    #[test]
    fn topk_matches_full_v_path_within_sampling_noise() {
        // Construct a synthetic vocab where the top 8 logits are
        // dominant and the rest are far below. Compare empirical
        // distributions of `sample_token` (full V) vs
        // `sample_token_from_topk` (pre-extracted top-K) at temp=0.5,
        // top_k=8. Frequencies must match within ±5 % per index.
        let v: usize = 1000;
        let mut full_logits = vec![-10.0_f32; v];
        // 8 dominant logits at known positions with descending values.
        let top_pos = [3usize, 17, 42, 99, 250, 500, 700, 999];
        let top_vals = [5.0_f32, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5];
        for (&pos, &val) in top_pos.iter().zip(top_vals.iter()) {
            full_logits[pos] = val;
        }

        let params = SamplingParams {
            temperature: 0.5,
            top_p: 1.0,
            top_k: 8,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };

        let n = 4_000usize;

        // Full-V path frequencies.
        let mut full_counts = vec![0usize; v];
        for _ in 0..n {
            let mut buf = full_logits.clone();
            let tok = sample_token(&mut buf, &params, &[]);
            full_counts[tok as usize] += 1;
        }

        // Top-K-only path frequencies. Indices/values must be parallel
        // and may be unsorted (matches kernel output).
        let topk_indices: Vec<u32> = top_pos.iter().map(|&p| p as u32).collect();
        let topk_values: Vec<f32> = top_vals.to_vec();
        let mut topk_counts = vec![0usize; v];
        for _ in 0..n {
            let tok = sample_token_from_topk(&topk_indices, &topk_values, &params);
            topk_counts[tok as usize] += 1;
        }

        // Verify the top 8 frequencies match within sampling tolerance.
        for &pos in &top_pos {
            let f_full = full_counts[pos] as f64 / n as f64;
            let f_topk = topk_counts[pos] as f64 / n as f64;
            assert!(
                (f_full - f_topk).abs() < 0.05,
                "top-K path diverges from full-V path at idx {}: \
                 full={:.4} topk={:.4} diff={:.4}",
                pos,
                f_full,
                f_topk,
                (f_full - f_topk).abs(),
            );
        }
        // Tail (everything outside the top 8) must be ~0 in both paths.
        for i in 0..v {
            if !top_pos.contains(&i) {
                assert_eq!(
                    full_counts[i], 0,
                    "full-V path leaked to tail idx {} ({} hits)",
                    i, full_counts[i]
                );
                assert_eq!(
                    topk_counts[i], 0,
                    "top-K path leaked to tail idx {} ({} hits)",
                    i, topk_counts[i]
                );
            }
        }
    }

    #[test]
    fn topk_unsorted_input_preserves_distribution() {
        // The kernel returns top-K unsorted. Verify that scrambling the
        // (idx, val) pair order does not change the sampling outcome at
        // temp=0 (greedy) — picks the max-value index regardless of
        // input ordering.
        let top_indices_a = vec![10u32, 20, 30, 40];
        let top_values_a = vec![1.0_f32, 5.0, 3.0, 2.0];
        // Same data, scrambled: (20, 5.0) was at index 1 → now at index 2.
        let top_indices_b = vec![10u32, 30, 20, 40];
        let top_values_b = vec![1.0_f32, 3.0, 5.0, 2.0];

        let params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        let a = sample_token_from_topk(&top_indices_a, &top_values_a, &params);
        let b = sample_token_from_topk(&top_indices_b, &top_values_b, &params);
        assert_eq!(a, 20, "expected max-value idx 20, got {}", a);
        assert_eq!(b, 20, "scrambled order changed greedy result: {}", b);
    }

    /// ADR-020 AC#7 — `sample_token_with_logprob` returns the chosen
    /// token + its log-softmax under the raw model distribution.
    /// Greedy on a uniform-shifted distribution gives `-log(N)` per
    /// element; the chosen token's logprob must be ≈ -log(vocab_size).
    #[test]
    fn sample_token_with_logprob_uniform_distribution() {
        // Uniform logits → uniform softmax → log_softmax = -log(N) for all.
        let n = 64usize;
        let mut logits = vec![0.5_f32; n];
        let params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        let (_token, logprob) = sample_token_with_logprob(&mut logits, &params, &[]);
        let expected = -(n as f32).ln();
        assert!(
            (logprob - expected).abs() < 1e-4,
            "uniform logprob: expected {expected:.6}, got {logprob:.6}"
        );
    }

    /// Greedy on a one-hot-ish distribution: chosen token has nearly
    /// all the probability mass, so logprob ≈ 0.
    #[test]
    fn sample_token_with_logprob_concentrated_distribution() {
        let n = 64usize;
        let mut logits = vec![-100.0_f32; n];
        logits[42] = 100.0;
        let params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        let (token, logprob) = sample_token_with_logprob(&mut logits, &params, &[]);
        assert_eq!(token, 42);
        assert!(
            logprob > -1e-3,
            "concentrated logprob: expected ≈ 0, got {logprob:.6}"
        );
    }

    /// Two-token logits where token 1 has 2× the probability of token 0:
    ///   logits = [0.0, ln(2)]  →  softmax = [1/3, 2/3]
    ///   greedy picks token 1; logprob = ln(2/3) ≈ -0.4055
    #[test]
    fn sample_token_with_logprob_known_two_token_distribution() {
        let mut logits = vec![0.0_f32, 2.0_f32.ln()];
        let params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        let (token, logprob) = sample_token_with_logprob(&mut logits, &params, &[]);
        assert_eq!(token, 1, "greedy should pick the larger logit");
        let expected = (2.0_f32 / 3.0).ln();
        assert!(
            (logprob - expected).abs() < 1e-5,
            "two-token logprob: expected {expected:.6}, got {logprob:.6}"
        );
    }

    /// Degenerate: all -inf logits → greedy fallback + logprob = -inf.
    #[test]
    fn sample_token_with_logprob_all_neg_inf_returns_inf() {
        let mut logits = vec![f32::NEG_INFINITY; 16];
        let params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1,
            seed: None,
        };
        let (_token, logprob) = sample_token_with_logprob(&mut logits, &params, &[]);
        assert!(logprob.is_infinite() && logprob < 0.0);
    }

    /// The strict first-wins scan `sample_greedy` replaced; its result is
    /// the contract.
    fn sample_greedy_scan(logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let mut best_idx = 0;
        let mut best_val = logits[0];
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        best_idx as u32
    }

    #[test]
    fn sample_greedy_matches_first_wins_scan_on_edge_cases() {
        let nan = f32::NAN;
        let cases: Vec<Vec<f32>> = vec![
            vec![],
            vec![nan],
            vec![nan, 1.0, 2.0],
            vec![1.0, nan, 2.0, nan],
            vec![2.0, 2.0, 2.0],
            vec![-0.0, 0.0],
            vec![0.0, -0.0],
            vec![-1.0, -0.0, 0.0, -0.0],
            vec![f32::NEG_INFINITY; 40],
            vec![f32::NEG_INFINITY, nan, f32::NEG_INFINITY],
            vec![1.0, f32::INFINITY, f32::INFINITY, 3.0],
            vec![f32::MIN, f32::MAX, f32::MAX],
            vec![1.0e-45, -1.0e-45, 1.0e-45],
        ];
        for logits in &cases {
            assert_eq!(sample_greedy(logits), sample_greedy_scan(logits), "{logits:?}");
        }
        // The maximum (twice, adjacent) at positions covering the lane tail
        // and both sides of each block boundary of a vocab-sized slice.
        const VOCAB: usize = 248_320;
        let mut logits = vec![0.5_f32; VOCAB];
        for index in [0, 15, 16, 511, 512, 513, 1023, 248_303, 248_304, 248_319] {
            let next = (index + 1) % VOCAB;
            logits[index] = 7.0;
            logits[next] = 7.0;
            assert_eq!(sample_greedy(&logits), sample_greedy_scan(&logits), "max at {index}");
            logits[index] = 0.5;
            logits[next] = 0.5;
        }
    }

    #[test]
    fn sample_greedy_matches_first_wins_scan_on_random_adversarial_slices() {
        let specials = [
            0.0_f32,
            -0.0,
            1.0,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            1.0e-45,
            -1.0e-45,
            3.5,
        ];
        let mut seed = 0x9E37_79B9_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            seed >> 8
        };
        for case in 0..50_000_u32 {
            let len = 1 + next() as usize % 97 + if case % 10 == 0 { 1_100 } else { 0 };
            let pool = 1 + next() as usize % specials.len();
            let logits: Vec<f32> = (0..len)
                .map(|_| {
                    if next() % 3 == 0 {
                        (next() % 7) as f32 - 3.0
                    } else {
                        specials[next() as usize % pool]
                    }
                })
                .collect();
            assert_eq!(
                sample_greedy(&logits),
                sample_greedy_scan(&logits),
                "case {case}: {logits:?}"
            );
        }
    }
}
