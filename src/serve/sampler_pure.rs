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
