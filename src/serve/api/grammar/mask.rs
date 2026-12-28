//! Logit-masking for grammar-constrained decoding.
//!
//! Given a running `GrammarRuntime` and a per-vocab pre-decoded token text
//! table, `mask_invalid_tokens` decodes candidates into one flat code-point
//! arena and rejects them as sets against the live grammar stacks: one shared
//! traversal per candidate set rather than one deep runtime clone per token.
//! Invalid candidates are set to `-inf`; the sampler (`sampler_pure`) then
//! picks from the remaining live tokens.
//!
//! This is the CPU-side half of live `response_format: {json_object}` /
//! `{json_schema}` and tool-call enforcement (ADR-005 Decision #6). Every
//! production family exposes logits and invokes this helper before sampling.
//!
//! # Complexity
//!
//! The candidate table is decoded once per mask and filtered collectively as
//! grammar branches advance.  This avoids the former `vocab_size` deep clones
//! and their repeated `Vec`/`HashSet` stack expansion.  Precompute the token
//! byte table (`Vec<Vec<u8>>`) once at engine load; rebuilding it per step
//! would still dominate this path.
//!
//! # Design notes
//!
//! - The caller owns the pre-decoded token text table. Rebuilding it every
//!   call would dominate runtime; cache it on the engine.
//! - The old clone-per-token implementation remains test-only as an exact
//!   oracle.  Regression tests require identical masks across literals,
//!   alternations, broad strings, UTF-8 partials, and dead/accepting states.
//! - Token text may contain partial UTF-8 (tokenizer pieces like GPT-2's
//!   `Ġ` prefix ARE full UTF-8 here after decoding; BPE byte-fallback
//!   tokens are handled by `GrammarRuntime::accept_token`'s incremental
//!   UTF-8 decoder).

use super::sampler::{
    decode_candidate_utf8, may_start, reject_candidates, GrammarCandidate, GrammarRuntime,
};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Maximum number of descending-logit candidates checked directly before
/// falling back to the exhaustive vocabulary mask.
const GREEDY_PROBE_LIMIT: usize = 64;

/// Grammar states whose mask a runtime keeps.
const KEPT_MASKS: usize = 16;

/// Masks of the last grammar states over one token table, for a runtime and
/// its clones. Text inside a tool argument leaves the grammar in the same state
/// after nearly every token, and the same state allows the same tokens.
#[derive(Debug)]
pub(super) struct KeptMasks {
    /// Held, so that no other table can take its address.
    table: Arc<Vec<Vec<u8>>>,
    kept: Mutex<Vec<KeptMask>>,
}

#[derive(Debug)]
struct KeptMask {
    stacks: super::sampler::Stacks,
    partial_utf8: super::sampler::PartialUtf8,
    dsml_scan: super::dsml_lexical::Scan,
    eog_token_ids: Vec<u32>,
    /// One bit for each token of the table.
    allowed: Arc<[u64]>,
}

impl KeptMasks {
    pub(super) fn new(table: Arc<Vec<Vec<u8>>>) -> Self {
        Self { table, kept: Mutex::default() }
    }

    fn get(&self, grammar: &GrammarRuntime, eog_token_ids: &[u32]) -> Option<Arc<[u64]>> {
        let mut kept = self.kept.lock().ok()?;
        let at = kept.iter().rposition(|mask| {
            mask.partial_utf8 == grammar.partial_utf8
                && mask.dsml_scan == grammar.dsml_scan
                && mask.stacks == grammar.stacks
                && mask.eog_token_ids == eog_token_ids
        })?;
        // The last one is the newest, the first one goes when room is needed.
        kept[at..].rotate_left(1);
        kept.last().map(|mask| mask.allowed.clone())
    }

    fn put(&self, grammar: &GrammarRuntime, eog_token_ids: &[u32], allowed: Arc<[u64]>) {
        let Ok(mut kept) = self.kept.lock() else { return };
        if kept.len() == KEPT_MASKS {
            kept.remove(0);
        }
        kept.push(KeptMask {
            stacks: grammar.stacks.clone(),
            partial_utf8: grammar.partial_utf8,
            dsml_scan: grammar.dsml_scan,
            eog_token_ids: eog_token_ids.to_vec(),
            allowed,
        });
    }
}

thread_local! {
    /// Reused candidate storage for temperature-zero grammar sampling. A
    /// 262K-entry Gemma vocabulary is ~4 MiB here and is retained per worker
    /// thread instead of allocated for every generated tool token.
    static GREEDY_CANDIDATES: RefCell<Vec<(usize, f32)>> = const { RefCell::new(Vec::new()) };
}

// ---------------------------------------------------------------------------
// Z_t instrumentation (pre-mask admissible probability mass).
//
// Z_t = sum of softmax probabilities over the tokens that SURVIVE the grammar
// mask, computed against the pre-mask logits.  It is the grammar campaign's
// cliff detector: a healthy constrained step has Z_t near 1 (the model's own
// mass already sits inside the language); a mandatory low-mass transition
// shows Z_t collapsing toward 0 before a mechanical failure appears.
//
// Gated by env HF2Q_ZT_LOG=<path>.  When unset, cost is one branch per mask.
// When set, appends one JSON line per mask call:
//   {"seq":N,"z":0.97,"masked":1234,"finite":250000}
// ---------------------------------------------------------------------------

/// Whether Z_t logging is active (resolved once from the environment).
static ZT_LOG_PATH: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
/// Monotonic sequence number for log lines.
static ZT_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn zt_log_path() -> Option<&'static std::path::PathBuf> {
    ZT_LOG_PATH
        .get_or_init(|| {
            std::env::var("HF2Q_ZT_LOG").ok().and_then(|v| {
                let v = v.trim();
                if v.is_empty() {
                    None
                } else {
                    Some(std::path::PathBuf::from(v))
                }
            })
        })
        .as_ref()
}

/// Compute Z_t and append one JSONL record.  Called AFTER the mask pass with
/// the post-mask logits plus the pre-mask snapshot of finite logits.
fn zt_record(pre_finite_logits: &[(usize, f32)], post_logits: &[f32], masked: usize) {
    let Some(path) = zt_log_path() else { return };
    // softmax denominator over the pre-mask finite logits
    let max = pre_finite_logits
        .iter()
        .map(|(_, l)| *l)
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return;
    }
    let denom: f64 = pre_finite_logits
        .iter()
        .map(|(_, l)| (*l - max) as f64)
        .map(f64::exp)
        .sum();
    if denom <= 0.0 {
        return;
    }
    // numerator: pre-mask probability mass whose logits are STILL finite
    let numer: f64 = pre_finite_logits
        .iter()
        .filter(|(i, _)| post_logits[*i].is_finite())
        .map(|(_, l)| (*l - max) as f64)
        .map(f64::exp)
        .sum();
    let z = numer / denom;
    let seq = ZT_SEQ.fetch_add(1, Ordering::Relaxed);
    let line = format!(
        "{{\"seq\":{seq},\"z\":{z:.6e},\"masked\":{masked},\"finite\":{}}}\n",
        pre_finite_logits.len()
    );
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        use std::io::Write;
        let _ = f.write_all(line.as_bytes());
    }
}

/// Select the highest-logit grammar-valid token for temperature-zero decode.
///
/// A full candidate-set grammar mask visits the whole vocabulary. That is
/// needlessly expensive for greedy agentic tool calls when the model's top
/// candidate is normally already valid. Probe candidates in
/// descending logit order by repeatedly finding the current argmax, and fall
/// back to the exhaustive mask after a bounded number of misses. The result is
/// exactly the same highest-logit valid token as mask-then-argmax; only the
/// amount of rejected work changes.
///
/// The first candidate (the usual winner) comes from one vectorizable scan
/// ([`first_probe_candidate`]); only when it is rejected are the remaining
/// candidates ordered, with the probe budget reduced by one, so the probe
/// sequence, the logits it rejects and the fallback are those of ordering
/// every candidate up front.
pub fn sample_greedy_valid_token(
    logits: &mut [f32],
    previous_tokens: &[u32],
    repetition_penalty: f64,
    grammar: &GrammarRuntime,
    token_bytes: &[Vec<u8>],
    eog_token_ids: &[u32],
) -> u32 {
    if repetition_penalty != 1.0 && !previous_tokens.is_empty() {
        crate::serve::sampler_pure::apply_repetition_penalty(
            logits,
            previous_tokens,
            repetition_penalty,
        );
    }
    if grammar.is_awaiting_trigger() {
        return crate::serve::sampler_pure::sample_greedy(logits);
    }

    // `Some(token)` accepts; `None` rejects and removes the token from the
    // candidates by masking its logit.
    let probe = |logits: &mut [f32], token: usize| -> Option<u32> {
        let Some(bytes) = token_bytes.get(token) else {
            return Some(token as u32);
        };
        if eog_token_ids.contains(&(token as u32)) {
            if grammar.is_terminally_accepted() {
                return Some(token as u32);
            }
            logits[token] = f32::NEG_INFINITY;
            return None;
        }
        // the peer rejects empty non-EOG pieces even after acceptance.
        if bytes.is_empty() || bytes.first() == Some(&0) {
            logits[token] = f32::NEG_INFINITY;
            return None;
        }
        let mut runtime = grammar.clone();
        if runtime.accept_token(token as u32, bytes) {
            return Some(token as u32);
        }
        logits[token] = f32::NEG_INFINITY;
        None
    };

    let Some(first) = first_probe_candidate(logits) else {
        // No finite candidate: the exhaustive mask decides, as before.
        mask_invalid_tokens_with_eog(grammar, token_bytes, eog_token_ids, logits);
        return crate::serve::sampler_pure::sample_greedy(logits);
    };
    if let Some(token) = probe(logits, first) {
        return token;
    }

    let selected = GREEDY_CANDIDATES.with(|cell| {
        let mut candidates = cell.borrow_mut();
        candidates.clear();
        candidates.reserve(logits.len());
        candidates.extend(
            logits
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, logit)| logit.is_finite()),
        );
        if candidates.is_empty() {
            return None;
        }

        let compare = |left: &(usize, f32), right: &(usize, f32)| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        };
        // The first of the GREEDY_PROBE_LIMIT probes is spent above.
        let limit = (GREEDY_PROBE_LIMIT - 1).min(candidates.len());
        if limit == 0 {
            return None;
        }
        if candidates.len() > limit {
            candidates.select_nth_unstable_by(limit - 1, compare);
            candidates.truncate(limit);
        }
        candidates.sort_unstable_by(compare);
        candidates
            .iter()
            .find_map(|&(token, _)| probe(logits, token))
    });
    if let Some(token) = selected {
        return token;
    }

    mask_invalid_tokens_with_eog(grammar, token_bytes, eog_token_ids, logits);
    crate::serve::sampler_pure::sample_greedy(logits)
}

/// The tokens that top-k picks from these very logits, with any bias or penalty
/// already in them, after the grammar's mask, best first. Only the best
/// candidates are compared with the grammar, for a small part of the cost of the
/// whole vocabulary; those it refuses are masked in `logits`. `None` where that
/// leaves fewer than `k`, or equal logits would leave the choice or its order
/// open: then the whole vocabulary has to be compared or ordered.
pub fn best_allowed(
    grammar: Option<(&GrammarRuntime, &[u32])>,
    token_bytes: &[Vec<u8>],
    logits: &mut [f32],
    k: usize,
) -> Option<Vec<(usize, f32)>> {
    // The log of removed probability needs the whole vocabulary.
    if zt_log_path().is_some() {
        return None;
    }
    // One more than needed shows whether the last place is a tie.
    let probes = k + 1 + 16;
    let mut best = crate::serve::sampler_pure::best(logits, probes);
    let all = best.len() < probes;
    if let Some((grammar, eog)) = grammar {
        mask_tokens(grammar, token_bytes, eog, logits, best.iter().map(|&(token, _)| token));
        best.retain(|&(token, _)| logits[token].is_finite());
    }
    best.truncate(k + 1);
    let clear = (all || best.len() > k) && best.windows(2).all(|pair| pair[0].1 != pair[1].1);
    best.truncate(k);
    (clear && !best.is_empty()).then_some(best)
}

/// The first candidate of the probe order: the finite logit that is largest
/// under [`f32::total_cmp`] (so `0.0` ranks above `-0.0`), lowest index among
/// equal values; `None` when no logit is finite. Two vectorizable passes over
/// the total-order integer key `total_cmp` itself compares.
fn first_probe_candidate(logits: &[f32]) -> Option<usize> {
    // Non-finite values get `i32::MIN`, which no finite value's key reaches
    // (only a negative NaN bit pattern maps there).
    let key = |value: f32| {
        let bits = value.to_bits() as i32;
        let key = bits ^ (((bits >> 31) as u32) >> 1) as i32;
        if value.is_finite() {
            key
        } else {
            i32::MIN
        }
    };
    const LANES: usize = 16;
    let mut lanes = [i32::MIN; LANES];
    let chunks = logits.chunks_exact(LANES);
    let tail = chunks.remainder();
    for chunk in chunks {
        for (lane, &value) in lanes.iter_mut().zip(chunk) {
            *lane = (*lane).max(key(value));
        }
    }
    let best = tail
        .iter()
        .map(|&value| key(value))
        .chain(lanes)
        .max()
        .unwrap_or(i32::MIN);
    if best == i32::MIN {
        return None;
    }
    logits.iter().position(|&value| key(value) == best)
}

/// Mask tokens whose byte-text would drive the grammar dead.
///
/// `token_bytes[i]` is the UTF-8 text emitted when token id `i` is
/// sampled (`token_text::token_raw_bytes`: the decoded text, or the raw
/// bytes of a lone byte-fallback/byte-level piece). Candidates are
/// decoded into one shared code-point arena and rejected against the live
/// grammar stacks; rejected `logits[i]` are set to `f32::NEG_INFINITY`.
///
/// Returns the number of tokens masked. `f32::NEG_INFINITY` is the
/// standard logit-mask value: after softmax it becomes zero probability
/// and the sampler's top-k / top-p pruning drops it naturally.
///
/// Declared EOG tokens survive only when the grammar is already accepting.
/// Empty non-EOG pieces are always masked, matching the peer's fail-closed
/// vocabulary path.
///
/// # Panics
///
/// None. Indices out of bounds are silently skipped.
pub fn mask_invalid_tokens(
    grammar: &GrammarRuntime,
    token_bytes: &[Vec<u8>],
    logits: &mut [f32],
) -> usize {
    mask_invalid_tokens_with_eog(grammar, token_bytes, &[], logits)
}

/// EOG-aware grammar mask matching the peer's vocabulary-bound apply path.
/// EOG ids survive only in an already-accepting state and never participate
/// in token-terminal matching. Empty non-EOG pieces are always rejected.
pub fn mask_invalid_tokens_with_eog(
    grammar: &GrammarRuntime,
    token_bytes: &[Vec<u8>],
    eog_token_ids: &[u32],
    logits: &mut [f32],
) -> usize {
    // Wave 2.6 W-α5 Q2: a suspended runtime (lazy-grammar awaiting its
    // open-marker trigger) masks NOTHING — preamble tokens before the
    // tool-call open marker are unconstrained.  Skip the per-token
    // clone+accept loop entirely (it would also self-gate, but each
    // clone is non-trivial).  This is the apply-half of the dual-gate
    // An awaiting-trigger grammar leaves preamble logits untouched.
    if grammar.is_awaiting_trigger() {
        return 0;
    }
    // Z_t instrumentation: snapshot pre-mask finite logits (only when the
    // HF2Q_ZT_LOG env gate is on; zero cost otherwise).
    let pre_snapshot: Option<Vec<(usize, f32)>> = if zt_log_path().is_some() {
        Some(
            logits
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, l)| l.is_finite())
                .collect(),
        )
    } else {
        None
    };
    let n = token_bytes.len().min(logits.len());
    let masks = grammar.masks.as_ref();
    let masks = masks.filter(|masks| std::ptr::eq(masks.table.as_slice(), token_bytes));
    let masked = if let Some(masks) = masks {
        let allowed = masks.get(grammar, eog_token_ids).unwrap_or_else(|| {
            // Of all tokens, not only of those that are finite in this row.
            let tokens = token_bytes.len();
            let mut all = vec![0.0; tokens];
            mask_tokens(grammar, token_bytes, eog_token_ids, &mut all, 0..tokens);
            let words = all.chunks(64).map(|tokens| {
                let bits = tokens.iter().enumerate();
                bits.fold(0, |word, (i, logit)| word | u64::from(logit.is_finite()) << i)
            });
            let allowed: Arc<[u64]> = words.collect();
            masks.put(grammar, eog_token_ids, allowed.clone());
            allowed
        });
        apply_mask(&allowed, &mut logits[..n])
    } else {
        mask_tokens(grammar, token_bytes, eog_token_ids, logits, 0..n)
    };
    if let Some(pre) = pre_snapshot {
        zt_record(&pre, logits, masked);
    }
    masked
}

/// Mask the finite logits without a bit in `allowed`; returns how many.
fn apply_mask(allowed: &[u64], logits: &mut [f32]) -> usize {
    let mut masked = 0;
    for (&word, logits) in allowed.iter().zip(logits.chunks_mut(64)) {
        if word == u64::MAX {
            continue;
        }
        for (i, logit) in logits.iter_mut().enumerate() {
            if word >> i & 1 == 0 && logit.is_finite() {
                *logit = f32::NEG_INFINITY;
                masked += 1;
            }
        }
    }
    masked
}

/// Mask those of `tokens` that the grammar refuses; returns how many.
fn mask_tokens(
    grammar: &GrammarRuntime,
    token_bytes: &[Vec<u8>],
    eog_token_ids: &[u32],
    logits: &mut [f32],
    tokens: impl ExactSizeIterator<Item = usize>,
) -> usize {
    if grammar.is_awaiting_trigger() {
        return 0;
    }
    let mut code_points = Vec::with_capacity(tokens.len().saturating_mul(2));
    let mut candidates = Vec::with_capacity(tokens.len());
    let mut masked = 0usize;
    // Fixed text allows a few characters next. Most tokens begin with another
    // one, so they go before they are decoded.
    let starts: [bool; 256] = std::array::from_fn(|byte| may_start(grammar, byte as u8));

    for i in tokens {
        if !logits[i].is_finite() {
            // Already masked (e.g. by logit_bias or a prior pass).
            continue;
        }
        let bytes = &token_bytes[i];
        if eog_token_ids.contains(&(i as u32)) {
            if !grammar.is_terminally_accepted() {
                logits[i] = f32::NEG_INFINITY;
                masked += 1;
            }
            continue;
        }
        if bytes.is_empty() || bytes.first() == Some(&0) {
            logits[i] = f32::NEG_INFINITY;
            masked += 1;
            continue;
        }
        if !starts[usize::from(bytes[0])] {
            logits[i] = f32::NEG_INFINITY;
            masked += 1;
            continue;
        }
        let start = code_points.len();
        let Some(partial_utf8) =
            decode_candidate_utf8(bytes, grammar.partial_utf8, &mut code_points)
        else {
            logits[i] = f32::NEG_INFINITY;
            masked += 1;
            continue;
        };
        candidates.push(GrammarCandidate {
            index: i,
            token_id: i as u32,
            cursor: start,
            end: code_points.len(),
            partial_utf8,
        });
    }

    let scans = grammar.dsml_guard.as_ref().map(|_| {
        super::dsml_lexical::Guard::scans(grammar.dsml_scan,&candidates,&code_points)
    });
    let rejects = reject_candidates(&grammar.grammar, &grammar.stacks, &candidates, &code_points,
        grammar.dsml_guard.as_deref(),scans.as_deref());
    for reject in rejects {
        if logits[reject.index].is_finite() {
            logits[reject.index] = f32::NEG_INFINITY;
            masked += 1;
        }
    }
    masked
}
