//! Native DeepSeek-V4-Flash serving adapter.
//!
//! The worker owns one demand-grown cache and the exact token sequence
//! committed into it. Growing OpenAI transcripts reuse that live prefix across
//! capacity changes and prefill only the rendered suffix;
//! divergent/compacted transcripts reset.

mod joint_decode;
mod live_calls;
#[cfg(test)]
mod mixed_step_tests;
mod progress;
pub(super) mod sampling;
mod slot_provision;
mod slots;
pub(super) mod stream;

pub(super) use sampling::generate_once;
pub(super) use slots::{
    Deepseek4CooperativePrefillPlan, Deepseek4PrefillAdvance, Deepseek4PrefillState,
    Deepseek4SlotCompletion, Deepseek4SlotState,
};
pub(super) use stream::generate_stream;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use mlx_native::gguf::GgufFile;
use mlx_native::MlxBuffer;
use tokenizers::Tokenizer;

use crate::inference::models::deepseek4::{
    cache::{Deepseek4Cache, Deepseek4CacheSnapshot},
    decode_scratch_stats, matrix_prefill_chunk_len, prefill_scratch_stats, release_decode_scratch,
    release_prefill_scratch, tokenizer as deepseek_tokenizer, Deepseek4Model,
    TransientScratchStats, MIN_MATRIX_APPEND_TOKENS,
};
use crate::serve::kv_persist::families::deepseek4_anchor::Deepseek4DiskPersistor;
use crate::serve::load_info::{
    self, ArchFamily, ChatTemplateSource, LoadInfo, LoadInfoBuilder, MoeShape, TokenizerSource,
};

use self::progress::RequestProgress;
use super::engine::LoadOptions;
use super::engine_error::EngineRequestError;
use super::engine_supervisor::EngineSupervisor;

const INITIAL_CACHE_LENGTH: usize = 131_072;
pub(crate) const RECOVERY_TAIL_TOKENS: usize = 8;

/// Rows of the next matrix chunk of one prompt segment (cursor to recovery
/// anchor, or anchor to prompt end), or 0 when the segment replays token-wise.
///
/// The chunk never leaves a 1..`MIN_MATRIX_APPEND_TOKENS` row remainder: it
/// shrinks so the remainder is exactly the matrix minimum. Every row of a
/// segment therefore takes the matrix route, unless the whole segment is below
/// the minimum at a nonzero cursor (then every row is token-wise). The route
/// class of a row is a function of the request alone (prompt length, cached
/// position, anchor). A shrunk chunk keeps at least
/// `sliding_window - MIN_MATRIX_APPEND_TOKENS + 1` rows, so it is itself a
/// legal matrix chunk.
///
/// Chunk boundaries still vary with the route: the window multiplier that
/// solo, Mixed, the Mixed cohort slice and the cohort width choose moves
/// them (an unequal-plan cohort plans every lane at the cohort's per-lane
/// cap, whatever the companions' cursors), and only the 33-row floor is
/// guaranteed. Route equivalence therefore rests on
/// matrix-chunk split invariance, shown model-free at real shapes by
/// `chunk_split_invariance_tests` and on the release artifact by
/// `official_artifact_prefill_route_boundary_is_route_independent` (#726).
fn resumable_matrix_prefill_chunk_len(
    cache_position: usize,
    remaining: usize,
    sliding_window: usize,
    window_multiplier: usize,
) -> usize {
    let mut chunk =
        matrix_prefill_chunk_len(cache_position, remaining, sliding_window, window_multiplier);
    if chunk > 0 && remaining > chunk {
        let tail = remaining - chunk;
        if tail < MIN_MATRIX_APPEND_TOKENS {
            chunk = chunk.saturating_sub(MIN_MATRIX_APPEND_TOKENS - tail);
        }
    }
    chunk
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResumablePrefillChunk {
    Matrix(usize),
    Incremental(usize),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ResumablePrefillSlice {
    pub(crate) chunk: ResumablePrefillChunk,
    pub(crate) capture_anchor_after: bool,
}

pub(crate) fn plan_resumable_prefill_chunk(
    cache_position: usize,
    remaining: usize,
    sliding_window: usize,
    window_multiplier: usize,
    recovery_position: usize,
) -> Result<ResumablePrefillSlice> {
    anyhow::ensure!(
        remaining > 0,
        "DeepSeek-V4 resumable prefill made no progress"
    );
    anyhow::ensure!(
        sliding_window > 0 && window_multiplier > 0,
        "DeepSeek-V4 resumable prefill has an invalid window plan (window={}, multiplier={})",
        sliding_window,
        window_multiplier
    );
    let batch = resumable_matrix_prefill_chunk_len(
        cache_position,
        remaining,
        sliding_window,
        window_multiplier,
    );
    let chunk = if batch > 0 {
        ResumablePrefillChunk::Matrix(batch)
    } else {
        anyhow::ensure!(
            remaining < MIN_MATRIX_APPEND_TOKENS,
            "DeepSeek-V4 resumable prefill selected an empty chunk at cursor {} with {} tokens remaining (window={}, multiplier={})",
            cache_position,
            remaining,
            sliding_window,
            window_multiplier
        );
        ResumablePrefillChunk::Incremental(remaining)
    };
    let tokens = match chunk {
        ResumablePrefillChunk::Matrix(tokens) | ResumablePrefillChunk::Incremental(tokens) => {
            tokens
        }
    };
    let end = cache_position
        .checked_add(tokens)
        .context("DeepSeek-V4 resumable prefill chunk end overflowed")?;
    Ok(ResumablePrefillSlice {
        chunk,
        capture_anchor_after: end == recovery_position,
    })
}
const MAX_CHEAP_INCREMENTAL_SUFFIX_TOKENS: usize = 32;
const MIN_MATRIX_REUSE_PREFIX_TOKENS: usize = 128;
const GPU_TRANSACTION_TIMEOUT: Duration = Duration::from_secs(30);
/// Preserve a modest hot decode arena across successful agent turns, but do
/// not leave a multi-gigabyte working set idle beside a 100 GiB model.
const MAX_RETAINED_DECODE_SCRATCH_BYTES: usize = 256 * 1024 * 1024;

fn balance_fresh_three_chunk_prefill(
    cache_position: usize,
    token_count: usize,
    sliding_window: usize,
    default_windows: usize,
) -> usize {
    if cache_position != 0 || sliding_window == 0 || default_windows == 0 {
        return default_windows;
    }
    let default_chunk = sliding_window.saturating_mul(default_windows);
    if token_count <= default_chunk.saturating_mul(2)
        || token_count >= default_chunk.saturating_mul(3)
    {
        return default_windows;
    }
    token_count
        .div_ceil(3)
        .div_ceil(sliding_window)
        .clamp(1, default_windows)
}

fn should_retain_decode_scratch(stats: TransientScratchStats) -> bool {
    stats.free_bytes <= MAX_RETAINED_DECODE_SCRATCH_BYTES
}

fn log_scratch(action: &'static str, phase: &'static str, stats: TransientScratchStats) {
    if stats.free_buffers == 0 && stats.free_bytes == 0 {
        return;
    }
    tracing::info!(
        action,
        phase,
        buffers = stats.free_buffers,
        bytes = stats.free_bytes,
        "DeepSeek-V4 transient scratch"
    );
}

pub(super) fn release_completed_prefill_scratch() {
    let stats = prefill_scratch_stats();
    if stats.free_bytes > 0 {
        log_scratch("release", "prefill-complete", release_prefill_scratch());
    }
}

struct Deepseek4ResumablePrefill {
    cursor: usize,
    recovery_position: usize,
    window_multiplier: usize,
    cached_tokens: usize,
    origin: Deepseek4PrefillOrigin,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Deepseek4PrefillOrigin {
    Cold,
    Cached,
}

impl Deepseek4ResumablePrefill {
    fn initial_cached_tokens(&self) -> usize {
        self.cached_tokens
    }

    fn is_cold_wave(&self) -> bool {
        self.origin == Deepseek4PrefillOrigin::Cold
    }
}

enum Deepseek4ResumablePrefillAdvance {
    Pending {
        advanced_tokens: usize,
    },
    Ready {
        logits: MlxBuffer,
        cached_tokens: usize,
        advanced_tokens: usize,
    },
}

/// Fail-safe cleanup for early returns. Successful requests keep a bounded
/// decode arena hot; failed/cancelled requests release both arenas.
pub(super) struct RequestScratchGuard {
    completed: bool,
}

impl RequestScratchGuard {
    pub(super) fn new() -> Self {
        Self { completed: false }
    }

    pub(super) fn complete(mut self) {
        release_completed_prefill_scratch();
        let decode = decode_scratch_stats();
        if !should_retain_decode_scratch(decode) {
            log_scratch("release", "decode-retention-cap", release_decode_scratch());
        } else {
            log_scratch("retain", "decode-hot", decode);
        }
        self.completed = true;
    }
}

impl Drop for RequestScratchGuard {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        log_scratch(
            "release",
            "request-abort-prefill",
            release_prefill_scratch(),
        );
        log_scratch("release", "request-abort-decode", release_decode_scratch());
    }
}

pub struct Deepseek4LoadedModel {
    pub model: Deepseek4Model,
    pub cache: Deepseek4Cache,
    pub model_id: String,
    pub model_path: PathBuf,
    pub context_length: Option<usize>,
    pub quant_type: Option<String>,
    pub tokenizer: Tokenizer,
    pub chat_template: String,
    pub eos_token_ids: Vec<u32>,
    pub load_duration: Duration,
    pub provenance: crate::core::provenance::Provenance,
    /// Exact tokens currently committed into `cache`.
    committed_tokens: Vec<u32>,
    /// Logits following the last committed token, retained for an exact hit.
    live_logits: Option<MlxBuffer>,
    /// Cache state a small fixed tail before the end of a recent prompt. The
    /// official encoder can rewrite that tail when it drops old reasoning.
    turn_anchor: Option<Deepseek4CacheSnapshot>,
    turn_anchor_tokens: Vec<u32>,
    /// Prompt-boundary checkpoint captured by the current request. It is not
    /// promoted to reusable affinity until that request completes.
    pending_turn_anchor: Option<Deepseek4CacheSnapshot>,
    pending_turn_anchor_tokens: Vec<u32>,
    keep_turn_anchor_on_success: bool,
    request_anchor_transaction_active: bool,
    /// ADR-062 D4 — disk persistor for the recovery-anchor prefix
    /// images (one per conversation). `Some` iff the typed
    /// `--kv-persist` path was set at load. Shared with every agent
    /// slot session so both schedulers persist and hydrate.
    disk_persistor: Option<Arc<Deepseek4DiskPersistor>>,
    /// Full-logical-context agent sessions provisioned only for SlotAware.
    slot_sessions: Option<Vec<Deepseek4Session>>,
}

/// One retained DeepSeek-V4 agent context. The model/Metal execution state is
/// shared, but each slot owns independent KV, compressor state, recovery
/// anchor, and exact rendered-token identity.
pub(super) struct Deepseek4Session {
    cache: Deepseek4Cache,
    committed_tokens: Vec<u32>,
    live_logits: Option<MlxBuffer>,
    turn_anchor: Option<Deepseek4CacheSnapshot>,
    turn_anchor_tokens: Vec<u32>,
    pending_turn_anchor: Option<Deepseek4CacheSnapshot>,
    pending_turn_anchor_tokens: Vec<u32>,
    keep_turn_anchor_on_success: bool,
    request_anchor_transaction_active: bool,
    /// ADR-062 D4 — cloned from the loaded model so a slot's committed
    /// anchor persists from the session state on SlotAware.
    disk_persistor: Option<Arc<Deepseek4DiskPersistor>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Deepseek4CancellationRecovery {
    TurnAnchor,
    Reset,
}

fn deepseek4_cancellation_recovery(
    cache_poisoned: bool,
    anchor_position: Option<usize>,
    anchor_tokens: usize,
) -> Deepseek4CancellationRecovery {
    if !cache_poisoned && anchor_position == Some(anchor_tokens) && anchor_tokens > 0 {
        Deepseek4CancellationRecovery::TurnAnchor
    } else {
        Deepseek4CancellationRecovery::Reset
    }
}

impl Deepseek4Session {
    /// Start with the same bounded cache shape as the proven SerialFifo path,
    /// while keeping append-only KV lazy so four idle slots do not register
    /// their complete initial arenas as resident.
    /// `Deepseek4LoadedModel::ensure_cache_capacity` grows this session in
    /// 131K-token steps when its request needs more space, up to the complete
    /// per-slot logical context. Logical context is therefore independent of
    /// slot count without making short turns pay 524K-shaped Metal strides.
    pub(super) fn new(loaded: &Deepseek4LoadedModel) -> Result<Self> {
        let initial_capacity = loaded.context_limit().min(INITIAL_CACHE_LENGTH);
        let mut cache = loaded
            .model
            .allocate_logical_cache(initial_capacity)
            .with_context(|| {
                format!("allocate initial {initial_capacity}-token DeepSeek-V4 agent slot cache")
            })?;
        // ADR-059 #308: every slot cache plants the same graft (mirroring
        // the boot splice); cache growth re-splices by migration (the
        // graft rows travel with the copied rows).
        if let Some(bound) = loaded.model.kv_graft.as_ref() {
            cache
                .plant_compressed_graft(&bound.bank)
                .with_context(|| "DeepSeek-V4 compressed_kv graft splice at slot creation")?;
        }
        Ok(Self::from_empty_cache(loaded, cache))
    }

    /// Move an independently owned cache; no tensor payload is cloned.
    fn from_empty_cache(loaded: &Deepseek4LoadedModel, cache: Deepseek4Cache) -> Self {
        Self {
            cache,
            committed_tokens: Vec::new(),
            live_logits: None,
            turn_anchor: None,
            turn_anchor_tokens: Vec::new(),
            pending_turn_anchor: None,
            pending_turn_anchor_tokens: Vec::new(),
            keep_turn_anchor_on_success: false,
            request_anchor_transaction_active: false,
            disk_persistor: loaded.disk_persistor.clone(),
        }
    }

    pub(super) fn committed_tokens(&self) -> &[u32] {
        &self.committed_tokens
    }

    pub(super) fn cache_position(&self) -> usize {
        self.cache.position()
    }

    pub(super) fn decode_cohort_compatible_with(&self, other: &Self) -> bool {
        self.cache.position() == self.committed_tokens.len()
            && other.cache.position() == other.committed_tokens.len()
            && self.live_logits.is_some()
            && other.live_logits.is_some()
            && self.cache.decode_cohort_compatible_with(&other.cache)
    }

    pub(super) fn prepare_cooperative_prefill(
        &mut self,
        start: usize,
        token_count: usize,
    ) -> Result<()> {
        anyhow::ensure!(
            self.cache.position() == start
                && self.committed_tokens.len() == start
                && self.live_logits.is_none(),
            "DeepSeek-V4 cooperative prefill start {start} disagrees with cache {} / token ledger {} / live logits {}",
            self.cache.position(),
            self.committed_tokens.len(),
            self.live_logits.is_some()
        );
        self.committed_tokens
            .try_reserve(token_count)
            .context("reserve DeepSeek-V4 cooperative token ledger")?;
        Ok(())
    }

    pub(super) fn validate_cooperative_prefill_result(
        &self,
        start: usize,
        token_count: usize,
    ) -> Result<()> {
        let end = start
            .checked_add(token_count)
            .context("DeepSeek-V4 cooperative token ledger overflow")?;
        anyhow::ensure!(
            self.cache.position() == end
                && self.committed_tokens.len() == start
                && self.live_logits.is_none(),
            "DeepSeek-V4 cooperative result end {end} disagrees with cache {} / token ledger {} / live logits {}",
            self.cache.position(),
            self.committed_tokens.len(),
            self.live_logits.is_some()
        );
        Ok(())
    }

    pub(super) fn publish_cooperative_tokens(&mut self, tokens: &[u32]) {
        debug_assert_eq!(
            self.cache.position(),
            self.committed_tokens.len() + tokens.len()
        );
        self.committed_tokens.extend_from_slice(tokens);
    }

    pub(super) fn capture_cooperative_turn_anchor(&mut self, prompt_prefix: &[u32]) -> Result<()> {
        self.pending_turn_anchor = None;
        self.pending_turn_anchor_tokens.clear();
        let snapshot = self
            .cache
            .snapshot()
            .context("snapshot DeepSeek-V4 cooperative prompt-boundary cache")?;
        anyhow::ensure!(
            snapshot.position() == prompt_prefix.len(),
            "DeepSeek-V4 cooperative prompt anchor position {} does not match {} rendered tokens",
            snapshot.position(),
            prompt_prefix.len()
        );
        self.pending_turn_anchor = Some(snapshot);
        self.pending_turn_anchor_tokens
            .extend_from_slice(prompt_prefix);
        Ok(())
    }

    /// Return the longest prefix this retained slot can safely resume for the
    /// rendered prompt. DeepSeek's native encoder may rewrite the generated
    /// reasoning/tool tail on the next turn, so scheduler affinity must
    /// consider the prompt-boundary recovery anchor as well as the exact live
    /// decode ledger. Selecting an empty slot when the anchor matches would
    /// discard the entire agent context before capacity growth can migrate it.
    pub(super) fn reusable_prefix_len(&self, prompt_tokens: &[u32]) -> usize {
        let live = (!self.cache.is_poisoned()
            && self.cache.position() == self.committed_tokens.len()
            && !self.committed_tokens.is_empty()
            && prompt_tokens.starts_with(&self.committed_tokens))
        .then_some(self.committed_tokens.len())
        .unwrap_or(0);
        let recovery = self
            .turn_anchor
            .as_ref()
            .filter(|anchor| {
                anchor.position() == self.turn_anchor_tokens.len()
                    && !self.turn_anchor_tokens.is_empty()
                    && prompt_tokens.len() > self.turn_anchor_tokens.len()
                    && prompt_tokens.starts_with(&self.turn_anchor_tokens)
            })
            .map_or(0, |_| self.turn_anchor_tokens.len());
        let selected = if live >= recovery && live > 0 {
            PrefixReuse::Live(live)
        } else if recovery > 0 {
            PrefixReuse::RecoveryAnchor(recovery)
        } else {
            PrefixReuse::Reset
        };
        match prefer_matrix_prefill(prompt_tokens.len(), selected) {
            PrefixReuse::Live(count) | PrefixReuse::RecoveryAnchor(count) => count,
            PrefixReuse::Reset => 0,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.committed_tokens.is_empty() && self.turn_anchor_tokens.is_empty()
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        self.cache
            .reset()
            .context("reset DeepSeek-V4 agent slot cache")?;
        self.committed_tokens.clear();
        self.live_logits = None;
        self.turn_anchor = None;
        self.turn_anchor_tokens.clear();
        self.pending_turn_anchor = None;
        self.pending_turn_anchor_tokens.clear();
        self.keep_turn_anchor_on_success = false;
        self.request_anchor_transaction_active = false;
        Ok(())
    }

    /// Cancelled work must not publish its partially extended live cursor, but
    /// a valid pre-request turn anchor remains safe to reuse. Restore that
    /// compact checkpoint when possible; cold/no-anchor cancellation retains
    /// the conservative full-reset fallback.
    pub(super) fn recover_after_cancellation(&mut self) -> Result<()> {
        self.pending_turn_anchor = None;
        self.pending_turn_anchor_tokens.clear();
        self.keep_turn_anchor_on_success = false;
        self.request_anchor_transaction_active = false;
        let recovery = deepseek4_cancellation_recovery(
            self.cache.is_poisoned(),
            self.turn_anchor
                .as_ref()
                .map(Deepseek4CacheSnapshot::position),
            self.turn_anchor_tokens.len(),
        );
        if recovery == Deepseek4CancellationRecovery::Reset {
            return self.reset();
        }
        let anchor = self
            .turn_anchor
            .as_ref()
            .context("DeepSeek-V4 cancellation turn anchor disappeared")?;
        self.cache
            .restore(anchor)
            .context("restore DeepSeek-V4 turn anchor after cancellation")?;
        self.committed_tokens.clone_from(&self.turn_anchor_tokens);
        self.live_logits = None;
        anyhow::ensure!(
            self.cache.position() == self.committed_tokens.len(),
            "DeepSeek-V4 cancellation rollback cache position {} disagrees with token ledger {}",
            self.cache.position(),
            self.committed_tokens.len()
        );
        Ok(())
    }

    /// Publish the current request's candidate checkpoint only after its
    /// terminal result is known to be successful.
    pub(super) fn commit_request_anchor(&mut self) {
        if !self.request_anchor_transaction_active {
            return;
        }
        self.request_anchor_transaction_active = false;
        let mut promoted_new_anchor = false;
        if let Some(anchor) = self.pending_turn_anchor.take() {
            self.turn_anchor = Some(anchor);
            self.turn_anchor_tokens = std::mem::take(&mut self.pending_turn_anchor_tokens);
            promoted_new_anchor = true;
        } else if !self.keep_turn_anchor_on_success {
            self.turn_anchor = None;
            self.turn_anchor_tokens.clear();
        }
        self.pending_turn_anchor_tokens.clear();
        self.keep_turn_anchor_on_success = false;
        // ADR-062 D4 — write the promoted anchor through to disk (one
        // prefix image per conversation). A retained anchor was already
        // persisted at its own promotion, so only a NEW anchor writes.
        if promoted_new_anchor {
            if let (Some(persistor), Some(anchor)) =
                (self.disk_persistor.as_ref(), self.turn_anchor.as_ref())
            {
                if !self.turn_anchor_tokens.is_empty() {
                    persistor.capture_and_submit(&self.cache, anchor, &self.turn_anchor_tokens);
                }
            }
        }
    }

    /// Swap this slot into the single model execution surface. The staging
    /// state in `loaded` is swapped back after the request/tick, so no KV bytes
    /// are copied and every slot retains its own compressor state.
    pub(super) fn swap_with_loaded(&mut self, loaded: &mut Deepseek4LoadedModel) {
        std::mem::swap(&mut self.cache, &mut loaded.cache);
        std::mem::swap(&mut self.committed_tokens, &mut loaded.committed_tokens);
        std::mem::swap(&mut self.live_logits, &mut loaded.live_logits);
        std::mem::swap(&mut self.turn_anchor, &mut loaded.turn_anchor);
        std::mem::swap(&mut self.turn_anchor_tokens, &mut loaded.turn_anchor_tokens);
        std::mem::swap(
            &mut self.pending_turn_anchor,
            &mut loaded.pending_turn_anchor,
        );
        std::mem::swap(
            &mut self.pending_turn_anchor_tokens,
            &mut loaded.pending_turn_anchor_tokens,
        );
        std::mem::swap(
            &mut self.keep_turn_anchor_on_success,
            &mut loaded.keep_turn_anchor_on_success,
        );
        std::mem::swap(
            &mut self.request_anchor_transaction_active,
            &mut loaded.request_anchor_transaction_active,
        );
    }
}

impl Deepseek4LoadedModel {
    /// Authoritative text prompt encoder selection, usable without a model load.
    pub(crate) fn serving_chat_template(architecture: &str) -> Option<&'static str> {
        crate::serve::deepseek_encoding::DeepseekEncoding::for_architecture(architecture)
            .map(|encoding| encoding.template())
    }

    pub(super) fn commit_generated_tokens_cohort(
        &mut self,
        token_ids: [u32; 4],
        sessions: &mut [Deepseek4Session],
        sorted_slot_indices: [usize; 4],
        supervisor: &EngineSupervisor,
    ) -> Result<[MlxBuffer; 4]> {
        anyhow::ensure!(
            sorted_slot_indices.windows(2).all(|pair| pair[0] < pair[1]),
            "DeepSeek-V4 decode cohort slot indices must be unique and sorted"
        );
        let mut wanted = sorted_slot_indices.into_iter().peekable();
        let mut selected = Vec::with_capacity(4);
        for (index, session) in sessions.iter_mut().enumerate() {
            if wanted.peek().copied() == Some(index) {
                anyhow::ensure!(
                    session.cache.position() == session.committed_tokens.len(),
                    "DeepSeek-V4 decode cohort slot {index} cache position {} disagrees with token ledger {}",
                    session.cache.position(),
                    session.committed_tokens.len()
                );
                session
                    .committed_tokens
                    .try_reserve(1)
                    .context("reserve DeepSeek-V4 decode cohort token ledger")?;
                selected.push(session);
                wanted.next();
            }
        }
        anyhow::ensure!(
            wanted.next().is_none() && selected.len() == 4,
            "DeepSeek-V4 decode cohort slot index is out of range"
        );
        let [lane0, lane1, lane2, lane3] = selected.as_mut_slice() else {
            unreachable!("validated four DeepSeek-V4 decode cohort sessions")
        };
        let mut caches = [
            &mut lane0.cache,
            &mut lane1.cache,
            &mut lane2.cache,
            &mut lane3.cache,
        ];
        let lease = supervisor.arm("deepseek4_decode_cohort", GPU_TRANSACTION_TIMEOUT)?;
        let state = self
            .model
            .forward_verifier_decode_cohort_with_commit_gate(token_ids, &mut caches, || {
                lease.finish()
            })
            .context("execute DeepSeek-V4 decode cohort verifier")?;
        for (session, token) in selected.iter_mut().zip(token_ids) {
            session.committed_tokens.push(token);
        }
        let logits = supervisor.run(
            "deepseek4_decode_cohort_head",
            GPU_TRANSACTION_TIMEOUT,
            || {
                self.model
                    .forward_logits(&state)
                    .context("execute DeepSeek-V4 decode cohort output head")
            },
        )?;
        let vocab = self.model.cfg.vocab_size as usize;
        anyhow::ensure!(
            logits.dtype() == mlx_native::DType::F32 && logits.shape() == [4, vocab],
            "DeepSeek-V4 decode cohort logits must be F32 [4, {vocab}], got {} {:?}",
            logits.dtype(),
            logits.shape()
        );
        let row_bytes = vocab
            .checked_mul(mlx_native::DType::F32.size_of())
            .context("DeepSeek-V4 decode cohort logits row overflow")?;
        let rows = std::array::from_fn(|lane| {
            logits
                .slice_view((lane * row_bytes) as u64, vocab)
                .with_shape(vec![1, vocab])
                .expect("validated DeepSeek-V4 decode cohort logits row")
        });
        for (session, row) in selected.iter_mut().zip(&rows) {
            session.live_logits = Some(row.clone());
        }
        Ok(rows)
    }

    pub(super) fn supervised_verifier_prefill_cohort(
        &mut self,
        token_batches: &[&[u32]],
        sessions: &mut [Deepseek4Session],
        sorted_slot_indices: &[usize],
        supervisor: &EngineSupervisor,
    ) -> Result<Vec<MlxBuffer>> {
        anyhow::ensure!(
            (2..=4).contains(&sorted_slot_indices.len())
                && token_batches.len() == sorted_slot_indices.len(),
            "DeepSeek-V4 cooperative serving requires 2..=4 aligned lanes"
        );
        anyhow::ensure!(
            sorted_slot_indices.windows(2).all(|pair| pair[0] < pair[1]),
            "DeepSeek-V4 cooperative slot indices must be unique and sorted"
        );
        let mut wanted = sorted_slot_indices.iter().copied().peekable();
        let mut caches = Vec::with_capacity(sorted_slot_indices.len());
        for (index, session) in sessions.iter_mut().enumerate() {
            if wanted.peek().copied() == Some(index) {
                caches.push(&mut session.cache);
                wanted.next();
            }
        }
        anyhow::ensure!(
            wanted.next().is_none() && caches.len() == token_batches.len(),
            "DeepSeek-V4 cooperative slot index is out of range"
        );
        let lease = supervisor.arm("deepseek4_cooperative_prefill", GPU_TRANSACTION_TIMEOUT)?;
        self.model.forward_verifier_prefill_cohort_with_commit_gate(
            token_batches,
            &mut caches,
            || lease.finish(),
        )
    }

    fn supervised_verifier_prefill(
        &mut self,
        token_ids: &[u32],
        supervisor: &EngineSupervisor,
        kind: &'static str,
    ) -> Result<MlxBuffer> {
        let lease = supervisor.arm(kind, GPU_TRANSACTION_TIMEOUT)?;
        self.model
            .forward_verifier_prefill_with_commit_gate(token_ids, &mut self.cache, || {
                lease.finish()
            })
    }

    fn supervised_verifier_one(
        &mut self,
        token_id: u32,
        supervisor: &EngineSupervisor,
        kind: &'static str,
    ) -> Result<MlxBuffer> {
        let lease = supervisor.arm(kind, GPU_TRANSACTION_TIMEOUT)?;
        self.model
            .forward_verifier_one_with_commit_gate(token_id, &mut self.cache, || lease.finish())
    }

    /// Token-wise prompt tokens: one exact rows step (bitwise equal to the
    /// same one-token steps), or a one-token step for a single token.
    fn supervised_verifier_rows(
        &mut self,
        tokens: &[u32],
        supervisor: &EngineSupervisor,
        kind: &'static str,
    ) -> Result<MlxBuffer> {
        if let [token] = tokens {
            return self.supervised_verifier_one(*token, supervisor, kind);
        }
        let lease = supervisor.arm(kind, GPU_TRANSACTION_TIMEOUT)?;
        self.model
            .forward_verifier_rows_step_with_commit_gate(tokens, &mut self.cache, || {
                lease.finish()
            })
    }

    pub fn load(opts: &LoadOptions) -> Result<Self> {
        Self::load_with_context(opts, None, None)
    }

    pub(crate) fn load_with_context(
        opts: &LoadOptions,
        effective_context: Option<u32>,
        admission: Option<crate::serve::load_resource_admission::ServingAdmission<'_>>,
    ) -> Result<Self> {
        let started = Instant::now();
        let gguf = crate::inference::gguf_storage::open(&opts.model_path)
            .map_err(|error| anyhow::anyhow!("GGUF open: {error}"))?;
        // This constructor also has direct callers. Reject before touching
        // the 0731 tokenizer, device or recovery-anchor directory.
        let architecture = gguf.metadata_string("general.architecture").unwrap_or_default();
        crate::serve::deepseek_encoding::DeepseekEncoding::for_architecture(architecture)
            .context("expected a DeepSeek-V4 text architecture")?
            .require_graph()?;
        let template = Self::serving_chat_template(architecture)
            .context("expected a DeepSeek-V4 text architecture")?;
        super::engine::LoadedModel::validate_architecture_for_load(&gguf, &opts.model_path)?;
        let tokenizer = if let Some(path) = opts.tokenizer_path.as_deref() {
            Tokenizer::from_file(path)
                .map_err(|error| anyhow::anyhow!("load tokenizer {}: {error}", path.display()))?
        } else {
            deepseek_tokenizer::build_tokenizer_from_gguf(&gguf)
                .context("build DeepSeek-V4 tokenizer from GGUF metadata")?
        };
        let path_model_id = || {
            crate::inference::gguf_storage::path_model_id(&opts.model_path)
                .unwrap_or_else(|| "DeepSeek-V4-Flash-0731".to_string())
        };
        let model_id = gguf
            .metadata_string("general.name")
            // The accepted artifact's name is its source SHA. Prefer a
            // descriptive value or the stable GGUF stem exposed by models.
            .filter(|name| name.to_ascii_lowercase().contains("deepseek"))
            .map(|name| crate::inference::gguf_storage::model_name(name).to_owned())
            .unwrap_or_else(path_model_id);
        let quant_type = load_info::infer_quant_label(&gguf);
        let provenance = crate::core::provenance::detect(&gguf);
        let eos = gguf
            .metadata_u32("tokenizer.ggml.eos_token_id")
            .unwrap_or(1);
        let prepared = Deepseek4Model::prepare_from_gguf(&gguf)
            .context("prepare native DeepSeek-V4 model")?;
        let context_length =
            effective_context.unwrap_or(prepared.config().max_position_embeddings) as usize;
        anyhow::ensure!(context_length > 0, "DeepSeek-V4 context must be nonzero");
        anyhow::ensure!(
            context_length >= prepared.config().sliding_window as usize,
            "DeepSeek-V4 serving context {context_length} must be at least the {}-token native window",
            prepared.config().sliding_window
        );
        let resource_plan = admission.as_ref()
            .map(|load| load.plan(&gguf, u32::try_from(context_length)?, opts))
            .transpose()?;
        let ctx = crate::serve::gpu::GpuContext::new()
            .map_err(|source| anyhow::anyhow!("DeepSeek-V4 Metal initialization: {source}"))?;
        if let Some((load, plan)) = admission.zip(resource_plan) {
            load.reserve(&plan, ctx.device())?;
        }
        let model = prepared.map(ctx).context("load native DeepSeek-V4 model")?;
        tracing::debug!(glp_path = ?opts.glp_path, "DeepSeek-V4 model loaded; binding GLP if requested");

        // ADR-053: bind a GLP steering vector when the operator supplied one.
        // Fail-closed at load; never serve unsteered when a vector was asked for.
        let model = if let Some(glp_path) = opts.glp_path.as_ref() {
            let device = model.ctx.device().clone();
            let vector = crate::inference::glp::GlpVector::load(glp_path)
                .with_context(|| format!("GLP load: {}", glp_path.display()))?;
            let bound = crate::inference::glp::BoundGlp::bind_for_family(
                vector,
                opts.glp_alpha,
                &device,
                // ADR-053 dual hook sites: DeepSeek-V4 binds the family's
                // supported site set (both spec sites); the post-layer
                // residual site steers an mHC `[rows, hc, hidden]` state —
                // project-mode only, directions of width `hidden` or
                // `hc*hidden` (bind refuses add mode and other widths
                // there with named errors).
                &[
                    crate::inference::glp::GlpHookPoint::ResidualStreamPostLayer,
                    crate::inference::glp::GlpHookPoint::FfnOutPreResidual,
                ],
                model.cfg.num_hidden_layers,
                model.cfg.hidden_size,
                crate::inference::glp::GlpResidualSite::MhcStreams {
                    hc: model.cfg.hyper_connection_count,
                },
            )
            .with_context(|| format!("GLP bind: {}", glp_path.display()))?;
            // ADR-053 dual hook sites: both sites in the family set have
            // apply arms in this engine's forward graph (the per-layer FFN
            // encode closure), hook-dispatched — an `ffn_out_pre_residual`
            // vector steers the FFN writer before the `dispatch_hc_post`
            // fold, a `residual_stream_post_layer` vector steers the folded
            // mHC state after it (project-mode only, bind-refused for
            // add). No interim load refusal remains for this engine; the
            // bind's site-set, mode, and width checks are the only gates.
            eprintln!(
                "[GLP] vector bound: layers={} width={} alpha={} mode={:?} hook={} derived_at={} path={}",
                bound.vector.layers.len(),
                bound.vector.width,
                bound.alpha,
                bound.mode(),
                bound.vector.hook_point.as_str(),
                bound.vector.derived_at.as_deref().unwrap_or("<same as hook>"),
                glp_path.display()
            );
            let mut model = model;
            model.glp = Some(bound);
            model
        } else {
            model
        };
        // ADR-059 #308 — bind a `compressed_kv` graft when the operator
        // supplied one. The bind (checkpoint identity through the GLP
        // trust boundary + the DeepSeek-V4 compressed-site shape) runs
        // here and aborts startup on any error: the flag previously never
        // reached this loader — a --kv-graft on a DeepSeek-V4 model was
        // silently ignored (the exact gemma4 silent-ignore class this ADR
        // forbids; fixed here). A bound graft is honored by the
        // graft-wired cache arithmetic (canary-cleared 2026-10-10, #308:
        // zero-slot byte-identical / live bank diverges / disable
        // restores, both schedulers).
        let mut model = model;
        let mut kv_graft = None;
        if let Some(graft_path) = opts.kv_graft_path.as_ref() {
            anyhow::ensure!(
                opts.kv_persist_dir.is_none(),
                "KV graft + typed persistent-KV is not supported in this build \
                 (ADR-059: disk snapshots exclude the graft region — the graft \
                 re-splices from the bound artifact at hydrate; the graft-aware \
                 disk codec lands after the in-memory path proves out); refusing \
                 to start with both --kv-graft and --kv-persist"
            );
            let (bank, compatibility) = crate::inference::graft::validate_graft_for_model(
                graft_path,
                &opts.model_path,
                &gguf,
            )
            .with_context(|| format!("KV graft bind: {}", graft_path.display()))?;
            if compatibility != crate::inference::glp::Compatibility::Checkpoint {
                tracing::warn!(
                    "KV graft does not declare a verified checkpoint revision; \
                     behavior requires validation (compatibility={compatibility:?})"
                );
            }
            let bound = crate::inference::graft::BoundGraft::bind(bank);
            tracing::info!(
                target: "hf2q::serve::api::engine::graft",
                path = %graft_path.display(),
                n_slots = bound.bank.n_slots,
                layers = ?bound.bank.layers.keys().collect::<Vec<_>>(),
                "KV graft bound to DeepSeek-V4 (splice: fabricated compressed \
                 rows at the reserved leading positions of every covered \
                 layer; recurrent pools track real rows only; canary-cleared \
                 on both schedulers, ADR-059 #308)"
            );
            kv_graft = Some(bound);
        }
        model.kv_graft = kv_graft;
        tracing::info!(
            logical_weight_bytes = model.weights.resident_bytes(),
            file_backed_weight_bytes = model.weights.file_backed_bytes(),
            anonymous_weight_bytes = model.weights.anonymous_bytes(),
            mapped_weight_segments = model.weights.mapped_segment_count(),
            "DeepSeek-V4 weight residency established"
        );
        let initial_cache_length = context_length.min(INITIAL_CACHE_LENGTH);
        let mut cache = model
            .allocate_cache(initial_cache_length)
            .with_context(|| {
                format!("allocate initial {initial_cache_length}-token DeepSeek-V4 cache")
            })?;
        // ADR-059 #308 boot splice: plant the fabricated rows into the
        // reserved leading positions of every covered layer's compressed
        // region (the gemma4 boot-bind precedent).
        if let Some(bound) = model.kv_graft.as_ref() {
            cache
                .plant_compressed_graft(&bound.bank)
                .with_context(|| "DeepSeek-V4 compressed_kv graft splice at boot")?;
        }
        tracing::info!(
            serving_context = context_length,
            allocated_cache_context = initial_cache_length,
            "DeepSeek-V4 cache admitted with demand-grown capacity"
        );

        // ADR-062 D4 — construct the recovery-anchor disk persistor when
        // the typed `--kv-persist` path is set. A bound graft already
        // refused above (ADR-059 gate 5), so images are only written
        // ungrafted. Construction failure (unusable directory) fails the
        // load with a clear message instead of silently serving without
        // persistence; per-FILE problems later only warn and fall back to
        // a cold prefill.
        let anchor_quant_identity = if opts.kv_persist_dir.is_some() {
            crate::serve::managed_artifacts::sets::anchor_quant_identity(
                &gguf, &opts.model_path, quant_type.as_deref(),
            )?
        } else { None };
        // Steered state must never resume in an unsteered or differently
        // steered server, so each GLP choice gets its own image directory.
        let anchor_quant_identity = match model.glp.as_ref() {
            Some(glp) => Some(format!(
                "{}+glp-{:016x}",
                anchor_quant_identity.as_deref().unwrap_or("unknown"),
                super::engine_qwen35::glp_steering_params_hash(Some(glp))
            )),
            None => anchor_quant_identity,
        };
        let disk_persistor = match opts.kv_persist_dir.as_ref() {
            Some(cache_dir) => Some(Arc::new(
                Deepseek4DiskPersistor::new(
                    cache_dir,
                    &model.cfg,
                    anchor_quant_identity.as_deref(),
                    opts.kv_persist_budget_bytes,
                )
                .context("DeepSeek-V4 --kv-persist: recovery-anchor persistence unavailable")?,
            )),
            None => None,
        };

        Ok(Self {
            model,
            cache,
            model_id,
            model_path: opts.model_path.clone(),
            context_length: Some(context_length),
            quant_type,
            tokenizer,
            // Routes the shared renderer through the stateful native encoder.
            chat_template: template.to_string(),
            eos_token_ids: vec![eos],
            load_duration: started.elapsed(),
            provenance,
            committed_tokens: Vec::new(),
            live_logits: None,
            turn_anchor: None,
            turn_anchor_tokens: Vec::new(),
            pending_turn_anchor: None,
            pending_turn_anchor_tokens: Vec::new(),
            keep_turn_anchor_on_success: false,
            request_anchor_transaction_active: false,
            disk_persistor,
            slot_sessions: None,
        })
    }

    /// Exercise the verifier and output head only after the worker supervisor
    /// exists. Loading used to submit these Metal transactions before any
    /// readiness poison/timeout authority was available, so a startup wedge
    /// could leave the server permanently warming with no bounded failure.
    pub(super) fn warmup(&mut self, supervisor: &EngineSupervisor) -> Result<()> {
        if std::env::var("HF2Q_DEEPSEEK_SKIP_WARMUP").as_deref() == Ok("1") {
            return Ok(());
        }
        let eos = self.eos_token_ids.first().copied().unwrap_or(1);
        let warm_tokens = vec![eos; 64];
        let warm_state = self
            .supervised_verifier_prefill(&warm_tokens, supervisor, "deepseek4_warmup_prefill")
            .context("warm DeepSeek-V4 matrix prefill")?;
        let warm_last = self
            .model
            .last_token_state(&warm_state)
            .context("view DeepSeek-V4 warmup state")?;
        supervisor.run("deepseek4_warmup_head", GPU_TRANSACTION_TIMEOUT, || {
            self.model
                .forward_logits(&warm_last)
                .context("warm DeepSeek-V4 output head")
        })?;
        self.cache
            .reset()
            .context("reset DeepSeek-V4 cache after warmup")?;
        log_scratch("release", "startup-warmup", release_prefill_scratch());
        Ok(())
    }

    pub(super) fn provision_slot_sessions(&mut self, max_slots: u32) -> Result<()> {
        slot_provision::provision(self, max_slots)
    }

    pub(super) fn take_slot_sessions(&mut self) -> Result<Vec<Deepseek4Session>> {
        self.slot_sessions
            .take()
            .context("DeepSeek-V4 SlotAware sessions were not provisioned")
    }

    fn context_limit(&self) -> usize {
        self.context_length
            .unwrap_or(self.model.cfg.max_position_embeddings as usize)
    }

    /// ADR-059 #308: the usable real-history context after the graft's
    /// reserved compressed rows (`n_slots` rows of the binding layer's
    /// region = `n_slots * ratio` tokens). Ungrafted: the plain context
    /// limit. Requests that exceed this are refused at admission (the
    /// typed context-length error); the cache's own plan bound
    /// (`GraftCapacity`) remains the fail-closed enforcement.
    fn graft_context_limit(&self) -> usize {
        self.context_limit()
            .saturating_sub(self.model.compressed_graft_token_footprint())
    }

    pub(super) fn reset_live_cache(&mut self) -> Result<()> {
        self.cache
            .reset()
            .context("reset DeepSeek-V4 serving cache")?;
        self.committed_tokens.clear();
        self.live_logits = None;
        self.turn_anchor = None;
        self.turn_anchor_tokens.clear();
        self.pending_turn_anchor = None;
        self.pending_turn_anchor_tokens.clear();
        self.keep_turn_anchor_on_success = false;
        self.request_anchor_transaction_active = false;
        Ok(())
    }

    fn reset_live_cache_preserving_turn_anchor(&mut self) -> Result<()> {
        self.cache
            .reset()
            .context("reset DeepSeek-V4 serving cache")?;
        self.committed_tokens.clear();
        self.live_logits = None;
        Ok(())
    }

    fn ensure_cache_capacity(&mut self, prompt_tokens: usize, max_tokens: usize) -> Result<bool> {
        let target = cache_capacity_for_request(
            self.context_limit(),
            self.cache.capacity(),
            prompt_tokens,
            max_tokens,
            self.model.compressed_graft_token_footprint(),
        );
        if target <= self.cache.capacity() {
            return Ok(false);
        }

        let previous = self.cache.capacity();
        let migration_started = Instant::now();
        let source_cache_bytes = self.cache.resident_bytes();
        let migrated_tokens = self.cache.position();
        let mut grown = self.model.allocate_logical_cache(target).with_context(|| {
            format!("grow DeepSeek-V4 cache from {previous} to {target} tokens")
        })?;
        grown
            .migrate_from(&self.cache, self.turn_anchor.as_mut())
            .with_context(|| {
                format!("migrate DeepSeek-V4 live cache from {previous} to {target} tokens")
            })?;
        let target_cache_bytes = grown.resident_bytes();
        let old = std::mem::replace(&mut self.cache, grown);
        drop(old);
        tracing::info!(
            previous_cache_context = previous,
            allocated_cache_context = target,
            serving_context = self.context_limit(),
            migrated_tokens,
            source_cache_bytes,
            target_cache_bytes,
            migration_elapsed_ms = migration_started.elapsed().as_secs_f64() * 1000.0,
            "DeepSeek-V4 cache capacity grown without prefix reset"
        );
        Ok(true)
    }

    fn begin_request_anchor_transaction(&mut self, prompt_tokens: &[u32]) {
        self.pending_turn_anchor = None;
        self.pending_turn_anchor_tokens.clear();
        self.request_anchor_transaction_active = true;
        self.keep_turn_anchor_on_success = self.turn_anchor.as_ref().is_some_and(|anchor| {
            anchor.position() == self.turn_anchor_tokens.len()
                && !self.turn_anchor_tokens.is_empty()
                && prompt_tokens.starts_with(&self.turn_anchor_tokens)
        });
    }

    pub(super) fn commit_request_anchor(&mut self) {
        if !self.request_anchor_transaction_active {
            return;
        }
        self.request_anchor_transaction_active = false;
        let mut promoted_new_anchor = false;
        if let Some(anchor) = self.pending_turn_anchor.take() {
            self.turn_anchor = Some(anchor);
            self.turn_anchor_tokens = std::mem::take(&mut self.pending_turn_anchor_tokens);
            promoted_new_anchor = true;
        } else if !self.keep_turn_anchor_on_success {
            self.turn_anchor = None;
            self.turn_anchor_tokens.clear();
        }
        self.pending_turn_anchor_tokens.clear();
        self.keep_turn_anchor_on_success = false;
        // ADR-062 D4 — write the promoted anchor through to disk (one
        // prefix image per conversation, SerialFifo surface). A retained
        // anchor was already persisted at its own promotion.
        if promoted_new_anchor {
            if let (Some(persistor), Some(anchor)) =
                (self.disk_persistor.as_ref(), self.turn_anchor.as_ref())
            {
                if !self.turn_anchor_tokens.is_empty() {
                    persistor.capture_and_submit(&self.cache, anchor, &self.turn_anchor_tokens);
                }
            }
        }
    }

    /// Whether the live surface already offers an in-memory reusable
    /// prefix (exact live ledger or the committed recovery anchor) for
    /// this prompt — the gate that keeps ADR-062 D4 hydration strictly a
    /// cold-miss recovery path.
    fn has_in_memory_prefix_reuse(&self, prompt_tokens: &[u32]) -> bool {
        let live = !self.committed_tokens.is_empty()
            && !self.cache.is_poisoned()
            && self.cache.position() == self.committed_tokens.len()
            && prompt_tokens.starts_with(&self.committed_tokens);
        let anchor = self.turn_anchor.as_ref().is_some_and(|anchor| {
            anchor.position() == self.turn_anchor_tokens.len()
                && !self.turn_anchor_tokens.is_empty()
                && prompt_tokens.len() > self.turn_anchor_tokens.len()
                && prompt_tokens.starts_with(&self.turn_anchor_tokens)
        });
        live || anchor
    }

    /// ADR-062 D4 — hydrate a persisted recovery-anchor image on a cold
    /// miss. Replaces the live surface (cache, token ledger, recovery
    /// anchor) with the image's exact state so the ordinary prefix-reuse
    /// machinery resumes the conversation and prefills only the suffix.
    /// Returns `false` (leaving a cold prefill) when no image matches,
    /// the file is missing, corrupt, or incompatible, or the image's
    /// context exceeds this run's serving context — warn, never fatal.
    fn try_hydrate_persisted_anchor(&mut self, prompt_tokens: &[u32]) -> bool {
        let Some(persistor) = self.disk_persistor.clone() else {
            return false;
        };
        let Some((key_hex, image_tokens)) = persistor.find_hydratable(prompt_tokens) else {
            return false;
        };
        let started = Instant::now();
        let bytes = match persistor.read_image(&key_hex) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return false,
            Err(error) => {
                tracing::warn!(
                    target: "hf2q::serve::api::engine_deepseek4::persist",
                    key = %key_hex,
                    error = %format!("{error:#}"),
                    "ADR-062 D4: persisted anchor image read failed; cold prefill"
                );
                return false;
            }
        };
        let device = self.model.ctx.device().clone();
        let hydration = match Deepseek4Cache::hydrate_anchor_image(&bytes, &self.model.cfg, &device)
        {
            Ok(hydration) => hydration,
            Err(error) => {
                // Corrupt files are removed so the next start does not
                // retry them; an intact but incompatible image (shape or
                // context drift) is kept for a matching future process.
                let remove_file = matches!(
                    error,
                    crate::inference::models::deepseek4::cache::CacheError::AnchorImageCorrupt { .. }
                );
                persistor.note_failed_hydrate(&key_hex, &format!("{error}"), remove_file);
                return false;
            }
        };
        if hydration.cache.capacity() > self.context_limit() {
            tracing::warn!(
                target: "hf2q::serve::api::engine_deepseek4::persist",
                key = %key_hex,
                image_context = hydration.cache.capacity(),
                serving_context = self.context_limit(),
                "ADR-062 D4: persisted anchor image exceeds this run's serving context; cold prefill"
            );
            return false;
        }
        let hydrated_tokens = hydration.tokens.len();
        self.cache = hydration.cache;
        self.committed_tokens = hydration.tokens.clone();
        self.live_logits = None;
        self.turn_anchor = Some(hydration.snapshot);
        self.turn_anchor_tokens = hydration.tokens;
        self.pending_turn_anchor = None;
        self.pending_turn_anchor_tokens.clear();
        self.keep_turn_anchor_on_success = false;
        self.request_anchor_transaction_active = false;
        tracing::info!(
            target: "hf2q::serve::api::engine_deepseek4::persist",
            key = %key_hex,
            hydrated_tokens = hydrated_tokens,
            image_tokens,
            elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
            "ADR-062 D4: cold miss hydrated from persisted recovery-anchor image"
        );
        true
    }

    pub(super) fn recover_after_cancellation(&mut self) -> Result<()> {
        self.pending_turn_anchor = None;
        self.pending_turn_anchor_tokens.clear();
        self.keep_turn_anchor_on_success = false;
        self.request_anchor_transaction_active = false;
        let recovery = deepseek4_cancellation_recovery(
            self.cache.is_poisoned(),
            self.turn_anchor
                .as_ref()
                .map(Deepseek4CacheSnapshot::position),
            self.turn_anchor_tokens.len(),
        );
        if recovery == Deepseek4CancellationRecovery::Reset {
            return self.reset_live_cache();
        }
        let anchor = self
            .turn_anchor
            .as_ref()
            .context("DeepSeek-V4 cancellation turn anchor disappeared")?;
        self.cache
            .restore(anchor)
            .context("restore DeepSeek-V4 turn anchor after cancellation")?;
        self.committed_tokens.clone_from(&self.turn_anchor_tokens);
        self.live_logits = None;
        anyhow::ensure!(
            self.cache.position() == self.committed_tokens.len(),
            "DeepSeek-V4 cancellation rollback cache position {} disagrees with token ledger {}",
            self.cache.position(),
            self.committed_tokens.len()
        );
        Ok(())
    }

    fn capture_turn_anchor(&mut self, prompt_prefix: &[u32]) -> Result<()> {
        // Release only this request's prior candidate before allocating its
        // replacement. The committed pre-request checkpoint remains private
        // until success promotes the new candidate.
        self.pending_turn_anchor = None;
        self.pending_turn_anchor_tokens.clear();
        let snapshot = self
            .cache
            .snapshot()
            .context("snapshot DeepSeek-V4 prompt-boundary cache")?;
        anyhow::ensure!(
            snapshot.position() == prompt_prefix.len(),
            "DeepSeek-V4 prompt anchor position {} does not match {} rendered tokens",
            snapshot.position(),
            prompt_prefix.len()
        );
        self.pending_turn_anchor = Some(snapshot);
        self.pending_turn_anchor_tokens
            .extend_from_slice(prompt_prefix);
        Ok(())
    }

    fn prefill_window_multiplier(&self, token_count: usize) -> Result<usize> {
        let explicit_prefill_windows = std::env::var_os("HF2Q_DEEPSEEK_PREFILL_WINDOWS").is_some();
        let mut window_multiplier = self.model.matrix_prefill_window_multiplier()?;
        if !explicit_prefill_windows && self.cache.capacity() > INITIAL_CACHE_LENGTH {
            window_multiplier = window_multiplier.min(8);
        } else if !explicit_prefill_windows {
            window_multiplier = balance_fresh_three_chunk_prefill(
                self.cache.position(),
                token_count,
                self.model.cfg.sliding_window as usize,
                window_multiplier,
            );
        }
        Ok(window_multiplier)
    }

    fn begin_resumable_cold_prefill(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        progress: &mut RequestProgress,
    ) -> Result<Deepseek4ResumablePrefill> {
        anyhow::ensure!(!prompt_tokens.is_empty(), "DeepSeek-V4 prompt is empty");
        anyhow::ensure!(
            prompt_tokens.len() >= self.model.cfg.sliding_window as usize,
            "DeepSeek-V4 resumable prefill requires at least one native window"
        );
        if prompt_tokens.len() > self.graft_context_limit() {
            // ADR-062 D2: a prompt over the serving context is the typed 400
            // `context_length_exceeded`, not a generic 500.
            return Err(EngineRequestError::context_overflow(
                self.graft_context_limit(),
                prompt_tokens.len(),
                format!(
                    "DeepSeek-V4 prompt has {} tokens, exceeding serving context {}",
                    prompt_tokens.len(),
                    self.graft_context_limit()
                ),
            )
            .into_anyhow());
        }
        // ADR-062 D4 — a true cold miss (no in-memory reuse on this
        // surface) first tries the persisted recovery-anchor image. On a
        // hit the hydrated state turns this into an ordinary cached
        // resume; on a miss (no image / missing / corrupt / incompatible)
        // the cold prefill below runs unchanged.
        if self.disk_persistor.is_some() && !self.has_in_memory_prefix_reuse(prompt_tokens) {
            if self.try_hydrate_persisted_anchor(prompt_tokens) {
                return self.begin_resumable_cached_prefill(prompt_tokens, max_tokens, progress);
            }
        }
        self.begin_request_anchor_transaction(prompt_tokens);
        let cache_grew = self.ensure_cache_capacity(prompt_tokens.len(), max_tokens)?;
        progress.cache_reset_diagnostic(
            self.committed_tokens.len(),
            self.cache.position(),
            common_prefix_len(prompt_tokens, &self.committed_tokens),
            self.turn_anchor_tokens.len(),
            self.turn_anchor
                .as_ref()
                .map_or(0, Deepseek4CacheSnapshot::position),
            common_prefix_len(prompt_tokens, &self.turn_anchor_tokens),
            self.cache.is_poisoned(),
            false,
            cache_grew,
        );
        self.reset_live_cache_preserving_turn_anchor()?;
        if let Some(trace) = &progress.trace {
            trace.restored(&self.committed_tokens, "reset");
        }
        progress.plan_prefill(
            0,
            prompt_tokens.len(),
            if cache_grew { "grow-reset" } else { "reset" },
        );
        let window_multiplier = self.prefill_window_multiplier(prompt_tokens.len())?;
        Ok(Deepseek4ResumablePrefill {
            cursor: 0,
            recovery_position: prompt_tokens.len().saturating_sub(RECOVERY_TAIL_TOKENS),
            window_multiplier,
            cached_tokens: 0,
            origin: Deepseek4PrefillOrigin::Cold,
        })
    }

    fn begin_resumable_cached_prefill(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        progress: &mut RequestProgress,
    ) -> Result<Deepseek4ResumablePrefill> {
        anyhow::ensure!(!prompt_tokens.is_empty(), "DeepSeek-V4 prompt is empty");
        if prompt_tokens.len() > self.graft_context_limit() {
            // ADR-062 D2: a prompt over the serving context is the typed 400
            // `context_length_exceeded`, not a generic 500.
            return Err(EngineRequestError::context_overflow(
                self.graft_context_limit(),
                prompt_tokens.len(),
                format!(
                    "DeepSeek-V4 prompt has {} tokens, exceeding serving context {}",
                    prompt_tokens.len(),
                    self.graft_context_limit()
                ),
            )
            .into_anyhow());
        }
        self.begin_request_anchor_transaction(prompt_tokens);
        let cache_grew = self.ensure_cache_capacity(prompt_tokens.len(), max_tokens)?;
        let cache_poisoned = self.cache.is_poisoned();
        let live_position = self.cache.position();
        let selectable_live_position = if cache_poisoned {
            usize::MAX
        } else {
            live_position
        };
        let anchor_position = self
            .turn_anchor
            .as_ref()
            .map_or(0, Deepseek4CacheSnapshot::position);
        let selected_reuse = select_prefix_reuse(
            prompt_tokens,
            &self.committed_tokens,
            selectable_live_position,
            &self.turn_anchor_tokens,
            anchor_position,
        );
        let reuse = prefer_matrix_prefill(prompt_tokens.len(), selected_reuse);
        let (cached_tokens, cache_action) = match reuse {
            PrefixReuse::Live(count) => (count, if cache_grew { "grow-live" } else { "live" }),
            PrefixReuse::RecoveryAnchor(count) => {
                let snapshot = self
                    .turn_anchor
                    .as_ref()
                    .context("DeepSeek-V4 turn anchor disappeared before cached resume")?;
                self.cache
                    .restore(snapshot)
                    .context("restore DeepSeek-V4 prompt-boundary cache for cached resume")?;
                self.committed_tokens.clone_from(&self.turn_anchor_tokens);
                (
                    count,
                    if cache_grew {
                        "grow-recovery-anchor"
                    } else {
                        "recovery-anchor"
                    },
                )
            }
            PrefixReuse::Reset => anyhow::bail!(
                "DeepSeek-V4 cached resumable prefill lost its effective reusable prefix"
            ),
        };
        anyhow::ensure!(
            cached_tokens > 0 && cached_tokens < prompt_tokens.len(),
            "DeepSeek-V4 cached resumable prefill requires a nonempty suffix (cached={}, prompt={})",
            cached_tokens,
            prompt_tokens.len()
        );
        anyhow::ensure!(
            self.cache.position() == cached_tokens
                && self.committed_tokens.len() == cached_tokens
                && prompt_tokens.starts_with(&self.committed_tokens),
            "DeepSeek-V4 cached resume cursor {} disagrees with cache {} / token ledger {}",
            cached_tokens,
            self.cache.position(),
            self.committed_tokens.len()
        );
        self.live_logits = None;
        if let Some(trace) = &progress.trace {
            trace.restored(&self.committed_tokens, cache_action);
        }
        progress.plan_prefill(
            cached_tokens,
            prompt_tokens.len().saturating_sub(cached_tokens),
            cache_action,
        );
        let window_multiplier =
            self.prefill_window_multiplier(prompt_tokens.len().saturating_sub(cached_tokens))?;
        Ok(Deepseek4ResumablePrefill {
            cursor: cached_tokens,
            recovery_position: prompt_tokens.len().saturating_sub(RECOVERY_TAIL_TOKENS),
            window_multiplier,
            cached_tokens,
            origin: Deepseek4PrefillOrigin::Cached,
        })
    }

    fn advance_resumable_prefill(
        &mut self,
        prompt_tokens: &[u32],
        plan: &mut Deepseek4ResumablePrefill,
        cancelled: &impl Fn() -> bool,
        progress: &mut RequestProgress,
        max_matrix_prefill_windows: Option<usize>,
        supervisor: &EngineSupervisor,
    ) -> Result<Deepseek4ResumablePrefillAdvance> {
        anyhow::ensure!(
            self.cache.position() == plan.cursor && self.committed_tokens.len() == plan.cursor,
            "DeepSeek-V4 paused prefill cursor {} disagrees with cache {} / token ledger {}",
            plan.cursor,
            self.cache.position(),
            self.committed_tokens.len()
        );
        anyhow::ensure!(
            self.live_logits.is_none(),
            "DeepSeek-V4 paused prefill published live logits before completion"
        );
        anyhow::ensure!(
            !cancelled(),
            "DeepSeek-V4 generation cancelled during prefill"
        );

        let segment_end = if plan.cursor < plan.recovery_position {
            plan.recovery_position
        } else {
            prompt_tokens.len()
        };
        let remaining = segment_end.saturating_sub(plan.cursor);
        let window_multiplier = max_matrix_prefill_windows
            .map(|limit| plan.window_multiplier.min(limit))
            .unwrap_or(plan.window_multiplier);
        let slice = plan_resumable_prefill_chunk(
            self.cache.position(),
            remaining,
            self.model.cfg.sliding_window as usize,
            window_multiplier,
            plan.recovery_position,
        )?;
        let (batch, incremental) = match slice.chunk {
            ResumablePrefillChunk::Matrix(batch) => (batch, false),
            ResumablePrefillChunk::Incremental(batch) => (batch, true),
        };
        if let Some(window_cap) = max_matrix_prefill_windows {
            progress.mixed_prefill_slice(batch, window_cap);
        }
        if incremental {
            let mut state = None;
            while plan.cursor < segment_end {
                // Width per chunk: an in-process Qwen3.8 load can revoke rows
                // steps mid-prompt; the rest then runs as one-token steps.
                let rows = self
                    .model
                    .token_wise_step_rows()
                    .min(segment_end - plan.cursor);
                let tokens = &prompt_tokens[plan.cursor..plan.cursor + rows];
                anyhow::ensure!(
                    !cancelled(),
                    "DeepSeek-V4 generation cancelled during incremental prefill"
                );
                state = Some(
                    self.supervised_verifier_rows(
                        tokens,
                        supervisor,
                        "deepseek4_incremental_prefill",
                    )
                    .context("execute DeepSeek-V4 resumable incremental tokens")?,
                );
                self.committed_tokens.extend_from_slice(tokens);
                plan.cursor += tokens.len();
                progress.advance_prefill(tokens.len(), self.committed_tokens.len());
            }
            let state = state.context("DeepSeek-V4 recovery-tail prefill produced no state")?;
            anyhow::ensure!(
                !cancelled(),
                "DeepSeek-V4 generation cancelled after committed incremental prefill"
            );
            if slice.capture_anchor_after {
                self.capture_turn_anchor(&prompt_tokens[..plan.recovery_position])?;
                progress.recovery_anchor_captured(plan.recovery_position);
            }
            if plan.cursor < prompt_tokens.len() {
                drop(state);
                return Ok(Deepseek4ResumablePrefillAdvance::Pending {
                    advanced_tokens: batch,
                });
            }
            let (logits, cached_tokens) =
                self.finish_prefill(state, plan.cached_tokens, supervisor)?;
            return Ok(Deepseek4ResumablePrefillAdvance::Ready {
                logits,
                cached_tokens,
                advanced_tokens: batch,
            });
        }
        let end = plan.cursor.saturating_add(batch);
        let state = self
            .supervised_verifier_prefill(
                &prompt_tokens[plan.cursor..end],
                supervisor,
                "deepseek4_matrix_prefill",
            )
            .context("execute DeepSeek-V4 resumable matrix prefill chunk")?;
        self.committed_tokens
            .extend_from_slice(&prompt_tokens[plan.cursor..end]);
        plan.cursor = end;
        progress.advance_prefill(batch, self.committed_tokens.len());
        anyhow::ensure!(
            !cancelled(),
            "DeepSeek-V4 generation cancelled after committed prefill chunk"
        );

        if slice.capture_anchor_after {
            self.capture_turn_anchor(&prompt_tokens[..plan.recovery_position])?;
            progress.recovery_anchor_captured(plan.recovery_position);
        }
        if plan.cursor < prompt_tokens.len() {
            drop(state);
            return Ok(Deepseek4ResumablePrefillAdvance::Pending {
                advanced_tokens: batch,
            });
        }
        let (logits, cached_tokens) = self.finish_prefill(state, plan.cached_tokens, supervisor)?;
        Ok(Deepseek4ResumablePrefillAdvance::Ready {
            logits,
            cached_tokens,
            advanced_tokens: batch,
        })
    }

    fn append_prompt_tokens(
        &mut self,
        tokens: &[u32],
        cancelled: &impl Fn() -> bool,
        progress: &mut RequestProgress,
        supervisor: &EngineSupervisor,
    ) -> Result<Option<MlxBuffer>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let mut state = None;
        let mut offset = 0;
        let window_multiplier = self.prefill_window_multiplier(tokens.len())?;
        while offset < tokens.len() {
            let batch = resumable_matrix_prefill_chunk_len(
                self.cache.position(),
                tokens.len() - offset,
                self.model.cfg.sliding_window as usize,
                window_multiplier,
            );
            if batch == 0 {
                break;
            }
            anyhow::ensure!(
                !cancelled(),
                "DeepSeek-V4 generation cancelled during prefill"
            );
            state = Some(
                self.supervised_verifier_prefill(
                    &tokens[offset..offset + batch],
                    supervisor,
                    "deepseek4_matrix_prefill",
                )
                .context("execute DeepSeek-V4 matrix prefill chunk")?,
            );
            self.committed_tokens
                .extend_from_slice(&tokens[offset..offset + batch]);
            offset += batch;
            progress.advance_prefill(batch, self.committed_tokens.len());
        }
        while offset < tokens.len() {
            // Width per chunk, as in the resumable path.
            let rows = self.model.token_wise_step_rows().min(tokens.len() - offset);
            let chunk = &tokens[offset..offset + rows];
            anyhow::ensure!(
                !cancelled(),
                "DeepSeek-V4 generation cancelled during prefill"
            );
            state = Some(
                self.supervised_verifier_rows(chunk, supervisor, "deepseek4_tail_prefill")
                    .context("execute DeepSeek-V4 cached-prefix append tokens")?,
            );
            self.committed_tokens.extend_from_slice(chunk);
            offset += rows;
            progress.advance_prefill(rows, self.committed_tokens.len());
        }
        Ok(state)
    }

    fn prefill_suffix(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        cancelled: impl Fn() -> bool,
        progress: &mut RequestProgress,
        supervisor: &EngineSupervisor,
    ) -> Result<(MlxBuffer, usize)> {
        anyhow::ensure!(!prompt_tokens.is_empty(), "DeepSeek-V4 prompt is empty");
        if prompt_tokens.len() > self.graft_context_limit() {
            // ADR-062 D2: a prompt over the serving context is the typed 400
            // `context_length_exceeded`, not a generic 500.
            return Err(EngineRequestError::context_overflow(
                self.graft_context_limit(),
                prompt_tokens.len(),
                format!(
                    "DeepSeek-V4 prompt has {} tokens, exceeding serving context {}",
                    prompt_tokens.len(),
                    self.graft_context_limit()
                ),
            )
            .into_anyhow());
        }
        // ADR-062 D4 — cold-miss hydration: when this surface holds no
        // reusable prefix, try the persisted recovery-anchor image before
        // resetting. A hit feeds the ordinary reuse selection below
        // (the hydrated ledger is an exact live prefix); a miss is
        // warn-only and the reset/cold path runs unchanged.
        if self.disk_persistor.is_some() && !self.has_in_memory_prefix_reuse(prompt_tokens) {
            self.try_hydrate_persisted_anchor(prompt_tokens);
        }
        self.begin_request_anchor_transaction(prompt_tokens);
        let cache_grew = self.ensure_cache_capacity(prompt_tokens.len(), max_tokens)?;

        let cache_poisoned = self.cache.is_poisoned();
        let live_position = self.cache.position();
        let selectable_live_position = if cache_poisoned {
            usize::MAX
        } else {
            live_position
        };
        let anchor_position = self
            .turn_anchor
            .as_ref()
            .map_or(0, Deepseek4CacheSnapshot::position);
        let selected_reuse = select_prefix_reuse(
            prompt_tokens,
            &self.committed_tokens,
            selectable_live_position,
            &self.turn_anchor_tokens,
            anchor_position,
        );
        let reuse = prefer_matrix_prefill(prompt_tokens.len(), selected_reuse);
        if matches!(reuse, PrefixReuse::Reset) {
            progress.cache_reset_diagnostic(
                self.committed_tokens.len(),
                live_position,
                common_prefix_len(prompt_tokens, &self.committed_tokens),
                self.turn_anchor_tokens.len(),
                anchor_position,
                common_prefix_len(prompt_tokens, &self.turn_anchor_tokens),
                cache_poisoned,
                selected_reuse != reuse,
                cache_grew,
            );
        }
        let reset_from_scratch = matches!(reuse, PrefixReuse::Reset);
        let (cached_tokens, cache_action) = match reuse {
            PrefixReuse::Live(count) => (count, if cache_grew { "grow-live" } else { "live" }),
            PrefixReuse::RecoveryAnchor(count) => {
                let snapshot = self
                    .turn_anchor
                    .as_ref()
                    .context("DeepSeek-V4 turn anchor disappeared before restore")?;
                self.cache
                    .restore(snapshot)
                    .context("restore DeepSeek-V4 prompt-boundary cache")?;
                self.committed_tokens.clone_from(&self.turn_anchor_tokens);
                self.live_logits = None;
                (
                    count,
                    if cache_grew {
                        "grow-recovery-anchor"
                    } else {
                        "recovery-anchor"
                    },
                )
            }
            PrefixReuse::Reset => {
                self.reset_live_cache_preserving_turn_anchor()?;
                (0, if cache_grew { "grow-reset" } else { "reset" })
            }
        };
        let recovery_position = prompt_tokens.len().saturating_sub(RECOVERY_TAIL_TOKENS);
        let native_prefill_rows = self.model.cfg.sliding_window as usize;
        let short_recovery_prepass =
            reset_from_scratch && recovery_position > 0 && recovery_position < native_prefill_rows;
        let work_tokens = prompt_tokens
            .len()
            .saturating_sub(cached_tokens)
            .saturating_add(
                short_recovery_prepass
                    .then_some(recovery_position)
                    .unwrap_or(0),
            );
        if let Some(trace) = &progress.trace {
            trace.restored(&self.committed_tokens, cache_action);
        }
        progress.plan_prefill(cached_tokens, work_tokens, cache_action);
        if prompt_tokens.len() == cached_tokens {
            return self
                .live_logits
                .clone()
                .map(|logits| (logits, cached_tokens))
                .context("DeepSeek-V4 exact-prefix cache hit has no aligned live logits");
        }

        // Short position-zero prompts must execute as one verifier batch.
        // Build their small recovery checkpoint in a separate prepass.
        if short_recovery_prepass {
            self.append_prompt_tokens(
                &prompt_tokens[..recovery_position],
                &cancelled,
                progress,
                supervisor,
            )?;
            self.capture_turn_anchor(&prompt_tokens[..recovery_position])?;
            progress.recovery_anchor_captured(recovery_position);
            self.cache
                .reset()
                .context("reset DeepSeek-V4 live cache after recovery prepass")?;
            self.committed_tokens.clear();
            self.live_logits = None;

            let final_state = self
                .append_prompt_tokens(prompt_tokens, &cancelled, progress, supervisor)?
                .context("DeepSeek-V4 prompt produced no verifier state")?;
            return self.finish_prefill(final_state, 0, supervisor);
        }

        let mut cursor = cached_tokens;
        let mut final_state = None;
        if recovery_position > cursor {
            final_state = self.append_prompt_tokens(
                &prompt_tokens[cursor..recovery_position],
                &cancelled,
                progress,
                supervisor,
            )?;
            cursor = recovery_position;
            self.capture_turn_anchor(&prompt_tokens[..recovery_position])?;
            progress.recovery_anchor_captured(recovery_position);
        }
        final_state = self
            .append_prompt_tokens(&prompt_tokens[cursor..], &cancelled, progress, supervisor)?
            .or(final_state);
        self.finish_prefill(
            final_state.context("DeepSeek-V4 suffix produced no verifier state")?,
            cached_tokens,
            supervisor,
        )
    }

    fn finish_prefill(
        &mut self,
        state: MlxBuffer,
        cached_tokens: usize,
        supervisor: &EngineSupervisor,
    ) -> Result<(MlxBuffer, usize)> {
        let last = self
            .model
            .last_token_state(&state)
            .context("view DeepSeek-V4 last prompt state")?;
        let logits = supervisor.run("deepseek4_prefill_head", GPU_TRANSACTION_TIMEOUT, || {
            self.model
                .forward_logits(&last)
                .context("execute DeepSeek-V4 prompt output head")
        })?;
        self.live_logits = Some(logits.clone());
        Ok((logits, cached_tokens))
    }

    pub(super) fn commit_generated_token(
        &mut self,
        token: u32,
        supervisor: &EngineSupervisor,
    ) -> Result<MlxBuffer> {
        let cache_position = self.cache.position();
        let state = self
            .supervised_verifier_one(token, supervisor, "deepseek4_decode_verifier")
            .with_context(|| {
                format!("execute DeepSeek-V4 decode token at cache position {cache_position}")
            })?;
        self.committed_tokens.push(token);
        let logits = supervisor.run("deepseek4_decode_head", GPU_TRANSACTION_TIMEOUT, || {
            self.model
                .forward_logits(&state)
                .context("execute DeepSeek-V4 decode output head")
        })?;
        self.live_logits = Some(logits.clone());
        Ok(logits)
    }
}

fn cache_capacity_for_request(
    serving_context: usize,
    current_capacity: usize,
    prompt_tokens: usize,
    max_tokens: usize,
    graft_footprint: usize,
) -> usize {
    // ADR-059 #308: the graft's reserved compressed rows are counted as
    // capacity demand (the same accounting that counts graft rows at the
    // cache-plan bound): `graft_slots` rows of the binding layer's
    // compressed region are occupied, i.e. `graft_slots * ratio` tokens of
    // real-history capacity, so the request's token demand grows by the
    // footprint.
    let required = prompt_tokens
        .saturating_add(max_tokens.max(1).saturating_sub(1))
        .saturating_add(graft_footprint)
        .min(serving_context);
    if required <= current_capacity {
        return current_capacity;
    }
    required
        .div_ceil(INITIAL_CACHE_LENGTH)
        .saturating_mul(INITIAL_CACHE_LENGTH)
        .min(serving_context)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixReuse {
    Live(usize),
    RecoveryAnchor(usize),
    Reset,
}

fn common_prefix_len(left: &[u32], right: &[u32]) -> usize {
    left.iter()
        .zip(right.iter())
        .take_while(|(left, right)| left == right)
        .count()
}

fn prefer_matrix_prefill(prompt_len: usize, reuse: PrefixReuse) -> PrefixReuse {
    let cached = match reuse {
        PrefixReuse::Live(count) | PrefixReuse::RecoveryAnchor(count) => count,
        PrefixReuse::Reset => return PrefixReuse::Reset,
    };
    let suffix = prompt_len.saturating_sub(cached);
    if suffix > MAX_CHEAP_INCREMENTAL_SUFFIX_TOKENS && cached < MIN_MATRIX_REUSE_PREFIX_TOKENS {
        PrefixReuse::Reset
    } else {
        reuse
    }
}

fn select_prefix_reuse(
    prompt: &[u32],
    live: &[u32],
    live_position: usize,
    anchor: &[u32],
    anchor_position: usize,
) -> PrefixReuse {
    if !live.is_empty() && live_position == live.len() && prompt.starts_with(live) {
        PrefixReuse::Live(live.len())
    } else if !anchor.is_empty()
        && anchor_position == anchor.len()
        && prompt.len() > anchor.len()
        && prompt.starts_with(anchor)
    {
        PrefixReuse::RecoveryAnchor(anchor.len())
    } else {
        PrefixReuse::Reset
    }
}

impl LoadInfoBuilder for Deepseek4LoadedModel {
    fn build_load_info(
        &self,
        gguf: &GgufFile,
        load_wall_clock: Duration,
        kv_cache_budget_bytes: Option<u64>,
        kv_spill_active: bool,
    ) -> LoadInfo {
        LoadInfo {
            model_id: self.model_id.clone(),
            arch_str: load_info::arch_str_from_gguf(gguf),
            arch_family: ArchFamily::Deepseek4,
            model_path: self.model_path.clone(),
            on_disk_bytes: load_info::on_disk_bytes(&self.model_path),
            backend_chip: self.model.ctx.gpu_name(),
            backend: "mlx-native",
            n_layers: self.model.cfg.num_hidden_layers,
            hidden_size: self.model.cfg.hidden_size,
            vocab_size: self.model.cfg.vocab_size,
            n_attention_heads: self.model.cfg.num_attention_heads,
            n_key_value_heads: self.model.cfg.num_key_value_heads,
            head_dim: self.model.cfg.head_dim,
            sliding_window: Some(self.model.cfg.sliding_window),
            full_attention_interval: None,
            max_context_length: crate::serve::operator_settings::declared_context_length(gguf)
                .ok()
                .or_else(|| self.context_length.map(|value| value as u32)),
            moe: Some(MoeShape {
                n_experts: self.model.cfg.num_experts,
                n_experts_per_tok: self.model.cfg.num_experts_per_tok,
            }),
            quant_label: self.quant_type.clone(),
            quant_bpw: load_info::compute_bpw(gguf),
            tokenizer_source: TokenizerSource::GgufEmbedded,
            eos_token_ids: self.eos_token_ids.clone(),
            bos_token_id: gguf.metadata_u32("tokenizer.ggml.bos_token_id"),
            chat_template_source: ChatTemplateSource::NativeEncoding {
                name: "DEEPSEEK_V4_FLASH_0731",
            },
            provenance: self.provenance.clone(),
            vision_projector: None,
            load_wall_clock,
            resident_weight_bytes: Some(self.model.weights.resident_bytes()),
            kv_cache_budget_bytes,
            kv_spill_active,
            tq_kv_active: false,
            // Context-linear compressed/indexer rows. Circular window,
            // compressor state, and compact recovery rollback are fixed.
            kv_bytes_per_token_override: Some(6_880),
            kv_fixed_bytes_per_slot_override: Some(load_info::deepseek4_fixed_kv_bytes_per_slot(
                &self.model.cfg,
                6_880,
            )),
            gemma_warm_attention_kernel: None,
            default_routes: self.model.default_route_audit(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        balance_fresh_three_chunk_prefill, cache_capacity_for_request, common_prefix_len,
        deepseek4_cancellation_recovery, plan_resumable_prefill_chunk, prefer_matrix_prefill,
        resumable_matrix_prefill_chunk_len, select_prefix_reuse, should_retain_decode_scratch,
        Deepseek4CancellationRecovery, PrefixReuse, ResumablePrefillChunk, ResumablePrefillSlice,
        TransientScratchStats, MIN_MATRIX_APPEND_TOKENS, RECOVERY_TAIL_TOKENS,
    };

    #[test]
    fn fresh_three_chunk_prefill_balances_only_the_underfilled_band() {
        assert_eq!(balance_fresh_three_chunk_prefill(0, 4_987, 128, 16), 13);
        assert_eq!(balance_fresh_three_chunk_prefill(0, 4_096, 128, 16), 16);
        assert_eq!(balance_fresh_three_chunk_prefill(0, 6_144, 128, 16), 16);
        assert_eq!(balance_fresh_three_chunk_prefill(0, 119_821, 128, 16), 16);
        assert_eq!(balance_fresh_three_chunk_prefill(1, 4_987, 128, 16), 16);
    }

    #[test]
    fn interactive_prefill_cap_leaves_a_legal_matrix_remainder() {
        assert_eq!(resumable_matrix_prefill_chunk_len(1, 285, 128, 2), 252);
        assert_eq!(285 - 252, 33);
        // #726: an 8-row remainder used to replay token-wise only under the
        // two-window Mixed cap; it is now a matrix chunk under every cap.
        assert_eq!(resumable_matrix_prefill_chunk_len(1, 264, 128, 2), 231);
        assert_eq!(264 - 231, MIN_MATRIX_APPEND_TOKENS);
        assert_eq!(resumable_matrix_prefill_chunk_len(1, 2_048 + 32, 128, 16), 2_047);
        assert_eq!(resumable_matrix_prefill_chunk_len(1, 2_048 + 1, 128, 16), 2_016);
        assert_eq!(resumable_matrix_prefill_chunk_len(1, 2_048 + 33, 128, 16), 2_048);
        assert_eq!(resumable_matrix_prefill_chunk_len(1, 2_048, 128, 16), 2_048);
        assert_eq!(resumable_matrix_prefill_chunk_len(1, 33, 128, 1), 33);
        assert_eq!(resumable_matrix_prefill_chunk_len(1, 32, 128, 16), 0);
        // Position zero keeps one whole matrix transaction for short prompts.
        assert_eq!(resumable_matrix_prefill_chunk_len(0, 32, 128, 16), 32);
    }

    /// Walk one request's prompt through the serving planner the way
    /// `advance_resumable_prefill` does: matrix work up to the recovery
    /// anchor, then the anchor tail. `cap(turn)` is the window cap the route
    /// imposes on that turn (Mixed, Mixed cohort slice, cohort lane rows).
    /// Returns every row's route class (`true` = matrix) and the turn count.
    fn walk_request(
        prompt: usize,
        cached: usize,
        plan_windows: usize,
        mut cap: impl FnMut(usize) -> usize,
    ) -> (Vec<bool>, usize) {
        let recovery = prompt.saturating_sub(RECOVERY_TAIL_TOKENS);
        let mut cursor = cached;
        let mut classes = Vec::with_capacity(prompt - cached);
        let mut turns = 0;
        while cursor < prompt {
            let segment_end = if cursor < recovery { recovery } else { prompt };
            let windows = plan_windows.min(cap(turns));
            let slice = plan_resumable_prefill_chunk(
                cursor,
                segment_end - cursor,
                128,
                windows,
                recovery,
            )
            .unwrap();
            let (rows, matrix) = match slice.chunk {
                ResumablePrefillChunk::Matrix(rows) => (rows, true),
                ResumablePrefillChunk::Incremental(rows) => (rows, false),
            };
            let label = format!("prompt {prompt} cached {cached} cursor {cursor} windows {windows}");
            assert!(rows > 0 && cursor + rows <= segment_end, "{label}: rows {rows}");
            assert!(rows <= 128 * windows, "{label}: rows {rows} exceed the route cap");
            if matrix && cursor > 0 {
                assert!(rows >= MIN_MATRIX_APPEND_TOKENS, "{label}: rows {rows}");
            }
            assert_eq!(slice.capture_anchor_after, cursor + rows == recovery, "{label}");
            classes.extend(std::iter::repeat_n(matrix, rows));
            cursor += rows;
            turns += 1;
        }
        (classes, turns)
    }

    /// The route class as a function of the request alone.
    fn request_route_classes(prompt: usize, cached: usize) -> Vec<bool> {
        let recovery = prompt.saturating_sub(RECOVERY_TAIL_TOKENS);
        (cached..prompt)
            .map(|row| {
                let (start, end) = if row < recovery {
                    (cached, recovery)
                } else {
                    (cached.max(recovery), prompt)
                };
                start == 0 || end - start >= MIN_MATRIX_APPEND_TOKENS
            })
            .collect()
    }

    /// Window caps per route: solo (plan only), Mixed (2 windows), the Mixed
    /// cohort slice (1 window per lane), cohort lanes at widths 2/3/4
    /// (1,024/640/512 rows), unequal-plan cohorts whose width changes turn
    /// by turn as companions at other cursors join, finish or reach their
    /// tails (and Mixed turns interleave), and turn-varying caps as peers
    /// start and stop decoding.
    fn route_policies() -> Vec<(&'static str, fn(usize) -> usize)> {
        vec![
            ("solo", (|_| usize::MAX) as fn(usize) -> usize),
            ("mixed", |_| 2),
            ("mixed-cohort", |_| 1),
            ("cohort-2", |_| 8),
            ("cohort-3", |_| 5),
            ("cohort-4", |_| 4),
            ("cohort-unequal", |turn| [4, 8, 5, 4, 16, 8][turn % 6]),
            ("cohort-unequal+mixed", |turn| [4, 1, 2, 8, 1, 5, 16][turn % 7]),
            ("interleaved", |turn| [2, 16, 4, 5, 8, 1][turn % 6]),
            ("varying", |turn| 1 + (turn * 7 + 3) % 16),
        ]
    }

    #[test]
    fn route_class_of_every_prompt_row_is_independent_of_the_route() {
        let mut prompts: Vec<usize> = (128..=300).collect();
        for boundary in [2_048, 4_096, 6_144] {
            // Prompts ending on a 2,048 boundary and 1..=40 rows past it,
            // and recovery anchors on and past the boundary.
            prompts.extend((0..=40).map(|past| boundary + past));
            prompts.extend((0..=40).map(|past| boundary + RECOVERY_TAIL_TOKENS + past));
        }
        prompts.sort_unstable();
        prompts.dedup();
        let mut walks = 0;
        for &prompt in &prompts {
            let recovery = prompt - RECOVERY_TAIL_TOKENS;
            let mut cached_positions = vec![0, 1, 100, 148, 1_000, 2_015, 2_048];
            for back in [1, 32, 33, 34, 64, 96, 128, 129] {
                cached_positions.push(recovery.saturating_sub(back));
            }
            cached_positions.extend([recovery, recovery + 1, prompt - 1]);
            cached_positions.retain(|&cached| cached < prompt);
            cached_positions.sort_unstable();
            cached_positions.dedup();
            for cached in cached_positions {
                let expected = request_route_classes(prompt, cached);
                for plan_windows in [16, 13, 8] {
                    for (route, cap) in route_policies() {
                        let (classes, _) = walk_request(prompt, cached, plan_windows, cap);
                        assert_eq!(
                            classes, expected,
                            "prompt {prompt} cached {cached} plan {plan_windows} route {route}"
                        );
                        walks += 1;
                    }
                }
            }
        }
        assert!(walks > 50_000, "grid shrank to {walks} walks");
    }

    #[test]
    fn route_class_edges_are_fixed_per_request() {
        let prompt = 4_096;
        let recovery = prompt - RECOVERY_TAIL_TOKENS;
        // Exactly 33 pre-anchor rows: one matrix chunk, then the token-wise
        // anchor tail.
        let classes = request_route_classes(prompt, recovery - 33);
        assert!(classes[..33].iter().all(|&matrix| matrix));
        assert!(classes[33..].iter().all(|&matrix| !matrix));
        // Exactly 32 pre-anchor rows (a segment below the minimum):
        // token-wise for every route.
        let classes = request_route_classes(prompt, recovery - 32);
        assert!(classes.iter().all(|&matrix| !matrix));
        for (route, cap) in route_policies() {
            for cached in [recovery - 33, recovery - 32] {
                assert_eq!(
                    walk_request(prompt, cached, 16, cap).0,
                    request_route_classes(prompt, cached),
                    "route {route} cached {cached}"
                );
            }
        }
        // The anchor tail is always the last eight rows, token-wise.
        for past in 1..=32 {
            let classes = request_route_classes(2_048 + past, 148);
            let tail = classes.len() - RECOVERY_TAIL_TOKENS;
            assert!(classes[..tail].iter().all(|&matrix| matrix), "past {past}");
            assert!(classes[tail..].iter().all(|&matrix| !matrix), "past {past}");
        }
    }

    #[test]
    fn continuous_peer_decode_never_starves_prefill() {
        // No route defers a turn: under a permanently capped route each turn
        // commits at least `128 - 32` rows until the remainder itself is a
        // final matrix chunk or the anchor tail.
        for prompt in [300_usize, 2_048, 2_080, 6_676, 131_072] {
            for cached in [0, 148, prompt / 2] {
                let rows = prompt - cached;
                let bound = rows.div_ceil(128 - (MIN_MATRIX_APPEND_TOKENS - 1)) + 2;
                for (route, cap) in route_policies() {
                    let (classes, turns) = walk_request(prompt, cached, 16, cap);
                    assert_eq!(classes.len(), rows);
                    assert!(
                        turns <= bound,
                        "prompt {prompt} cached {cached} route {route}: {turns} turns > {bound}"
                    );
                }
            }
        }
    }

    #[test]
    fn cached_suffix_below_matrix_minimum_replays_without_an_empty_chunk() {
        let cached_tokens = 107_066;
        let prompt_tokens = 107_090;
        let recovery_position = prompt_tokens - RECOVERY_TAIL_TOKENS;

        for remaining in 1..MIN_MATRIX_APPEND_TOKENS {
            assert_eq!(
                plan_resumable_prefill_chunk(cached_tokens, remaining, 128, 16, usize::MAX,)
                    .unwrap(),
                ResumablePrefillSlice {
                    chunk: ResumablePrefillChunk::Incremental(remaining),
                    capture_anchor_after: false,
                }
            );
        }

        let before_anchor = plan_resumable_prefill_chunk(
            cached_tokens,
            recovery_position - cached_tokens,
            128,
            16,
            recovery_position,
        )
        .unwrap();
        assert_eq!(
            before_anchor,
            ResumablePrefillSlice {
                chunk: ResumablePrefillChunk::Incremental(16),
                capture_anchor_after: true,
            }
        );
        let ResumablePrefillChunk::Incremental(before_anchor_tokens) = before_anchor.chunk else {
            panic!("sub-matrix suffix before the recovery anchor must replay incrementally");
        };
        assert_eq!(cached_tokens + before_anchor_tokens, recovery_position);

        let recovery_tail = plan_resumable_prefill_chunk(
            recovery_position,
            prompt_tokens - recovery_position,
            128,
            16,
            recovery_position,
        )
        .unwrap();
        assert_eq!(
            recovery_tail,
            ResumablePrefillSlice {
                chunk: ResumablePrefillChunk::Incremental(8),
                capture_anchor_after: false,
            }
        );
        let ResumablePrefillChunk::Incremental(recovery_tail_tokens) = recovery_tail.chunk else {
            panic!("the recovery tail must replay incrementally");
        };
        assert_eq!(recovery_position + recovery_tail_tokens, prompt_tokens);
        assert_eq!(
            plan_resumable_prefill_chunk(
                recovery_position,
                MIN_MATRIX_APPEND_TOKENS,
                128,
                16,
                usize::MAX,
            )
            .unwrap(),
            ResumablePrefillSlice {
                chunk: ResumablePrefillChunk::Matrix(MIN_MATRIX_APPEND_TOKENS),
                capture_anchor_after: false,
            }
        );
        assert!(
            plan_resumable_prefill_chunk(cached_tokens, 16, 128, 0, recovery_position).is_err()
        );
        assert!(
            plan_resumable_prefill_chunk(cached_tokens, 0, 128, 16, recovery_position).is_err()
        );
    }

    #[test]
    fn decode_scratch_retention_is_bounded() {
        assert!(should_retain_decode_scratch(TransientScratchStats {
            free_buffers: 1,
            free_bytes: 256 * 1024 * 1024,
        }));
        assert!(!should_retain_decode_scratch(TransientScratchStats {
            free_buffers: 1,
            free_bytes: 256 * 1024 * 1024 + 1,
        }));
    }

    #[test]
    fn advertised_context_does_not_eagerly_allocate_unused_kv() {
        assert_eq!(
            cache_capacity_for_request(524_288, 131_072, 98_000, 8_192, 0),
            131_072
        );
        assert_eq!(
            cache_capacity_for_request(524_288, 131_072, 131_000, 8_192, 0),
            262_144
        );
        assert_eq!(
            cache_capacity_for_request(524_288, 262_144, 510_000, 32_768, 0),
            524_288
        );
        // ADR-059 #308: the graft footprint counts as capacity demand
        // (n_slots * binding ratio tokens of reserved compressed rows).
        assert_eq!(
            cache_capacity_for_request(524_288, 131_072, 131_000, 8_192, 8_192),
            262_144
        );
    }

    #[test]
    fn growing_transcript_prefers_longest_live_prefix() {
        assert_eq!(
            select_prefix_reuse(&[1, 2, 3, 4, 5], &[1, 2, 3, 4], 4, &[1, 2], 2),
            PrefixReuse::Live(4)
        );
    }

    #[test]
    fn reset_diagnostics_measure_the_exact_divergence_point() {
        assert_eq!(common_prefix_len(&[1, 2, 3, 4], &[1, 2, 9, 4]), 2);
        assert_eq!(common_prefix_len(&[1, 2], &[1, 2, 3]), 2);
        assert_eq!(common_prefix_len(&[1], &[2]), 0);
    }

    #[test]
    fn canonical_reasoning_drop_restores_pre_answer_turn_anchor() {
        assert_eq!(
            select_prefix_reuse(&[1, 2, 7, 8], &[1, 2, 9, 7], 4, &[1, 2], 2),
            PrefixReuse::RecoveryAnchor(2)
        );
    }

    #[test]
    fn cancellation_preserves_only_a_valid_unpoisoned_turn_anchor() {
        assert_eq!(
            deepseek4_cancellation_recovery(false, Some(7_174), 7_174),
            Deepseek4CancellationRecovery::TurnAnchor
        );
        for (poisoned, position, tokens) in [
            (true, Some(7_174), 7_174),
            (false, Some(7_173), 7_174),
            (false, None, 7_174),
            (false, Some(0), 0),
        ] {
            assert_eq!(
                deepseek4_cancellation_recovery(poisoned, position, tokens),
                Deepseek4CancellationRecovery::Reset
            );
        }
    }

    #[test]
    fn compaction_or_edit_resets_when_neither_exact_prefix_matches() {
        assert_eq!(
            select_prefix_reuse(&[4, 5, 6], &[1, 2, 3], 3, &[1, 2], 2),
            PrefixReuse::Reset
        );
    }

    #[test]
    fn trivial_prefix_reuse_yields_to_full_matrix_prefill() {
        assert_eq!(
            prefer_matrix_prefill(306, PrefixReuse::RecoveryAnchor(1)),
            PrefixReuse::Reset
        );
        assert_eq!(
            prefer_matrix_prefill(516, PrefixReuse::Live(16)),
            PrefixReuse::Reset
        );
    }

    #[test]
    fn short_suffix_and_meaningful_prefix_still_reuse_cache() {
        assert_eq!(
            prefer_matrix_prefill(48, PrefixReuse::Live(37)),
            PrefixReuse::Live(37)
        );
        assert_eq!(
            prefer_matrix_prefill(180, PrefixReuse::RecoveryAnchor(140)),
            PrefixReuse::RecoveryAnchor(140)
        );
    }
}

#[cfg(test)]
pub mod backing_roles;
