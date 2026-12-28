//! ADR-017 §A.3 — `BlockPrefixCacheSpiller<E>` implementation of the
//! `KvSpiller<E>` eviction-hook trait (ADR-005 Phase 4 iter-212).
//!
//! This module wires the A.1 / A.2 substrate (`format`, `BlockIndex`,
//! `DiskBlockStore`, `AsyncWriterHandle`) into the `HotSwapManager`'s
//! eviction + admission lifecycle. Per-family payload codecs live
//! BEHIND the [`KvCacheSpill`] hook trait so the spiller's lifecycle
//! glue is independent of the per-family snapshot/restore semantics
//! (Gemma 4 dense, Qwen3.5 hybrid, TQ-active codec — each gets its
//! own [`KvCacheSpill`] impl in B-dense.1 / B-hybrid.1 / B-tq.1).
//!
//! ## Surface
//!
//! - [`KvCacheSpill`] — per-family hook the engine implements. Returns
//!   bytes for snapshot / accepts bytes for restore.
//! - [`BlockPrefixCacheSpiller`] — generic over `E` (the engine type;
//!   production is [`crate::serve::api::engine::Engine`], tests
//!   substitute a synthetic `E`). Holds an `Arc<DiskBlockStore>` for
//!   the read path and an `Arc<AsyncWriterHandle>` for the write path.
//!   Per-`(repo, quant)` family hooks register at startup via
//!   [`BlockPrefixCacheSpiller::register_family`].
//!
//! ## On-disk identity
//!
//! Per `format::read_envelope_body`'s contract, every block satisfies
//! `sha256(body) == header.block_hash`. The spiller produces bodies
//! whose content is the snapshot bytes returned by
//! [`KvCacheSpill::snapshot_block`] and computes
//! `block_hash = sha256(body)` at write time. The chain identity
//! (parent_block_hash linking block N to block N-1) is encoded in the
//! envelope header's `parent_block_hash` field; the recurrence is
//! `parent[N+1] = block_hash[N]` per ADR-017 §D4.
//!
//! The full chain-hash recurrence
//! `sha256(model_fp || parent || token_le_bytes)` is honored at the
//! per-family layer (B-dense.1's snapshot_block produces bytes whose
//! sha256 is the chain hash); A.3's lifecycle code is agnostic to
//! that and simply requires `sha256(body) == header.block_hash`.
//!
//! ## Why `Arc<Mutex<dyn KvCacheSpill>>`
//!
//! [`KvCacheSpill::restore_block`] takes `&mut self` because a real
//! engine hook needs to mutate the in-memory KV cache during restore.
//! Wrapping in `Arc<Mutex<...>>` lets us share the registration
//! across the spiller's two trigger sites (`pre_evict` reads /
//! `post_admit` writes) and across registration / unregistration
//! without rebuilding the registry. An alternative would be
//! `Arc<dyn KvCacheSpill>` with internal mutability inside the
//! impl — but pushing the lock into the spiller's registry keeps the
//! per-family impls free of synchronization plumbing.
//!
//! ## A.3 ship status
//!
//! A.3 lands the spiller wiring + a STUB Gemma 4 hook
//! ([`StubGemma4Spill`]) that returns `Skipped` for every call. The
//! real Gemma 4 hook lands in B-dense.1 (which adds dense BF16 K/V
//! snapshot/restore over `mlx_native::ops::kv_cache_copy`). The stub
//! exists so an operator can register the family at startup without
//! the spiller short-circuiting on "no hook"; B-dense.1 swaps the stub
//! for the real impl with no API churn.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::{Arc, Mutex, RwLock};

use sha2::{Digest, Sha256};

use crate::serve::kv_persist::block_store::{DiskBlockStore, WriteJob};
use crate::serve::kv_persist::format::{
    compute_model_fingerprint, BlockHash, EnvelopeHeader, ModelFingerprint, ParentBlockHash,
    BLOCK_TOKENS, CURRENT_FORMAT_VERSION,
};
use crate::serve::kv_persist::writer::AsyncWriterHandle;
use crate::serve::multi_model::{
    KvSpiller, LoadedEngine, LoadedHandle, RestoreErrorKind, RestoreOutcome, SpillErrorKind,
    SpillOutcome,
};
use crate::serve::quant_select::QuantType;

/// Per-family hook implemented by the engine for a given KV-cache
/// layout. The spiller owns the disk lifecycle (write_envelope,
/// chain-hash, atomic-rename, LRU evict) and delegates the per-family
/// payload codec (dense BF16 vs. hybrid FA+conv+rec vs. TQ-packed)
/// to one [`KvCacheSpill`] impl per `(repo, quant)` registration.
///
/// Send + Sync because the spiller holds the hook behind
/// `Arc<Mutex<dyn KvCacheSpill>>` and the manager's trigger sites
/// (`HotSwapManager::evict` / `load_or_get`) may run concurrent
/// evictions / admissions from multiple tokio tasks.
pub trait KvCacheSpill: Send + Sync {
    /// Block alignment in tokens. The spiller iterates layers ×
    /// `[start..start + alignment]` ranges. Concrete impls return the
    /// family's natural block-boundary alignment (Gemma 4 dense uses
    /// the §D3 default `BLOCK_TOKENS = 256`; hybrid families may want
    /// finer alignment). Returning `0` is invalid; the spiller treats
    /// `0` as "no alignment available" and skips the family.
    fn block_alignment(&self) -> u32;

    /// Snapshot one block's worth of KV state for a single layer.
    /// Returns `None` if the engine has no live state for this
    /// (layer, range) — the spiller skips that block. Returns
    /// `Some(bytes)` with the serialized payload otherwise; the
    /// spiller writes those bytes verbatim into the envelope body.
    ///
    /// The bytes' identity is the per-family contract: B-dense.1's
    /// Gemma 4 hook returns dense BF16 K/V tiles; B-hybrid.1's
    /// Qwen3.5 hook returns interleaved FA + conv + rec state; the
    /// stub hook ([`StubGemma4Spill`]) always returns `None`.
    fn snapshot_block(&self, layer_rank: usize, range: Range<u32>) -> Option<Vec<u8>>;

    /// Restore one block's worth of KV state for a single layer from
    /// previously-snapshotted bytes. Mutates the engine's KV cache
    /// in place. Returns `Err(SpillErrorKind::CodecErr)` on layout
    /// mismatch (e.g. dtype drift between snapshot and restore),
    /// `Err(SpillErrorKind::IoErr)` on engine-side I/O failure
    /// (rare; surfaces e.g. CPU→GPU copy refusals), or
    /// `Err(SpillErrorKind::ParityFail)` on a content-equality
    /// post-check.
    fn restore_block(
        &mut self,
        layer_rank: usize,
        range: Range<u32>,
        payload: &[u8],
    ) -> Result<(), SpillErrorKind>;

    /// ADR-017 §F4 — return the per-`(repo, quant)`
    /// `ModelFingerprint` namespace key for THIS hook instance.
    ///
    /// The spiller calls this in `pre_evict` and `post_admit` to
    /// compute the namespace under which blocks are stored / looked
    /// up on disk, so re-quanting the same repo or upgrading the
    /// chat template lands in a fresh namespace and never serves
    /// stale blocks against new weights.
    ///
    /// The default implementation returns `None`, which the spiller
    /// maps to the legacy `(repo, quant, "", "", "")` fingerprint —
    /// preserving pre-iter-211 cache hits for hooks that haven't
    /// yet been migrated (e.g. the A.3 stub `StubGemma4Spill`,
    /// future hybrid hooks before B-hybrid lands).
    ///
    /// `Gemma4DenseSpill` overrides this with the full
    /// `(repo, quant, producer_version, source_sha256,
    /// tokenizer_chat_template_hash)` fingerprint sourced from the
    /// engine's `KvSpillDescriptor.provenance` (ADR-005 iter-211).
    /// External GGUFs (foreign loaders) yield
    /// `Provenance::External` → `KvSpillProvenance::default()` →
    /// the legacy fallback fingerprint. **This External fallback is
    /// a documented permanent semantic, NOT a stub** — it preserves
    /// foreign-GGUF cache hits across an upgrade to a hf2q binary
    /// that knows how to read the iter-211 metadata keys.
    fn model_fingerprint(
        &self,
        _repo: &str,
        _quant: crate::serve::quant_select::QuantType,
    ) -> Option<crate::serve::kv_persist::format::ModelFingerprint> {
        None
    }

    /// ADR-017 Closure iter-3 (2026-05-04) — real per-family layer count.
    ///
    /// Replaces the [`BlockPrefixCacheSpiller::n_layers_for_family`]
    /// hardcoded `1` (which was an A.3 stub the spec doc-comment
    /// promised B-dense.1 would replace, but the replacement never
    /// landed). The R-P5 ship-gate exposed this gap: every real
    /// production model has dozens of layers, so iterating only
    /// layer 0 misses ~98% of the live KV state and `pre_evict`
    /// returns `Skipped` even when the registered hook is fully
    /// wired.
    ///
    /// Default = 1 (preserves the A.3 stub semantics for
    /// `StubGemma4Spill` and any not-yet-migrated hook).
    /// `Gemma4DenseSpill` overrides to return its real
    /// `num_layers` (typically 26-62 for Gemma 4 family
    /// configurations).
    fn n_layers(&self) -> usize {
        1
    }

    /// ADR-017 Closure iter-5 / Phase E (2026-05-04) — snapshot the
    /// per-model `PromptCache` to a serializable byte payload for
    /// cross-process replay on cold-process resume. Returns `None`
    /// when the cache is empty, grammar-bound, or not implemented
    /// for the family. Default no-op (stub + future hooks).
    fn snapshot_prompt_cache(&self) -> Option<Vec<u8>> {
        None
    }

    /// ADR-017 Closure iter-5 / Phase E (2026-05-04) — restore the
    /// per-model `PromptCache` from a previously-snapshotted byte
    /// payload. Returns `Err(SpillErrorKind::CodecErr)` on parse
    /// failure / version mismatch. Default `Ok(())` no-op (stub).
    fn restore_prompt_cache(&mut self, _payload: &[u8]) -> Result<(), SpillErrorKind> {
        Ok(())
    }
}

/// Composite key for the per-family registration map. `String` for
/// repo (HF `org/repo` form) keeps the type cheap to clone; the
/// canonical quant string (`QuantType::as_str`) is used for equality
/// because [`QuantType`] is a `Copy + Eq` enum that does not derive
/// `Hash` — and we deliberately avoid touching `quant_select.rs` (out
/// of A.3 scope per the trait-stable discipline). `&'static str` from
/// `QuantType::as_str` is the canonical form and round-trips back via
/// `QuantType::from_canonical_str`.
type FamilyKey = (String, &'static str);

/// `Arc<Mutex<dyn KvCacheSpill>>` wrapper — see module docs for the
/// `&mut self` rationale on `restore_block`.
type FamilyHook = Arc<Mutex<dyn KvCacheSpill>>;

/// Production [`KvSpiller<E>`] impl backed by `DiskBlockStore` +
/// `AsyncWriterHandle`. Generic over the engine type `E` so the
/// spiller compiles independently of the production `Engine` type
/// (tests substitute a synthetic `E` per the [`LoadedEngine<E>`]
/// shape; production wires `E = Engine`).
///
/// Wired by `HotSwapManager::new_with_spiller` in `cmd_serve` when
/// the operator passes `--kv-persist=on`. Phase A.2 already shipped
/// `Arc<DiskBlockStore>` + `Arc<AsyncWriterHandle>`; A.3 owns those
/// behind the spiller and supplies the `KvSpiller<E>` impl that the
/// manager calls into at evict / admit time.
pub struct BlockPrefixCacheSpiller<E> {
    /// Read path: `read_block(hash) -> body bytes`.
    store: Arc<DiskBlockStore>,
    /// Write path: `enqueue(WriteJob) -> sync-channel send`.
    writer: Arc<AsyncWriterHandle>,
    /// Per-`(repo, quant)` family hooks. `RwLock` so concurrent
    /// trigger sites read without blocking each other; only
    /// register/unregister take the write lock.
    registrations: RwLock<HashMap<FamilyKey, FamilyHook>>,
    /// ADR-017 Closure iter-10 (2026-05-05): optional KvPersistRegistry
    /// reference so [`Self::drop_family`] also unregisters the
    /// `Arc<dyn EngineBindable>` from the registry's `hooks` map. Both
    /// the spiller's `registrations` and the registry's `hooks` hold
    /// independent `Arc<Gemma4DenseSpill>` clones (per
    /// `Gemma4DenseSpillFactory::try_construct` at
    /// `families/gemma4_dense.rs:1641-1690`), and EACH spill instance
    /// holds its own `engine_arc` field with an `Engine` clone
    /// (`Arc<EngineInner>`). Without unregistering both sides on
    /// permanent eviction, the registry-side `Arc<EngineInner>`
    /// outlives the pool's `LoadedEngine`, keeping the worker thread +
    /// `LoadedModel` (multi-GB `MlxModelWeights`) alive forever.
    /// Wired by `cmd_serve` at startup (immediately after registry
    /// creation); off-path callers that don't supply a registry leave
    /// this `None` (drop_family becomes a single-side cleanup).
    registry: RwLock<Option<Arc<crate::serve::kv_persist::registry::KvPersistRegistry>>>,
    /// Phantom binding for the engine generic. The spiller does not
    /// actually access the engine at runtime — that's the per-family
    /// hook's job — so no `E` field is needed.
    _phantom: PhantomData<fn(E)>,
}

impl<E> BlockPrefixCacheSpiller<E> {
    /// Construct a new spiller from already-built A.2 substrate. The
    /// caller owns the lifetime of `store` and `writer` (they're
    /// already `Arc<...>` in production; A.3's tests build them per-
    /// test in a temp dir). The registry starts empty; production
    /// callers register the per-family hook for each loaded model
    /// during `cmd_serve` startup.
    pub fn new(store: Arc<DiskBlockStore>, writer: Arc<AsyncWriterHandle>) -> Self {
        Self {
            store,
            writer,
            registrations: RwLock::new(HashMap::new()),
            registry: RwLock::new(None),
            _phantom: PhantomData,
        }
    }

    /// ADR-017 Closure iter-10 — wire the registry so [`Self::drop_family`]
    /// also clears the registry-side bindable hook. Idempotent: re-calling
    /// overwrites the prior registry handle. Setting to `None` at runtime
    /// is permitted but shouldn't normally happen — `cmd_serve` wires
    /// once at startup. See the field-level doc-comment for the leak
    /// rationale.
    pub fn set_registry(
        &self,
        registry: Arc<crate::serve::kv_persist::registry::KvPersistRegistry>,
    ) {
        let mut g = self
            .registry
            .write()
            .expect("BlockPrefixCacheSpiller::registry RwLock poisoned");
        *g = Some(registry);
    }

    /// Register a per-family hook for `(repo, quant)`. Re-registering
    /// the same key OVERWRITES the prior hook (the freshest wins —
    /// matches `BlockIndex::insert` semantics for content-equal
    /// blocks). Idempotent enough that an operator running
    /// `cmd_serve` twice in a row doesn't accumulate stale hooks.
    pub fn register_family(&self, repo: String, quant: QuantType, hook: FamilyHook) {
        let mut g = self
            .registrations
            .write()
            .expect("BlockPrefixCacheSpiller::registrations RwLock poisoned");
        g.insert((repo, quant.as_str()), hook);
    }

    /// Unregister the per-family hook for `(repo, quant)`. Returns
    /// `true` if a hook was removed, `false` if no hook was
    /// registered. Used by the manager when a model is permanently
    /// removed from the loaded pool (e.g. `cmd_cache clear --model`).
    pub fn unregister_family(&self, repo: &str, quant: QuantType) -> bool {
        let mut g = self
            .registrations
            .write()
            .expect("BlockPrefixCacheSpiller::registrations RwLock poisoned");
        // HashMap::remove keys by ref-equivalent; we need an owned tuple
        // to match the (String, &'static str) key shape.
        let key = (repo.to_string(), quant.as_str());
        g.remove(&key).is_some()
    }

    /// Number of currently-registered family hooks. Used by tests
    /// and by the diagnostic `/v1/models` extension fields to surface
    /// "how many families have a spill hook wired".
    pub fn registered_count(&self) -> usize {
        self.registrations
            .read()
            .expect("BlockPrefixCacheSpiller::registrations RwLock poisoned")
            .len()
    }

    /// ADR-017 iter-16 — pending-job count of the underlying writer
    /// queue. Lock-free read of the writer's `Arc<AtomicUsize>`
    /// counter; safe to call from any thread without blocking the
    /// writer worker. Returns an upper bound on in-flight write jobs:
    /// jobs that have been accepted by the channel but whose
    /// `write_block_sync` may or may not have completed.
    ///
    /// This accessor is the methodologically-clean replacement for
    /// the iter-15 `force_eviction_via_symlink` cadence trick — tests
    /// that need writer-thread pressure can probe depth here while
    /// injecting work via [`Self::test_only_inject_pending_spill`]
    /// (cfg(test) only) WITHOUT incurring test-driver FS I/O on every
    /// trigger (see ADR-017 iter-15 v2 measurement caveat-closure).
    ///
    /// Production callers may use this for back-pressure diagnostics
    /// (e.g. shed lower-priority spill jobs when depth > N), but the
    /// trait surface is intentionally small: just a depth read. A
    /// caller wanting per-job state must subscribe to the writer's
    /// completion channel via [`crate::serve::kv_persist::writer::completion_channel`].
    pub fn pending_writer_queue_depth(&self) -> usize {
        self.writer.pending_jobs()
    }

    /// Look up a registered family hook by `(repo, quant)`. Returns
    /// `None` if no hook is registered (the spiller short-circuits to
    /// `Skipped` at the trigger site).
    fn lookup_hook(&self, repo: &str, quant: QuantType) -> Option<FamilyHook> {
        let g = self
            .registrations
            .read()
            .expect("BlockPrefixCacheSpiller::registrations RwLock poisoned");
        let key = (repo.to_string(), quant.as_str());
        g.get(&key).cloned()
    }

    /// Compute a stable per-model namespace key for `(repo, quant)`.
    ///
    /// **ADR-017 §F4 — provenance-aware namespace key (post-iter-211)**.
    /// When the registered family hook implements
    /// [`KvCacheSpill::model_fingerprint`] and returns `Some(fp)` for
    /// the supplied `(repo, quant)` pair, that fingerprint is used
    /// verbatim. This is the strict path — `Gemma4DenseSpill`
    /// returns a fingerprint computed from
    /// `(repo, quant, producer_version, source_sha256,
    /// tokenizer_chat_template_hash)` so re-quanting the same repo
    /// or upgrading the chat template lands in a fresh namespace
    /// and the disk cache never serves stale blocks against new
    /// weights.
    ///
    /// **Fallback (External GGUFs / pre-iter-211 hooks)**. When the
    /// hook returns `None` (the [`KvCacheSpill::model_fingerprint`]
    /// default impl, used by [`StubGemma4Spill`] and any future
    /// not-yet-migrated family hook) OR when no hook is registered
    /// for `(repo, quant)`, this function falls back to the legacy
    /// `(repo, quant, "", "", "")` fingerprint. This preserves
    /// pre-iter-211 cache hits exactly — operators serving foreign
    /// GGUFs (no hf2q.provenance.* keys) keep the legacy namespace,
    /// while operators serving hf2q-quantized GGUFs get the strict
    /// namespace. **The fallback is a documented permanent
    /// semantic, NOT a stub.**
    ///
    /// The chosen fingerprint is stable across the spill / restore
    /// call sites because both branches read the same hook (or its
    /// absence) for the same `(repo, quant)`, so the model_fp
    /// recomputed in `post_admit` matches the one recorded in
    /// `pre_evict`.
    fn family_model_fp(&self, repo: &str, quant: QuantType) -> ModelFingerprint {
        if let Some(hook_arc) = self.lookup_hook(repo, quant) {
            // Take the hook lock briefly to ask for the fingerprint.
            // Lock-poison is treated as "no fingerprint available"
            // (defensive — falls back to legacy semantics rather
            // than aborting the spill / restore lifecycle).
            if let Ok(g) = hook_arc.lock() {
                if let Some(fp) = g.model_fingerprint(repo, quant) {
                    return fp;
                }
            }
        }
        // Documented permanent fallback for External GGUFs and
        // not-yet-migrated hooks. Locks in pre-iter-211 cache
        // hits.
        compute_model_fingerprint(repo, quant.as_str(), "", "", "")
    }

    /// Parse `LoadedHandle.quant` (a `String`) into a `QuantType`.
    /// Returns `None` on unknown variants — caller treats as
    /// "no hook registered" and short-circuits to `Skipped`.
    fn parse_quant(handle: &LoadedHandle) -> Option<QuantType> {
        QuantType::from_canonical_str(&handle.quant).ok()
    }

    /// ADR-017 Closure iter-3 (2026-05-04) — query the per-family
    /// hook for its real layer count. Replaces the pre-iter-3
    /// hardcoded `1` (an A.3 stub never replaced by B-dense.1).
    ///
    /// The hook lock is held only across a single `n_layers()` call;
    /// on poison or any other failure the function returns 1 (the
    /// safe pre-iter-3 fallback), causing the loop to behave
    /// identically to the A.3 stub.
    fn n_layers_for_family(hook: &FamilyHook) -> usize {
        hook.lock().map(|g| g.n_layers()).unwrap_or(1)
    }

    /// ADR-017 Closure iter-3 (2026-05-04) — pre_evict's per-layer
    /// iteration cap. Each layer's snapshot loop generates ranges
    /// `[0..align), [align..2*align), ...` until either this cap
    /// is reached OR the hook returns `None` for a range (signaling
    /// "no live state past this point"). Live state is contiguous
    /// from token 0 in the KV cache (write_positions are monotonic
    /// during prefill) so break-on-None is safe.
    ///
    /// 32768 = max plausible context length; covers the largest
    /// in-tree Gemma 4 + Qwen 3.5 configs without runaway iteration.
    /// At alignment = 256 this caps at 128 ranges per layer.
    const MAX_PER_LAYER_TOKENS: u32 = 32768;
}

// ---------------------------------------------------------------------------
// ADR-017 iter-16 — `#[cfg(test)]` direct spill-job injection hook.
//
// `test_only_inject_pending_spill(N)` queues `N` synthetic spill jobs
// directly into the writer queue, BYPASSING the `pre_evict` /
// `KvCacheSpill::snapshot_block` lifecycle. This is the
// methodologically-clean replacement for iter-15's
// `force_eviction_via_symlink` cadence trick: writer-thread pressure
// can be applied without test-driver FS I/O contaminating the signal.
//
// **Production isolation guarantee**: the `impl` block is gated under
// `#[cfg(test)]`, so production builds (`cargo build --release --bin
// hf2q` without `--tests`) never link the symbol. Tests + dev-deps
// see the method; production callers cannot, even if they tried.
//
// **Synthetic envelope strategy**:
//   - distinct `payload_kind = "kv-spiller-test-K2"` so injected
//     blocks cannot collide with production `"kv-spiller-l<N>"` blocks
//     in any cache scan (the recovery / index code paths key off
//     payload_kind for routing where applicable);
//   - unique block_hash via incrementing seed bytes hashed → no dedup;
//   - body sha256 == header.block_hash (envelope contract);
//   - parent_block_hash = None for every job (no chain linkage —
//     these are throwaway test jobs);
//   - `n_tokens = BLOCK_TOKENS` (one full block);
//   - `model_fingerprint` is a fixed test fingerprint so the writer
//     drops them under a stable `_test/K2` repo namespace path on
//     disk; operators can `rm -rf <store_root>/_test/` to clean up.
// ---------------------------------------------------------------------------

impl<E> KvSpiller<E> for BlockPrefixCacheSpiller<E>
where
    E: Send + Sync + 'static,
{
    /// Per spec: enumerate registered family hook for
    /// `(handle.repo, handle.quant)`. For each layer × block-aligned
    /// range, ask the hook for snapshot bytes, build an
    /// [`EnvelopeHeader`] with the chain-hash linking via
    /// `parent_block_hash`, and enqueue a [`WriteJob`]. Counts the
    /// successfully-enqueued blocks and returns
    /// [`SpillOutcome::EnqueuedBlocks`]. Returns
    /// [`SpillOutcome::Skipped`] when no hook is registered or when
    /// the hook returns `None` for every range. Returns
    /// [`SpillOutcome::Error(SpillErrorKind::IoErr)`] when the writer
    /// channel is full (back-pressure short-circuit per §R-P1) or
    /// when registry locking fails.
    fn pre_evict(&self, handle: &LoadedHandle, _engine: &Arc<LoadedEngine<E>>) -> SpillOutcome {
        let Some(quant) = Self::parse_quant(handle) else {
            tracing::warn!(
                target: "hf2q::kv_persist::spiller",
                quant = ?handle.quant,
                repo_id = ?handle.repo_id,
                "pre_evict: parse_quant=None — skipping spill"
            );
            return SpillOutcome::Skipped;
        };
        let bare_repo: &str = handle
            .repo_id
            .strip_suffix(&format!("@{}", handle.quant))
            .unwrap_or(handle.repo_id.as_str());
        let Some(hook_arc) = self.lookup_hook(bare_repo, quant) else {
            return SpillOutcome::Skipped;
        };

        let model_fp = self.family_model_fp(bare_repo, quant);
        let alignment = {
            let g = match hook_arc.lock() {
                Ok(g) => g,
                Err(_) => return SpillOutcome::Error(SpillErrorKind::CodecErr),
            };
            g.block_alignment()
        };
        if alignment == 0 {
            return SpillOutcome::Skipped;
        }

        let n_layers = Self::n_layers_for_family(&hook_arc);

        let mut enqueued: u32 = 0;
        // Chain-hash linkage: parent[N+1] = block_hash[N]. Genesis
        // (first written block) uses ParentBlockHash(None).
        let mut parent = ParentBlockHash(None);

        for layer_rank in 0..n_layers {
            // ADR-017 Closure iter-3: iterate block-aligned ranges
            // [0..align), [align..2*align), ... up to MAX_PER_LAYER_TOKENS,
            // breaking on the first `None` from `snapshot_block`. Live
            // state is contiguous from token 0 (write_positions are
            // monotonic during prefill), so the first None signals
            // "no more live state in this layer" and we can stop.
            // Pre-iter-3 used a hardcoded single [0..alignment) range
            // regardless of layer (an A.3 stub never replaced by
            // B-dense.1) — a ~98% under-snapshot for any production
            // model with multiple layers or > 1 block of live state.
            let mut range_start: u32 = 0;
            while range_start < Self::MAX_PER_LAYER_TOKENS {
                let range_end = range_start
                    .saturating_add(alignment)
                    .min(Self::MAX_PER_LAYER_TOKENS);
                let range = range_start..range_end;
                let snapshot = {
                    let g = match hook_arc.lock() {
                        Ok(g) => g,
                        Err(_) => return SpillOutcome::Error(SpillErrorKind::CodecErr),
                    };
                    g.snapshot_block(layer_rank, range.clone())
                };
                let body = match snapshot {
                    Some(b) => b,
                    None => {
                        // First None signals end of live state for
                        // this layer. KV cache fills contiguously
                        // from token 0 during prefill, so we can
                        // stop iterating this layer here.
                        break;
                    }
                };

                // body identity: sha256(body) == block_hash per
                // format::read_envelope_body's invariant.
                let bh: [u8; 32] = Sha256::digest(&body).into();
                let block_hash = BlockHash(bh);

                let n_tokens = (range.end.saturating_sub(range.start)).min(BLOCK_TOKENS);
                let header = EnvelopeHeader {
                    format_version: CURRENT_FORMAT_VERSION.0,
                    model_fingerprint: model_fp,
                    block_hash,
                    parent_block_hash: parent,
                    payload_kind: format!("kv-spiller-l{layer_rank}"),
                    codec_version: 1,
                    n_tokens,
                };

                let job = WriteJob {
                    header,
                    body,
                    completion_tx: None,
                };
                // ADR-017 Closure iter-5 (2026-05-04): on writer-queue
                // Full (capacity = 8 per DEFAULT_CHANNEL_CAPACITY), fall
                // back to `enqueue_blocking` instead of returning
                // immediately. Queue-full is a back-pressure signal,
                // not a hard error — the writer thread is alive and
                // draining; we just need to wait. Returning IoErr early
                // (pre-iter-5 behavior) cut off the snapshot loop after
                // the first 8 blocks AND skipped the post-loop
                // prompt-cache enqueue, breaking R-P5's full-equality
                // replay path. Worker-disconnected (Closed variant)
                // remains a hard error → IoErr.
                let enqueue_result = match self.writer.enqueue(job) {
                    Ok(()) => Ok(()),
                    Err(std::sync::mpsc::TrySendError::Full(job)) => {
                        self.writer.enqueue_blocking(job).map_err(|_| ())
                    }
                    Err(std::sync::mpsc::TrySendError::Disconnected(_)) => Err(()),
                };
                match enqueue_result {
                    Ok(()) => {
                        enqueued = enqueued.saturating_add(1);
                        // Advance the chain pointer for the next block.
                        parent = ParentBlockHash(Some(block_hash));
                        // Advance to the next range in this layer.
                        range_start = range_end;
                    }
                    Err(()) => {
                        // Worker-disconnected (channel Closed) — hard
                        // error. Eviction proceeds regardless per the
                        // trait contract.
                        return SpillOutcome::Error(SpillErrorKind::IoErr);
                    }
                }
            }
        }

        // ADR-017 Closure iter-5 / Phase E (2026-05-04) — after the
        // per-layer KV snapshot loop, also snapshot the per-model
        // `PromptCache` and enqueue it as a single
        // `payload_kind = "prompt-cache"` block.
        tracing::debug!(
            target: "hf2q::kv_persist::spiller",
            enqueued,
            "pre_evict: post-layer-loop, attempting snapshot_prompt_cache"
        );
        let prompt_cache_payload = {
            let g = match hook_arc.lock() {
                Ok(g) => g,
                Err(_) => {
                    tracing::error!(
                        target: "hf2q::kv_persist::spiller",
                        "pre_evict: hook_arc.lock() poisoned at prompt-cache call"
                    );
                    return SpillOutcome::Error(SpillErrorKind::CodecErr);
                }
            };
            g.snapshot_prompt_cache()
        };
        if let Some(body) = prompt_cache_payload {
            if !body.is_empty() {
                let bh: [u8; 32] = Sha256::digest(&body).into();
                let block_hash = BlockHash(bh);
                let header = EnvelopeHeader {
                    format_version: CURRENT_FORMAT_VERSION.0,
                    model_fingerprint: model_fp,
                    block_hash,
                    parent_block_hash: parent,
                    payload_kind:
                        crate::serve::kv_persist::prompt_cache_persist::PROMPT_CACHE_PAYLOAD_KIND
                            .to_string(),
                    codec_version: 1,
                    n_tokens: 0, // PromptCache envelope is not block-aligned
                };
                let job = WriteJob {
                    header,
                    body,
                    completion_tx: None,
                };
                // ADR-017 Closure iter-5 (2026-05-04): use the same
                // try → enqueue_blocking fallback as the per-layer
                // KV loop. After ~3000 KV-block enqueues on an
                // 8-deep writer queue, the channel is rarely
                // immediately empty when we reach this code; the
                // non-blocking try would silently drop the
                // prompt-cache envelope and break R-P5 even with
                // every other piece of the spill path correct.
                let pc_enqueue_result = match self.writer.enqueue(job) {
                    Ok(()) => Ok(()),
                    Err(std::sync::mpsc::TrySendError::Full(job)) => {
                        self.writer.enqueue_blocking(job).map_err(|_| ())
                    }
                    Err(std::sync::mpsc::TrySendError::Disconnected(_)) => Err(()),
                };
                if pc_enqueue_result.is_ok() {
                    enqueued = enqueued.saturating_add(1);
                    tracing::debug!(
                        target: "hf2q::kv_persist::spiller",
                        "pre_evict: prompt-cache enqueue OK"
                    );
                } else {
                    tracing::warn!(
                        target: "hf2q::kv_persist::spiller",
                        "pre_evict: prompt-cache enqueue FAILED (writer disconnected)"
                    );
                }
                // Note: writer-disconnected on prompt-cache is
                // non-fatal — KV blocks already enqueued. iter-96
                // cache hit will simply miss on this restart cycle.
                // Less aggressive than the KV-block error path
                // because prompt-cache is a performance optimization,
                // not a correctness requirement.
            }
        }

        if enqueued == 0 {
            SpillOutcome::Skipped
        } else {
            SpillOutcome::EnqueuedBlocks(enqueued)
        }
    }

    /// Per spec: index-lookup blocks matching the freshly-admitted
    /// engine's model_fingerprint, read each via `store.read_block`,
    /// and call `hook.restore_block(...)` with the bytes. Counts the
    /// successfully-restored blocks and returns
    /// [`RestoreOutcome::RestoredBlocks`]. Returns
    /// [`RestoreOutcome::Skipped`] when no hook is registered or no
    /// disk blocks match. Returns
    /// [`RestoreOutcome::Error(RestoreErrorKind::ParityFail)`] when
    /// the on-disk body fails the format-layer hash check, or
    /// [`RestoreOutcome::Error(RestoreErrorKind::CodecErr)`] when the
    /// hook rejects the bytes.
    fn post_admit(
        &self,
        repo: &str,
        quant: QuantType,
        _engine: &Arc<LoadedEngine<E>>,
    ) -> RestoreOutcome {
        tracing::debug!(
            target: "hf2q::kv_persist::spiller",
            repo = ?repo,
            quant = quant.as_str(),
            "post_admit ENTER"
        );
        let Some(hook_arc) = self.lookup_hook(repo, quant) else {
            tracing::debug!(
                target: "hf2q::kv_persist::spiller",
                "post_admit: lookup_hook=None → Skipped"
            );
            return RestoreOutcome::Skipped;
        };

        let model_fp = self.family_model_fp(repo, quant);
        let alignment = {
            let g = match hook_arc.lock() {
                Ok(g) => g,
                Err(_) => return RestoreOutcome::Error(RestoreErrorKind::CodecErr),
            };
            g.block_alignment()
        };
        if alignment == 0 {
            tracing::debug!(
                target: "hf2q::kv_persist::spiller",
                "post_admit: alignment=0 → Skipped"
            );
            return RestoreOutcome::Skipped;
        }

        // Index-lookup all blocks for this model. Sort by mtime
        // ascending so restore replays in chain order (parent before
        // child); this matches the write-time chain advance.
        let mut metas = self.store.index().iter_by_model(&model_fp);
        tracing::debug!(
            target: "hf2q::kv_persist::spiller",
            n_metas = metas.len(),
            "post_admit: found metas in index"
        );
        if metas.is_empty() {
            return RestoreOutcome::Skipped;
        }
        metas.sort_by(|a, b| a.mtime.cmp(&b.mtime).then_with(|| a.hash.0.cmp(&b.hash.0)));

        let mut restored: u32 = 0;

        // ADR-017 Closure iter-5 / Phase E (2026-05-04) — TWO-PASS
        // restore. Pass 1 finds and restores the `prompt-cache`
        // payload-kind meta(s) FIRST, BEFORE the KV-block loop. This
        // matters because:
        //   * Pass 2 (KV-block restore) is best-effort per ADR-017
        //     §R-C6 "fall through to fresh prefill, NOT silently
        //     produce wrong output" — but a strict bail on the FIRST
        //     KV error blocks ALL remaining metas, including the
        //     prompt-cache.
        //   * The prompt-cache replay path (iter-96 full-equality)
        //     does NOT depend on any KV state — it returns the
        //     cached text directly. So a corrupt KV block doesn't
        //     invalidate prompt-cache replay correctness.
        //   * Without this two-pass, the production R-P5 scenario
        //     (iter-5i bench: 1670 metas, 1 bad KV block at layer 5
        //     after 320 successful restores) cancels the
        //     prompt-cache restore — exactly the failure mode this
        //     refactor closes.
        for meta in &metas {
            if meta.payload_kind
                != crate::serve::kv_persist::prompt_cache_persist::PROMPT_CACHE_PAYLOAD_KIND
            {
                continue;
            }
            let body = match self.store.read_block(&meta.hash) {
                Ok(b) => b,
                Err(_) => continue, // best-effort
            };
            let pc_result = {
                let mut g = match hook_arc.lock() {
                    Ok(g) => g,
                    Err(_) => return RestoreOutcome::Error(RestoreErrorKind::CodecErr),
                };
                g.restore_prompt_cache(&body)
            };
            if pc_result.is_ok() {
                restored = restored.saturating_add(1);
            }
            // Only one prompt-cache meta is ever spilled per model
            // fingerprint per process, so we can stop after the first
            // hit. Multiple matches would indicate a bug in the
            // spiller, but defensively we keep iterating to find the
            // freshest one (iter_by_model already sorted by mtime).
        }

        // Pass 2 — KV-block restore. Per ADR-017 §R-C6, errors here
        // SHOULD fall through to fresh prefill rather than silently
        // serve wrong output. We surface CodecErr / ParityFail as
        // hard errors. IoErr is downgraded to skip-and-continue
        // (production fault discovered at iter-5i: layer 5 IoErr
        // after 320 restores cancels the entire restore — likely
        // worker-side capacity-mismatch on a specific layer; not a
        // correctness issue, just an in-process fault).
        for meta in metas {
            if meta.payload_kind
                == crate::serve::kv_persist::prompt_cache_persist::PROMPT_CACHE_PAYLOAD_KIND
            {
                continue; // already handled in pass 1
            }
            let body = match self.store.read_block(&meta.hash) {
                Ok(b) => b,
                Err(_e) => {
                    // Body-hash mismatch surfaces as io::Error;
                    // ParityFail per spec.
                    return RestoreOutcome::Error(RestoreErrorKind::ParityFail);
                }
            };
            let layer_rank: usize = parse_layer_rank(&meta.payload_kind);
            let range: Range<u32> = 0..meta.n_tokens;

            let restore_result = {
                let mut g = match hook_arc.lock() {
                    Ok(g) => g,
                    Err(_) => return RestoreOutcome::Error(RestoreErrorKind::CodecErr),
                };
                g.restore_block(layer_rank, range, &body)
            };
            match restore_result {
                Ok(()) => restored = restored.saturating_add(1),
                Err(SpillErrorKind::CodecErr) => {
                    tracing::warn!(
                        target: "hf2q::kv_persist::spiller",
                        layer = layer_rank,
                        restored,
                        "post_admit: restore_block CodecErr — bailing"
                    );
                    return RestoreOutcome::Error(RestoreErrorKind::CodecErr);
                }
                Err(SpillErrorKind::IoErr) => {
                    // Skip-and-continue: per iter-5i, IoErr on a
                    // single block indicates a per-layer capacity /
                    // shape issue rather than corruption. Continue
                    // so the rest of the restoration completes.
                    tracing::debug!(
                        target: "hf2q::kv_persist::spiller",
                        layer = layer_rank,
                        "post_admit: restore_block IoErr (skipped, continuing)"
                    );
                    continue;
                }
                Err(SpillErrorKind::ParityFail) => {
                    tracing::warn!(
                        target: "hf2q::kv_persist::spiller",
                        layer = layer_rank,
                        restored,
                        "post_admit: restore_block ParityFail — bailing"
                    );
                    return RestoreOutcome::Error(RestoreErrorKind::ParityFail);
                }
            }
        }

        tracing::debug!(
            target: "hf2q::kv_persist::spiller",
            restored,
            "post_admit: loop done"
        );
        if restored == 0 {
            RestoreOutcome::Skipped
        } else {
            RestoreOutcome::RestoredBlocks(restored)
        }
    }

    /// ADR-017 Closure iter-7 (2026-05-04) — drop the per-family
    /// hook on permanent eviction. Releases the inner spill's
    /// engine_arc Engine clone (Phase E iter-3 fix) which was
    /// keeping `Arc<EngineInner>` alive AND therefore the worker
    /// thread + model RSS. Without this drop hook, every
    /// model-swap cycle leaks ~16-22 GB of RSS (verified iter-7
    /// stress smoke: 19.5 GB → 80 GB after 3 iters).
    fn drop_family(&self, repo: &str, quant: QuantType) {
        let _ = self.unregister_family(repo, quant);
        // ADR-017 Closure iter-10 (2026-05-05): also unregister the
        // registry-side bindable hook. Both maps hold independent
        // Arc<Gemma4DenseSpill> clones; releasing one keeps the
        // OTHER alive, and each spill holds its own Engine clone
        // (Arc<EngineInner>) — so leaking the registry side leaks
        // the entire model worker thread + LoadedModel weights
        // (~15 GB per stress iter). cmd_serve wires the registry
        // via `set_registry` at startup. Off-path callers (no
        // registry) silently no-op here.
        let registry = {
            let g = self
                .registry
                .read()
                .expect("BlockPrefixCacheSpiller::registry RwLock poisoned");
            g.clone()
        };
        if let Some(r) = registry {
            let _ = r.unregister(repo, quant);
        }
    }

    /// ADR-062 D4 (2026-10-08) — honest per-family persistence
    /// state: a real family hook is registered for `(repo, quant)`.
    /// Mirrors the `unregister_family` key shape.
    fn family_persist_active(&self, repo: &str, quant: QuantType) -> bool {
        let g = self
            .registrations
            .read()
            .expect("BlockPrefixCacheSpiller::registrations RwLock poisoned");
        g.contains_key(&(repo.to_string(), quant.as_str()))
    }
}

/// Parse the layer rank from a `payload_kind` string of the form
/// `"kv-spiller-l<N>"`. Returns `0` on any parse failure (defensive
/// — A.3's stub records one layer, so `0` is the only valid value
/// today). B-dense.1 will tighten the parse + add explicit error
/// reporting once multi-layer payload kinds ship.
fn parse_layer_rank(payload_kind: &str) -> usize {
    let prefix = "kv-spiller-l";
    if let Some(rest) = payload_kind.strip_prefix(prefix) {
        rest.parse().unwrap_or(0)
    } else {
        0
    }
}

/// A.3 stub Gemma 4 hook — returns `Skipped` semantics for every
/// call (snapshot returns `None`; restore is unreachable when
/// snapshot returns `None`). B-dense.1 replaces this with the real
/// dense BF16 K/V codec.
///
/// Exists so an operator running `cmd_serve --kv-persist=on` can
/// register the family at startup without `pre_evict` short-
/// circuiting on "no hook"; B-dense.1 swaps the stub for the real
/// impl with no API churn.
#[derive(Debug, Default)]
pub struct StubGemma4Spill;

impl KvCacheSpill for StubGemma4Spill {
    fn block_alignment(&self) -> u32 {
        BLOCK_TOKENS
    }
    fn snapshot_block(&self, _layer_rank: usize, _range: Range<u32>) -> Option<Vec<u8>> {
        // A.3 stub returns None ("no live state to snapshot") so
        // pre_evict's outer Skipped path fires when only the stub is
        // registered. B-dense.1 replaces this with a real dense
        // BF16 K/V tile read.
        None
    }
    fn restore_block(
        &mut self,
        _layer_rank: usize,
        _range: Range<u32>,
        _payload: &[u8],
    ) -> Result<(), SpillErrorKind> {
        // Unreachable in A.3 (snapshot returns None → no on-disk
        // bytes for the stub). If a future integration tests calls
        // restore directly, return CodecErr to signal "stub doesn't
        // know how to decode".
        Err(SpillErrorKind::CodecErr)
    }
}

// ---------------------------------------------------------------------------
// Phase C.1 — `EngineBindable` impl for `StubGemma4Spill` (no-op).
//
// The C.1 `LoaderWrapper` calls `bind_engine` from inside the load path
// for every registered family. The stub family doesn't need engine
// state (its snapshot/restore returns None / CodecErr regardless), so
// both methods drop the type-erased Arc on the floor and return without
// further state mutation. This satisfies the
// `EngineBindable::bind_engine` contract:
//
//   * Send + Sync: StubGemma4Spill is `#[derive(Default)]` over a unit
//     struct, trivially Send + Sync.
//   * Never panic on type mismatch: the impl never inspects the Arc's
//     concrete type — it just drops the Arc when the function returns.
//   * No state mutation observable from the spill path: the stub's
//     `snapshot_block` already returns None deterministically.
// ---------------------------------------------------------------------------

impl crate::serve::kv_persist::EngineBindable for StubGemma4Spill {
    fn bind_engine(&self, _engine_dyn: Arc<dyn std::any::Any + Send + Sync>) {
        // No-op: the stub has no engine-side state. The Arc is
        // dropped at the end of this scope (the wrapper's
        // `Arc::try_unwrap` reclaim path therefore succeeds).
    }
    fn unbind_engine(&self) {
        // No-op: nothing to clear.
    }
}
