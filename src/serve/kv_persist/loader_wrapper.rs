//! ADR-017 §C.1 — `LoaderWrapper<E>`: a `ModelLoader<E>`-decorating
//! pass-through that drives [`crate::serve::kv_persist::KvPersistRegistry::bind_for`]
//! on every successful load and `unbind_for` at evict time.
//!
//! ## Why this exists (Chesterton's fence)
//!
//! Phase A.3's [`crate::serve::kv_persist::BlockPrefixCacheSpiller`]
//! has a per-family hook table keyed on `(repo, quant)`. Per-family
//! hooks that need engine-side state (e.g. Gemma 4 dense K/V buffers
//! living inside `MlxModelWeights`) need their engine handle wired
//! BEFORE the spiller's `post_admit` trigger fires (see
//! `spiller.rs:398-477`). The natural seam is the load path — the
//! moment a fresh `Engine` is constructed.
//!
//! `LoaderWrapper` decorates `Arc<dyn ModelLoader<E>>` to perform that
//! binding without modifying the `ModelLoader` trait surface (which
//! is stable per the iter-212 ship contract). On every successful
//! `load(path, config) -> E`, the wrapper:
//!
//! 1. Reads its `pending_bind` slot for `(repo, quant)`. The slot is
//!    populated by `cmd_serve` immediately before the `pool.load_or_get`
//!    call that drives this loader.
//! 2. Wraps the freshly-loaded `E` in `Arc<E>` and constructs an
//!    `Arc<dyn Any + Send + Sync>` view on the same allocation.
//! 3. Calls `registry.bind_for(repo, quant, engine_dyn)`. The hook's
//!    `EngineBindable::bind_engine` impl performs the downcast — for
//!    Gemma 4 dense it pulls out an `Arc<EngineHandle>`; for the C.1
//!    StubGemma4Spill it's a silent no-op.
//! 4. Reclaims the inner `E` via `Arc::try_unwrap` and returns it to
//!    the manager. This succeeds iff the bind hook didn't keep a clone
//!    of the `Arc`. The `EngineBindable` contract requires hooks to
//!    keep only what they downcast OUT of the Arc (e.g. the inner
//!    `Arc<EngineHandle>` reachable from the type-erased Any), not
//!    the Arc itself.
//!
//! ## Why a `pending_bind` slot instead of a thread-local
//!
//! The `ModelLoader::load(path, config)` signature carries no
//! `(repo, quant)` context — `HotSwapManager::load_or_get` knows
//! those values but the loader callsite inside `load_or_get` does
//! not pass them through (see `multi_model.rs::HotSwapManager`'s
//! load path; modifying that surface is out-of-scope for C.1).
//!
//! Two seams are available without touching `multi_model.rs`:
//!
//! 1. A thread-local set by `cmd_serve` before `load_or_get`. Fragile
//!    under tokio's work-stealing scheduler — the load can resume on
//!    a different thread than the setter.
//! 2. A `Mutex<Option<(String, QuantType)>>` "pending" slot on the
//!    wrapper itself, set by `cmd_serve` before the
//!    synchronous `load_or_get` call. The wrapper consumes the slot
//!    inside its `load(...)` impl. Production `cmd_serve` startup is
//!    single-threaded so there is no setter/load race. Tests assert
//!    the discipline directly (the bind only fires when a pending
//!    slot is set).
//!
//! Option 2 is the chosen design. It keeps the dependency graph
//! local (no env / TLS pollution) and exercises a synchronous
//! contract that's easy to test.
//!
//! ## What the wrapper does NOT do
//!
//! - Does NOT panic on `Arc::try_unwrap` failure. A failure here means
//!   the hook held a clone of the type-erased Arc (which violates the
//!   `EngineBindable` contract). The wrapper surfaces this as a
//!   `LoaderFailed`-shaped `anyhow::Error` so the manager treats the
//!   load as failed (same shape as a real load error). Production
//!   hooks NEVER hit this path; tests assert the shape of the error.
//! - Does NOT enforce that the registry has a hook registered for
//!   `(repo, quant)`. Missing-hook is a silent no-op at the registry
//!   layer (per `KvPersistRegistry::bind_for` semantics).
//! - Does NOT clear the pending slot on load failure — the inner
//!   loader's failure is the operator's signal to retry, and a stale
//!   pending slot is a no-op until the next successful load consumes
//!   it.

use std::any::Any;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::Result;

use crate::serve::kv_persist::registry::KvPersistRegistry;
use crate::serve::kv_persist::spiller::{BlockPrefixCacheSpiller, KvCacheSpill};
use crate::serve::multi_model::{EngineConfig, ModelLoader};
use crate::serve::quant_select::QuantType;

/// Decorating `ModelLoader<E>` that drives the C.1 engine-binding
/// registry. See module docs for the full design rationale.
///
/// ## Phase B-dense.2 — factory substitution seam
///
/// `LoaderWrapper::load`'s post-load callback now calls
/// `registry.try_substitute_on_load(repo, quant, engine_dyn)` BEFORE
/// the existing `registry.bind_for(...)` step. If a registered
/// `FamilyHookFactory` produces a real per-family hook (e.g.
/// `Gemma4DenseSpill` from `Gemma4DenseSpillFactory`), the wrapper
/// also updates the *spiller's* `register_family` map (via the
/// optional `spiller` field) so the on-disk snapshot/restore
/// dispatch lands on the real hook, not the C.1 stub.
///
/// Both updates run atomically per the P1-1 fix (adversarial review
/// 2026-05-01 §P1-1): the wrapper holds a dedicated
/// `substitute_lock: Mutex<()>` across BOTH the registry's
/// `try_substitute_on_load` write AND the spiller's
/// `register_family` write, so a concurrent `pre_evict` / `post_admit`
/// triggered from another tokio task NEVER observes the registry as
/// "real-substituted" while the spiller still carries the C.1 stub.
/// Without this lock, the registry write and the spiller write are
/// two independent `RwLock` writers and a tiny (~µs) divergence
/// window exists between them. If substitution returns `None` (no
/// factory OR factory rejects the engine type), the wrapper falls
/// through to `bind_for` on the existing stub registration — a clean
/// no-op for the auto-Arc<E> path.
pub struct LoaderWrapper<E> {
    /// Underlying loader. Production wires `DefaultModelLoader`;
    /// tests substitute a mock.
    inner: Arc<dyn ModelLoader<E>>,
    /// C.1 registry — `bind_for` / `unbind_for` are routed through
    /// this `Arc`. Cheap-clones into the wrapper at construction.
    registry: Arc<KvPersistRegistry>,
    /// Operator-set `(repo, quant)` for the next pending load.
    /// Consumed (taken) inside `ModelLoader::load`. Always `None`
    /// outside of an in-flight `set_pending_bind` → `load_or_get`
    /// transition.
    pending_bind: Mutex<Option<(String, QuantType)>>,
    /// Phase B-dense.2 — optional spiller for the
    /// `try_substitute_on_load` flow. When set, a successful factory
    /// substitution also overwrites the spiller's per-family hook
    /// table so the spiller's `pre_evict` / `post_admit` triggers
    /// dispatch on the real hook. When None (e.g. C.1-only test
    /// fixtures), the substitution path skips the spiller update —
    /// the registry's hook map is still updated, but the spiller
    /// keeps its prior `register_family` entry.
    spiller: Mutex<Option<Arc<BlockPrefixCacheSpiller<E>>>>,
    /// P1-1 atomicity fix (adversarial review 2026-05-01 §P1-1).
    /// Held by `load(...)` across the two-step sequence:
    ///
    ///   1. `registry.try_substitute_on_load(...)` (write-locks the
    ///      registry's `hooks` map internally), then
    ///   2. `update_spiller_registration(...)` (write-locks the
    ///      spiller's `registrations` map internally).
    ///
    /// Without this critical section the two write-locks are
    /// independent: a concurrent reader (e.g. `pre_evict` from a
    /// tokio task) can observe a state where the registry already
    /// has the real substituted hook but the spiller still has the
    /// C.1 stub. The lock is never held across calls into the inner
    /// `ModelLoader` (only around the post-load substitution), so
    /// it does not serialize the load itself.
    substitute_lock: Mutex<()>,
    /// PhantomData to bind the `E` generic to the wrapper. The
    /// `fn(E)` form makes `LoaderWrapper<E>` invariant in `E` and
    /// avoids unnecessary auto-trait implications.
    _phantom: PhantomData<fn(E)>,
}

impl<E> LoaderWrapper<E>
where
    E: Send + Sync + 'static,
{
    /// Construct a wrapper around `inner` driving `registry`. The
    /// wrapper starts with no pending bind; `cmd_serve` arms the slot
    /// before each `pool.load_or_get` call.
    pub fn new(inner: Arc<dyn ModelLoader<E>>, registry: Arc<KvPersistRegistry>) -> Self {
        Self {
            inner,
            registry,
            pending_bind: Mutex::new(None),
            spiller: Mutex::new(None),
            substitute_lock: Mutex::new(()),
            _phantom: PhantomData,
        }
    }

    /// Phase B-dense.2 — wire the spiller for the
    /// `try_substitute_on_load` flow. When set, a successful factory
    /// substitution also calls `spiller.register_family(repo, quant,
    /// kv_hook)` so the on-disk snapshot/restore dispatch lands on
    /// the real per-family hook.
    ///
    /// `cmd_serve` calls this immediately after constructing the
    /// `BlockPrefixCacheSpiller` and the `LoaderWrapper`, before
    /// arming `set_pending_bind`. C.1-only callers (no factory
    /// registered) may safely skip this — the wrapper degrades to
    /// the C.1 behavior (registry-only update on bind_for).
    pub fn set_spiller(&self, spiller: Arc<BlockPrefixCacheSpiller<E>>) {
        let mut g = self
            .spiller
            .lock()
            .expect("LoaderWrapper::spiller Mutex poisoned");
        *g = Some(spiller);
    }

    /// Arm the pending-bind slot for the next `load(...)` call. Must
    /// be invoked synchronously immediately before the load_or_get
    /// driver call (see module docs for the synchronous-contract
    /// rationale).
    ///
    /// Calling twice without an intervening `load(...)` overwrites the
    /// prior pending — the second `(repo, quant)` wins.
    pub fn set_pending_bind(&self, repo: String, quant: QuantType) {
        let mut g = self
            .pending_bind
            .lock()
            .expect("LoaderWrapper::pending_bind Mutex poisoned");
        *g = Some((repo, quant));
    }

    /// Drop the pending-bind slot without firing a load. Used by
    /// `cmd_serve` if the load sequence is aborted before it can
    /// drive `load_or_get` (defensive — the production path always
    /// drives the load_or_get immediately so this should never fire).
    pub fn clear_pending_bind(&self) {
        let mut g = self
            .pending_bind
            .lock()
            .expect("LoaderWrapper::pending_bind Mutex poisoned");
        *g = None;
    }

    /// Test / diagnostic accessor: returns the current pending slot
    /// without consuming it.
    pub fn pending_bind(&self) -> Option<(String, QuantType)> {
        let g = self
            .pending_bind
            .lock()
            .expect("LoaderWrapper::pending_bind Mutex poisoned");
        g.clone()
    }

    /// Drive `unbind_for(repo, quant)` directly through the registry.
    /// Phase C.1's evict-path wire-up calls this from `cmd_serve`'s
    /// graceful-shutdown / explicit-evict paths so stale engine
    /// handles drop in lock-step with the manager's evict.
    ///
    /// Idempotent (matches `KvPersistRegistry::unbind_for`
    /// semantics — no-op when no hook is registered).
    pub fn drive_unbind(&self, repo: &str, quant: QuantType) {
        self.registry.unbind_for(repo, quant);
    }

    /// Test / diagnostic accessor: returns the registry Arc for
    /// downstream inspection.
    pub fn registry(&self) -> Arc<KvPersistRegistry> {
        Arc::clone(&self.registry)
    }

    /// Phase B-dense.2 — update the spiller's `register_family` map
    /// after a successful factory substitution. No-op when no
    /// spiller is wired (C.1-only callers / unit tests).
    ///
    /// Called from inside `load(...)` after
    /// `registry.try_substitute_on_load` returns `Some(kv_hook)`.
    /// The spiller's `register_family` overwrites any prior C.1
    /// stub registration (matches its existing
    /// "freshest-registration-wins" semantic).
    ///
    /// P1-1 (adversarial review 2026-05-01): the caller MUST hold
    /// `LoaderWrapper::substitute_lock` across both the preceding
    /// `try_substitute_on_load` call and this update so the two
    /// internal-RwLock writes are observably atomic to any
    /// concurrent `pre_evict` / `post_admit` reader.
    fn update_spiller_registration(
        &self,
        repo: &str,
        quant: QuantType,
        kv_hook: Arc<Mutex<dyn KvCacheSpill>>,
    ) {
        let g = self
            .spiller
            .lock()
            .expect("LoaderWrapper::spiller Mutex poisoned");
        if let Some(spiller_arc) = g.as_ref() {
            spiller_arc.register_family(repo.to_string(), quant, kv_hook);
        }
    }
}

impl<E> ModelLoader<E> for LoaderWrapper<E>
where
    E: Send + Sync + 'static,
{
    /// Load via the inner loader, then drive the registry's
    /// `bind_for` for the pending `(repo, quant)` (if any). Returns
    /// the freshly-loaded `E` to the manager.
    ///
    /// Returns `Err(...)` iff the inner loader failed OR the bind
    /// hook held a clone of the type-erased Arc (contract violation;
    /// see module docs).
    fn admission_bytes(&self, path: &Path, config: Option<&EngineConfig>) -> Option<u64> {
        self.inner.admission_bytes(path, config)
    }

    fn check(
        &self,
        header: &mlx_native::gguf::GgufFile,
        path: &Path,
        config: Option<&mut EngineConfig>,
    ) -> Result<()> {
        self.inner.check(header, path, config)
    }

    fn retained_bytes(&self, engine: &E) -> Option<u64> {
        self.inner.retained_bytes(engine)
    }

    fn load(&self, path: &Path, config: &EngineConfig) -> Result<E> {
        // 1. Drive the inner loader. Propagate errors verbatim — the
        //    wrapper does NOT bind on failure (per Hypothesis 2 in the
        //    spec; covered by the loader-wrapper-does-not-bind-on-load-failure
        //    test).
        let engine = self.inner.load(path, config)?;

        // 2. Consume the pending-bind slot. If empty, pass-through —
        //    the bind only fires when `cmd_serve` armed it.
        let pending = {
            let mut g = self
                .pending_bind
                .lock()
                .expect("LoaderWrapper::pending_bind Mutex poisoned");
            g.take()
        };
        let Some((repo, quant)) = pending else {
            return Ok(engine);
        };

        // 3. Build a type-erased Arc view on the freshly-loaded
        //    engine and drive the registry.
        //
        // Phase B-dense.2: BEFORE bind_for, call
        // `try_substitute_on_load`. If a factory is registered for
        // (repo, quant) AND the engine type matches (e.g.
        // `Arc<EngineHandle>` for Gemma4 production wiring), the
        // factory produces a real per-family hook tuple
        // `(kv_hook, bindable_hook)`. The registry's hook map is
        // already updated by `try_substitute_on_load`; the wrapper
        // also updates the spiller's `register_family` map so the
        // on-disk snapshot/restore dispatch lands on the real hook.
        //
        // If `try_substitute_on_load` returns None (no factory OR
        // factory rejects the engine type), the substitution is a
        // no-op and the existing C.1 stub registration remains in
        // the spiller + registry. Post-B-dense.2-follow-up
        // (commit 420ef94, gemma4_dense.rs:1373-1390): the
        // Gemma4DenseSpillFactory downcasts `Arc<Engine>` FIRST and
        // reads the cached `KvSpillDescriptor` from
        // `EngineInner.kv_spill_descriptor` (set in
        // `Engine::spawn` at engine.rs:1503-1530 for
        // `LoadedModel::Gemma`), so the auto-Arc<E> path SUCCEEDS
        // for Gemma 4 production loads. The Arc<EngineHandle>
        // fallback path is for B-dense.1 backwards-compat tests.
        let arc_engine: Arc<E> = Arc::new(engine);
        let dyn_view: Arc<dyn Any + Send + Sync> = Arc::clone(&arc_engine) as _;

        // 3a. Try substitution. The clone of dyn_view is consumed by
        //     try_substitute_on_load (it must take ownership of the
        //     Arc<dyn Any>). On Some(_), update the spiller's
        //     register_family table to keep registry + spiller in
        //     lock-step.
        //
        // P1-1 atomicity (adversarial review 2026-05-01 §P1-1):
        // `try_substitute_on_load` write-locks the registry's
        // internal `hooks` map, and `update_spiller_registration`
        // write-locks the spiller's internal `registrations` map —
        // two SEPARATE locks. Without an outer critical section a
        // concurrent reader (e.g. `pre_evict` from a tokio task)
        // could observe (registry=REAL, spiller=STUB) in the µs
        // window between the two write-locks. We hold
        // `substitute_lock` across BOTH operations so the two-map
        // update is observably atomic from any concurrent reader.
        // The lock is never held across the inner loader call
        // (above) or `bind_for` (below), so it does not serialize
        // the load itself or the C.1 stub-bind path.
        let dyn_view_for_substitute: Arc<dyn Any + Send + Sync> = Arc::clone(&dyn_view);
        {
            let _substitute_guard = self
                .substitute_lock
                .lock()
                .expect("LoaderWrapper::substitute_lock Mutex poisoned");
            if let Some(kv_hook) =
                self.registry
                    .try_substitute_on_load(&repo, quant, dyn_view_for_substitute)
            {
                self.update_spiller_registration(&repo, quant, kv_hook);
            }
        }

        // 3b. The C.1 bind_for flow always fires after the optional
        //     B-dense.2 substitution — for the auto-Arc<E> path, the
        //     stub's bind_engine is a silent no-op; for the explicit
        //     Arc<EngineHandle> path (which cmd_serve drives via a
        //     SEPARATE post-load bind, not this auto-call),
        //     try_substitute_on_load already wired the real spill
        //     and bind_for is redundant but harmless.
        self.registry.bind_for(&repo, quant, dyn_view);

        // 4. Reclaim the inner E. `Arc::try_unwrap` succeeds iff the
        //    only outstanding strong reference is `arc_engine` itself.
        //    The contract on `EngineBindable::bind_engine` requires
        //    hooks to drop the type-erased Arc before returning (they
        //    keep at most a downcast-derived inner Arc — e.g.
        //    `Arc<EngineHandle>` rather than the original
        //    `Arc<dyn Any>`).
        Arc::try_unwrap(arc_engine).map_err(|_| {
            anyhow::anyhow!(
                "LoaderWrapper: registry hook for (repo={repo}, quant={}) \
                 retained a clone of the type-erased engine Arc; \
                 this violates the EngineBindable contract",
                quant.as_str()
            )
        })
    }
}
