//! ADR-017 §C.1 — `KvPersistRegistry`: per-`(repo, quant)` table of
//! [`crate::serve::kv_persist::EngineBindable`] hooks.
//!
//! ## Why this exists (Chesterton's fence)
//!
//! Phase A.3's [`crate::serve::kv_persist::BlockPrefixCacheSpiller`]
//! holds a parallel registration table keyed on `(repo, quant)` for
//! [`crate::serve::kv_persist::KvCacheSpill`] hooks. The spiller's
//! `post_admit` trigger fires from inside `HotSwapManager::load_or_get`
//! AFTER the engine load succeeds but BEFORE the manager publishes the
//! Arc into its engines map (see `multi_model.rs:687-728` for the
//! [`crate::serve::multi_model::KvSpiller`] trait surface). At that
//! trigger site the engine ref is held only locally — it is NOT
//! threaded through to the per-family hook (the hook gets `repo +
//! quant` only, see `spiller.rs:398-477`). So a per-family hook that
//! needs to mutate engine-side state (e.g. Gemma 4 dense K/V buffers
//! living inside `MlxModelWeights`) must have its engine reference
//! ALREADY WIRED at the moment `post_admit` fires.
//!
//! `KvPersistRegistry` is the only natural seam: it carries one entry
//! per `(repo, quant)` registered at startup, and Phase C.1's
//! [`crate::serve::kv_persist::loader_wrapper::LoaderWrapper`] calls
//! `bind_for(...)` from inside the load path BEFORE the spiller's
//! `post_admit` runs — closing the gap without modifying the
//! `KvSpiller` trait surface (which is stable per the iter-212 ship
//! contract).
//!
//! ## What this registry does NOT do
//!
//! - It does NOT own the per-family `KvCacheSpill` hook. That stays
//!   inside `BlockPrefixCacheSpiller::registrations`. The registry
//!   here holds only an [`crate::serve::kv_persist::EngineBindable`]
//!   view on the same hook (or a stateless stub when no engine
//!   binding is needed).
//! - It does NOT enforce that `bind_for` precedes `post_admit`. The
//!   ordering is the caller's responsibility (in production, the
//!   `LoaderWrapper` enforces it; tests assert the order via mocks).
//! - It does NOT panic on type mismatch in the underlying
//!   `Arc<dyn Any>` downcast. The hook's `bind_engine` impl is
//!   responsible for downcast handling and silent no-op on mismatch
//!   (the registry itself never inspects the Any payload).
//!
//! ## Concurrency
//!
//! `RwLock` on the inner `HashMap` so concurrent `bind_for` /
//! `unbind_for` calls don't serialize against `register`. Production
//! `cmd_serve` registers all hooks at startup (write-locked once),
//! then handlers and the loader-wrapper read-lock for every load
//! event. The two trigger paths (load and evict) never contend on
//! the same key in practice — the manager's outer `RwLock` already
//! serializes load/evict into a write-lock — but the inner RwLock
//! makes the registry's behavior independent of that outer
//! contract.

use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use crate::serve::kv_persist::spiller::KvCacheSpill;
use crate::serve::kv_persist::EngineBindable;
use crate::serve::quant_select::QuantType;

/// Composite key for the per-family hook table. Mirrors the
/// `BlockPrefixCacheSpiller::FamilyKey` shape so the two registries
/// stay key-equivalent: an entry inserted into the spiller via
/// `register_family((repo, quant), hook)` should round-trip to the
/// same key shape `(repo, quant)` in this registry.
type FamilyKey = (String, &'static str);

/// Per-`(repo, quant)` factory for "lazy real-hook construction at
/// first load". Phase B-dense.2 adds this trait so a per-family hook
/// that needs the live engine to even be CONSTRUCTED (e.g.
/// [`crate::serve::kv_persist::families::gemma4_dense::Gemma4DenseSpill`]
/// — its shape config + dtype come from `MlxModelWeights`) can be
/// registered AS A FACTORY at startup, then materialized on first
/// load when the engine is finally available.
///
/// ## Why a factory not a direct hook
///
/// At `cmd_serve` startup the operator's GGUF has not yet been
/// loaded — `MlxModelWeights` does not exist. The C.1 stub
/// registration exists precisely so the spiller substrate has *some*
/// hook to dispatch into; B-dense.2 wires the real hook lazily on
/// the first load via this factory.
///
/// ## Substitution flow (atomic)
///
/// On first successful load for a `(repo, quant)` with a registered
/// factory, [`KvPersistRegistry::try_substitute_on_load`] invokes
/// `factory.try_construct(engine_dyn)` and atomically:
///
///   1. Updates the registry's `hooks` map (overwriting the prior
///      stub `EngineBindable`).
///   2. Returns the new `Arc<Mutex<dyn KvCacheSpill>>` so the caller
///      ([`crate::serve::kv_persist::loader_wrapper::LoaderWrapper`])
///      can also call `BlockPrefixCacheSpiller::register_family` —
///      keeping the two registration tables (registry + spiller) in
///      lock-step.
///
/// If `try_construct` returns `None` (engine type mismatch), no
/// substitution happens and the existing stub registration remains
/// the active hook for that `(repo, quant)`. The caller falls
/// through to the existing `bind_for` flow (which also no-ops on the
/// stub's mismatching downcast — see `StubGemma4Spill`'s
/// `EngineBindable` impl).
///
/// ## Send + Sync
///
/// Required because the registry's `factories` map lives behind an
/// `RwLock` accessed from concurrent load triggers (per the
/// `KvPersistRegistry` concurrency note in module docs).
pub trait FamilyHookFactory: Send + Sync {
    /// Try to construct a real per-family hook from the live engine.
    /// Returns `Some((kv_hook, bindable_hook))` on success — the
    /// caller substitutes BOTH simultaneously (spiller registration
    /// + registry registration). Returns `None` on engine type
    /// mismatch — the registry leaves the prior stub hook in place
    /// and the load proceeds with stub-Skipped semantics.
    ///
    /// ## Contract: no panic on type mismatch
    ///
    /// Implementations MUST use `Arc::downcast` (or equivalent
    /// non-panicking extraction) and return `None` on mismatch. A
    /// panic here would propagate up through `LoaderWrapper::load`
    /// and break the load path.
    ///
    /// ## Contract: no Arc retention
    ///
    /// Implementations MUST NOT keep a clone of `engine_dyn` itself.
    /// They may keep clones of the inner `Arc<...>` they downcast
    /// out of `engine_dyn` (e.g.
    /// `Arc<crate::serve::kv_persist::families::gemma4_dense::EngineHandle>`),
    /// but the type-erased outer Arc must drop at end of scope so
    /// the [`crate::serve::kv_persist::loader_wrapper::LoaderWrapper`]'s
    /// `Arc::try_unwrap` succeeds (mirrors the
    /// [`EngineBindable::bind_engine`] retention contract).
    fn try_construct(
        &self,
        engine_dyn: Arc<dyn Any + Send + Sync>,
    ) -> Option<(Arc<Mutex<dyn KvCacheSpill>>, Arc<dyn EngineBindable>)>;
}

/// Per-`(repo, quant)` registry of [`EngineBindable`] hooks. See
/// module docs for the design rationale.
///
/// `Default` via [`KvPersistRegistry::new`].
pub struct KvPersistRegistry {
    /// Inner map. `RwLock` for concurrent reads (per
    /// concurrency note in module docs).
    hooks: RwLock<HashMap<FamilyKey, Arc<dyn EngineBindable>>>,
    /// Per-`(repo, quant)` factories (Phase B-dense.2). Populated
    /// once at `cmd_serve` startup; `try_substitute_on_load`
    /// consumes a factory entry on first successful load to
    /// materialize the real hook. Factories are NOT removed after
    /// use — they remain for any subsequent re-load (HotSwap evict
    /// → readmit) so the materialization repeats with the fresh
    /// engine.
    factories: RwLock<HashMap<FamilyKey, Arc<dyn FamilyHookFactory>>>,
}

impl Default for KvPersistRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl KvPersistRegistry {
    /// Construct an empty registry. Production `cmd_serve` builds one
    /// per `HotSwapManager` instance; tests build per-test instances.
    pub fn new() -> Self {
        Self {
            hooks: RwLock::new(HashMap::new()),
            factories: RwLock::new(HashMap::new()),
        }
    }

    /// Register an [`EngineBindable`] hook for `(repo, quant)`.
    ///
    /// Re-registering the same key OVERWRITES the prior hook (matches
    /// `BlockPrefixCacheSpiller::register_family` semantics — the
    /// freshest registration wins). Idempotent enough that an
    /// operator running `cmd_serve` twice in a row doesn't accumulate
    /// stale hooks.
    pub fn register(&self, repo: String, quant: QuantType, hook: Arc<dyn EngineBindable>) {
        let mut g = self
            .hooks
            .write()
            .expect("KvPersistRegistry::hooks RwLock poisoned");
        g.insert((repo, quant.as_str()), hook);
    }

    /// Remove the registration for `(repo, quant)`. Returns `true` if
    /// a hook was removed, `false` if no hook was registered. Used by
    /// the manager when a model is permanently removed from the loaded
    /// pool (e.g. `cmd_cache clear --model`). Mirror of
    /// `BlockPrefixCacheSpiller::unregister_family`.
    pub fn unregister(&self, repo: &str, quant: QuantType) -> bool {
        let mut g = self
            .hooks
            .write()
            .expect("KvPersistRegistry::hooks RwLock poisoned");
        let key = (repo.to_string(), quant.as_str());
        g.remove(&key).is_some()
    }

    /// Number of currently-registered hooks. Used by tests + the
    /// `/v1/models` extension fields to surface "how many families
    /// have an engine-binding hook wired".
    pub fn registered_count(&self) -> usize {
        self.hooks
            .read()
            .expect("KvPersistRegistry::hooks RwLock poisoned")
            .len()
    }

    /// Bind a live engine reference to the hook registered for
    /// `(repo, quant)`. Calls
    /// [`EngineBindable::bind_engine`] on the hook with the
    /// type-erased `engine_dyn`. The hook is responsible for
    /// downcasting the `Arc<dyn Any>` to its expected concrete type
    /// and silently no-opping on type mismatch.
    ///
    /// No-op (returns without action) when no hook is registered for
    /// `(repo, quant)`. The C.1 contract is "best-effort": a
    /// missing registration is not an error — an operator may run
    /// `cmd_serve --kv-persist` against a family with no registered
    /// hook (e.g. early Phase B before `B-hybrid.1` lands), in which
    /// case the pool falls through to the spiller's own `Skipped`
    /// short-circuit at `post_admit` time.
    pub fn bind_for(&self, repo: &str, quant: QuantType, engine_dyn: Arc<dyn Any + Send + Sync>) {
        let g = self
            .hooks
            .read()
            .expect("KvPersistRegistry::hooks RwLock poisoned");
        let key = (repo.to_string(), quant.as_str());
        if let Some(hook) = g.get(&key) {
            hook.bind_engine(engine_dyn);
        }
    }

    /// Drop the live engine reference for `(repo, quant)`. Calls
    /// [`EngineBindable::unbind_engine`] on the registered hook.
    /// No-op when no hook is registered. Symmetric counterpart to
    /// [`Self::bind_for`].
    pub fn unbind_for(&self, repo: &str, quant: QuantType) {
        let g = self
            .hooks
            .read()
            .expect("KvPersistRegistry::hooks RwLock poisoned");
        let key = (repo.to_string(), quant.as_str());
        if let Some(hook) = g.get(&key) {
            hook.unbind_engine();
        }
    }

    /// Register a [`FamilyHookFactory`] for `(repo, quant)`. Phase
    /// B-dense.2's lazy real-hook construction seam.
    ///
    /// Re-registering the same key OVERWRITES the prior factory
    /// (matches `register` semantics — freshest wins). Idempotent.
    ///
    /// The factory remains registered after a substitution succeeds:
    /// a subsequent evict + readmit cycle re-materializes the hook
    /// against the freshly-loaded engine. This mirrors how
    /// `register_family` on the spiller is "one entry per
    /// `(repo, quant)` for the lifetime of the loaded model".
    pub fn register_factory(
        &self,
        repo: String,
        quant: QuantType,
        factory: Arc<dyn FamilyHookFactory>,
    ) {
        let mut g = self
            .factories
            .write()
            .expect("KvPersistRegistry::factories RwLock poisoned");
        g.insert((repo, quant.as_str()), factory);
    }

    /// Number of currently-registered factories. Symmetric to
    /// [`Self::registered_count`] for hooks. Used by tests to
    /// verify factory wiring without leaking the `Arc<dyn FamilyHookFactory>`.
    pub fn factory_count(&self) -> usize {
        self.factories
            .read()
            .expect("KvPersistRegistry::factories RwLock poisoned")
            .len()
    }

    /// Test / diagnostic accessor: returns `true` iff a factory is
    /// registered for `(repo, quant)`.
    pub fn contains_factory(&self, repo: &str, quant: QuantType) -> bool {
        let g = self
            .factories
            .read()
            .expect("KvPersistRegistry::factories RwLock poisoned");
        let key = (repo.to_string(), quant.as_str());
        g.contains_key(&key)
    }

    /// Phase B-dense.2 — try to substitute the registered stub hook
    /// for a real per-family hook by invoking the registered factory
    /// (if any) with the live `engine_dyn`. Returns the new
    /// `Arc<Mutex<dyn KvCacheSpill>>` so the caller (the
    /// `LoaderWrapper`) can also update the spiller's registration
    /// table — keeping registry + spiller in lock-step.
    ///
    /// Returns `None` when:
    ///   * no factory is registered for `(repo, quant)`, OR
    ///   * the factory's `try_construct` returned `None` (engine
    ///     type mismatch — e.g. a non-Gemma 4 family loaded against
    ///     a Gemma 4 factory).
    ///
    /// On `Some(_)`, the registry's `hooks` map is OVERWRITTEN
    /// atomically with the factory-produced `Arc<dyn EngineBindable>`.
    /// Subsequent `bind_for` calls hit the new hook directly.
    ///
    /// Lock discipline: write-locks `hooks` only when substitution
    /// succeeds; `factories` is read-only on this path so concurrent
    /// load triggers don't serialize against each other.
    pub fn try_substitute_on_load(
        &self,
        repo: &str,
        quant: QuantType,
        engine_dyn: Arc<dyn Any + Send + Sync>,
    ) -> Option<Arc<Mutex<dyn KvCacheSpill>>> {
        let key = (repo.to_string(), quant.as_str());
        // 1. Look up the factory under a read lock; clone the Arc
        //    out so we don't hold the lock across `try_construct`
        //    (which may run for non-trivial time as it inspects the
        //    type-erased engine).
        let factory = {
            let g = self
                .factories
                .read()
                .expect("KvPersistRegistry::factories RwLock poisoned");
            g.get(&key).cloned()
        };
        let factory = factory?;
        // 2. Invoke the factory. `None` = type mismatch ⇒ leave the
        //    existing stub registration in place.
        let (kv_hook, bindable_hook) = factory.try_construct(engine_dyn)?;
        // 3. Substitute the registry's hook entry atomically.
        {
            let mut g = self
                .hooks
                .write()
                .expect("KvPersistRegistry::hooks RwLock poisoned");
            g.insert(key, bindable_hook);
        }
        Some(kv_hook)
    }

    /// Test / diagnostic accessor: returns `true` iff a hook is
    /// registered for `(repo, quant)`. Avoids leaking the
    /// `Arc<dyn EngineBindable>` from the read path.
    pub fn contains(&self, repo: &str, quant: QuantType) -> bool {
        let g = self
            .hooks
            .read()
            .expect("KvPersistRegistry::hooks RwLock poisoned");
        let key = (repo.to_string(), quant.as_str());
        g.contains_key(&key)
    }
}
