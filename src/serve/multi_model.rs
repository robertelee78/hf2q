//! Multi-model in-memory pool for ADR-005 Phase 4 hot-swap (iter-206 W74).
//!
//! This module is the **pure data primitive** that Phase 4's hot-swap
//! orchestrator (iter-208) and AppState integration (iter-209) compose
//! against.  It contains *no* engine load, *no* GPU code, *no* `AppState`
//! wiring — those live downstream.  The pattern mirrors iter-201
//! `serve::quant_select`: a synthetic-fixture-tested data structure that
//! later iters glue into the live serve path.
//!
//! # What this module does
//!
//! - Tracks N currently-loaded model handles (handle metadata only).
//! - Enforces two simultaneous bounds:
//!   1. **Capacity:** at most `capacity_models` distinct repos resident.
//!   2. **Memory budget:** sum of `bytes_resident` across the pool must
//!      stay `<= memory_budget_bytes`.
//! - LRU eviction order: when an `insert` would breach either bound, the
//!   pool drops the least-recently-used handle(s) until both bounds hold.
//! - `touch(repo)` promotes an existing entry to MRU without changing
//!   resident bytes — used by handler entry points before they read
//!   from the engine.
//! - `from_hardware(&HardwareProfile, n)` adapter applies the spec'd
//!   80% of total unified memory ceiling (line 929 of ADR-005).
//!
//! # What this module does NOT do
//!
//! - Hold the actual `Engine` (or any `mlx_native` buffers) — `LoadedHandle`
//!   is a pure descriptor.  iter-208's `HotSwapManager` will own
//!   `Arc<Engine>` and use this pool for the eviction-policy decision
//!   only.
//! - Reach the disk or GGUF reader — entry construction is by-value;
//!   the orchestrator builds handles after the engine load succeeds.
//! - Touch `AppState`, `cmd_serve`, or any handler — wiring is iter-209.
//! - Mutate the on-disk cache manifest — `cache::touch(repo)` is the
//!   parallel on-disk LRU stamp; the in-memory pool's LRU is
//!   independent (different lifetime, different policy).
//!
//! # Eviction algorithm
//!
//! `insert(handle)` runs in two passes:
//!
//! 1. **Capacity pass:** if `len() == capacity_models` and `repo` is not
//!    already in the pool, evict the LRU entry once.
//! 2. **Budget pass:** while `total_resident_bytes + handle.bytes >
//!    memory_budget_bytes`, evict the LRU entry.  Stop when either
//!    the bound is satisfied or the pool is empty.  If the pool is
//!    empty and `handle.bytes > memory_budget_bytes`, the insert is
//!    refused with `PoolError::OversizedHandle`.
//!
//! Re-inserting an already-present `repo_id` is treated as an in-place
//! update: the existing handle's `bytes_resident` and `loaded_at`
//! refresh and the entry is promoted to MRU; no eviction runs unless
//! the new bytes push the total over budget (in which case OTHER
//! entries are evicted, not the re-inserted one — that would be a
//! self-eviction defect; the re-insert intent is "this model just
//! re-loaded with different bytes / weights").
//!
//! # Why a hand-rolled LRU and not a crate
//!
//! `Cargo.toml` is fenced this session (ADR-014 P7 actively bumping
//! deps), so adding `indexmap` or `lru` is not allowed.  The stdlib
//! `HashMap<String, LoadedHandle>` plus `Vec<String>` order list
//! delivers identical semantics for `N <= 8` (Phase 4 default N=3,
//! configurable) at O(N) per op — fine for a pool of ~3 entries
//! where every op is a request-rate event.
//!
//! # Tests
//!
//! Synthetic-fixture unit tests cover:
//!
//! - empty pool + capacity-1 overflow
//! - capacity-3 LRU eviction order
//! - memory-budget eviction without capacity overflow
//! - combined eviction (capacity + budget in the same `insert`)
//! - `touch` promotes MRU; `get` is read-only (does NOT touch)
//! - `remove` returns the dropped handle + updates `total_resident_bytes`
//! - idempotent insert (same `repo_id`) updates bytes + promotes
//! - zero-budget refuses any non-zero handle
//! - oversized single handle refuses (handle.bytes > budget)
//! - `from_hardware` produces the 80% ceiling
//! - `len`, `is_empty`, `iter` semantics
//!
//! # ADR-005 Phase 4 lineage
//!
//! - Lines 928–936: narrative spec.
//! - AC 5357 (line 5357): "Cached pool holds up to 3 loaded models with
//!   LRU eviction bounded by 80% of system unified memory (configurable)".
//!   This module is the foundation primitive that AC closes against.
//! - Plan: line 5354 (Phase 4 audit + iter-by-iter plan, iter 206 row).

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::SystemTime;

use crate::core::hardware::HardwareProfile;

/// Configuration consumed by [`crate::serve::load_engine`] (and by extension
/// the [`ModelLoader`] trait that the [`HotSwapManager`] dispatches against).
///
/// Mirrors the per-load fields previously inlined in `cmd_serve`'s
/// model-load block (`src/serve/mod.rs`, pre-iter-208 lines 1107–1167):
/// the optional sidecar paths the operator supplied via `--tokenizer` /
/// `--config`, the FIFO queue capacity used by `Engine::spawn`, and a
/// `warmup_synchronously` knob that preserves the iter-103 ordering
/// (chat-warmup BEFORE any other Metal device activity).
///
/// Held by-value because every field is small and the loader closure runs
/// once per load (no hot-path concern with cloning).  The `PathBuf` fields
/// are `Option<_>` because `--tokenizer` / `--config` default to a
/// next-to-the-GGUF lookup performed inside `LoadedModel::load`.
#[derive(Clone, Default)]
pub struct EngineConfig {
    /// Local C2 preflight only. Never an ordinary pool quant or a serving route.
    pub experimental_qwen4_ple: Option<crate::inference::models::qwen4exp::ple::Placement>,
    /// Stable operator-facing path for a model opened through a retained
    /// descriptor such as `/dev/fd/N`. The loader uses the descriptor for
    /// bytes while load telemetry continues to name this logical path.
    pub operator_model_path: Option<PathBuf>,
    /// Optional explicit `tokenizer.json` path for families that consume a
    /// sidecar. Qwen3.5/Qwen3.6 deliberately ignore it and build from the
    /// GGUF-embedded tokenizer metadata.
    pub tokenizer_path: Option<PathBuf>,
    /// Optional explicit `config.json` path.  `None` ⇒ auto-resolve via
    /// `find_config`.
    pub config_path: Option<PathBuf>,
    /// FIFO queue capacity passed to `Engine::spawn`.  Bounded backpressure
    /// surface (Decision #19): when full, handlers see `queue_full` and
    /// map to 429 + Retry-After.
    pub queue_capacity: usize,
    /// ADR-053: the operator's GLP reference (local file, `owner/repo`,
    /// Hub file URL, or `auto`). It is server-wide steering policy: every
    /// model this server loads resolves it against that exact model inside
    /// [`crate::serve::load_engine`], and a model that cannot bind it fails to
    /// load. It is never resolved only for the startup model.
    pub glp_reference: Option<PathBuf>,
    /// ADR-053: steering dose override, applied with `glp_reference`.
    pub glp_alpha: Option<f32>,
    /// ADR-059: optional KV-cache graft artifact path (loaded at
    /// model-load; explicit file only, no discovery).
    pub kv_graft_path: Option<PathBuf>,
    /// The projector for this one model, when its family loader reads it
    /// (DeepSeek-V4.1). Other families load theirs beside it.
    pub mmproj_path: Option<crate::serve::api::engine_deepseek41::ProjectorPath>,
    /// When `true`, run `Engine::warmup()` on a temporary tokio runtime
    /// before returning.  The hot-swap orchestrator and the existing
    /// `cmd_serve` startup both pass `true` so the returned engine is
    /// fully primed; tests using a `MockLoader` can pass `false`.
    pub warmup_synchronously: bool,
    /// ADR-017 Phase E.a iter-2 — optional handle to the AppState-owned
    /// `KvSpillCounters` (upcast to `Arc<dyn KvCacheMetricsSink>`) so
    /// the engine worker thread's per-request LCP probe bumps the same
    /// Arc the `/metrics` handler reads.  Set by `cmd_serve` from
    /// `state.kv_spill_counters`. `None` for tests / standalone engine
    /// constructions; the LCP probe becomes a no-op there.
    pub kv_metrics_sink:
        Option<std::sync::Arc<dyn crate::serve::kv_persist::metrics::KvCacheMetricsSink>>,
    /// ADR-020 AC#5 Iter D — optional path to a DWQ-trained mlx-affine
    /// safetensors overlay.  When `Some`, applied after GGUF load via
    /// `MlxModelWeights::apply_dwq_overlay` (dense families only;
    /// qwen35moe MoE-expert tensors skipped pending Iter C2).  Set by
    /// `cmd_serve` from `args.dwq_overlay`.
    pub dwq_overlay_path: Option<PathBuf>,

    /// ADR-040 Phase C iter-4 (C4) — scheduler-policy selection for the
    /// engine spawned from this config.
    ///
    /// `EngineMode::SerialFifo` (the [`Default`] impl) preserves the
    /// ADR-005 Decision #2 + #19 contract byte-for-byte per ADR-040
    /// §3.6. When `cmd_serve` resolves `--scheduler inflight-batched` (or
    /// the matching setup config), this becomes
    /// `EngineMode::SlotAware { max_slots: N }` and `load_engine` calls
    /// [`Engine::spawn_with_mode`] instead of [`Engine::spawn`]. The
    /// downstream `Engine::spawn_with_mode` provisions the family-specific
    /// full-context slot cache and fails startup rather than falling back if
    /// that family cannot honor the requested mode.
    pub engine_mode: crate::serve::api::engine::EngineMode,
    /// The slot count was typed for this run with `--max-slots`. A saved or
    /// built-in one is a preference, and a model may run fewer.
    pub max_slots_from_cli: bool,
    /// Optional operator-requested per-slot context cap. `None` means resolve
    /// each loaded model to the maximum declared in that model's GGUF.
    pub requested_context: Option<crate::serve::operator_settings::RequestedContext>,
    /// Aggregate physical KV-cache budget for SlotAware full-context slots.
    /// Logical context capacity is independent of this value. `None`/zero
    /// preserves the unbounded legacy behavior.
    pub kv_cache_budget_bytes: Option<u64>,
    /// Typed persistent-KV root selected by `serve --kv-persist`. Keeping it
    /// in the engine configuration makes model swaps use the same exact path
    /// as the generic block store instead of rereading process environment.
    pub kv_persist_dir: Option<PathBuf>,
    /// On-disk persistent-KV ceiling. Zero preserves unlimited behavior.
    pub kv_persist_budget_bytes: u64,
    /// In-memory LCP resume registry byte budget, resolved once at server
    /// start so every model load (including swaps) uses the same value.
    pub lcp_resume_budget: crate::serve::kv_persist::lcp_registry::LcpResumeBudget,
    /// #727: host byte budget for Qwen and Gemma SlotAware conversations spilled when
    /// another request reclaims their slot. `None` keeps the loaded model's
    /// built-in default; `Some(0)` disables spilling.
    pub slot_spill_budget_bytes: Option<u64>,
}

impl std::fmt::Debug for EngineConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineConfig")
            .field("operator_model_path", &self.operator_model_path)
            .field("tokenizer_path", &self.tokenizer_path)
            .field("config_path", &self.config_path)
            .field("queue_capacity", &self.queue_capacity)
            .field("warmup_synchronously", &self.warmup_synchronously)
            .field("kv_metrics_sink_present", &self.kv_metrics_sink.is_some())
            .field("dwq_overlay_path", &self.dwq_overlay_path)
            // ADR-040 Phase C iter-4 (C4) — surface the parsed
            // scheduler-policy selection so operator log greps + test
            // assertions see what mode the engine spawn will request.
            .field("engine_mode", &self.engine_mode)
            .field("requested_context", &self.requested_context)
            .field("max_slots_from_cli", &self.max_slots_from_cli)
            .field("kv_cache_budget_bytes", &self.kv_cache_budget_bytes)
            .field("kv_persist_dir", &self.kv_persist_dir)
            .field("kv_persist_budget_bytes", &self.kv_persist_budget_bytes)
            .field("lcp_resume_budget", &self.lcp_resume_budget)
            .field("slot_spill_budget_bytes", &self.slot_spill_budget_bytes)
            .finish()
    }
}

/// Path-free identity of the configuration that produced one engine
/// generation. This is safe to expose through the local runtime endpoint and
/// lets model-swap receipts prove that a reloaded artifact retained its
/// process-wide scheduler/KV policy and its model-specific sidecar contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfigIdentity {
    pub queue_capacity: usize,
    pub warmup_synchronously: bool,
    pub kv_metrics_sink: bool,
    pub engine_mode: crate::serve::api::engine::EngineMode,
    pub requested_context_tokens: Option<u32>,
    pub kv_cache_budget_bytes: Option<u64>,
    pub kv_persist_enabled: bool,
    pub kv_persist_budget_bytes: u64,
    pub lcp_resume_budget_bytes: u64,
    pub slot_spill_budget_bytes: Option<u64>,
    pub explicit_tokenizer: bool,
    pub explicit_config: bool,
    pub dwq_overlay: bool,
    /// Steering is part of the loaded engine configuration, independently
    /// of request grammars. Store float bits to retain an exact Eq identity.
    pub glp_active: bool,
    pub glp_alpha_bits: Option<u32>,
    /// ADR-059: a bound graft changes what the engine's cache bytes mean;
    /// grafted and ungrafted engines are different configurations.
    pub kv_graft_active: bool,
}

impl Default for EngineConfigIdentity {
    fn default() -> Self {
        Self::from(&EngineConfig::default())
    }
}

impl From<&EngineConfig> for EngineConfigIdentity {
    fn from(config: &EngineConfig) -> Self {
        Self {
            queue_capacity: config.queue_capacity,
            warmup_synchronously: config.warmup_synchronously,
            kv_metrics_sink: config.kv_metrics_sink.is_some(),
            engine_mode: config.engine_mode,
            requested_context_tokens: config.requested_context.map(|request| request.tokens),
            kv_cache_budget_bytes: config.kv_cache_budget_bytes,
            kv_persist_enabled: config.kv_persist_dir.is_some(),
            kv_persist_budget_bytes: config.kv_persist_budget_bytes,
            lcp_resume_budget_bytes: config.lcp_resume_budget.bytes(),
            slot_spill_budget_bytes: config.slot_spill_budget_bytes,
            explicit_tokenizer: config.tokenizer_path.is_some(),
            explicit_config: config.config_path.is_some(),
            dwq_overlay: config.dwq_overlay_path.is_some(),
            glp_active: config.glp_reference.is_some(),
            glp_alpha_bits: config.glp_alpha.map(f32::to_bits),
            kv_graft_active: config.kv_graft_path.is_some(),
        }
    }
}

/// Default pool capacity per ADR-005 Phase 4 narrative (line 929).
/// Configurable via [`LoadedPool::with_capacity_and_budget`].
pub const DEFAULT_POOL_CAPACITY: usize = 3;

/// Default memory budget fraction of total unified memory per
/// ADR-005 Phase 4 narrative (line 929: "memory ceiling of **80% of
/// system unified memory**").  Used by [`LoadedPool::from_hardware`].
pub const DEFAULT_MEMORY_BUDGET_FRACTION: f64 = 0.80;

/// Descriptor for one currently-loaded model handle.
///
/// Pure metadata — does NOT hold the actual `Engine` or any GPU
/// buffers.  The hot-swap orchestrator (iter-208) maintains a
/// parallel `HashMap<String, Arc<Engine>>` keyed by `repo_id` and
/// uses this pool's eviction decisions to drop entries from that map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedHandle {
    /// HuggingFace repo id (`org/repo`), the canonical pool key.
    pub repo_id: String,
    /// Quantization the loaded weights were materialized at.
    /// Carried for observability + `/v1/models` extension fields.
    pub quant: String,
    /// Wall-clock when the handle was loaded.  Used for diagnostics
    /// (e.g. `Server-Timing: model_load=NNNms` headers); does NOT
    /// drive eviction — eviction reads the pool's internal MRU
    /// order list, which is updated on every `insert` and `touch`.
    pub loaded_at: SystemTime,
    /// On-GPU resident-bytes attributed to this handle.  Sum of all
    /// model weights + KV cache region + any pinned scratch.  The
    /// pool sums these to enforce `memory_budget_bytes`.
    pub bytes_resident: u64,
}

impl LoadedHandle {
    /// Construct a handle with `loaded_at = SystemTime::now()`.
    /// Tests use this; the orchestrator sets `loaded_at` from the
    /// engine-load completion timestamp.
    pub fn new(repo_id: impl Into<String>, quant: impl Into<String>, bytes_resident: u64) -> Self {
        Self {
            repo_id: repo_id.into(),
            quant: quant.into(),
            loaded_at: SystemTime::now(),
            bytes_resident,
        }
    }
}

/// Errors the pool can return from `insert`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolError {
    /// `handle.bytes_resident > memory_budget_bytes`: the pool can
    /// never accommodate this handle even when empty.  Caller must
    /// reject the load attempt with a clear operator-facing message.
    OversizedHandle {
        repo_id: String,
        handle_bytes: u64,
        budget_bytes: u64,
    },
    /// `capacity_models == 0`: the pool was constructed disabled.
    /// Caller is expected to refuse the insert with a config-error
    /// message; this exists so a misconfigured deployment fails
    /// loudly rather than silently dropping every load.
    ZeroCapacity,
}

impl std::fmt::Display for PoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OversizedHandle {
                repo_id: _,
                handle_bytes,
                budget_bytes,
            } => write!(
                f,
                "the model needs {:.1} GB for its weights and hf2q may use {:.1} GB on this machine; \
                 choose a smaller quantization, or raise HF2Q_POOL_BUDGET_BYTES if you set it",
                *handle_bytes as f64 / 1e9,
                *budget_bytes as f64 / 1e9,
            ),
            Self::ZeroCapacity => write!(
                f,
                "multi-model pool is configured with capacity_models = 0; refusing \
                 every load.  Either raise capacity (default 3) or remove the pool \
                 entirely from the deployment config."
            ),
        }
    }
}

impl std::error::Error for PoolError {}

/// Bounded in-memory LRU pool of [`LoadedHandle`] descriptors.
///
/// See module docs for the eviction algorithm and what this type does
/// (and explicitly does NOT) do.
#[derive(Debug, Clone)]
pub struct LoadedPool {
    /// Maximum number of distinct repos resident.  See module docs.
    capacity_models: usize,
    /// Maximum sum of `bytes_resident` across the pool.  See module docs.
    memory_budget_bytes: u64,
    /// Largest model admitted on its own. This is the budget when the user set
    /// one; the default budget only limits what is kept side by side.
    sole_model_bytes: u64,
    /// Repo → handle lookup.  O(1) reads.
    entries: HashMap<String, LoadedHandle>,
    /// LRU ordering.  Index 0 is the LRU; the last index is the MRU.
    /// `lru_order.len() == entries.len()` is an invariant.
    lru_order: Vec<String>,
    /// Cumulative `bytes_resident` across `entries`.  Maintained
    /// incrementally so capacity checks are O(1).
    total_resident_bytes: u64,
    /// Monotonic mutation revision used to bind diagnostic admission
    /// confirmations to the exact LRU/budget state they displayed.
    revision: u64,
}

/// Operator-visible result of the pool's pure admission calculation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmissionOutcome {
    Resident,
    FitsAlongside {
        projected_bytes: u64,
    },
    WouldEvict {
        victims: Vec<LoadedHandle>,
        projected_bytes: u64,
    },
    Impossible {
        reason: PoolError,
    },
}

/// Pure admission receipt. The private post-state is consumed by
/// [`LoadedPool::insert`], keeping planning and execution on one algorithm.
#[derive(Debug, Clone)]
pub struct AdmissionPlan {
    pub revision: u64,
    pub outcome: AdmissionOutcome,
    next_pool: Option<LoadedPool>,
    evicted: Vec<LoadedHandle>,
}

impl LoadedPool {
    /// Construct a pool with explicit capacity and memory budget.
    /// `capacity_models == 0` produces a pool that refuses every
    /// insert with [`PoolError::ZeroCapacity`] — the constructor
    /// allows it so misconfigured deployments fail at insert-time
    /// rather than at construct-time (where the error has less
    /// context).
    pub fn with_capacity_and_budget(capacity_models: usize, memory_budget_bytes: u64) -> Self {
        Self {
            capacity_models,
            memory_budget_bytes,
            sole_model_bytes: memory_budget_bytes,
            entries: HashMap::with_capacity(capacity_models.max(1)),
            lru_order: Vec::with_capacity(capacity_models.max(1)),
            total_resident_bytes: 0,
            revision: 0,
        }
    }

    /// Construct a pool with [`DEFAULT_POOL_CAPACITY`] and the
    /// 80%-of-total-unified-memory budget per ADR-005 line 929.
    ///
    /// Reads `HardwareProfile::total_memory_bytes` (the pool reserves
    /// against the *physical* unified memory, not the
    /// available-now-bytes — an in-flight model that hasn't released
    /// memory yet should still be allowed to fit, the pool's own
    /// accounting determines that).
    pub fn from_hardware(hw: &HardwareProfile) -> Self {
        let total = hw.total_memory_bytes;
        let mut pool =
            Self::with_capacity_and_budget(DEFAULT_POOL_CAPACITY, Self::configured_budget(total));
        if Self::user_budget().is_none() {
            // The loader checks the exact need against the host.
            pool.sole_model_bytes = pool.memory_budget_bytes.max(total - total / 16);
        }
        pool
    }

    /// `HF2Q_POOL_BUDGET_BYTES`, if the user set it. It limits the weights of
    /// all loaded models; KV caches, prompt scratch and the 2 GiB runtime
    /// reserve come on top.
    pub(crate) fn user_budget() -> Option<u64> {
        std::env::var("HF2Q_POOL_BUDGET_BYTES").ok()?.parse().ok()
    }

    pub(super) fn configured_budget(physical_bytes: u64) -> u64 {
        // ADR-017 Closure iter-8 (2026-05-05): operator can override the
        // hardware-derived budget via `HF2Q_POOL_BUDGET_BYTES` (raw bytes
        // as a u64). Used by the stress smoke + production deployments
        // that want a tighter cap than the default 80%-of-RAM.
        //
        // Why this exists: on RAM-rich hardware (e.g., 128 GB M5 Max)
        // the default 80% budget = ~102 GB easily fits 4-5 16-GB models
        // simultaneously. The LRU-evict path never fires under the
        // stress-loop's swap-cycle workload, so KV-persist's
        // `pre_evict` + `drop_family` paths are never exercised. With
        // a 20 GB budget, every other model load forces eviction →
        // exercises the spill+restore lifecycle for real leak
        // detection. Iter-7 stress smoke surfaced this gap as a
        // false-positive RSS-leak reading (60 GB of accumulated
        // models, no real leak).
        //
        // Env unset: identical to pre-iter-8 behavior (80% of RAM at
        // DEFAULT_POOL_CAPACITY model slots). Env set but unparseable:
        // logged as a warning and falls through to the default —
        // never panics on a malformed env, so misconfigured operators
        // don't lose their server.
        if let Ok(s) = std::env::var("HF2Q_POOL_BUDGET_BYTES") {
            if let Ok(n) = s.parse::<u64>() {
                return n;
            } else {
                eprintln!(
                    "[ADR-017 iter-8] HF2Q_POOL_BUDGET_BYTES={s:?} did not \
                     parse as u64; falling through to hardware-derived budget"
                );
            }
        }
        Self::fraction_budget(physical_bytes, DEFAULT_MEMORY_BUDGET_FRACTION)
    }

    /// Same as [`Self::from_hardware`] with explicit capacity and
    /// fraction overrides.  `fraction` outside `(0.0, 1.0]` is clamped
    /// to that range — passing 1.5 yields full physical memory; passing
    /// 0.0 yields a zero-budget pool that refuses everything (matches
    /// `from_hardware_with(_, 0, _)` semantically).
    pub fn from_hardware_with(hw: &HardwareProfile, capacity_models: usize, fraction: f64) -> Self {
        Self::with_capacity_and_budget(
            capacity_models,
            Self::fraction_budget(hw.total_memory_bytes, fraction),
        )
    }

    fn fraction_budget(physical_bytes: u64, fraction: f64) -> u64 {
        let f = fraction.clamp(0.0, 1.0);
        // f64 → u64 with floor; never panics for finite f.
        ((physical_bytes as f64) * f).floor() as u64
    }

    /// Capacity (number of distinct loaded models permitted).
    pub fn capacity_models(&self) -> usize {
        self.capacity_models
    }

    /// Memory budget in bytes.
    pub fn memory_budget_bytes(&self) -> u64 {
        self.memory_budget_bytes
    }

    /// Cumulative resident bytes across loaded handles.
    pub fn total_resident_bytes(&self) -> u64 {
        self.total_resident_bytes
    }

    /// Monotonic revision of admission-relevant state (membership, bytes,
    /// and LRU order). Read-only diagnostics do not change it.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Number of currently-resident handles.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// `true` if the pool has zero resident handles.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Read-only borrow of a handle by `repo_id`.  Does NOT touch the
    /// LRU order — call [`Self::touch`] explicitly if the caller is
    /// servicing a request and wants to promote.  Separating get
    /// from touch lets diagnostic / metrics endpoints peek without
    /// poisoning the eviction policy.
    pub fn get(&self, repo_id: &str) -> Option<&LoadedHandle> {
        self.entries.get(repo_id)
    }

    /// Promote `repo_id` to MRU.  Returns `true` if the entry existed
    /// and was promoted; `false` if it wasn't in the pool (no-op).
    pub fn touch(&mut self, repo_id: &str) -> bool {
        if !self.entries.contains_key(repo_id) {
            return false;
        }
        // Move the entry to the back of `lru_order` (MRU end).
        if let Some(pos) = self.lru_order.iter().position(|r| r == repo_id) {
            if pos + 1 != self.lru_order.len() {
                let key = self.lru_order.remove(pos);
                self.lru_order.push(key);
                self.revision = self.revision.saturating_add(1);
            }
        }
        true
    }

    /// Iterate handles in LRU → MRU order (pool internals' canonical
    /// order).  Useful for `/v1/models` listing and pool diagnostics.
    pub fn iter(&self) -> impl Iterator<Item = &LoadedHandle> {
        self.lru_order
            .iter()
            .filter_map(move |k| self.entries.get(k))
    }

    /// Drop a handle by `repo_id`.  Returns the dropped handle if
    /// present, `None` otherwise.  Updates `total_resident_bytes`.
    /// Does NOT free GPU buffers — that's the orchestrator's
    /// responsibility (drop the parallel `Arc<Engine>`).
    pub fn remove(&mut self, repo_id: &str) -> Option<LoadedHandle> {
        let handle = self.entries.remove(repo_id)?;
        if let Some(pos) = self.lru_order.iter().position(|r| r == repo_id) {
            self.lru_order.remove(pos);
        }
        self.total_resident_bytes = self
            .total_resident_bytes
            .saturating_sub(handle.bytes_resident);
        self.revision = self.revision.saturating_add(1);
        Some(handle)
    }

    /// Calculate admission without mutating membership, bytes, LRU order,
    /// or revision. The returned private post-state is the exact state that
    /// [`Self::insert`] commits, preventing prediction/execution drift.
    pub fn admission_plan(&self, handle: &LoadedHandle) -> AdmissionPlan {
        let was_resident = self.entries.contains_key(&handle.repo_id);
        let mut next_pool = self.clone();
        match next_pool.insert_unplanned(handle.clone()) {
            Ok(evicted) => {
                next_pool.revision = self.revision.saturating_add(1);
                let projected_bytes = next_pool.total_resident_bytes;
                let outcome = if was_resident {
                    AdmissionOutcome::Resident
                } else if evicted.is_empty() {
                    AdmissionOutcome::FitsAlongside { projected_bytes }
                } else {
                    AdmissionOutcome::WouldEvict {
                        victims: evicted.clone(),
                        projected_bytes,
                    }
                };
                AdmissionPlan {
                    revision: self.revision,
                    outcome,
                    next_pool: Some(next_pool),
                    evicted,
                }
            }
            Err(reason) => AdmissionPlan {
                revision: self.revision,
                outcome: AdmissionOutcome::Impossible {
                    reason: reason.clone(),
                },
                next_pool: None,
                evicted: Vec::new(),
            },
        }
    }

    /// Insert a handle into the pool, evicting LRU entries as needed.
    ///
    /// Returns the list of evicted handles (LRU-first order — the
    /// first element is the oldest evictee).  An empty `Vec` means
    /// no eviction was needed.
    ///
    /// Re-inserting an existing `repo_id` updates the handle's
    /// `bytes_resident` + `loaded_at` and promotes the entry to MRU.
    /// In that case the `total_resident_bytes` delta may still drive
    /// budget eviction of *other* entries — but the re-inserted
    /// handle itself is never evicted from the same `insert` call.
    ///
    /// # Errors
    ///
    /// - [`PoolError::ZeroCapacity`] if `capacity_models == 0`.
    /// - [`PoolError::OversizedHandle`] if `handle.bytes_resident >
    ///   memory_budget_bytes` and the pool would have to be empty
    ///   to fit it (i.e. impossible to satisfy under any LRU
    ///   eviction sequence).
    pub fn insert(&mut self, handle: LoadedHandle) -> Result<Vec<LoadedHandle>, PoolError> {
        let plan = self.admission_plan(&handle);
        match plan.outcome {
            AdmissionOutcome::Impossible { reason } => Err(reason),
            _ => {
                let next_pool = plan
                    .next_pool
                    .expect("successful admission plan carries post-state");
                *self = next_pool;
                Ok(plan.evicted)
            }
        }
    }

    /// Mutating implementation used only on a cloned pool while planning.
    fn insert_unplanned(&mut self, handle: LoadedHandle) -> Result<Vec<LoadedHandle>, PoolError> {
        if self.capacity_models == 0 {
            return Err(PoolError::ZeroCapacity);
        }
        if handle.bytes_resident > self.sole_model_bytes {
            return Err(PoolError::OversizedHandle {
                repo_id: handle.repo_id,
                handle_bytes: handle.bytes_resident,
                budget_bytes: self.sole_model_bytes,
            });
        }

        let mut evicted: Vec<LoadedHandle> = Vec::new();

        // Re-insert path: update bytes + promote to MRU.  Eviction of
        // OTHER entries may still happen in the budget pass below.
        if let Some(existing) = self.entries.get_mut(&handle.repo_id) {
            // Drop the old contribution first to avoid an underflow in
            // `total_resident_bytes` if the new bytes are smaller.
            self.total_resident_bytes = self
                .total_resident_bytes
                .saturating_sub(existing.bytes_resident);
            existing.bytes_resident = handle.bytes_resident;
            existing.loaded_at = handle.loaded_at;
            existing.quant = handle.quant.clone();
            self.total_resident_bytes = self
                .total_resident_bytes
                .saturating_add(handle.bytes_resident);
            // Promote: move to MRU end in `lru_order`.
            if let Some(pos) = self.lru_order.iter().position(|r| r == &handle.repo_id) {
                let key = self.lru_order.remove(pos);
                self.lru_order.push(key);
            }
            // Budget pass: evict OTHERS until the bound holds.  The
            // re-inserted entry is now at the MRU end (last index)
            // so the LRU-first eviction loop will not touch it
            // unless it is the only entry, which the OversizedHandle
            // precheck already admitted on its own.
            self.evict_until_within_budget(&mut evicted, &handle.repo_id);
            return Ok(evicted);
        }

        // Capacity pass: if at capacity, evict the LRU entry exactly
        // once.  (We only evict ONE here; the budget pass below may
        // evict more.)
        if self.entries.len() >= self.capacity_models {
            if let Some(victim_key) = self.lru_order.first().cloned() {
                if let Some(victim) = self.entries.remove(&victim_key) {
                    self.total_resident_bytes = self
                        .total_resident_bytes
                        .saturating_sub(victim.bytes_resident);
                    self.lru_order.remove(0);
                    evicted.push(victim);
                }
            }
        }

        // Budget pass (pre-insert).  Evict LRU until adding the new
        // handle would fit.  We hold `handle` outside the pool here
        // so the loop only touches existing entries.
        while !self.lru_order.is_empty()
            && self
                .total_resident_bytes
                .saturating_add(handle.bytes_resident)
                > self.memory_budget_bytes
        {
            let victim_key = self.lru_order.remove(0);
            if let Some(victim) = self.entries.remove(&victim_key) {
                self.total_resident_bytes = self
                    .total_resident_bytes
                    .saturating_sub(victim.bytes_resident);
                evicted.push(victim);
            }
        }

        // Either the budget holds now, or the pool is empty and the
        // OversizedHandle precheck admitted this model on its own.

        // Insert + push to MRU end.
        self.total_resident_bytes = self
            .total_resident_bytes
            .saturating_add(handle.bytes_resident);
        self.lru_order.push(handle.repo_id.clone());
        self.entries.insert(handle.repo_id.clone(), handle);

        Ok(evicted)
    }

    /// Helper used by the re-insert path: evict LRU entries until
    /// `total_resident_bytes <= memory_budget_bytes`, skipping the
    /// just-promoted entry (`spare_repo_id`).
    fn evict_until_within_budget(&mut self, evicted: &mut Vec<LoadedHandle>, spare_repo_id: &str) {
        while self.total_resident_bytes > self.memory_budget_bytes {
            // Find the LRU entry that is NOT the spare.
            let victim_idx = self.lru_order.iter().position(|k| k != spare_repo_id);
            let Some(idx) = victim_idx else {
                // Only the spare remains, admitted on its own.
                break;
            };
            let victim_key = self.lru_order.remove(idx);
            if let Some(victim) = self.entries.remove(&victim_key) {
                self.total_resident_bytes = self
                    .total_resident_bytes
                    .saturating_sub(victim.bytes_resident);
                evicted.push(victim);
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────
// HotSwapManager — pool-backed engine cache with LRU eviction.
//
// ADR-005 Phase 4 spec item 3/5 (W76 iter-208).  Composes the pure
// [`LoadedPool`] data primitive (W74 iter-206) with a pluggable
// [`ModelLoader`] trait so tests can substitute a synthetic engine
// fixture and production wires the [`DefaultModelLoader`] that delegates
// to [`crate::serve::load_engine`].
//
// **Generic over the engine type.**  The production wire-up uses
// `E = crate::serve::api::engine::Engine` ([`HotSwapManager::default`] +
// [`DefaultModelLoader`]).  Unit tests substitute `E = ()`-equivalent
// synthetic fixture types so the manager's eviction + accounting +
// in-flight-Arc-safety logic can be exercised without a real Metal
// device or GGUF on disk.  The shape `Engine` ships with — worker
// thread, GPU buffers, tokenizer, etc. — has no synthetic constructor;
// the trait approach keeps the production type free of test-only
// scaffolding.
// ─────────────────────────────────────────────────────────────────────

use std::path::Path;
use std::sync::Arc;

use crate::serve::api::engine::Engine;
use crate::serve::quant_select::QuantType;

/// A loaded engine + the metadata the pool tracks for eviction.  The
/// `HotSwapManager` hands out `Arc<LoadedEngine<E>>` clones; in-flight
/// requests that hold an Arc keep the engine alive past eviction (the
/// pool slot drops the manager's Arc; the engine itself drops when the
/// last handler releases — refcount semantics).
///
/// Generic over the engine type so tests can substitute a synthetic `E`
/// (the production type [`Engine`] requires a real Metal device + GGUF).
#[derive(Debug)]
pub struct LoadedEngine<E> {
    /// The actual engine handle.  In production this is
    /// [`crate::serve::api::engine::Engine`] (owns the worker thread,
    /// model weights, KV caches).
    pub engine: E,
    /// HuggingFace repo id (or path stem) — same key the pool uses.
    pub repo: String,
    /// The file this engine was loaded from, with links followed at that time.
    /// Empty only in synthetic tests.
    pub gguf_path: PathBuf,
    /// Quantization variant resident on this engine.
    pub quant: QuantType,
    /// On-GPU resident-bytes estimate (typically GGUF file size; the
    /// pool sums these to enforce the memory budget).  Set at admission
    /// time and never updated.
    pub bytes_resident: u64,
    /// Wall-clock when the engine finished loading.
    pub loaded_at: SystemTime,
    /// Monotonic identity for this concrete admission. A later engine for
    /// the same pool key receives a different generation so request leases
    /// from the old engine can never be mistaken for the new one.
    pub generation: u64,
    /// Path-free identity of the exact load policy used for this generation.
    pub config_identity: EngineConfigIdentity,
}

/// Trait for loading a GGUF into a live engine of type `E`.
///
/// The production implementation ([`DefaultModelLoader`]) delegates to
/// [`crate::serve::load_engine`], which performs the full mlx-native load
/// (header parse + weights mmap → GPU + tokenizer + chat-template +
/// synchronous warmup).  Tests substitute a `MockLoader` that returns a
/// synthetic engine fixture without touching disk or Metal.
///
/// `Send + Sync` because the manager is held inside an
/// `Arc<RwLock<HotSwapManager>>` (iter-209) and concurrent handlers may
/// call `load_or_get` from multiple tokio tasks.
pub trait ModelLoader<E>: Send + Sync {
    /// Load a GGUF at `path` using `config` and return the live engine.
    /// May take seconds (full GPU weights upload + warmup).
    ///
    /// Errors propagate from header parse, weights load, tokenizer parse,
    /// chat-template resolution, or warmup; the manager treats any error
    /// as a load-failure and does NOT admit a partial entry.
    fn load(&self, path: &Path, config: &EngineConfig) -> anyhow::Result<E>;

    /// Whether this loader can run the file with this config, before anything
    /// is evicted for it. A `--glp` that names a moving Hub reference is
    /// replaced by the exact file found, so the load does not ask again.
    fn check(
        &self,
        _header: &mlx_native::gguf::GgufFile,
        _path: &Path,
        _config: Option<&mut EngineConfig>,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    /// Total startup ownership beside the KV budget, including planned body
    /// storage and any drafter, prepared planes or retained scratch. The pool
    /// enforces the native body-storage floor before allocating anything.
    /// `None` uses that storage plan alone. `config` is `None` for bare plans.
    fn admission_bytes(&self, _path: &Path, _config: Option<&EngineConfig>) -> Option<u64> {
        None
    }

    /// Source-free retained ownership after a successful load, when startup
    /// had a disjoint preparation peak. `None` preserves the admitted charge.
    /// A result must not exceed the startup bound or lower the body-storage floor.
    fn retained_bytes(&self, _engine: &E) -> Option<u64> {
        None
    }
}

/// Production [`ModelLoader`] — delegates to
/// [`crate::serve::load_engine`].  Stateless; cheap to clone.
#[derive(Debug, Clone, Default)]
pub struct DefaultModelLoader;

impl ModelLoader<Engine> for DefaultModelLoader {
    fn check(
        &self,
        header: &mlx_native::gguf::GgufFile,
        path: &Path,
        config: Option<&mut EngineConfig>,
    ) -> anyhow::Result<()> {
        crate::inference::gguf_contract::require_model(header)?;
        crate::inference::gguf_contract::check(header)?;
        if let Some(reference) = config.and_then(|config| config.glp_reference.as_mut()) {
            use crate::inference::glp;
            let architecture = header.metadata_string("general.architecture").unwrap_or_default();
            glp::ensure_steerable(architecture, path)?;
            *reference = glp::check(reference, header)?.exact(reference);
        }
        Ok(())
    }

    fn admission_bytes(&self, path: &Path, config: Option<&EngineConfig>) -> Option<u64> {
        let failed = |error: anyhow::Error| {
            tracing::warn!("memory estimate failed; counting the model file only: {error:#}");
        };
        let gguf = crate::inference::gguf_storage::open(path).map_err(failed).ok()?;
        if gguf.metadata_string("general.architecture") == Some("deepseek41") {
            return crate::serve::api::engine_deepseek41::resident_weight_bytes(path, config?)
                .map_err(failed)
                .ok();
        }
        crate::serve::dflash2_policy::admission_bytes(path, config)
    }

    fn retained_bytes(&self, engine: &Engine) -> Option<u64> {
        engine.canonical_retained_admission_bytes()
    }

    fn load(&self, path: &Path, config: &EngineConfig) -> anyhow::Result<Engine> {
        let engine = crate::serve::load_engine(path, config)?;
        Ok(match config.operator_model_path.as_deref() {
            Some(logical) => engine.with_operator_model_path(logical),
            None => engine,
        })
    }
}

// ─────────────────────────────────────────────────────────────────────
// KvSpiller — eviction-hook trait surface (ADR-005 Phase 4 reopen,
// iter-212 / AC 5471).
//
// Pluggable hook into the manager's eviction + admission lifecycle so
// ADR-017 (Persistent Block Prefix Cache for serve mode) can spill KV
// blocks to disk on swap-out and restore them on swap-back-in WITHOUT
// `HotSwapManager` taking a direct dependency on the persistence
// implementation.  Mirrors the [`ModelLoader`] injection pattern: a
// trait + a no-op default ([`NoopKvSpiller`]) + a production wire-up
// substitution that lives in ADR-017's tree.
//
// Phase 4 reopen ships:
//   - the trait + outcome / error enums + the no-op default
//   - two trigger sites in `load_or_get` (pre-evict per evictee +
//     post-admit on cold load)
//   - one trigger site in `evict()` (symmetric pre-evict)
//   - a `MockSpiller` test fixture (in the tests module) that mirrors
//     the existing `MockLoader` shape
//
// ADR-017 ships:
//   - the real `KvSpiller<Engine>` impl that talks to disk
//   - the `cmd_serve --kv-persist` CLI flag that constructs the real
//     spiller and feeds it through `HotSwapManager::new_with_spiller`
//   - the telemetry counter increments that consume `SpillOutcome` /
//     `RestoreOutcome` (zeroed surface lands iter-213 in this reopen)
//
// **Behavior with the noop spiller wired** is byte-identical to the
// pre-iter-212 manager: the trigger sites call `spiller.pre_evict(...)`
// / `spiller.post_admit(...)` and discard the outcome (`let _ =
// outcome;`).  The 39 existing `serve::multi_model::tests` cases pass
// UNCHANGED — proves the surface is non-disruptive.
// ─────────────────────────────────────────────────────────────────────

/// Failure mode for [`SpillOutcome::Error`].  Carried separately from
/// [`RestoreErrorKind`] because the spill path (snapshotting an in-memory
/// KV block to disk) and the restore path (rehydrating + parity-checking
/// a previously-spilled block) fail in disjoint ways even though both
/// share the same broad categories (codec / IO / parity).
///
/// `Copy` so trigger-site call-sites can store the outcome in a local
/// `let _ = ...` slot without an Arc wrapper; `Debug` so test assertions
/// can match on a specific kind via `matches!(...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpillErrorKind {
    /// Codec-level failure: the in-memory KV block could not be encoded
    /// to the on-disk envelope (e.g. dtype mismatch, layout drift).
    CodecErr,
    /// Filesystem failure: write / fsync / truncate refused (disk full,
    /// permissions, EIO).
    IoErr,
    /// Parity check failure on a round-trip verify.
    ParityFail,
}

/// Failure mode for [`RestoreOutcome::Error`].  Symmetric to
/// [`SpillErrorKind`] for the restore path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreErrorKind {
    /// Codec-level failure: the on-disk envelope could not be decoded
    /// back to the in-memory KV layout (envelope version drift, header
    /// mismatch, truncated body).
    CodecErr,
    /// Filesystem failure: read / open refused (file vanished, EIO).
    IoErr,
    /// Parity check failure: the restored KV bytes did not match the
    /// recorded SHA / checksum.  Treated as a hard restore-fail; the
    /// engine continues without the spilled cache (re-prefill on demand).
    ParityFail,
}

/// Result of [`KvSpiller::pre_evict`].  The trigger site discards the
/// outcome with `let _ = ...` in iter-212 (this iter); iter-213 wires
/// each variant to a `/metrics` counter increment with a fixed
/// `outcome` label cardinality (`success` / `codec_err` / `io_err` /
/// `parity_fail` / `skipped`).
///
/// `Skipped` is the no-op default's outcome and is NOT a failure — it
/// signals "no work was attempted" (the noop spiller has nothing to
/// spill; ADR-017 may also short-circuit on heuristics like "block
/// list empty" or "in-flight write quota exhausted").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpillOutcome {
    /// No spill work was attempted.  The noop spiller returns this.
    Skipped,
    /// `N` KV blocks were enqueued for spill.  Block count is operator-
    /// observable; the per-block byte count rides on a separate gauge
    /// in ADR-017.
    EnqueuedBlocks(u32),
    /// Spill attempt failed.  Eviction proceeds regardless — the spill
    /// is a best-effort hint, not a precondition.
    Error(SpillErrorKind),
}

/// Result of [`KvSpiller::post_admit`].  Symmetric to [`SpillOutcome`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreOutcome {
    /// No restore work was attempted.
    Skipped,
    /// `N` KV blocks were restored from the on-disk envelope.
    RestoredBlocks(u32),
    /// Restore attempt failed.  Admission proceeds regardless — the
    /// restore is a best-effort hint, not a precondition.  The engine
    /// will re-prefill on demand.
    Error(RestoreErrorKind),
}

/// Eviction-hook trait surface for [`HotSwapManager`].
///
/// Two trigger sites:
///
/// - [`Self::pre_evict`] fires from `HotSwapManager::load_or_get` (per
///   evicted handle, before the manager's `Arc<LoadedEngine<E>>` drops
///   from the engines map) AND from `HotSwapManager::evict` (the
///   explicit-evict path).  The Arc is still live at call time so an
///   impl can snapshot live KV state without a race.
/// - [`Self::post_admit`] fires from `HotSwapManager::load_or_get`
///   between `loader.load()` returning an engine and the manager
///   publishing the Arc into the engines map.  The Arc is freshly
///   constructed and held by the manager only at call time, so an
///   impl can rehydrate KV state into the engine before any handler
///   sees it.
///
/// **Best-effort.**  The manager discards the returned outcome at the
/// trigger site in iter-212 — eviction + admission proceed regardless
/// of `Skipped` / `EnqueuedBlocks` / `Error`.  iter-213 wires the
/// outcomes to `/metrics` counter increments.  An impl returning
/// `Error(...)` does NOT block the manager's lifecycle.
///
/// **Send + Sync** because the manager is held inside an
/// `Arc<RwLock<HotSwapManager<E>>>` (see `AppState::pool` at
/// `src/serve/api/state.rs:202`); concurrent handlers may call
/// `load_or_get` from multiple tokio tasks.
pub trait KvSpiller<E>: Send + Sync {
    /// Called BEFORE the manager drops its Arc<LoadedEngine<E>> from the
    /// engines map.  The Arc is live; the impl may inspect engine state
    /// (e.g. via interior mutability or worker-thread message-pass) to
    /// snapshot any KV blocks worth spilling.
    fn pre_evict(&self, handle: &LoadedHandle, engine: &Arc<LoadedEngine<E>>) -> SpillOutcome;

    /// Called AFTER `loader.load()` succeeds and BEFORE the manager
    /// publishes the Arc into its engines map.  The impl may rehydrate
    /// KV blocks into the freshly-loaded engine.
    fn post_admit(
        &self,
        repo: &str,
        quant: QuantType,
        engine: &Arc<LoadedEngine<E>>,
    ) -> RestoreOutcome;

    /// ADR-062 D4 (2026-10-08) — does this spiller have a real
    /// per-family hook for `(repo, quant)`? The manager corrects
    /// `EngineConfigIdentity::kv_persist_enabled` with this after a
    /// successful load, so `/hf2q/v1/runtime` reports what each
    /// loaded engine actually does, not the config flag. Default
    /// `false` (the noop spiller persists nothing).
    fn family_persist_active(&self, _repo: &str, _quant: QuantType) -> bool {
        false
    }

    /// ADR-017 Closure iter-7 (2026-05-04) — called AFTER the manager
    /// has dropped its `Arc<LoadedEngine<E>>` from the engines map
    /// (post-evict). The impl may release any per-family resources
    /// it accumulated since registration (e.g. cloned `Engine` refs
    /// that were keeping the worker thread alive — the iter-3
    /// Phase-E engine_arc Engine clone is exactly this kind of
    /// reference, and without explicit drop it leaks across
    /// model-swap cycles).
    ///
    /// Default = no-op. `BlockPrefixCacheSpiller` overrides to call
    /// its inherent `unregister_family`, which removes the family
    /// hook from the registrations map; the inner spill's
    /// `Arc<EngineInner>` strong-count drops to zero on the
    /// concrete-spill drop, the worker thread exits via channel
    /// close, and the model's RSS frees deterministically.
    fn drop_family(&self, _repo: &str, _quant: QuantType) {}
}

/// No-op default [`KvSpiller`] — every method returns `Skipped` and
/// performs no work.  Wired by [`HotSwapManager::new`] (the back-compat
/// 2-arg constructor) so behavior is byte-identical to pre-iter-212
/// across every existing manager test.
///
/// ADR-017 substitutes this with a real impl via
/// [`HotSwapManager::new_with_spiller`] when the operator passes
/// `cmd_serve --kv-persist`.
///
/// Stateless; cheap to clone.  The manager holds it behind `Arc<dyn
/// KvSpiller<E>>` so impls that need state (file handles, in-flight
/// queues) compose without changing the wiring shape.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopKvSpiller;

impl<E> KvSpiller<E> for NoopKvSpiller {
    fn pre_evict(&self, _handle: &LoadedHandle, _engine: &Arc<LoadedEngine<E>>) -> SpillOutcome {
        SpillOutcome::Skipped
    }
    fn post_admit(
        &self,
        _repo: &str,
        _quant: QuantType,
        _engine: &Arc<LoadedEngine<E>>,
    ) -> RestoreOutcome {
        RestoreOutcome::Skipped
    }
}

/// Pool diagnostics — bytes used, count, capacity — surfaced for
/// `/v1/models` extension fields and `/metrics` Prometheus output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    pub loaded_count: usize,
    pub capacity_models: usize,
    pub total_resident_bytes: u64,
    pub memory_budget_bytes: u64,
    pub revision: u64,
}

/// Per-loaded-handle summary for `/v1/models` extension fields.
/// `pool_key` is the manager-internal `format!("{repo}@{quant}")` form;
/// `quant` is the canonical GGML name string (matches
/// [`QuantType::as_str`] output).  Bytes-resident is the on-GPU
/// allocation accounted against the pool's memory budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedSummary {
    pub pool_key: String,
    pub quant: String,
    pub bytes_resident: u64,
    pub generation: u64,
}

/// Result of the diagnostic no-evict load path.
#[derive(Debug)]
pub enum NonEvictingLoad<E> {
    Resident(Arc<LoadedEngine<E>>),
    Loaded(Arc<LoadedEngine<E>>),
    Conflict(AdmissionPlan),
}

/// Opaque, non-cloneable receipt proving exactly which engine instances
/// were spilled by [`HotSwapManager::prepare_evictions`].
#[derive(Debug)]
pub struct PreparedEvictions<E> {
    revision: u64,
    entries: Vec<(LoadedHandle, Arc<LoadedEngine<E>>)>,
}

impl<E> PreparedEvictions<E> {
    pub fn engines(&self) -> impl Iterator<Item = &Arc<LoadedEngine<E>>> {
        self.entries.iter().map(|(_, engine)| engine)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreparedEvictionError {
    StaleRevision { expected: u64, actual: u64 },
    VictimChanged { pool_key: String },
}

impl std::fmt::Display for PreparedEvictionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StaleRevision { expected, actual } => {
                write!(
                    f,
                    "pool revision changed: expected {expected}, actual {actual}"
                )
            }
            Self::VictimChanged { pool_key } => {
                write!(f, "confirmed eviction victim changed: {pool_key}")
            }
        }
    }
}

impl std::error::Error for PreparedEvictionError {}

/// Errors returned by [`HotSwapManager`] operations.
#[derive(Debug)]
pub enum HotSwapError {
    /// The pool refused the new entry — wraps a [`PoolError`].  Common
    /// when the requested model exceeds the entire budget even after
    /// evicting every existing entry, or the pool is configured at
    /// zero capacity.
    PoolRefused(PoolError),
    /// The configured loader returned an error (GGUF parse failure,
    /// tokenizer missing, warmup error, etc.).  The manager does not
    /// admit the entry on loader failure.
    LoaderFailed(anyhow::Error),
    /// Filesystem error reading the GGUF file size for budget accounting.
    /// Surfaced as a load-failure rather than swallowed because a
    /// missing or unreadable GGUF is a load-time defect.
    FileSize {
        path: PathBuf,
        source: std::io::Error,
    },
}

impl std::fmt::Display for HotSwapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PoolRefused(e) => write!(f, "{e}"),
            // The cause is the source; naming it here too would print it twice.
            Self::LoaderFailed(_) => write!(f, "hot-swap loader failed"),
            Self::FileSize { path, source } => write!(
                f,
                "hot-swap failed to read GGUF file size for {}: {source}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for HotSwapError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::PoolRefused(e) => Some(e),
            Self::LoaderFailed(e) => Some(e.as_ref()),
            Self::FileSize { source, .. } => Some(source),
        }
    }
}

/// Compose a pool key from `(repo, quant)`.  Two distinct quant variants
/// of the same repo may coexist; the pool keys on `repo_id` so we
/// disambiguate by appending the canonical quant name.
fn pool_key(repo: &str, quant: QuantType) -> String {
    format!("{repo}@{}", quant.as_str())
}

fn followed(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

/// Inverse of [`pool_key`] for the iter-213 telemetry path.  Given a
/// victim's composed pool key (`{repo}@{quant_str}`) plus its
/// canonical quant string (already stored on [`LoadedHandle.quant`] —
/// no re-parse required), strip the `@<quant>` suffix and re-parse the
/// quant via [`QuantType::from_canonical_str`].  Returns `None` on
/// either malformed key (no `@`) or unknown quant variant; callers
/// silently skip the counter bump in that case (best-effort
/// telemetry).
///
/// Used at the LRU-eviction trigger site in `load_or_get`: each victim
/// `LoadedHandle` carries a composed `repo_id` rather than the original
/// `(repo, quant)` pair, so the counter-recording call needs to
/// reconstruct the (repo, quant) shape that
/// [`crate::serve::api::state::KvSpillCounters::record_spill`] expects.
fn unpack_pool_key(pool_key_str: &str, quant_str: &str) -> Option<(String, QuantType)> {
    // The canonical key shape is `{repo}@{quant}`; the suffix length
    // is `quant_str.len() + 1` (including the `@`).  We trim that
    // exactly to recover `repo` even if the repo itself contains `@`
    // (defensive — current pool_key callers all pass HF-style
    // `org/name` repos without `@`, but better robust than not).
    let suffix_len = quant_str.len().checked_add(1)?;
    if pool_key_str.len() < suffix_len {
        return None;
    }
    let split = pool_key_str.len() - suffix_len;
    let (repo, sep_and_quant) = pool_key_str.split_at(split);
    if !sep_and_quant.starts_with('@') || &sep_and_quant[1..] != quant_str {
        return None;
    }
    QuantType::from_canonical_str(quant_str)
        .ok()
        .map(|qt| (repo.to_string(), qt))
}

/// Pool-backed engine cache with LRU eviction.
///
/// Composes [`LoadedPool`] (eviction policy, byte accounting) with a
/// [`ModelLoader`] (load path) and a parallel `HashMap<key,
/// Arc<LoadedEngine<E>>>` (the actual engine handles, keyed identically
/// to the pool).
///
/// **Generic over `E`.**  Production wires `E = Engine`; tests use a
/// synthetic stand-in.  The pool eviction + byte accounting logic is
/// engine-agnostic.
///
/// **In-flight request safety.**  Eviction drops the manager's
/// `Arc<LoadedEngine<E>>` from the engines map.  If an axum handler is
/// mid-`generate` and holds its own Arc clone, the engine itself does
/// NOT drop until the handler releases — refcount semantics.  The pool
/// slot becomes available immediately so the new model can admit; the
/// freed bytes don't materialize until the last in-flight request
/// completes.  This is acceptable for a request-rate eviction policy:
/// briefly exceeding the budget while a long generation drains is
/// preferable to either (a) interrupting in-flight work or (b) blocking
/// the new load on an arbitrary in-flight latency.
///
/// **Concurrency.**  The manager itself is not internally synchronized;
/// callers wrap it in `Arc<RwLock<...>>` (iter-209's AppState
/// integration).  `load_or_get` is mutating (LRU touch + insert), so
/// concurrent calls serialize on the write-lock; `try_get` is
/// non-mutating and could be called under the read-lock if the wrapper
/// adds that path.
pub struct HotSwapManager<E> {
    pool: LoadedPool,
    loader: Arc<dyn ModelLoader<E>>,
    /// Eviction-hook surface (ADR-005 Phase 4 reopen iter-212 / AC 5471).
    /// `Arc<dyn KvSpiller<E>>` parallel to the `ModelLoader<E>` field
    /// above so ADR-017 can inject a disk-spilling impl without
    /// `HotSwapManager` taking a direct dependency on the persistence
    /// stack.  The 2-arg back-compat constructor [`Self::new`] defaults
    /// this to `Arc::new(NoopKvSpiller)`; production substitutes via
    /// [`Self::new_with_spiller`].
    spiller: Arc<dyn KvSpiller<E>>,
    /// Optional KV-spill telemetry counters (ADR-005 Phase 4 reopen
    /// iter-213, AC 5472).  When `Some(counters)`, the trigger sites in
    /// `load_or_get` / `evict` bump the per-`(repo, quant, outcome)`
    /// counter row on every `pre_evict` / `post_admit` outcome (Skipped
    /// is excluded — see [`SpillOutcome::Skipped`] semantics).  When
    /// `None`, the trigger sites still call the spiller but no counter
    /// activity is recorded — preserves the back-compat 2-arg
    /// [`HotSwapManager::new`] surface for callers that don't surface
    /// `/metrics` (test fixtures, embedded usages).  Production wiring
    /// via `AppState::new_for_serve` injects the counters with
    /// [`Self::set_kv_counters`].
    kv_counters: Option<Arc<crate::serve::api::state::KvSpillCounters>>,
    /// Parallel map keyed identically to the pool — holds the actual
    /// engine handles.  Invariant: `engines.contains_key(k) ==
    /// pool.get(k).is_some()` for every `k` after every `load_or_get` /
    /// `evict` call returns.
    engines: HashMap<String, Arc<LoadedEngine<E>>>,
    next_generation: u64,
}

impl<E> HotSwapManager<E> {
    /// Construct a new manager from a pool + a loader.  Production
    /// passes [`LoadedPool::from_hardware`] (or a fixed-budget pool
    /// for tests) and [`DefaultModelLoader`].  The manager starts
    /// empty; the first `load_or_get` admits the first engine.
    ///
    /// Defaults the eviction-hook surface to [`NoopKvSpiller`].  Use
    /// [`Self::new_with_spiller`] when ADR-017's persistence handler
    /// (or a test fixture) needs to observe eviction + admission.
    pub fn new(pool: LoadedPool, loader: Arc<dyn ModelLoader<E>>) -> Self
    where
        E: 'static,
    {
        Self::new_with_spiller(pool, loader, Arc::new(NoopKvSpiller))
    }

    /// Construct a new manager with an explicit [`KvSpiller`] impl
    /// (ADR-005 Phase 4 reopen iter-212 / AC 5471).  ADR-017's
    /// `cmd_serve --kv-persist` substitutes a disk-backed spiller via
    /// this entry point; tests substitute a `MockSpiller` to assert
    /// trigger-site invariants.
    ///
    /// The manager starts empty; the first `load_or_get` admits the
    /// first engine and fires `spiller.post_admit(...)` between the
    /// loader returning a fresh engine and the engines map publication.
    pub fn new_with_spiller(
        pool: LoadedPool,
        loader: Arc<dyn ModelLoader<E>>,
        spiller: Arc<dyn KvSpiller<E>>,
    ) -> Self {
        Self {
            pool,
            loader,
            spiller,
            kv_counters: None,
            engines: HashMap::new(),
            next_generation: 1,
        }
    }

    /// Inject KV-spill telemetry counters (ADR-005 Phase 4 reopen
    /// iter-213, AC 5472).  Production [`crate::serve::api::state::AppState`]
    /// constructors call this immediately after [`Self::new`] so every
    /// trigger-site outcome (`pre_evict` / `post_admit`) bumps the
    /// per-`(repo, quant, outcome)` row that the `/metrics` handler
    /// emits.  Test paths that don't care about counter telemetry
    /// (`mgr_with_spiller` etc.) skip this call — Skipped outcomes
    /// would not increment anyway, and explicit-outcome tests in
    /// router-level tests construct via `AppState` so the counters
    /// thread through automatically.
    pub fn set_kv_counters(&mut self, counters: Arc<crate::serve::api::state::KvSpillCounters>) {
        self.kv_counters = Some(counters);
    }

    /// Loaded count + capacity + memory budget — surfaced for diagnostics.
    pub fn pool_stats(&self) -> PoolStats {
        PoolStats {
            loaded_count: self.pool.len(),
            capacity_models: self.pool.capacity_models(),
            total_resident_bytes: self.pool.total_resident_bytes(),
            memory_budget_bytes: self.pool.memory_budget_bytes(),
            revision: self.pool.revision(),
        }
    }

    /// Read-only borrow — does NOT touch the LRU order, does NOT trigger
    /// a load.  Returns `None` when the requested `(repo, quant)` is not
    /// resident in the pool.  Used by routing-only / metrics paths that
    /// need to observe the cache state without mutating it.
    pub fn try_get(&self, repo: &str, quant: QuantType) -> Option<Arc<LoadedEngine<E>>> {
        let k = pool_key(repo, quant);
        self.engines.get(&k).cloned()
    }

    /// Snapshot every currently-pooled `Arc<LoadedEngine<E>>`.  Used by
    /// `cmd_serve`'s graceful-shutdown path (iter-209) to enumerate the
    /// worker handles and join them in parallel.  Cheap-clones every
    /// Arc; does NOT touch the LRU order, does NOT trigger a load.
    /// LRU → MRU iteration order (matches [`LoadedPool::iter`]).
    pub fn snapshot_engines(&self) -> Vec<Arc<LoadedEngine<E>>> {
        self.pool
            .iter()
            .filter_map(|h| self.engines.get(&h.repo_id).cloned())
            .collect()
    }

    /// Iterate the pool's `(pool_key, repo, quant_str, bytes_resident, loaded)` tuples
    /// for `/v1/models` extension fields.  LRU → MRU order.  Read-only.
    pub fn iter_loaded(&self) -> impl Iterator<Item = LoadedSummary> + '_ {
        self.pool.iter().map(|h| LoadedSummary {
            pool_key: h.repo_id.clone(),
            quant: h.quant.clone(),
            bytes_resident: h.bytes_resident,
            generation: self
                .engines
                .get(&h.repo_id)
                .map(|engine| engine.generation)
                .unwrap_or(0),
        })
    }

    fn allocate_generation(&mut self) -> u64 {
        let generation = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);
        generation
    }

    /// Pure admission plan for a candidate whose byte estimate is already
    /// known. This does not touch LRU state and does not invoke the loader.
    pub fn admission_plan(
        &self,
        repo: &str,
        quant: QuantType,
        bytes_resident: u64,
    ) -> AdmissionPlan {
        self.pool.admission_plan(&LoadedHandle {
            repo_id: pool_key(repo, quant),
            quant: quant.as_str().to_string(),
            loaded_at: SystemTime::UNIX_EPOCH,
            bytes_resident,
        })
    }

    /// Charge loader-owned startup storage, never less than the native body's
    /// planned physical storage. Excluded Engram bytes are not resident.
    fn resident_bytes_for(
        &self,
        gguf_path: &Path,
        mut config: Option<&mut EngineConfig>,
    ) -> Result<u64, HotSwapError> {
        std::fs::metadata(gguf_path)
            .map_err(|source| HotSwapError::FileSize {
                path: gguf_path.to_path_buf(),
                source,
            })?;
        let (header, body_bytes) = super::qwen4_admission::ordinary_header(gguf_path)
            .map_err(HotSwapError::LoaderFailed)?;
        // A file that cannot run is refused for that, whatever its size.
        self.loader
            .check(&header, gguf_path, config.as_deref_mut())
            .map_err(HotSwapError::LoaderFailed)?;
        let config = config.as_deref();
        let tokenizer = config.and_then(|config| config.tokenizer_path.as_deref());
        crate::inference::gguf_contract::check_tokenizer(&header, gguf_path, tokenizer)
            .map_err(HotSwapError::LoaderFailed)?;
        let bytes = self
            .loader
            .admission_bytes(gguf_path, config)
            .map_or(body_bytes, |bytes| bytes.max(body_bytes));
        tracing::debug!(bytes, body_bytes, "estimated memory for admission");
        Ok(bytes)
    }

    fn retained_bytes_for(
        &self,
        path: &Path,
        engine: &E,
        startup_bytes: u64,
    ) -> Result<u64, HotSwapError> {
        let Some(retained) = self.loader.retained_bytes(engine) else {
            return Ok(startup_bytes);
        };
        let body_bytes = crate::inference::gguf_storage::resident_bytes(path)
            .map_err(HotSwapError::LoaderFailed)?;
        let retained = retained.max(body_bytes);
        if retained > startup_bytes {
            return Err(HotSwapError::LoaderFailed(anyhow::anyhow!(
                "retained model ownership {retained} exceeds admitted startup bound {startup_bytes}"
            )));
        }
        Ok(retained)
    }

    /// The pool name for a file requested by path. Two files can share a file
    /// name; each gets its own engine.
    pub(crate) fn repo_for_file(&self, repo: &str, path: &Path) -> String {
        if repo != crate::serve::pool_key_for_path(path) {
            return repo.to_owned();
        }
        let file = followed(path);
        if let Some(loaded) = self.engines.values().find(|loaded| loaded.gguf_path == file) {
            return loaded.repo.clone();
        }
        if self.engines.values().any(|loaded| loaded.repo == repo) {
            // Clients see this name, so it tells the files apart without the path.
            let digest = hex::encode(<sha2::Sha256 as sha2::Digest>::digest(file.as_os_str().as_encoded_bytes()));
            return format!("{repo}-{}", &digest[..8]);
        }
        repo.to_owned()
    }

    /// Refuse a load for the reasons known before it, and settle what the
    /// config names, while the models it would replace still run.
    pub(crate) fn check_load(&self, path: &Path, config: &mut EngineConfig) -> Result<(), HotSwapError> {
        self.resident_bytes_for(path, Some(config)).map(drop)
    }

    /// The verdict a load of this model alone would get, for `info`.
    pub(crate) fn check_alone(&self, path: &Path, config: &EngineConfig) -> Result<(), HotSwapError> {
        let bytes = self.resident_bytes_for(path, Some(&mut config.clone()))?;
        match self.admission_plan("model", QuantType::OTHER, bytes).outcome {
            AdmissionOutcome::Impossible { reason } => Err(HotSwapError::PoolRefused(reason)),
            _ => Ok(()),
        }
    }

    /// Read the native body-storage plan and calculate admission without loading.
    pub fn plan_path(
        &self,
        repo: &str,
        quant: QuantType,
        gguf_path: &Path,
    ) -> Result<AdmissionPlan, HotSwapError> {
        super::qwen4_admission::require_ordinary_document(gguf_path)
            .map_err(HotSwapError::LoaderFailed)?;
        let bytes_resident = self.resident_bytes_for(gguf_path, None)?;
        Ok(self.admission_plan(repo, quant, bytes_resident))
    }

    /// Force-drop the entry for `(repo, quant)` — symmetric to
    /// [`LoadedPool::remove`].  Returns the bytes freed (0 if the entry
    /// was not in the pool — idempotent).  In-flight requests holding
    /// their own Arc clones keep the engine alive until they release;
    /// the pool slot becomes available immediately.
    ///
    /// **Eviction-hook trigger (iter-212 / AC 5471).**  Fires
    /// `spiller.pre_evict(handle, &Arc<LoadedEngine<E>>)` BEFORE
    /// `engines.remove(&k)` drops the manager's Arc.  The Arc is still
    /// live at call time so the spiller may snapshot KV state without a
    /// race.  The returned [`SpillOutcome`] is intentionally discarded
    /// here in iter-212; iter-213 wires it into the
    /// `hf2q_pool_kv_spills_total{outcome=...}` counter.
    pub fn evict(&mut self, repo: &str, quant: QuantType) -> u64 {
        let k = pool_key(repo, quant);
        let Some(summary) = self.iter_loaded().find(|entry| entry.pool_key == k) else {
            return 0;
        };
        let bytes = summary.bytes_resident;
        let expected_revision = self.pool.revision();
        match self.prepare_evictions(expected_revision, &[summary]) {
            Ok(prepared) => {
                // ADR-005's ordinary request path intentionally commits
                // immediately; diagnostic switching inserts a lease drain
                // and worker shutdown between these two phases.
                if self.commit_prepared(prepared).is_ok() {
                    bytes
                } else {
                    0
                }
            }
            Err(_) => 0,
        }
    }

    /// Run the spill phase for an exact revision-bound victim set without
    /// changing pool membership. All identities are prevalidated before the
    /// first spill, and the returned token cannot be cloned, so a successful
    /// switch cannot accidentally spill the same generation twice.
    pub fn prepare_evictions(
        &self,
        expected_revision: u64,
        victims: &[LoadedSummary],
    ) -> Result<PreparedEvictions<E>, PreparedEvictionError> {
        let actual = self.pool.revision();
        if actual != expected_revision {
            return Err(PreparedEvictionError::StaleRevision {
                expected: expected_revision,
                actual,
            });
        }

        let mut entries = Vec::with_capacity(victims.len());
        for victim in victims {
            let Some(handle) = self.pool.get(&victim.pool_key).cloned() else {
                return Err(PreparedEvictionError::VictimChanged {
                    pool_key: victim.pool_key.clone(),
                });
            };
            let Some(engine) = self.engines.get(&victim.pool_key).cloned() else {
                return Err(PreparedEvictionError::VictimChanged {
                    pool_key: victim.pool_key.clone(),
                });
            };
            if handle.quant != victim.quant
                || handle.bytes_resident != victim.bytes_resident
                || engine.generation != victim.generation
            {
                return Err(PreparedEvictionError::VictimChanged {
                    pool_key: victim.pool_key.clone(),
                });
            }
            entries.push((handle, engine));
        }

        for (handle, engine) in &entries {
            let outcome = self.spiller.pre_evict(handle, engine);
            if let (Some(counters), Some((repo, quant))) = (
                self.kv_counters.as_ref(),
                unpack_pool_key(&handle.repo_id, &handle.quant),
            ) {
                counters.record_spill(&repo, quant, outcome);
            }
        }
        Ok(PreparedEvictions {
            revision: expected_revision,
            entries,
        })
    }

    /// Commit a previously prepared exact victim set. No spill hook runs in
    /// this phase. Identity and revision are rechecked before any removal.
    pub fn commit_prepared(
        &mut self,
        prepared: PreparedEvictions<E>,
    ) -> Result<u64, PreparedEvictionError> {
        let actual = self.pool.revision();
        if actual != prepared.revision {
            return Err(PreparedEvictionError::StaleRevision {
                expected: prepared.revision,
                actual,
            });
        }
        for (handle, expected_engine) in &prepared.entries {
            let current = self.engines.get(&handle.repo_id).ok_or_else(|| {
                PreparedEvictionError::VictimChanged {
                    pool_key: handle.repo_id.clone(),
                }
            })?;
            if !Arc::ptr_eq(current, expected_engine) {
                return Err(PreparedEvictionError::VictimChanged {
                    pool_key: handle.repo_id.clone(),
                });
            }
        }

        let mut removed_bytes = 0u64;
        for (handle, _) in &prepared.entries {
            if let Some(removed) = self.pool.remove(&handle.repo_id) {
                removed_bytes = removed_bytes.saturating_add(removed.bytes_resident);
            }
            self.engines.remove(&handle.repo_id);
            if let Some((repo, quant)) = unpack_pool_key(&handle.repo_id, &handle.quant) {
                self.spiller.drop_family(&repo, quant);
            }
        }
        Ok(removed_bytes)
    }

    /// Load and warm only when the canonical plan has no victims. Conflict
    /// and impossible plans return before the loader is invoked.
    pub fn load_or_get_non_evicting(
        &mut self,
        repo: &str,
        quant: QuantType,
        gguf_path: &Path,
        config: &EngineConfig,
    ) -> Result<NonEvictingLoad<E>, HotSwapError> {
        let repo = &self.repo_for_file(repo, gguf_path);
        let k = pool_key(repo, quant);
        if let Some(existing) = self.engines.get(&k).cloned() {
            self.pool.touch(&k);
            return Ok(NonEvictingLoad::Resident(existing));
        }

        super::qwen4_admission::require_ordinary_document(gguf_path)
            .map_err(HotSwapError::LoaderFailed)?;
        let mut loader_config = config.clone();
        let bytes_resident = self.resident_bytes_for(gguf_path, Some(&mut loader_config))?;
        let plan = self.admission_plan(repo, quant, bytes_resident);
        if !matches!(plan.outcome, AdmissionOutcome::FitsAlongside { .. }) {
            return Ok(NonEvictingLoad::Conflict(plan));
        }

        let file = followed(gguf_path);
        let engine = self
            .loader
            .load(gguf_path, &loader_config)
            .map_err(HotSwapError::LoaderFailed)?;
        let bytes_resident = self.retained_bytes_for(gguf_path, &engine, bytes_resident)?;
        let loaded_engine = Arc::new(LoadedEngine {
            engine,
            repo: repo.to_string(),
            gguf_path: file,
            quant,
            bytes_resident,
            loaded_at: SystemTime::now(),
            generation: self.allocate_generation(),
            config_identity: {
                let mut identity = EngineConfigIdentity::from(config);
                // ADR-062 D4 — report what this engine does, not the
                // config: kv-persist is enabled only when a real
                // per-family hook matched at load.
                identity.kv_persist_enabled = identity.kv_persist_enabled
                    && self
                        .spiller
                        .family_persist_active(repo, quant);
                identity
            },
        });
        let handle = LoadedHandle {
            repo_id: k.clone(),
            quant: quant.as_str().to_string(),
            loaded_at: loaded_engine.loaded_at,
            bytes_resident,
        };
        let evicted = self
            .pool
            .insert(handle)
            .map_err(HotSwapError::PoolRefused)?;
        debug_assert!(
            evicted.is_empty(),
            "non-evicting admission published a victim"
        );
        if !evicted.is_empty() {
            return Ok(NonEvictingLoad::Conflict(self.admission_plan(
                repo,
                quant,
                bytes_resident,
            )));
        }
        let outcome = self.spiller.post_admit(repo, quant, &loaded_engine);
        if let Some(counters) = self.kv_counters.as_ref() {
            counters.record_restore(repo, quant, outcome);
        }
        self.engines.insert(k, Arc::clone(&loaded_engine));
        Ok(NonEvictingLoad::Loaded(loaded_engine))
    }

    /// Return the engine for `(repo, quant)`, loading + admitting if
    /// not already pooled.  On a hit: promotes to MRU and returns the
    /// existing `Arc<LoadedEngine<E>>` clone. On a miss, admit the startup
    /// bound and evict its exact LRU victims before invoking the loader.
    /// Publish the validated retained charge only after the load succeeds.
    ///
    /// **Errors.**
    ///
    /// - [`HotSwapError::FileSize`] when the GGUF cannot be `metadata`'d.
    /// - [`HotSwapError::LoaderFailed`] when the loader returns an
    ///   error. No incoming entry is published; startup victims already
    ///   evicted to make the attempt safe cannot be restored.
    /// - [`HotSwapError::PoolRefused`] when startup cannot fit even after
    ///   eviction (oversized handle or zero capacity). The loader never runs.
    pub fn load_or_get(
        &mut self,
        repo: &str,
        quant: QuantType,
        gguf_path: &Path,
        config: &EngineConfig,
    ) -> Result<Arc<LoadedEngine<E>>, HotSwapError> {
        self.load_or_get_from_authority(repo, quant, gguf_path, gguf_path, config)
    }

    /// Load through a retained descriptor path while publishing the stable
    /// operator path as the resident identity. This closes the pathname
    /// swap-and-restore window for structurally admitted manual artifacts
    /// without changing pool keys or API paths. Byte accounting comes from
    /// the same activation authority as the loader, never the mutable public
    /// name.
    pub fn load_or_get_from_authority(
        &mut self,
        repo: &str,
        quant: QuantType,
        gguf_path: &Path,
        activation_path: &Path,
        config: &EngineConfig,
    ) -> Result<Arc<LoadedEngine<E>>, HotSwapError> {
        let repo = &self.repo_for_file(repo, gguf_path);
        let k = pool_key(repo, quant);

        // Fast path: already loaded.  Touch the LRU and clone the Arc.
        if let Some(existing) = self.engines.get(&k).cloned() {
            self.pool.touch(&k);
            return Ok(existing);
        }

        // Only the retained activation authority may be reopened on a miss.
        // The public descriptor can have changed since selection.
        super::qwen4_admission::require_ordinary_document(activation_path)
            .map_err(HotSwapError::LoaderFailed)?;

        let mut loader_config = config.clone();
        if activation_path != gguf_path {
            loader_config.operator_model_path = Some(gguf_path.to_path_buf());
            if loader_config.tokenizer_path.is_none() {
                let sibling = gguf_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("tokenizer.json");
                if sibling.is_file() {
                    loader_config.tokenizer_path = Some(sibling);
                }
            }
        }

        // Slow path: load.  Read the file size FIRST so a missing GGUF
        // fails fast without driving the loader (which would itself
        // bail at header-open time, but a clean upfront error is
        // better tracing).
        let bytes_resident = self.resident_bytes_for(activation_path, Some(&mut loader_config))?;
        let startup = self.admission_plan(repo, quant, bytes_resident);
        match startup.outcome {
            AdmissionOutcome::Impossible { reason } => {
                return Err(HotSwapError::PoolRefused(reason));
            }
            AdmissionOutcome::WouldEvict { victims, .. } => {
                let summaries: Vec<_> = self.iter_loaded().filter(|entry| {
                    victims.iter().any(|victim| victim.repo_id == entry.pool_key)
                }).collect();
                let prepared = self.prepare_evictions(startup.revision, &summaries)
                    .map_err(|error| HotSwapError::LoaderFailed(error.into()))?;
                self.commit_prepared(prepared)
                    .map_err(|error| HotSwapError::LoaderFailed(error.into()))?;
            }
            _ => {}
        }

        let file = followed(gguf_path);
        let engine = self
            .loader
            .load(activation_path, &loader_config)
            .map_err(HotSwapError::LoaderFailed)?;
        let bytes_resident = self.retained_bytes_for(activation_path, &engine, bytes_resident)?;

        let loaded_engine = Arc::new(LoadedEngine {
            engine,
            repo: repo.to_string(),
            gguf_path: file,
            quant,
            bytes_resident,
            loaded_at: SystemTime::now(),
            generation: self.allocate_generation(),
            config_identity: {
                let mut identity = EngineConfigIdentity::from(config);
                // ADR-062 D4 — report what this engine does, not the
                // config: kv-persist is enabled only when a real
                // per-family hook matched at load.
                identity.kv_persist_enabled = identity.kv_persist_enabled
                    && self
                        .spiller
                        .family_persist_active(repo, quant);
                identity
            },
        });

        // Startup victims have already left. Retained ownership was checked
        // against that startup bound, so publication needs no new evictions.
        let handle = LoadedHandle {
            repo_id: k.clone(),
            quant: quant.as_str().to_string(),
            loaded_at: loaded_engine.loaded_at,
            bytes_resident,
        };

        let evicted = self.pool.insert(handle).map_err(HotSwapError::PoolRefused)?;
        debug_assert!(evicted.is_empty(), "retained publication exceeded its startup plan");

        // Admission-hook trigger (iter-212 / AC 5471).  Fire
        // `post_admit` AFTER `loader.load()` returns and BEFORE the
        // manager publishes the Arc into `engines`.  At call time the
        // Arc is held only by the manager's local `loaded_engine`
        // binding; the spiller may rehydrate KV state into the engine
        // before any handler can observe it.  An `Error(...)` outcome
        // MUST NOT block admission — the restore is best-effort.
        let outcome = self.spiller.post_admit(repo, quant, &loaded_engine);
        // ADR-005 Phase 4 reopen iter-213 (AC 5472): record outcome to
        // `hf2q_pool_kv_restores_total{repo,quant,outcome=...}`.
        if let Some(counters) = self.kv_counters.as_ref() {
            counters.record_restore(repo, quant, outcome);
        }

        self.engines.insert(k, Arc::clone(&loaded_engine));
        Ok(loaded_engine)
    }
}
