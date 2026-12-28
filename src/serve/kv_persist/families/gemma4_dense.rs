//! ADR-017 §B-dense.1 — `KvCacheSpill` impl for Gemma 4's dense F32/F16
//! K/V cache (`MlxModelWeights.dense_kvs`).
//!
//! ## What this module owns
//!
//! The byte codec for snapshotting and restoring one `(layer_rank,
//! token_range)` slice of Gemma 4's dense K/V cache. The Phase A.3
//! spiller (`crate::serve::kv_persist::spiller`) owns the on-disk
//! envelope + chain-hash + atomic-rename lifecycle; this module owns
//! the per-block payload format that rides inside the envelope body
//! AND the in-memory cache mutation needed to rehydrate the GPU
//! buffers on a fresh engine admission.
//!
//! ## Activation conditions
//!
//! All three must hold for this hook to do real work (vs. the
//! `Skipped` no-op path):
//!
//! 1. The loaded family is Gemma 4 / GemmaMoE (the operator-side
//!    family resolver registers this hook only for those repos).
//! 2. `--kv-persist PATH` wires the spiller chain at startup; without the
//!    typed path the hook never sees a trigger.
//! 3. `HF2Q_USE_DENSE=1` so the engine actually populates `dense_kvs`
//!    at decode (the F32-dense regime). Under TQ-active decode the
//!    hook still receives `post_admit` triggers but its restore is a
//!    no-op because TQ-active layers don't allocate `dense_kvs`.
//!    B-tq.1 is the symmetric hook for the TQ-active codec.
//!
//! ## Cache-shape constants captured at registration
//!
//! Phase C.1 builds the hook from `Gemma4Config` once per loaded
//! `(repo, quant)` pair. The shape (per-layer K/V head count, head
//! dim, layer types, sliding window, max-decode budget, dtype) is
//! immutable for the lifetime of the loaded weights, so capturing it
//! in the hook avoids a re-read of the engine's config on every
//! trigger AND lets the hook short-circuit on shape-mismatch payloads
//! before reaching the GPU.
//!
//! ## Ring-buffer write-pos recovery
//!
//! Sliding layers use a ring buffer keyed on `slot = tok_pos %
//! sliding_window`. Once the ring wraps (token position >=
//! sliding_window), the *physical slot order* no longer encodes the
//! oldest→newest token order — but attention is permutation-invariant
//! over the cached `(K, V)` set under a pure-causal mask, so the
//! restore writes payload bytes into the slot order they occupied
//! pre-eviction. The post-eviction write_pos is captured in
//! `pre_evict` and passed to `post_admit` via the `EngineHandle`'s
//! `Arc<RwLock<Vec<usize>>>` so the next decode step writes the
//! freshly-decoded token at the correct slot index.
//!
//! ## Post-admit-before-prefill allocation
//!
//! At engine admission, `dense_kvs` is `None` — `forward_prefill`
//! allocates it on the first prefill call (lines 274–285 of
//! `forward_prefill.rs`). The spiller's `post_admit` fires BEFORE
//! that first prefill, so this hook's `restore_block` must allocate
//! `dense_kvs` itself (mirroring the `forward_prefill` allocation
//! pattern exactly) before writing payload bytes back. Layers that
//! have no on-disk snapshot stay zero-filled; they'll be correctly
//! populated by the next prefill's per-layer KV write (a layer-by-
//! layer prefill always writes its full slot range; spilled state
//! for a layer is overwritten if-and-only-if the next prefix
//! disagrees, which by definition can't happen for the chain-hashed
//! prefix the spiller guarantees identity-equality on).
//!
//! ## Payload format (binary, little-endian, fixed schema)
//!
//! The payload bytes returned by `snapshot_block` and consumed by
//! `restore_block` are NOT the envelope (the spiller wraps these
//! bytes in an `EnvelopeHeader`); they're a self-describing per-
//! family blob:
//!
//! ```text
//! offset  size  field
//! ------  ----  ----------------------------------------
//!   0      4    magic = b"G4D1" (Gemma 4 dense, version 1)
//!   4      1    dtype tag (0 = F32, 1 = F16)
//!   5      1    is_sliding flag (0 = full-attention, 1 = sliding-ring)
//!   6      2    nkv_heads (u16 LE)
//!   8      2    head_dim   (u16 LE)
//!  10      4    capacity   (u32 LE) — slot count for the layer
//!  14      4    write_pos  (u32 LE) — sliding ring write_pos at
//!                          eviction; u32::MAX for full-attention
//!                          layers (sentinel — full-attn capacity is
//!                          dynamic so write_pos isn't meaningful).
//!  18      4    range_start (u32 LE) — token-position range start
//!  22      4    range_end   (u32 LE) — token-position range end
//!                                       (exclusive)
//!  26      4    k_byte_len  (u32 LE) — count of K bytes that follow
//!  30      4    v_byte_len  (u32 LE) — count of V bytes that follow
//!  34      k_byte_len bytes of K (head-major: nkv_heads × n_slots × head_dim)
//!  ..      v_byte_len bytes of V (same layout as K)
//! ```
//!
//! Both `k_byte_len` and `v_byte_len` equal `nkv_heads * n_slots *
//! head_dim * dtype_bytes` where `n_slots = range.end - range.start`
//! (capped at `capacity`). Header is 34 bytes total; the format is
//! self-describing so the hook can verify shape against its captured
//! config and reject mismatched payloads with `CodecErr` instead of
//! corrupting the cache.
//!
//! Ring-wrap blocks contain the K/V bytes in *token-position* order,
//! not *slot* order — so a restore reading sequentially from token
//! `range.start` to `range.end` gets monotonic content and can write
//! it into ring slots `[start..end] % capacity` without further
//! stitching. This matches how a contiguous decode trajectory writes
//! the cache in the first place.

use std::ops::Range;
use std::sync::{Arc, Mutex, RwLock};

use mlx_native::{DType, MlxBuffer, MlxDevice};

use crate::serve::api::engine::Engine;
use crate::serve::api::kv_spill_descriptor::{KvDType, KvSpillDescriptor};
use crate::serve::config::LayerType;
use crate::serve::kv_persist::format::BLOCK_TOKENS;
use crate::serve::kv_persist::spiller::KvCacheSpill;
use crate::serve::multi_model::SpillErrorKind;

/// 4-byte magic at the head of every payload — `b"G4D1"`. Lets the
/// hook reject cross-family payloads (e.g. a B-tq blob accidentally
/// surfaced via stale registry state) before any further parse.
pub const PAYLOAD_MAGIC: &[u8; 4] = b"G4D1";

/// Fixed-size header byte count (sum of fields above).
pub const PAYLOAD_HEADER_BYTES: usize = 34;

/// Sentinel `write_pos` used for full-attention (linear-cap) layers.
/// `u32::MAX` is unrepresentable as a real ring-write position
/// because `capacity <= MAX_POS_EMBED << u32::MAX` for every Gemma 4
/// configuration; reading this back signals "this layer was linear,
/// not ring".
const WRITE_POS_LINEAR_SENTINEL: u32 = u32::MAX;

/// Dtype tag stored in the payload header. Two values today; future
/// quant codecs (BF16, int8) extend this enum and bump the magic.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DtypeTag {
    F32 = 0,
    F16 = 1,
}

impl DtypeTag {
    fn from_dtype(dt: DType) -> Result<Self, SpillErrorKind> {
        match dt {
            DType::F32 => Ok(DtypeTag::F32),
            DType::F16 => Ok(DtypeTag::F16),
            // BF16 / U8 / U16 / U32 / I32 are not valid dense KV
            // dtypes for Gemma 4. The forward_prefill allocator only
            // ever picks F32 or F16 (line 260: `kv_dtype = if
            // use_f16_kv { F16 } else { F32 }`).
            _ => Err(SpillErrorKind::CodecErr),
        }
    }

    fn to_dtype(self) -> DType {
        match self {
            DtypeTag::F32 => DType::F32,
            DtypeTag::F16 => DType::F16,
        }
    }

    fn from_byte(b: u8) -> Result<Self, SpillErrorKind> {
        match b {
            0 => Ok(DtypeTag::F32),
            1 => Ok(DtypeTag::F16),
            _ => Err(SpillErrorKind::CodecErr),
        }
    }
}

/// Per-layer dense K/V buffer pair plus shape metadata. Mirrors
/// `crate::inference::models::gemma4::DenseKvBuffers` but lives here to keep
/// the hook independent of the engine's internal types — the C.1
/// wire-up will adapt via `From<&DenseKvBuffers>`.
///
/// Shape is `[nkv_heads, capacity, head_dim]`; element type is `dtype`.
#[derive(Debug)]
pub struct DenseKvBuffer {
    pub k: MlxBuffer,
    pub v: MlxBuffer,
    pub capacity: usize,
    pub is_sliding: bool,
}

/// Live engine handle. C.1 constructs this once per engine admission
/// and calls `set_engine_handle` on the registered hook. The hook
/// reads the device + dense_kvs through the handle on every
/// snapshot/restore call.
///
/// Held behind `Arc<RwLock<Option<EngineHandle>>>` inside the hook so
/// the trait's `&self` / `&mut self` dichotomy on snapshot vs. restore
/// can both reach the underlying state. The handle is replaced
/// (Some → None → Some on re-load) at engine admission/eviction
/// boundaries; stale handles never leak past `clear_engine_handle`.
///
/// `Clone` shares the underlying `MlxDevice` via `Arc`, the dense_kvs
/// slot via `Arc<RwLock<...>>`, and the write_positions via
/// `Arc<RwLock<...>>` — so all clones see the same live cache state.
#[derive(Clone)]
pub struct EngineHandle {
    /// Device used to allocate fresh K/V buffers on a restore-before-
    /// prefill admission. `MlxDevice` is `Send + Sync` but does not
    /// implement `Clone`, so we wrap in `Arc` to keep `EngineHandle`
    /// cheaply cloneable.
    pub device: Arc<MlxDevice>,
    /// Live dense_kvs slot. `None` before the first prefill (or
    /// before the first restore-side allocation). `Some` once any
    /// path has populated it.
    pub dense_kvs: Arc<RwLock<Option<Vec<DenseKvBuffer>>>>,
    /// Per-layer write_pos for ring-buffer recovery. Length equals
    /// `num_layers`; each element is the next slot index a sliding
    /// layer would write at decode (0..capacity). Full-attention
    /// layers store the sentinel `WRITE_POS_LINEAR_SENTINEL as
    /// usize` (cast back to u32 in the payload header).
    pub write_positions: Arc<RwLock<Vec<usize>>>,
}

impl std::fmt::Debug for EngineHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineHandle")
            .field("device", &self.device)
            .field(
                "dense_kvs_present",
                &self.dense_kvs.read().map(|g| g.is_some()).unwrap_or(false),
            )
            .field(
                "write_positions_len",
                &self.write_positions.read().map(|g| g.len()).unwrap_or(0),
            )
            .finish()
    }
}

/// Phase B-dense.1 `KvCacheSpill` impl for Gemma 4 dense F32/F16 K/V.
///
/// Construction is shape-only (no live engine state); the live engine
/// is wired in via [`Self::set_engine_handle`] at admission time. This
/// matches the spiller's registration model: the hook is registered
/// once per `(repo, quant)` and persists across evictions, but the
/// underlying `LoadedEngine` instance changes on every re-admit.
pub struct Gemma4DenseSpill {
    /// Live engine handle (B-dense.1 path). `None` between evict and
    /// admit cycles. `RwLock` so concurrent snapshot calls from the
    /// spiller's trigger sites don't serialize on a `Mutex`.
    ///
    /// **B-dense.2 follow-up**: the production code path uses
    /// `engine_arc` (below) instead. This `engine` slot is preserved
    /// for backwards compatibility with B-dense.1's tests +
    /// `EngineBindable::bind_engine` callers; when both `engine_arc`
    /// and `engine` are set, `engine_arc` wins.
    engine: Arc<RwLock<Option<EngineHandle>>>,

    /// Live `Engine` clone — Phase B-dense.2 follow-up production
    /// path. The factory's `try_from_engine_arc` populates this when
    /// it downcasts to `Arc<Engine>`; `snapshot_block` /
    /// `restore_block` prefer it over the B-dense.1 `engine` slot
    /// because the Engine's worker thread owns the live
    /// `MlxModelWeights.dense_kvs` and is the only path that can
    /// safely read/write it without crossing the worker boundary.
    ///
    /// **P0-bench fix 2026-05-04 (Closure iter-3)**: this slot stores
    /// an `Engine` value (cheap-clone of `Arc<EngineInner>`), NOT
    /// `Weak<Engine>` and NOT `Arc<Engine>`. The pre-iter-3 design
    /// stored `Weak<Engine>` to allow `LoaderWrapper::load`'s
    /// `Arc::try_unwrap` to succeed — but the resulting `Weak`
    /// could never `upgrade()` because no strong `Arc<Engine>`
    /// survives `try_unwrap` (the inner Engine is moved by-value
    /// into `LoadedEngine.engine`; the OUTER Arc is consumed). Net
    /// effect: every `snapshot_block` call returned None →
    /// SpillOutcome::Skipped → cache_dir empty after eviction. The
    /// fix exploits Engine's own `#[derive(Clone)]` + internal
    /// `inner: Arc<EngineInner>` topology: cloning Engine clones
    /// only the inner `Arc<EngineInner>` (the worker channel),
    /// which has no relationship to the OUTER `Arc<Engine>` that
    /// `try_unwrap` operates on. So the spill gets live worker
    /// access AND `try_unwrap` still succeeds.
    ///
    /// Lifecycle: the spill's `Engine` clone keeps the worker thread
    /// alive (via Arc<EngineInner> strong-count) until the spill is
    /// unregistered or replaced. This matches the per-model registration
    /// scope of the spiller (each loaded model has one persistent
    /// hook, not transient).
    engine_arc: Arc<RwLock<Option<Engine>>>,

    /// Per-layer attention type. Captured from `Gemma4Config` at
    /// registration. Length == num_layers.
    layer_types: Arc<Vec<LayerType>>,

    /// Per-layer KV-head count. For Gemma 4 sliding layers this is
    /// `num_key_value_heads`; for full-attention layers it's
    /// `num_global_key_value_heads`.
    nkv_heads: Arc<Vec<usize>>,

    /// Per-layer head dim. For Gemma 4 sliding layers this is
    /// `head_dim` (256); for full-attention layers it's
    /// `global_head_dim` (512).
    head_dim: Arc<Vec<usize>>,

    /// Shared dtype across all K/V layers. Gemma 4 uses one dtype
    /// for the whole cache: F32 by default, F16 under HF2Q_F16_KV=1.
    kv_dtype: DType,

    /// Sliding-window size. Drives ring-buffer capacity for sliding
    /// layers (`capacity == sliding_window`).
    sliding_window: usize,

    /// Max decode tokens budget. Drives linear capacity for full-
    /// attention layers (`capacity = seq_len + max_decode_tokens`,
    /// computed at restore time using the live prefill seq_len).
    /// Captured here so the restore allocator can reproduce the
    /// `forward_prefill` shape exactly.
    max_decode_tokens: usize,

    /// Number of attention layers. Equals `layer_types.len() ==
    /// nkv_heads.len() == head_dim.len()`.
    num_layers: usize,
}

/// Configuration bundle passed to [`Gemma4DenseSpill::new`]. All
/// fields are captured by value at registration; the hook owns its
/// own `Arc`-wrapped copies after construction.
#[derive(Debug, Clone)]
pub struct Gemma4DenseConfig {
    pub layer_types: Vec<LayerType>,
    pub nkv_heads: Vec<usize>,
    pub head_dim: Vec<usize>,
    pub kv_dtype: DType,
    pub sliding_window: usize,
    pub max_decode_tokens: usize,
}

impl Gemma4DenseConfig {
    /// Phase B-dense.2 follow-up — convert from a runtime
    /// [`KvSpillDescriptor`] (snapshot of live `MlxModelWeights`).
    /// The two structures carry the same fields; this conversion
    /// translates between the two stable surfaces. Used by
    /// [`Gemma4DenseSpill::new_with_engine`].
    pub fn from_descriptor(d: &KvSpillDescriptor) -> Self {
        Self {
            layer_types: d.layer_types.clone(),
            nkv_heads: d.nkv_heads.clone(),
            head_dim: d.head_dim.clone(),
            kv_dtype: match d.kv_dtype {
                KvDType::F32 => DType::F32,
                KvDType::F16 => DType::F16,
            },
            sliding_window: d.sliding_window,
            max_decode_tokens: d.max_decode_tokens,
        }
    }
}

impl Gemma4DenseSpill {
    /// Build a hook from shape-only config. No live engine state is
    /// captured here — call [`Self::set_engine_handle`] at admission
    /// time before the first `pre_evict` / `post_admit` trigger.
    ///
    /// Returns an error iff the shape vectors disagree on length
    /// (defensive — every C.1 caller will pull these from a single
    /// `Gemma4Config` so they should always agree).
    pub fn new(cfg: Gemma4DenseConfig) -> Result<Self, SpillErrorKind> {
        if cfg.layer_types.len() != cfg.nkv_heads.len()
            || cfg.layer_types.len() != cfg.head_dim.len()
        {
            return Err(SpillErrorKind::CodecErr);
        }
        let num_layers = cfg.layer_types.len();
        // Validate dtype is one we can encode without further work.
        let _tag = DtypeTag::from_dtype(cfg.kv_dtype)?;
        Ok(Self {
            engine: Arc::new(RwLock::new(None)),
            engine_arc: Arc::new(RwLock::new(None)),
            layer_types: Arc::new(cfg.layer_types),
            nkv_heads: Arc::new(cfg.nkv_heads),
            head_dim: Arc::new(cfg.head_dim),
            kv_dtype: cfg.kv_dtype,
            sliding_window: cfg.sliding_window,
            max_decode_tokens: cfg.max_decode_tokens,
            num_layers,
        })
    }

    /// Phase B-dense.2 follow-up — construct a spill from a
    /// `KvSpillDescriptor` (read off a live `Engine`) plus the live
    /// `Arc<Engine>` itself. The descriptor carries the immutable
    /// shape config; the Arc<Engine> is the worker bridge for
    /// snapshot/restore byte access.
    ///
    /// This is the production constructor used by
    /// [`Gemma4DenseSpillFactory::try_from_engine_arc`]. The
    /// B-dense.1 [`Self::new`] + [`Self::set_engine_handle`] path is
    /// preserved for backwards compat with B-dense.1's tests +
    /// EngineBindable callers.
    pub fn new_with_engine(
        descriptor: KvSpillDescriptor,
        engine: Arc<Engine>,
    ) -> Result<Self, SpillErrorKind> {
        let cfg = Gemma4DenseConfig::from_descriptor(&descriptor);
        let spill = Self::new(cfg)?;
        // Set engine_arc directly — the spill is freshly constructed
        // so no concurrent snapshot calls can be in flight.
        // P0 fix 2026-05-01: downgrade to Weak<Engine>; the spill
        // observes the engine's lifetime, it does not own it.
        {
            let mut g = spill
                .engine_arc
                .write()
                .map_err(|_| SpillErrorKind::CodecErr)?;
            // ADR-017 Closure iter-3: clone Engine value (cheap),
            // not Arc::downgrade — see field-level comment.
            *g = Some((*engine).clone());
        }
        Ok(spill)
    }

    /// Phase B-dense.2 follow-up — set/replace the live engine
    /// reference. Mirrors [`Self::set_engine_handle`] for the
    /// production path. Subsequent calls overwrite the prior engine.
    ///
    /// **P0 fix 2026-05-01**: stores `Weak<Engine>` (downgraded from
    /// the supplied `Arc<Engine>`) so the spill does NOT retain a
    /// strong reference. This is mandatory for
    /// `LoaderWrapper::load`'s `Arc::try_unwrap` recovery path; any
    /// retained strong Arc aborts pre-warm with the EngineBindable
    /// contract-violation error. Call sites continue to pass
    /// `Arc<Engine>` (zero ergonomic change).
    pub fn set_engine_arc(&self, engine: Arc<Engine>) {
        // ADR-017 Closure iter-3 (2026-05-04): clone the inner
        // Engine value (cheap — only clones inner Arc<EngineInner>).
        // We deliberately do NOT downgrade the OUTER Arc<Engine>
        // because Weak<Engine>::upgrade() always returns None after
        // LoaderWrapper::load's Arc::try_unwrap consumes the outer
        // Arc — see the field-level doc comment for the full
        // rationale.
        let cloned: Engine = (*engine).clone();
        let mut g = self
            .engine_arc
            .write()
            .expect("Gemma4DenseSpill::engine_arc RwLock poisoned");
        *g = Some(cloned);
    }

    /// Phase B-dense.2 follow-up — drop the live `Arc<Engine>` slot.
    /// Mirrors [`Self::clear_engine_handle`].
    pub fn clear_engine_arc(&self) {
        let mut g = self
            .engine_arc
            .write()
            .expect("Gemma4DenseSpill::engine_arc RwLock poisoned");
        *g = None;
    }

    /// Wire a live engine handle. Called by Phase C.1's `cmd_serve`
    /// at engine-admit time, BEFORE the spiller's `post_admit` fires.
    /// Subsequent calls overwrite the prior handle (the freshest
    /// admission wins).
    pub fn set_engine_handle(&self, handle: EngineHandle) {
        let mut g = self
            .engine
            .write()
            .expect("Gemma4DenseSpill::engine RwLock poisoned");
        *g = Some(handle);
    }

    /// Drop the engine handle (e.g. after eviction). Subsequent
    /// `snapshot_block` calls return `None` (Skipped) until the next
    /// `set_engine_handle`.
    pub fn clear_engine_handle(&self) {
        let mut g = self
            .engine
            .write()
            .expect("Gemma4DenseSpill::engine RwLock poisoned");
        *g = None;
    }

    /// Shape introspection: how many layers this hook manages.
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Shape introspection: dtype of K/V elements.
    pub fn kv_dtype(&self) -> DType {
        self.kv_dtype
    }

    /// Per-layer capacity (slot count) — matches the
    /// `forward_prefill.rs:274–285` allocator. Sliding layers use
    /// `sliding_window`; full-attention layers use a linear capacity
    /// derived from `seq_len + max_decode_tokens`. The seq_len is
    /// not known at registration; the restore allocator passes it in.
    fn capacity_for_layer(&self, layer_idx: usize, seq_len: usize) -> usize {
        match self.layer_types[layer_idx] {
            LayerType::Sliding => self.sliding_window,
            LayerType::Full => seq_len.saturating_add(self.max_decode_tokens),
        }
    }

    /// Allocate one layer's `DenseKvBuffer` mirroring the prefill
    /// allocator (`forward_prefill.rs:274–285`). Returns
    /// `SpillErrorKind::IoErr` on Metal allocation failure (rare;
    /// surfaces as OOM at the GPU level).
    fn alloc_layer(
        &self,
        device: &MlxDevice,
        layer_idx: usize,
        seq_len: usize,
    ) -> Result<DenseKvBuffer, SpillErrorKind> {
        let nkv = self.nkv_heads[layer_idx];
        let hd = self.head_dim[layer_idx];
        let is_sliding = self.layer_types[layer_idx] == LayerType::Sliding;
        let capacity = self.capacity_for_layer(layer_idx, seq_len);
        let n = nkv * capacity * hd;
        let elem_bytes = self.kv_dtype.size_of();
        let byte_len = n * elem_bytes;
        let k = device
            .alloc_buffer(byte_len, self.kv_dtype, vec![nkv, capacity, hd])
            .map_err(|_| SpillErrorKind::IoErr)?;
        let v = device
            .alloc_buffer(byte_len, self.kv_dtype, vec![nkv, capacity, hd])
            .map_err(|_| SpillErrorKind::IoErr)?;
        Ok(DenseKvBuffer {
            k,
            v,
            capacity,
            is_sliding,
        })
    }

    /// Allocate every layer, mirroring `forward_prefill.rs:274–285`'s
    /// loop. `seq_len_hint` drives the full-attention linear capacity;
    /// for the restore-before-prefill case we pass `0` so capacity
    /// equals `max_decode_tokens` (the next prefill will reallocate
    /// at its real seq_len when we drop this allocation — but as long
    /// as the spilled tokens fit, restore stays correct).
    ///
    /// The restore-allocate-then-prefill-reallocate pattern is the
    /// price of `post_admit` firing before the engine knows its next
    /// prefix length. The next-prefill reallocation is unconditional
    /// in `forward_prefill.rs:274–285` (`Vec::with_capacity` resets
    /// `dense_kvs`); our pre-allocated buffers are dropped at that
    /// point. To avoid the realloc churn, the restore writes content
    /// directly into where the prefill allocator would write — but
    /// since we don't know the prefill's seq_len in advance, the
    /// safest correctness-first choice is "allocate now, let prefill
    /// realloc and re-populate". B-dense.2's parity matrix locks in
    /// that the realloc + repopulate cycle still produces byte-exact
    /// decode tokens.
    ///
    /// For sliding layers the capacity is invariant under seq_len so
    /// restore-allocated buffers survive prefill unchanged.
    fn alloc_all_layers(
        &self,
        device: &MlxDevice,
        seq_len_hint: usize,
    ) -> Result<Vec<DenseKvBuffer>, SpillErrorKind> {
        let mut out = Vec::with_capacity(self.num_layers);
        for li in 0..self.num_layers {
            out.push(self.alloc_layer(device, li, seq_len_hint)?);
        }
        Ok(out)
    }

    /// Convert the per-layer write_pos (or sentinel) to its on-disk
    /// u32 representation.
    fn pack_write_pos(&self, layer_idx: usize, raw: usize) -> u32 {
        match self.layer_types[layer_idx] {
            LayerType::Sliding => {
                // Defensively cap at capacity to avoid surprises if
                // the engine over-shoots. Real sliding layers always
                // hold `write_pos < capacity`.
                let cap = self.sliding_window as u32;
                let v = (raw as u32).min(cap.saturating_sub(1));
                if cap == 0 {
                    0
                } else {
                    v
                }
            }
            LayerType::Full => WRITE_POS_LINEAR_SENTINEL,
        }
    }

    /// Validate decoded payload-header fields against this hook's
    /// captured config. Returns `CodecErr` on any mismatch.
    fn validate_header(
        &self,
        layer_rank: usize,
        hdr: &PayloadHeader,
    ) -> Result<(), SpillErrorKind> {
        if layer_rank >= self.num_layers {
            return Err(SpillErrorKind::CodecErr);
        }
        if hdr.dtype.to_dtype() != self.kv_dtype {
            return Err(SpillErrorKind::CodecErr);
        }
        let want_sliding = self.layer_types[layer_rank] == LayerType::Sliding;
        if hdr.is_sliding != want_sliding {
            return Err(SpillErrorKind::CodecErr);
        }
        if hdr.nkv_heads as usize != self.nkv_heads[layer_rank] {
            return Err(SpillErrorKind::CodecErr);
        }
        if hdr.head_dim as usize != self.head_dim[layer_rank] {
            return Err(SpillErrorKind::CodecErr);
        }
        if hdr.range_start > hdr.range_end {
            return Err(SpillErrorKind::CodecErr);
        }
        Ok(())
    }
}

/// Decoded payload-header view. `from_bytes` parses the on-disk
/// 34-byte header; `encode_into` writes it back. Both fail on
/// malformed input via `CodecErr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PayloadHeader {
    dtype: DtypeTag,
    is_sliding: bool,
    nkv_heads: u16,
    head_dim: u16,
    capacity: u32,
    write_pos: u32,
    range_start: u32,
    range_end: u32,
    k_byte_len: u32,
    v_byte_len: u32,
}

impl PayloadHeader {
    fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(PAYLOAD_MAGIC);
        out.push(self.dtype as u8);
        out.push(if self.is_sliding { 1 } else { 0 });
        out.extend_from_slice(&self.nkv_heads.to_le_bytes());
        out.extend_from_slice(&self.head_dim.to_le_bytes());
        out.extend_from_slice(&self.capacity.to_le_bytes());
        out.extend_from_slice(&self.write_pos.to_le_bytes());
        out.extend_from_slice(&self.range_start.to_le_bytes());
        out.extend_from_slice(&self.range_end.to_le_bytes());
        out.extend_from_slice(&self.k_byte_len.to_le_bytes());
        out.extend_from_slice(&self.v_byte_len.to_le_bytes());
    }

    fn from_bytes(buf: &[u8]) -> Result<Self, SpillErrorKind> {
        if buf.len() < PAYLOAD_HEADER_BYTES {
            return Err(SpillErrorKind::CodecErr);
        }
        if &buf[0..4] != PAYLOAD_MAGIC.as_slice() {
            return Err(SpillErrorKind::CodecErr);
        }
        let dtype = DtypeTag::from_byte(buf[4])?;
        let is_sliding = match buf[5] {
            0 => false,
            1 => true,
            _ => return Err(SpillErrorKind::CodecErr),
        };
        let nkv_heads = u16::from_le_bytes([buf[6], buf[7]]);
        let head_dim = u16::from_le_bytes([buf[8], buf[9]]);
        let capacity = u32::from_le_bytes([buf[10], buf[11], buf[12], buf[13]]);
        let write_pos = u32::from_le_bytes([buf[14], buf[15], buf[16], buf[17]]);
        let range_start = u32::from_le_bytes([buf[18], buf[19], buf[20], buf[21]]);
        let range_end = u32::from_le_bytes([buf[22], buf[23], buf[24], buf[25]]);
        let k_byte_len = u32::from_le_bytes([buf[26], buf[27], buf[28], buf[29]]);
        let v_byte_len = u32::from_le_bytes([buf[30], buf[31], buf[32], buf[33]]);
        Ok(Self {
            dtype,
            is_sliding,
            nkv_heads,
            head_dim,
            capacity,
            write_pos,
            range_start,
            range_end,
            k_byte_len,
            v_byte_len,
        })
    }
}

/// Compute the per-token byte stride for a `(nkv_heads, head_dim,
/// dtype)` triple. One token's K (or V) state spans
/// `nkv_heads * head_dim * dtype_bytes` bytes.
fn token_stride_bytes(nkv_heads: usize, head_dim: usize, dtype: DType) -> usize {
    nkv_heads * head_dim * dtype.size_of()
}

/// Read a contiguous run of tokens from a head-major K (or V) buffer
/// in *token-position* order. For sliding (ring) layers the run may
/// wrap the ring boundary — in that case we emit two segments
/// concatenated in token order (first segment from
/// `[start_slot..capacity)`, second from `[0..end_slot)`).
///
/// The buffer layout is `[nkv_heads, capacity, head_dim]` row-major,
/// so token position `tok` of head `h` lives at byte offset
/// `(h * capacity + (tok % capacity)) * head_dim * dtype_bytes`.
/// Reading "token tok across all heads" requires gathering one
/// `head_dim * dtype_bytes` chunk from each head — we do this by
/// looping heads on the outside and tokens on the inside.
///
/// Output layout matches the buffer: `[nkv_heads, n_tokens,
/// head_dim]` head-major. So for a contiguous range we can copy
/// `nkv_heads` strided runs directly.
fn read_kv_range_to_bytes(
    src: &MlxBuffer,
    nkv_heads: usize,
    capacity: usize,
    head_dim: usize,
    dtype: DType,
    is_sliding: bool,
    range: Range<u32>,
) -> Result<Vec<u8>, SpillErrorKind> {
    let n_tokens = (range.end - range.start) as usize;
    let elem_bytes = dtype.size_of();
    let head_stride_bytes = capacity * head_dim * elem_bytes;
    let tok_chunk_bytes = head_dim * elem_bytes;

    // SAFETY contract on as_slice<u8>: caller upholds "no GPU command
    // buffer that writes this buffer is currently in flight". The
    // spiller's eviction trigger fires from `HotSwapManager::evict` /
    // `load_or_get` after the engine's prefill+decode loop has
    // returned to idle, so all GPU work is drained.
    let src_bytes: &[u8] = src.as_slice::<u8>().map_err(|_| SpillErrorKind::CodecErr)?;
    let expected_bytes = nkv_heads * capacity * head_dim * elem_bytes;
    if src_bytes.len() < expected_bytes {
        return Err(SpillErrorKind::CodecErr);
    }

    let mut out = Vec::with_capacity(nkv_heads * n_tokens * tok_chunk_bytes);

    if is_sliding {
        // Ring-buffer read: emit tokens in token-position order.
        // For each head, loop the tokens [range.start..range.end]
        // and read `slot = tok % capacity`. Two contiguous segments
        // when the range wraps; one when it doesn't.
        if capacity == 0 {
            return Err(SpillErrorKind::CodecErr);
        }
        for h in 0..nkv_heads {
            let head_base = h * head_stride_bytes;
            for tok in range.start..range.end {
                let slot = (tok as usize) % capacity;
                let off = head_base + slot * tok_chunk_bytes;
                let end = off + tok_chunk_bytes;
                if end > src_bytes.len() {
                    return Err(SpillErrorKind::CodecErr);
                }
                out.extend_from_slice(&src_bytes[off..end]);
            }
        }
    } else {
        // Linear (full-attention) layer: tokens are stored at slot
        // == position. The spiller's caller bounds the range to the
        // populated prefix, so we trust that here. A monotonic loop
        // over heads × tokens emits the same shape as the ring path.
        for h in 0..nkv_heads {
            let head_base = h * head_stride_bytes;
            for tok in range.start..range.end {
                let slot = tok as usize;
                if slot >= capacity {
                    return Err(SpillErrorKind::CodecErr);
                }
                let off = head_base + slot * tok_chunk_bytes;
                let end = off + tok_chunk_bytes;
                if end > src_bytes.len() {
                    return Err(SpillErrorKind::CodecErr);
                }
                out.extend_from_slice(&src_bytes[off..end]);
            }
        }
    }

    Ok(out)
}

/// Write a contiguous run of tokens into a head-major K (or V)
/// buffer in *token-position* order — the inverse of
/// [`read_kv_range_to_bytes`]. Sliding layers write into ring slots
/// `[start..end] % capacity`; full-attention layers write into
/// `slot == position`.
fn write_bytes_into_kv_range(
    dst: &mut MlxBuffer,
    nkv_heads: usize,
    capacity: usize,
    head_dim: usize,
    dtype: DType,
    is_sliding: bool,
    range: Range<u32>,
    payload: &[u8],
) -> Result<(), SpillErrorKind> {
    let n_tokens = (range.end - range.start) as usize;
    let elem_bytes = dtype.size_of();
    let head_stride_bytes = capacity * head_dim * elem_bytes;
    let tok_chunk_bytes = head_dim * elem_bytes;
    let expected_payload = nkv_heads * n_tokens * tok_chunk_bytes;
    if payload.len() != expected_payload {
        return Err(SpillErrorKind::CodecErr);
    }
    let dst_bytes: &mut [u8] = dst
        .as_mut_slice::<u8>()
        .map_err(|_| SpillErrorKind::CodecErr)?;
    let dst_total = nkv_heads * capacity * head_dim * elem_bytes;
    if dst_bytes.len() < dst_total {
        return Err(SpillErrorKind::CodecErr);
    }

    if is_sliding {
        if capacity == 0 {
            return Err(SpillErrorKind::CodecErr);
        }
        let mut payload_off = 0usize;
        for h in 0..nkv_heads {
            let head_base = h * head_stride_bytes;
            for tok in range.start..range.end {
                let slot = (tok as usize) % capacity;
                let off = head_base + slot * tok_chunk_bytes;
                let end = off + tok_chunk_bytes;
                if end > dst_bytes.len() {
                    return Err(SpillErrorKind::CodecErr);
                }
                dst_bytes[off..end]
                    .copy_from_slice(&payload[payload_off..payload_off + tok_chunk_bytes]);
                payload_off += tok_chunk_bytes;
            }
        }
    } else {
        let mut payload_off = 0usize;
        for h in 0..nkv_heads {
            let head_base = h * head_stride_bytes;
            for tok in range.start..range.end {
                let slot = tok as usize;
                if slot >= capacity {
                    return Err(SpillErrorKind::CodecErr);
                }
                let off = head_base + slot * tok_chunk_bytes;
                let end = off + tok_chunk_bytes;
                if end > dst_bytes.len() {
                    return Err(SpillErrorKind::CodecErr);
                }
                dst_bytes[off..end]
                    .copy_from_slice(&payload[payload_off..payload_off + tok_chunk_bytes]);
                payload_off += tok_chunk_bytes;
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Phase B-dense.2 follow-up — Arc<Engine> worker-bridge helpers
// ---------------------------------------------------------------------------

impl Gemma4DenseSpill {
    /// Snapshot via the `Arc<Engine>` worker bridge. The Engine's
    /// worker thread reads `dense_kvs[layer_rank].k.as_slice::<u8>()`
    /// directly and replies with K+V bytes plus per-layer shape.
    ///
    /// Returns `None` (Skipped) when the worker reports
    /// `Ok(None)` (no prefill yet) OR when any I/O / shape error
    /// surfaces — matches the existing snapshot_block None-on-error
    /// contract.
    fn snapshot_via_engine(
        &self,
        engine: &Engine,
        layer_rank: usize,
        range: Range<u32>,
    ) -> Option<Vec<u8>> {
        let n_tokens = (range.end - range.start) as usize;
        let nkv_expected = self.nkv_heads[layer_rank];
        let hd_expected = self.head_dim[layer_rank];
        let is_sliding_expected = self.layer_types[layer_rank] == LayerType::Sliding;

        // Send the request. Errors → None (skip).
        let snap = engine
            .request_kv_snapshot(layer_rank, range.clone())
            .ok()??;

        // Validate worker-reported shape against captured config.
        if snap.nkv_heads as usize != nkv_expected {
            return None;
        }
        if snap.head_dim as usize != hd_expected {
            return None;
        }
        if snap.is_sliding != is_sliding_expected {
            return None;
        }
        let capacity = snap.capacity as usize;
        if capacity == 0 {
            return None;
        }
        // Worker-side n_tokens vs spiller-side n_tokens.
        let expected_kv_bytes = nkv_expected * n_tokens * hd_expected * self.kv_dtype.size_of();
        if snap.k.len() != expected_kv_bytes || snap.v.len() != expected_kv_bytes {
            return None;
        }

        // Build the same payload header `gemma4_dense.rs` already
        // produces in the EngineHandle path so the on-disk envelope
        // is byte-identical regardless of which path produced it.
        let dtype_tag = DtypeTag::from_dtype(self.kv_dtype).ok()?;
        let header = PayloadHeader {
            dtype: dtype_tag,
            is_sliding: is_sliding_expected,
            nkv_heads: snap.nkv_heads,
            head_dim: snap.head_dim,
            capacity: snap.capacity,
            write_pos: if is_sliding_expected {
                self.pack_write_pos(layer_rank, snap.write_pos as usize)
            } else {
                snap.write_pos
            },
            range_start: range.start,
            range_end: range.end,
            k_byte_len: snap.k.len() as u32,
            v_byte_len: snap.v.len() as u32,
        };
        let mut out = Vec::with_capacity(PAYLOAD_HEADER_BYTES + snap.k.len() + snap.v.len());
        header.encode_into(&mut out);
        out.extend_from_slice(&snap.k);
        out.extend_from_slice(&snap.v);
        Some(out)
    }

    /// Restore via the `Arc<Engine>` worker bridge. The header has
    /// already been parsed + validated by the caller; this method
    /// splits the payload body into K + V slices and forwards to
    /// `Engine::request_kv_restore`.
    fn restore_via_engine(
        &self,
        engine: &Engine,
        layer_rank: usize,
        range: Range<u32>,
        hdr: &PayloadHeader,
        payload: &[u8],
    ) -> Result<(), SpillErrorKind> {
        // Validate range agreement (already partly done by caller's
        // validate_header but we need n_tokens for the body split).
        let n_tokens_payload = (hdr.range_end - hdr.range_start) as usize;
        let n_tokens_spiller = (range.end - range.start) as usize;
        if n_tokens_payload != n_tokens_spiller {
            return Err(SpillErrorKind::CodecErr);
        }
        // Validate body length.
        let stride = token_stride_bytes(
            hdr.nkv_heads as usize,
            hdr.head_dim as usize,
            hdr.dtype.to_dtype(),
        );
        let expected_kv = n_tokens_payload * stride;
        if hdr.k_byte_len as usize != expected_kv || hdr.v_byte_len as usize != expected_kv {
            return Err(SpillErrorKind::CodecErr);
        }
        let body_start = PAYLOAD_HEADER_BYTES;
        let body_total = hdr.k_byte_len as usize + hdr.v_byte_len as usize;
        if payload.len() != body_start + body_total {
            return Err(SpillErrorKind::CodecErr);
        }
        // Split body into K + V.
        let body = &payload[body_start..];
        let k_slice = body[..hdr.k_byte_len as usize].to_vec();
        let v_slice = body[hdr.k_byte_len as usize..].to_vec();

        // Route to worker.
        engine
            .request_kv_restore(layer_rank, range, k_slice, v_slice, hdr.write_pos)
            .map_err(|_| SpillErrorKind::IoErr)
    }
}

impl KvCacheSpill for Gemma4DenseSpill {
    fn block_alignment(&self) -> u32 {
        BLOCK_TOKENS
    }

    fn snapshot_block(&self, layer_rank: usize, range: Range<u32>) -> Option<Vec<u8>> {
        // 1. Bounds + sanity checks.
        if layer_rank >= self.num_layers {
            return None;
        }
        if range.end <= range.start {
            return None;
        }

        // 2a. Phase B-dense.2 follow-up: production path — prefer the
        //     `Arc<Engine>` worker bridge if set. The Engine's worker
        //     thread is the sole owner of `MlxModelWeights.dense_kvs`
        //     and the only safe path that does not require crossing
        //     the worker boundary.
        //
        //     P0 fix 2026-05-01: the slot now holds `Weak<Engine>`;
        //     `.upgrade()` to a temporary `Arc<Engine>` for this call.
        //     If the engine has been dropped (`None`), fall through to
        //     the EngineHandle path (which itself short-circuits to
        //     None when unset → Skipped no-op).
        if let Some(engine) = self
            .engine_arc
            .read()
            .ok()
            .and_then(|g| g.as_ref().cloned())
        {
            return self.snapshot_via_engine(&engine, layer_rank, range);
        }

        // 2b. B-dense.1 fallback — EngineHandle path. Preserved for
        //     backwards compat with B-dense.1's tests + the
        //     `EngineBindable::bind_engine` Arc<EngineHandle> contract.
        let engine_guard = self.engine.read().ok()?;
        let engine = engine_guard.as_ref()?;

        // 3. Read dense_kvs.
        let kvs_guard = engine.dense_kvs.read().ok()?;
        let kvs = kvs_guard.as_ref()?;
        if layer_rank >= kvs.len() {
            return None;
        }
        let layer = &kvs[layer_rank];

        // 4. Validate layer shape against captured config.
        let nkv = self.nkv_heads[layer_rank];
        let hd = self.head_dim[layer_rank];
        let is_sliding = self.layer_types[layer_rank] == LayerType::Sliding;
        if layer.is_sliding != is_sliding {
            return None;
        }
        let capacity = layer.capacity;
        if capacity == 0 {
            return None;
        }
        // Sliding: range must fit within capacity (a snapshot can't
        // exceed the ring's storage). Full-attn: range must fit within
        // capacity. Both checks collapse to one here.
        let n_tokens = (range.end - range.start) as usize;
        if n_tokens > capacity {
            return None;
        }

        // 5. Read K/V byte ranges from GPU buffer (zero-copy on
        //    StorageModeShared via as_slice<u8>).
        let k_bytes = read_kv_range_to_bytes(
            &layer.k,
            nkv,
            capacity,
            hd,
            self.kv_dtype,
            is_sliding,
            range.clone(),
        )
        .ok()?;
        let v_bytes = read_kv_range_to_bytes(
            &layer.v,
            nkv,
            capacity,
            hd,
            self.kv_dtype,
            is_sliding,
            range.clone(),
        )
        .ok()?;

        // 6. Read write_pos for sliding layers.
        let raw_pos = engine
            .write_positions
            .read()
            .ok()
            .and_then(|g| g.get(layer_rank).copied())
            .unwrap_or(0);
        let packed_pos = self.pack_write_pos(layer_rank, raw_pos);

        // 7. Build payload header + body.
        let dtype_tag = DtypeTag::from_dtype(self.kv_dtype).ok()?;
        let header = PayloadHeader {
            dtype: dtype_tag,
            is_sliding,
            nkv_heads: nkv as u16,
            head_dim: hd as u16,
            capacity: capacity as u32,
            write_pos: packed_pos,
            range_start: range.start,
            range_end: range.end,
            k_byte_len: k_bytes.len() as u32,
            v_byte_len: v_bytes.len() as u32,
        };

        // Sanity: K/V byte counts must match the
        // `nkv * n_tokens * head_dim * dtype_bytes` formula.
        let stride = token_stride_bytes(nkv, hd, self.kv_dtype);
        let expected = nkv * n_tokens * stride / nkv;
        // Above simplifies to n_tokens * stride; written verbosely
        // for reviewer clarity.
        let _ = expected;
        let expected_kv_bytes = nkv * n_tokens * hd * self.kv_dtype.size_of();
        if k_bytes.len() != expected_kv_bytes || v_bytes.len() != expected_kv_bytes {
            return None;
        }

        let mut out = Vec::with_capacity(PAYLOAD_HEADER_BYTES + k_bytes.len() + v_bytes.len());
        header.encode_into(&mut out);
        out.extend_from_slice(&k_bytes);
        out.extend_from_slice(&v_bytes);
        Some(out)
    }

    fn restore_block(
        &mut self,
        layer_rank: usize,
        range: Range<u32>,
        payload: &[u8],
    ) -> Result<(), SpillErrorKind> {
        // 1. Parse header.
        let hdr = PayloadHeader::from_bytes(payload)?;

        // 2. Validate against captured config.
        self.validate_header(layer_rank, &hdr)?;

        // 2a. Phase B-dense.2 follow-up: production path — prefer the
        //     `Arc<Engine>` worker bridge if set.
        //
        //     P0 fix 2026-05-01: slot is `Weak<Engine>`; upgrade to a
        //     temporary strong Arc here. Dropped engine ⇒ fall through
        //     to EngineHandle path; the contract is best-effort
        //     restore, never an error from a missing engine.
        if let Some(engine_arc) = self
            .engine_arc
            .read()
            .ok()
            .and_then(|g| g.as_ref().cloned())
        {
            return self.restore_via_engine(&engine_arc, layer_rank, range, &hdr, payload);
        }

        // 3. Validate range agrees with payload header. The spiller
        //    passes `0..n_tokens` derived from `EnvelopeHeader.n_tokens`
        //    (A.3 contract), so the payload's own range fields are
        //    the authoritative slot range; we trust them and assert
        //    the spiller's range matches in `n_tokens`.
        let n_tokens_payload = (hdr.range_end - hdr.range_start) as usize;
        let n_tokens_spiller = (range.end - range.start) as usize;
        if n_tokens_payload != n_tokens_spiller {
            return Err(SpillErrorKind::CodecErr);
        }

        // 4. Validate body length.
        let stride = token_stride_bytes(
            hdr.nkv_heads as usize,
            hdr.head_dim as usize,
            hdr.dtype.to_dtype(),
        );
        let expected_kv = n_tokens_payload * stride;
        if hdr.k_byte_len as usize != expected_kv || hdr.v_byte_len as usize != expected_kv {
            return Err(SpillErrorKind::CodecErr);
        }
        let body_start = PAYLOAD_HEADER_BYTES;
        let body_total = hdr.k_byte_len as usize + hdr.v_byte_len as usize;
        if payload.len() != body_start + body_total {
            return Err(SpillErrorKind::CodecErr);
        }

        // 5. Engine handle present? Without a handle the restore
        //    cannot mutate any cache; surface as CodecErr (the
        //    spiller's contract is "errors come back here", and
        //    a missing handle at restore time is a configuration
        //    bug — Phase C.1 wires the handle BEFORE post_admit
        //    fires).
        let engine_guard = self.engine.read().map_err(|_| SpillErrorKind::CodecErr)?;
        let engine = engine_guard.as_ref().ok_or(SpillErrorKind::CodecErr)?;

        // 6. Allocate dense_kvs if absent. The spiller fires
        //    post_admit BEFORE the first prefill, at which point the
        //    engine's dense_kvs is still None.
        {
            let mut kvs_guard = engine
                .dense_kvs
                .write()
                .map_err(|_| SpillErrorKind::CodecErr)?;
            if kvs_guard.is_none() {
                let layers = self.alloc_all_layers(&engine.device, 0)?;
                *kvs_guard = Some(layers);
                // Resize write_positions to match if needed.
                let mut wp = engine
                    .write_positions
                    .write()
                    .map_err(|_| SpillErrorKind::CodecErr)?;
                if wp.len() != self.num_layers {
                    wp.clear();
                    wp.resize(self.num_layers, 0);
                }
            }
        }

        // 7. Validate the freshly-allocated (or already-allocated)
        //    layer's capacity matches the payload's recorded
        //    capacity. Sliding capacity is fixed at sliding_window so
        //    must match exactly. Full-attn capacity may differ
        //    (allocator used seq_len_hint=0 → cap = max_decode_tokens)
        //    but only need to be at least as large as the payload's
        //    range_end. CodecErr otherwise.
        let mut kvs_guard = engine
            .dense_kvs
            .write()
            .map_err(|_| SpillErrorKind::CodecErr)?;
        let kvs = kvs_guard.as_mut().ok_or(SpillErrorKind::CodecErr)?;
        if layer_rank >= kvs.len() {
            return Err(SpillErrorKind::CodecErr);
        }
        let layer = &mut kvs[layer_rank];
        let nkv = hdr.nkv_heads as usize;
        let hd = hdr.head_dim as usize;
        let dtype = hdr.dtype.to_dtype();
        if hdr.is_sliding {
            if layer.capacity != hdr.capacity as usize {
                return Err(SpillErrorKind::CodecErr);
            }
        } else if (layer.capacity as u32) < hdr.range_end {
            return Err(SpillErrorKind::CodecErr);
        }

        // 8. Memcpy K + V payload chunks into ring/linear slots.
        let body = &payload[body_start..];
        let k_slice = &body[..hdr.k_byte_len as usize];
        let v_slice = &body[hdr.k_byte_len as usize..];
        write_bytes_into_kv_range(
            &mut layer.k,
            nkv,
            layer.capacity,
            hd,
            dtype,
            hdr.is_sliding,
            range.clone(),
            k_slice,
        )?;
        write_bytes_into_kv_range(
            &mut layer.v,
            nkv,
            layer.capacity,
            hd,
            dtype,
            hdr.is_sliding,
            range.clone(),
            v_slice,
        )?;

        // 9. Restore write_pos for sliding layers.
        if hdr.is_sliding && hdr.write_pos != WRITE_POS_LINEAR_SENTINEL {
            let mut wp = engine
                .write_positions
                .write()
                .map_err(|_| SpillErrorKind::CodecErr)?;
            if layer_rank < wp.len() {
                wp[layer_rank] = hdr.write_pos as usize;
            }
        }

        Ok(())
    }

    /// ADR-017 §F4 — return the strict
    /// `(repo, quant, producer_version, source_sha256,
    /// tokenizer_chat_template_hash)` fingerprint for THIS spill's
    /// loaded model. Sourced from the engine's
    /// `KvSpillDescriptor.provenance` (populated at
    /// [`crate::serve::api::engine::Engine::spawn`] from the GGUF's
    /// iter-211 metadata + the loaded chat template).
    ///
    /// **Returns**:
    /// - `Some(fp)` for a hf2q-quantized GGUF (provenance was
    ///   `Provenance::Hf2q`): `fp` differs across re-quants of the
    ///   same repo (different `source_sha256`), across producer-
    ///   version upgrades, AND across chat-template rotations.
    /// - `Some(fp_legacy)` for an External GGUF (foreign quant):
    ///   `fp_legacy = compute_model_fingerprint(repo, quant.as_str(),
    ///   "", "", "")` — byte-identical to the spiller's pre-iter-211
    ///   fallback. This locks in the documented permanent semantic
    ///   that foreign GGUFs keep the legacy `(repo, quant)` namespace.
    /// - `None` ONLY when neither the `Arc<Engine>` slot nor the
    ///   `EngineHandle` slot is populated (the spiller falls back to
    ///   the legacy fingerprint via the trait default's
    ///   `family_model_fp` flow). This is unreachable in production
    ///   because the spiller registers the hook only after the
    ///   engine is bound.
    fn model_fingerprint(
        &self,
        repo: &str,
        quant: crate::serve::quant_select::QuantType,
    ) -> Option<crate::serve::kv_persist::format::ModelFingerprint> {
        // Production path: read provenance off the live engine's
        // descriptor. The engine's descriptor was populated at
        // spawn-time by `Engine::spawn`'s descriptor builder
        // (engine.rs ~line 1503), so the provenance is the same
        // for every snapshot/restore cycle for the same loaded
        // model.
        let engine_arc = self
            .engine_arc
            .read()
            .ok()
            .and_then(|g| g.as_ref().cloned())?;
        let descriptor = engine_arc.kv_spill_descriptor()?;
        let prov = &descriptor.provenance;

        // Both Hf2q and External cases route through the same
        // `compute_model_fingerprint` call. For External GGUFs the
        // KvSpillProvenance fields are all empty strings, which
        // collapses to the legacy
        // `compute_model_fingerprint(repo, quant.as_str(), "", "", "")`
        // — byte-identical to `BlockPrefixCacheSpiller::family_model_fp`'s
        // legacy fallback. This preserves pre-iter-211 cache hits.
        Some(crate::serve::kv_persist::format::compute_model_fingerprint(
            repo,
            quant.as_str(),
            &prov.producer_version,
            &prov.source_sha256,
            &prov.tokenizer_chat_template_hash,
        ))
    }

    /// ADR-017 Closure iter-3 (2026-05-04) — real per-family layer
    /// count. Replaces the spiller's pre-iter-3 hardcoded `1`
    /// (which was the A.3 stub never replaced by B-dense.1).
    fn n_layers(&self) -> usize {
        self.num_layers
    }

    /// ADR-017 Closure iter-5 / Phase E (2026-05-04) — snapshot the
    /// loaded model's `PromptCache` via the worker bridge.
    ///
    /// Reads the engine_arc Engine clone (cheap — just inner
    /// `Arc<EngineInner>` access) and dispatches a
    /// `Request::PromptCacheSnapshot` round-trip to the worker
    /// thread. The worker is the sole owner of `loaded.prompt_cache`
    /// so the bridge is the only race-free read path.
    ///
    /// Returns `None` when:
    ///   * `engine_arc` slot is empty (spill is unbound, e.g. between
    ///     evict and admit cycles);
    ///   * the worker bridge errors (engine gone — graceful
    ///     fall-through);
    ///   * the underlying serializer returns `None` (empty cache
    ///     OR grammar-bound — see prompt_cache_persist module docs).
    fn snapshot_prompt_cache(&self) -> Option<Vec<u8>> {
        let engine = self
            .engine_arc
            .read()
            .ok()
            .and_then(|g| g.as_ref().cloned())?;
        let result = engine.request_prompt_cache_snapshot().ok().flatten();
        eprintln!(
            "[KV-DIAG] snapshot_prompt_cache: result={} bytes",
            result.as_ref().map(|b| b.len()).unwrap_or(0)
        );
        result
    }

    /// ADR-017 Closure iter-5 / Phase E (2026-05-04) — restore the
    /// loaded model's `PromptCache` from a serialized payload via
    /// the worker bridge. Returns
    /// `Err(SpillErrorKind::CodecErr)` on parse failure / engine
    /// gone / non-Gemma model.
    fn restore_prompt_cache(&mut self, payload: &[u8]) -> Result<(), SpillErrorKind> {
        eprintln!(
            "[KV-DIAG] restore_prompt_cache: payload {} bytes",
            payload.len()
        );
        let engine = self
            .engine_arc
            .read()
            .ok()
            .and_then(|g| g.as_ref().cloned())
            .ok_or(SpillErrorKind::CodecErr)?;
        let r = engine
            .request_prompt_cache_restore(payload.to_vec())
            .map_err(|_| SpillErrorKind::CodecErr);
        eprintln!("[KV-DIAG] restore_prompt_cache: result={:?}", r);
        r
    }
}

// Send + Sync invariant: every field is Arc-wrapped Send+Sync state.
// `MlxDevice` (inside EngineHandle) is documented Send+Sync via
// metal::Device + Arc; `MlxBuffer` is Send+Sync per
// `mlx-native/src/buffer.rs:80` `static_assertions_send_sync!`.
// Compile-time witnesses below.
#[doc(hidden)]
#[allow(dead_code)]
fn _assert_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Gemma4DenseSpill>();
    assert_send_sync::<EngineHandle>();
    // Mutex<Gemma4DenseSpill> wraps the spill hook in
    // `Arc<Mutex<dyn KvCacheSpill>>` per spiller.rs's FamilyHook
    // type alias — this static check makes sure the trait object
    // itself is Send.
    assert_send_sync::<Arc<Mutex<dyn KvCacheSpill>>>();
}

// ---------------------------------------------------------------------------
// Phase C.1 — `EngineBindable` impl for `Gemma4DenseSpill`.
//
// The C.1 `LoaderWrapper` delivers a type-erased `Arc<dyn Any + Send + Sync>`
// at load time. For Gemma 4 the expected concrete is `Arc<EngineHandle>`
// — the live device + dense_kvs slot + write_positions tuple defined
// above. The impl downcasts via `Arc::downcast::<EngineHandle>()`:
//
//   * On success → clone the inner EngineHandle (cheap-clone via the
//     existing `EngineHandle::clone` impl above) and store via the
//     existing `set_engine_handle` method (which acquires the
//     interior `Arc<RwLock<Option<EngineHandle>>>`'s write lock).
//   * On mismatch → silently no-op. The downcast returns
//     `Err(Arc<dyn Any>)` which we drop at end of scope. This
//     satisfies the contract: hooks NEVER panic on type mismatch.
//
// `unbind_engine` clears the engine handle slot via the existing
// `clear_engine_handle` method. Subsequent `snapshot_block` calls
// then return `None` (the existing engine-handle-None short-circuit
// at `gemma4_dense.rs:743-744`).
//
// The C.1 cmd_serve wire-up DOES NOT route the loaded `Engine` here
// directly — instead, cmd_serve builds an `Arc<EngineHandle>` from
// the engine's MlxModelWeights once load_or_get returns and binds
// THAT through the registry. The LoaderWrapper's automatic bind path
// (which would deliver `Arc<Engine>` here) finds the type mismatch
// and silently no-ops; the explicit `cmd_serve` bind delivers the
// `Arc<EngineHandle>` and succeeds. This split lets the Engine
// remain fully owned by the manager (no Arc retention contract
// violation) while still threading the live KV state to the hook.
// ---------------------------------------------------------------------------

impl crate::serve::kv_persist::EngineBindable for Gemma4DenseSpill {
    fn bind_engine(&self, engine_dyn: Arc<dyn std::any::Any + Send + Sync>) {
        // Phase B-dense.2 follow-up: try `Arc<Engine>` first
        // (production LoaderWrapper path), then `Arc<EngineHandle>`
        // (B-dense.1 backwards-compat path). Silent no-op on neither
        // matching, per the EngineBindable contract.
        let engine_or_other = match engine_dyn.downcast::<Engine>() {
            Ok(engine_arc) => {
                self.set_engine_arc(engine_arc);
                return;
            }
            Err(other) => other,
        };
        match engine_or_other.downcast::<EngineHandle>() {
            Ok(handle_arc) => {
                // Cheap-clone the inner EngineHandle (every field is
                // `Arc`-wrapped). The downcast Arc itself drops at
                // end of scope.
                let handle: EngineHandle = (*handle_arc).clone();
                self.set_engine_handle(handle);
            }
            Err(_other_dyn) => {
                // Silent no-op on type mismatch (per the
                // EngineBindable contract). The wrapped Any drops
                // at end of scope.
            }
        }
    }

    fn unbind_engine(&self) {
        self.clear_engine_handle();
        self.clear_engine_arc();
    }
}

// ---------------------------------------------------------------------------
// Phase B-dense.2 — `FamilyHookFactory` impl for `Gemma4DenseSpill`.
//
// The C.1 wire-up registers a *stub* `EngineBindable` at `cmd_serve`
// startup because the real `Gemma4DenseSpill` shape config comes from
// the live engine (post-load `MlxModelWeights`). B-dense.2 closes that
// gap with a factory: at startup, `cmd_serve` registers a
// `Gemma4DenseSpillFactory` carrying the shape config; on the first
// successful load, the registry's `try_substitute_on_load` invokes
// `factory.try_construct(engine_dyn)` and atomically substitutes the
// stub for a real `Gemma4DenseSpill` already wired to the engine.
//
// ## Construction-from-engine helper (`try_from_engine_arc`)
//
// `Gemma4DenseSpill::new(cfg)` is shape-only. The factory's job is
// to invoke `set_engine_handle` on the freshly-constructed spill IFF
// the type-erased engine downcasts to `Arc<EngineHandle>`. The
// helper returns `Option<Self>` (None on type mismatch); the
// factory's `try_construct` wraps this in the larger
// `(kv_hook, bindable_hook)` tuple.
//
// ## Why downcast to `Arc<EngineHandle>` (not `Arc<Engine>`)
//
// Phase C.1's `LoaderWrapper` auto-delivers `Arc<Engine>` after every
// load — but the `Engine` type is owned by the worker thread (it's
// `Clone` over `Arc<EngineInner>`); pulling shape config out of it
// would cross the worker-thread boundary. The cleanly-decoupled
// design is: `cmd_serve` builds an `Arc<EngineHandle>` directly from
// the loaded `MlxModelWeights` (already done in C.1 for the
// `EngineBindable::bind_engine` path) and feeds that
// `Arc<EngineHandle>` through the registry's
// `try_substitute_on_load`. The auto-path's `Arc<Engine>` mismatches
// our downcast and returns `None` cleanly.
//
// ## Why no panic on type mismatch
//
// `Arc::downcast::<EngineHandle>()` returns `Result<Arc<EngineHandle>, Arc<dyn Any>>`
// — the `Err` branch drops the type-erased Arc silently. This
// mirrors the existing `EngineBindable::bind_engine` impl above and
// satisfies the `FamilyHookFactory` contract (no panic on type
// mismatch).
// ---------------------------------------------------------------------------

impl Gemma4DenseSpill {
    /// Phase B-dense.2 — try to construct a `Gemma4DenseSpill` whose
    /// engine handle is already wired. Returns `Some(spill)` iff
    /// `engine_dyn` downcasts to `Arc<EngineHandle>`; returns
    /// `None` on type mismatch (the type-erased Arc drops silently).
    ///
    /// `cfg` carries the shape-only config (per
    /// [`Gemma4DenseConfig`]); the engine handle delivers the live
    /// device + dense_kvs slot + write_positions tuple.
    ///
    /// Returns `None` when:
    ///   * `engine_dyn` is not `Arc<EngineHandle>`, OR
    ///   * `Gemma4DenseSpill::new(cfg)` fails (shape vector length
    ///     mismatch — defensive; shouldn't fire under
    ///     well-formed cmd_serve registration).
    pub fn try_from_engine_arc(
        cfg: Gemma4DenseConfig,
        engine_dyn: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Option<Self> {
        // Phase B-dense.2 follow-up: try `Arc<Engine>` first (the
        // production LoaderWrapper path delivers `Arc<E>` where
        // `E = Engine`). Falls back to `Arc<EngineHandle>` for
        // backwards compat with B-dense.1 callers + tests.
        let engine_or_other = match engine_dyn.downcast::<Engine>() {
            Ok(engine_arc) => {
                // Production path — pull the descriptor from the
                // Engine itself; the cfg parameter is overridden on
                // shape-equivalent fields. We trust the Engine's
                // descriptor (it was captured at spawn from live
                // weights); the `cfg` argument is only used to seed
                // `max_decode_tokens` if the descriptor's value is
                // 0 (defensive).
                let descriptor = engine_arc.kv_spill_descriptor()?.clone();
                let mut effective_cfg = Gemma4DenseConfig::from_descriptor(&descriptor);
                if effective_cfg.max_decode_tokens == 0 {
                    effective_cfg.max_decode_tokens = cfg.max_decode_tokens;
                }
                let spill = Self::new(effective_cfg).ok()?;
                spill.set_engine_arc(engine_arc);
                return Some(spill);
            }
            Err(other) => other,
        };
        // B-dense.1 fallback: try `Arc<EngineHandle>`.
        let handle_arc = match engine_or_other.downcast::<EngineHandle>() {
            Ok(arc) => arc,
            Err(_other_dyn) => return None,
        };
        let spill = match Self::new(cfg) {
            Ok(s) => s,
            Err(_) => return None,
        };
        // Cheap-clone the inner EngineHandle (every field is
        // Arc-wrapped). The downcast Arc itself drops at end of scope.
        let handle: EngineHandle = (*handle_arc).clone();
        spill.set_engine_handle(handle);
        Some(spill)
    }

    /// Phase B-dense.2 follow-up — direct constructor from
    /// `Arc<Engine>` (skips the `Arc<dyn Any>` downcast). Used by
    /// `cmd_serve` post-load wiring where the concrete `Arc<Engine>`
    /// is already in hand. Reads the `KvSpillDescriptor` from the
    /// engine; returns `None` if the engine is a Qwen35 variant
    /// (descriptor will be `None`).
    pub fn try_from_engine(engine: Arc<Engine>) -> Option<Self> {
        let descriptor = engine.kv_spill_descriptor()?.clone();
        let spill = Self::new_with_engine(descriptor, engine).ok()?;
        Some(spill)
    }
}

/// Phase B-dense.2 — `FamilyHookFactory` impl for `Gemma4DenseSpill`.
///
/// Carries the shape-only `Gemma4DenseConfig` captured at `cmd_serve`
/// startup. On `try_construct(engine_dyn)`:
///
///   1. Calls [`Gemma4DenseSpill::try_from_engine_arc`] which
///      downcasts to `Arc<EngineHandle>` and constructs a fully-wired
///      spill on success.
///   2. On `None` (type mismatch) → returns `None` (the registry's
///      caller leaves the prior stub registration in place).
///   3. On `Some(spill)` → wraps the spill in the
///      `(Arc<Mutex<dyn KvCacheSpill>>, Arc<dyn EngineBindable>)`
///      tuple expected by the `FamilyHookFactory` trait. The same
///      `Arc<Gemma4DenseSpill>` is referenced by both ends of the
///      tuple — so a `bind_engine` call through the registry side
///      mutates the same engine slot that a `restore_block` call
///      through the spiller side reads.
pub struct Gemma4DenseSpillFactory {
    cfg: Gemma4DenseConfig,
}

impl Gemma4DenseSpillFactory {
    /// Construct a factory carrying the supplied shape config. The
    /// config is captured by value; subsequent factory invocations
    /// reuse the same shape (the loaded model's shape is immutable
    /// across evict/readmit cycles).
    pub fn new(cfg: Gemma4DenseConfig) -> Self {
        Self { cfg }
    }
}

impl crate::serve::kv_persist::registry::FamilyHookFactory for Gemma4DenseSpillFactory {
    fn try_construct(
        &self,
        engine_dyn: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Option<(
        Arc<Mutex<dyn crate::serve::kv_persist::spiller::KvCacheSpill>>,
        Arc<dyn crate::serve::kv_persist::EngineBindable>,
    )> {
        // 1. Try to materialize a fully-wired spill from the engine.
        //    None on type mismatch ⇒ no substitution.
        let spill = Gemma4DenseSpill::try_from_engine_arc(self.cfg.clone(), engine_dyn)?;

        // 2. Phase B-dense.2 follow-up: the spill produced in step 1
        //    holds either an `Arc<Engine>` (production path) OR an
        //    `EngineHandle` (B-dense.1 backwards-compat path). Build a
        //    second spill instance for the spiller-side Mutex and
        //    populate the SAME engine slot that's set on `spill`.
        //    Both instances share the same engine state because
        //    `Arc<Engine>` and `EngineHandle` are both Arc-wrapped.
        let spill_arc = Arc::new(spill);
        let bindable: Arc<dyn crate::serve::kv_persist::EngineBindable> = spill_arc.clone();

        // Determine effective config — for the Arc<Engine> path we
        // can re-derive from the engine's descriptor; for the
        // EngineHandle path we fall back to self.cfg.
        //
        // P0 fix 2026-05-01: the engine_arc slot holds Weak<Engine>;
        // upgrade just long enough to read the descriptor and seed the
        // spiller-side spill. The spiller-side spill ALSO stores the
        // engine as Weak (via new_with_engine → Arc::downgrade), so no
        // strong ref escapes try_construct. The temporary Arc dropped
        // at end of `if let` keeps strong_count == 1 across the
        // function boundary, satisfying LoaderWrapper::load's
        // try_unwrap contract.
        let spiller_side = if let Some(engine_for_spiller) = spill_arc
            .engine_arc
            .read()
            .ok()
            .and_then(|g| g.as_ref().cloned())
        {
            // Arc<Engine> production path. Both spill instances point
            // at the same Engine via Weak; the worker-thread bridge
            // serializes any concurrent snapshot/restore calls
            // through the channel anyway.
            let descriptor = engine_for_spiller.kv_spill_descriptor()?.clone();
            // ADR-017 Closure iter-3: engine_for_spiller is now an
            // Engine (not Arc<Engine>) since the field stores cheap
            // clones. Re-wrap in Arc::new for new_with_engine's
            // signature compatibility — this is a fresh Arc, no
            // relationship to LoaderWrapper's outer Arc.
            Gemma4DenseSpill::new_with_engine(descriptor, Arc::new(engine_for_spiller)).ok()?
        } else if let Some(handle_for_spiller) = spill_arc
            .engine
            .read()
            .ok()
            .and_then(|g| g.as_ref().cloned())
        {
            // B-dense.1 EngineHandle path.
            let s = Gemma4DenseSpill::new(self.cfg.clone()).ok()?;
            s.set_engine_handle(handle_for_spiller);
            s
        } else {
            // Defensive: neither slot populated — spiller side is
            // unusable without a bound engine.
            return None;
        };
        let kv_hook: Arc<Mutex<dyn crate::serve::kv_persist::spiller::KvCacheSpill>> =
            Arc::new(Mutex::new(spiller_side));
        Some((kv_hook, bindable))
    }
}
