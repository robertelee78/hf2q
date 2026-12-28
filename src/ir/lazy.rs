//! Lazy tensor primitive (ADR-014 Decisions 1 + 2).
//!
//! The streaming convert pipeline produces tensors on demand: shape and
//! dtype are known at parse time, but the bytes only materialise at
//! quantize time. This module is the foundation that lifts
//! `read_safetensors → Phase 1.x transforms → quantize → write` from
//! "every byte resident at every stage" to "one tensor in flight, the
//! rest still pages on disk."
//!
//! ## Design contract
//!
//! - [`LazyTensor`] is `FnOnce`-backed: a tensor produces its bytes
//!   exactly once. Re-materialisation is a compile-time error, not a
//!   runtime allocation. This is intentional — the bytes are owned and
//!   dropped by the caller; producing them again would silently double
//!   memory pressure.
//! - [`LazyTensor::shape`] / [`dtype`] / [`name`] are metadata-only; they
//!   never invoke the materialiser. Phase 1.x transforms that only need
//!   metadata (Phase 1.4 prefix-strip is the canonical example) compose
//!   without ever touching the bulk bytes.
//! - [`LazyTensorMap`] uses `BTreeMap` (not `HashMap`) for deterministic
//!   iteration order, required for the byte-identical regression
//!   contract on uncalibrated paths (ADR-014 Decision 17).
//! - All public types are `Send`. Workers in the rayon pool from
//!   ADR-014 P3 (Decision 5) move `LazyTensor`s across threads; the
//!   `Send` bound is verified by [`tests::test_send_bound`].
//!
//! ## Why FnOnce
//!
//! Materialisation produces an owned `Vec<u8>` (or `TensorRef` wrapping
//! one). Re-materialising would re-allocate — that's exactly the
//! double-mmap-tap pathology the lazy IR exists to prevent. Rust's
//! `FnOnce` lets the consume-once invariant be a compile-time error
//! rather than a runtime panic.
//!
//! ## Materialisation sources
//!
//! Three flavours, all carried as the closure body of [`LazyState::Pending`]:
//!
//! | Source | Closure captures |
//! |--------|------------------|
//! | mmap'd safetensors slice | `Arc<Mmap>` + offset + len |
//! | already-resident bytes | `Vec<u8>` (rare; for tests + post-merge spans) |
//! | derived (transform output) | parent `LazyTensor` + `FnOnce` transform |
//!
//! The derived form is what powers `.map()` composition — three Phase
//! 1.x transforms chained on one tensor produce a single
//! `LazyState::Pending` whose closure runs the chain at materialisation
//! time, exactly once.

use std::collections::BTreeMap;
use std::fmt;

use thiserror::Error;

use super::{DType, IrError, TensorMap, TensorRef};

/// Error returned when a lazy materialiser fails.
#[derive(Error, Debug)]
pub enum MaterializeError {
    /// I/O error while reading from a memory-mapped source.
    #[error("I/O error materialising tensor '{name}': {source}")]
    Io {
        name: String,
        #[source]
        source: std::io::Error,
    },

    /// A transform applied via `.map()` returned an error.
    #[error("Transform failed for tensor '{name}': {reason}")]
    Transform { name: String, reason: String },

    /// Bytes produced by the materialiser don't match the declared metadata.
    #[error(
        "Tensor '{name}' materialised with {actual} bytes; declared metadata expects {expected} bytes"
    )]
    SizeMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },

    /// A core IR error surfaced through the materialiser (e.g. dtype
    /// conversion failed inside a derived transform).
    #[error("IR error materialising tensor '{name}': {source}")]
    Ir {
        name: String,
        #[source]
        source: IrError,
    },
}

/// Metadata about a tensor that is queryable without invoking the
/// materialiser. Carries everything callers need to plan transforms,
/// route to the right quantizer, and emit GGUF/safetensors headers.
#[derive(Debug, Clone)]
pub struct LazyMeta {
    /// Fully qualified tensor name (e.g.,
    /// `model.layers.0.self_attn.q_proj.weight`).
    pub name: String,
    /// Shape of the tensor.
    pub shape: Vec<usize>,
    /// Element dtype.
    pub dtype: DType,
    /// Expected byte length on materialisation
    /// (`numel * dtype.element_size()`). Pre-computed so
    /// [`LazyTensor::materialize`] can validate the materialiser without
    /// touching tensor bytes.
    pub byte_len: usize,
}

impl LazyMeta {
    /// Construct from explicit fields, deriving `byte_len` from
    /// `shape × dtype.element_size()`. The constructor is the canonical
    /// way to create metadata; it makes `byte_len` impossible to set
    /// inconsistently with `shape × dtype`.
    pub fn new(name: String, shape: Vec<usize>, dtype: DType) -> Self {
        let numel: usize = shape.iter().product();
        let byte_len = numel * dtype.element_size();
        Self {
            name,
            shape,
            dtype,
            byte_len,
        }
    }
}

/// Internal materialisation state.
///
/// Public API ([`LazyTensor::materialize`], [`LazyTensor::map`], etc.)
/// hides this — callers should not destructure. The enum is exposed at
/// the module-private level so `.map()` composition can construct
/// either variant without going through a constructor that would
/// re-validate already-validated metadata.
enum LazyState {
    /// Bytes already in memory.
    Materialized(Vec<u8>),
    /// Bytes already in memory, behind a refcounted pointer.  ADR-014 P13
    /// step 1 (iter-76): added so `quantize_via_streaming_borrowed` and
    /// other transitional wedges can refcount-share bytes from the
    /// caller's `tensor_map` rather than deep-cloning per-tensor.  The
    /// `Arc` is consumed at materialise time — we unwrap or clone the
    /// inner `Vec<u8>` depending on whether refcount==1.  Equivalent to
    /// `Materialized` from the streaming consumer's perspective, but
    /// the upstream caller can hand multiple `LazyTensor`s a shared
    /// `Arc<Vec<u8>>` without paying N×bytes.
    MaterializedShared(std::sync::Arc<Vec<u8>>),
    /// Closure that produces bytes on demand. `FnOnce` enforces
    /// consume-once semantics at compile time.
    Pending(Box<dyn FnOnce() -> Result<Vec<u8>, MaterializeError> + Send + 'static>),
}

impl fmt::Debug for LazyState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LazyState::Materialized(bytes) => f
                .debug_tuple("Materialized")
                .field(&format_args!("<{} bytes>", bytes.len()))
                .finish(),
            LazyState::MaterializedShared(bytes) => f
                .debug_tuple("MaterializedShared")
                .field(&format_args!(
                    "<{} bytes, refcount {}>",
                    bytes.len(),
                    std::sync::Arc::strong_count(bytes)
                ))
                .finish(),
            LazyState::Pending(_) => f.debug_tuple("Pending").field(&"<closure>").finish(),
        }
    }
}

/// A tensor whose bytes have not (necessarily) been materialised.
///
/// Carries [`LazyMeta`] (cheap to read; the `shape`/`dtype`/`name`
/// accessors never invoke the materialiser) plus a [`LazyState`] that
/// is either already-resident bytes or a deferred closure.
///
/// Construct via [`LazyTensor::from_bytes`] (already-resident),
/// [`LazyTensor::from_closure`] (pending), or [`LazyTensor::map`]
/// (derived from another LazyTensor).
#[derive(Debug)]
pub struct LazyTensor {
    meta: LazyMeta,
    state: LazyState,
}

impl LazyTensor {
    /// Construct from already-materialised bytes. Used when the input
    /// path is eager (e.g. tests, in-memory transforms applied
    /// pre-stream) and for the `Materialized` form returned by
    /// [`materialize`](Self::materialize) consumers that re-wrap.
    pub fn from_bytes(meta: LazyMeta, bytes: Vec<u8>) -> Self {
        Self {
            meta,
            state: LazyState::Materialized(bytes),
        }
    }

    /// ADR-014 P13 step 1 (iter-76) — construct from refcount-shared
    /// bytes.  Used by transitional wedges
    /// ([`crate::quantize::quantize_via_streaming_borrowed`] et al.)
    /// that want to feed the streaming pipeline without paying a
    /// per-tensor deep clone.
    ///
    /// The `Arc<Vec<u8>>` allows the same bytes to be shared by
    /// multiple LazyTensors (or stay live in the caller's `TensorRef`
    /// while the LazyTensor is in flight).  At materialise time, if
    /// refcount==1 the inner `Vec<u8>` is unwrapped (zero copy); if >1
    /// the inner is cloned (one copy).
    ///
    /// Memory profile vs [`Self::from_bytes`]: same when refcount==1
    /// (both move the Vec through); strictly better when refcount>1
    /// because the Arc-shared variant amortises the bytes across all
    /// holders, while `from_bytes` requires the caller to clone
    /// upfront.
    ///
    /// The full P13 win lands when [`crate::ir::TensorRef::data`]
    /// itself becomes `Arc<[u8]>` so the upstream tensor_map can
    /// hand `Arc::clone(&t.data)` to the wedge.  This constructor is
    /// the API foothold for that future migration.
    pub fn from_arc_bytes(meta: LazyMeta, bytes: std::sync::Arc<Vec<u8>>) -> Self {
        Self {
            meta,
            state: LazyState::MaterializedShared(bytes),
        }
    }

    /// Construct from a deferred closure. The closure produces the raw
    /// bytes for this tensor; `materialize()` calls it exactly once and
    /// validates that the byte count matches `meta.byte_len`.
    pub fn from_closure<F>(meta: LazyMeta, load: F) -> Self
    where
        F: FnOnce() -> Result<Vec<u8>, MaterializeError> + Send + 'static,
    {
        Self {
            meta,
            state: LazyState::Pending(Box::new(load)),
        }
    }

    /// Tensor name. Metadata-only: never invokes the materialiser.
    pub fn name(&self) -> &str {
        &self.meta.name
    }

    /// Tensor shape. Metadata-only: never invokes the materialiser.
    pub fn shape(&self) -> &[usize] {
        &self.meta.shape
    }

    /// Tensor dtype. Metadata-only: never invokes the materialiser.
    pub fn dtype(&self) -> DType {
        self.meta.dtype
    }

    /// Expected byte length on materialisation. Metadata-only.
    pub fn byte_len(&self) -> usize {
        self.meta.byte_len
    }

    /// Borrow the metadata struct. Metadata-only.
    pub fn meta(&self) -> &LazyMeta {
        &self.meta
    }

    /// Materialise the tensor's bytes into a [`TensorRef`].
    ///
    /// Consumes `self`: a `LazyTensor` produces its bytes exactly once.
    /// Re-materialising would silently double memory pressure; the
    /// `FnOnce` move into this method makes that a compile-time error
    /// (verified by [`tests::test_materialize_once_fnonce_compile`]).
    ///
    /// Validates that the produced byte count matches `meta.byte_len`
    /// before constructing the `TensorRef` — a materialiser that returns
    /// the wrong size is a programming error in the producer (e.g. a
    /// stale safetensors header), not something callers should
    /// silently absorb.
    pub fn materialize(self) -> Result<TensorRef, MaterializeError> {
        let LazyTensor { meta, state } = self;
        let bytes = match state {
            LazyState::Materialized(bytes) => bytes,
            LazyState::MaterializedShared(arc) => {
                // refcount==1 → unwrap zero-copy; >1 → clone the inner
                // Vec.  Cf. `Arc::try_unwrap` doc; we use the simpler
                // `Arc::unwrap_or_clone` (stable since 1.76) for the
                // exact "unwrap if sole owner else clone" semantic.
                std::sync::Arc::unwrap_or_clone(arc)
            }
            LazyState::Pending(load) => load()?,
        };

        if bytes.len() != meta.byte_len {
            return Err(MaterializeError::SizeMismatch {
                name: meta.name,
                expected: meta.byte_len,
                actual: bytes.len(),
            });
        }

        Ok(TensorRef {
            name: meta.name,
            shape: meta.shape,
            dtype: meta.dtype,
            data: std::sync::Arc::new(bytes),
        })
    }

    /// Materialise a by-reference copy of an already-resident tensor.
    ///
    /// This is intentionally narrower than [`Self::materialize`]: it only
    /// supports already-resident entries ([`LazyState::Materialized`] or
    /// [`LazyState::MaterializedShared`]) and returns a typed error for
    /// pending `FnOnce` entries. The streaming contract remains intact for
    /// mmap-backed tensors; this exists for bridge paths whose caller
    /// already chose to keep bytes resident and must pass a
    /// `&LazyTensorMap` through an existing trait surface.
    ///
    /// ADR-020 iter-6: the `MaterializedShared` arm hands the same
    /// `Arc<Vec<u8>>` over to the returned `TensorRef` (pointer-bump
    /// share), instead of deep-cloning the inner `Vec`. The original
    /// `LazyTensor` keeps its Arc clone — by-reference semantic
    /// preserved. On 27B-class models this saves ~52 GB peak per
    /// `clone_tensor_map_to_lazy → load_lazy_f32` pass. The
    /// `Materialized` arm still must clone the inner `Vec` because that
    /// variant doesn't share — it's the one-owner form used by tests
    /// and post-merge spans (cf. lazy.rs module-level docs).
    pub fn materialize_cloned(&self) -> Result<TensorRef, MaterializeError> {
        let data: std::sync::Arc<Vec<u8>> = match &self.state {
            LazyState::Materialized(bytes) => std::sync::Arc::new(bytes.clone()),
            LazyState::MaterializedShared(arc) => std::sync::Arc::clone(arc),
            LazyState::Pending(_) => {
                return Err(MaterializeError::Transform {
                    name: self.meta.name.clone(),
                    reason:
                        "borrowed materialization is only available for already-resident tensors"
                            .to_string(),
                });
            }
        };

        if data.len() != self.meta.byte_len {
            return Err(MaterializeError::SizeMismatch {
                name: self.meta.name.clone(),
                expected: self.meta.byte_len,
                actual: data.len(),
            });
        }

        Ok(TensorRef {
            name: self.meta.name.clone(),
            shape: self.meta.shape.clone(),
            dtype: self.meta.dtype,
            data,
        })
    }

    /// Compose a shape- and dtype-preserving transform onto this lazy
    /// tensor. The transform runs at materialisation time, exactly once.
    ///
    /// The transform receives a fully-realised [`TensorRef`] and must
    /// return one with the same `shape`, `dtype`, and `byte_len`
    /// (enforced by the size check inside [`materialize`](Self::materialize)).
    /// For shape- or dtype-changing operations (e.g. expert merge, dtype
    /// cast), use [`LazyTensor::map_with_meta`] instead.
    ///
    /// `.map()` composes — three transforms chained produce one
    /// `LazyState::Pending` whose closure runs the entire chain at
    /// materialisation time, never re-allocating intermediate bytes that
    /// are immediately overwritten.
    pub fn map<F>(self, f: F) -> Self
    where
        F: FnOnce(TensorRef) -> Result<TensorRef, MaterializeError> + Send + 'static,
    {
        let new_meta = self.meta.clone();
        let parent = self;
        LazyTensor::from_closure(new_meta, move || {
            let materialized = parent.materialize()?;
            let transformed = f(materialized)?;
            Ok(std::sync::Arc::unwrap_or_clone(transformed.data))
        })
    }

    /// Compose a transform that may change shape and/or dtype.
    ///
    /// Caller supplies the post-transform metadata; the transform body
    /// must produce bytes whose length matches `new_meta.byte_len`.
    ///
    /// Used by Phase 1.5 (qwen35moe expert merge — shape changes from
    /// per-expert `[hidden, moe_inter]` to merged
    /// `[N=256, hidden, moe_inter]`) and the eager-pipeline `bf16→f16`
    /// path (dtype changes; `byte_len` is identical only because both
    /// dtypes are 2 bytes — the constructor still computes it from
    /// `shape × dtype.element_size()` so future dtype-size changes can't
    /// silently skip validation).
    pub fn map_with_meta<F>(self, new_meta: LazyMeta, f: F) -> Self
    where
        F: FnOnce(TensorRef) -> Result<TensorRef, MaterializeError> + Send + 'static,
    {
        let parent = self;
        LazyTensor::from_closure(new_meta, move || {
            let materialized = parent.materialize()?;
            let transformed = f(materialized)?;
            Ok(std::sync::Arc::unwrap_or_clone(transformed.data))
        })
    }
}

// Send-bound proof: any closure crossed via `.map()`/`.from_closure()`
// must be `Send`, and the materialised payload (`Vec<u8>`) is
// inherently `Send`. Verified at compile time by
// [`tests::test_send_bound`].
// SAFETY: `LazyState::Materialized(Vec<u8>)` is Send. `LazyState::Pending`
// stores a `Box<dyn FnOnce(...) + Send + 'static>` whose `Send` bound is
// declared in the trait object — the auto-trait derivation already covers
// this. We add no unsafe assertion; this comment exists to lock the
// invariant against accidental future drift (e.g. someone making the
// closure non-Send by adding a captured Rc<_>).

/// Map of tensor names to `LazyTensor`s.
///
/// Iteration order is **deterministic** (BTreeMap) — required for the
/// byte-identical regression contract on uncalibrated paths
/// (ADR-014 Decision 17). The previous eager [`TensorMap`] used
/// `HashMap` and called `tensor_names.sort()` at every consumer; the
/// lazy IR enforces sortedness at the data structure level so callers
/// can iterate directly.
#[derive(Debug, Default)]
pub struct LazyTensorMap {
    inner: BTreeMap<String, LazyTensor>,
}

impl LazyTensorMap {
    /// Create an empty map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a lazy tensor. The tensor's `meta.name` is used as the key;
    /// any previous entry with the same name is replaced.
    pub fn insert(&mut self, tensor: LazyTensor) {
        let key = tensor.meta.name.clone();
        self.inner.insert(key, tensor);
    }

    /// Borrow a lazy tensor by name. Metadata-only access; does not
    /// materialise.
    pub fn get(&self, name: &str) -> Option<&LazyTensor> {
        self.inner.get(name)
    }

    /// Remove a lazy tensor by name and return ownership. Used by
    /// transforms that produce a new tensor under a different name
    /// (Phase 1.4 prefix strip), so the old key is consumed and the new
    /// key inserted.
    pub fn remove(&mut self, name: &str) -> Option<LazyTensor> {
        self.inner.remove(name)
    }

    /// Whether a tensor with this name is present. Metadata-only.
    pub fn contains_key(&self, name: &str) -> bool {
        self.inner.contains_key(name)
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the map is empty.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Iterate (name, &LazyTensor) in deterministic order. Metadata-only.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &LazyTensor)> {
        self.inner.iter()
    }

    /// ADR-014 P7 iter-55 — convert all BF16 tensors to F16 in-place.
    /// Mirrors `TensorMap::convert_bf16_to_f16` but operates lazily:
    /// each BF16 tensor is replaced with a `LazyTensor` that
    /// materialises → casts → drops the BF16 byte buffer per tensor.
    ///
    /// The cast itself is deferred to materialisation time — calling
    /// this method only rebuilds the closure stack and updates the
    /// meta dtype.  Memory profile during the call is metadata-only;
    /// the per-tensor BF16→F16 cost lands at materialise.
    ///
    /// Required by iter-3 wholesale-skip plan (iter-53 survey) for
    /// `main.rs:1188`'s `tensor_map.convert_bf16_to_f16()` call site:
    ///   tensor_map.convert_bf16_to_f16() → lazy_map.convert_bf16_to_f16()
    ///
    /// Returns the count of converted tensors (matches eager variant's
    /// signature exactly).
    ///
    /// **Byte-equality contract** to `TensorMap::convert_bf16_to_f16`:
    /// after both paths complete, `materialize_all()` produces a
    /// TensorMap with the same set of (name, F16 bytes) pairs.
    /// Verified by `convert_bf16_to_f16_matches_eager`.
    pub fn convert_bf16_to_f16(&mut self) -> Result<usize, MaterializeError> {
        let bf16_names: Vec<String> = self
            .inner
            .iter()
            .filter(|(_, t)| t.meta().dtype == DType::BF16)
            .map(|(name, _)| name.clone())
            .collect();
        let count = bf16_names.len();

        for name in bf16_names {
            if let Some(lazy) = self.inner.remove(&name) {
                let meta = lazy.meta();
                let new_meta = LazyMeta::new(meta.name.clone(), meta.shape.clone(), DType::F16);
                let new_lazy = lazy.map_with_meta(new_meta, |tensor| {
                    tensor.to_f16().map_err(|e| MaterializeError::Transform {
                        name: tensor.name.clone(),
                        reason: format!("bf16→f16: {e}"),
                    })
                });
                self.inner.insert(name, new_lazy);
            }
        }
        Ok(count)
    }

    /// ADR-014 P7 iter-54 — total bytes across all tensors, computed
    /// metadata-only.  Mirrors `TensorMap::total_size_bytes` but
    /// without requiring materialisation: each `LazyMeta::byte_len`
    /// is pre-computed at construction (`numel × dtype.element_size()`)
    /// per `LazyMeta::new` invariant.
    ///
    /// Required by the iter-3 wholesale-skip plan (iter-53 survey)
    /// for `main.rs:1166`'s telemetry call site:
    /// `tensor_map.total_size_bytes()` → `lazy_map.total_size_bytes()`.
    ///
    /// Byte-equality to `TensorMap::total_size_bytes` after a round-trip
    /// through `materialize_all()` is verified by
    /// `total_size_bytes_matches_post_materialize`.
    pub fn total_size_bytes(&self) -> usize {
        self.inner.values().map(|t| t.meta().byte_len).sum()
    }

    /// Iterate names in deterministic order. Metadata-only.
    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.inner.keys()
    }

    /// Consume the map, yielding `(name, LazyTensor)` in deterministic
    /// order. The streaming quantize loop (ADR-014 P2) consumes via
    /// this iterator: each tensor is materialised, quantised, written,
    /// and dropped before the next is touched.
    pub fn into_iter(self) -> impl Iterator<Item = (String, LazyTensor)> {
        self.inner.into_iter()
    }

    /// Construct a [`LazyTensorMap`] from an eager [`TensorMap`] —
    /// every tensor's bytes are already resident, so each entry becomes
    /// a [`LazyTensor::from_bytes`] (Materialized variant) at insertion.
    ///
    /// **No streaming benefit on this path.** Callers should use
    /// [`crate::input::safetensors::read_tensors_lazy`] for the streaming
    /// path; `from_eager` is the bridge for cases where a
    /// `TensorMap` already exists (e.g. ADR-014 P2 iter-2's transitional
    /// wiring of `quantize_streaming` into `cmd_convert` paths whose
    /// upstream still produces eager `TensorMap`).
    pub fn from_eager(tensor_map: TensorMap) -> Self {
        let mut out = Self::new();
        for (_, tref) in tensor_map.tensors.into_iter() {
            let meta = LazyMeta::new(tref.name.clone(), tref.shape.clone(), tref.dtype);
            out.insert(LazyTensor::from_arc_bytes(meta, tref.data));
        }
        out
    }

    /// Construct a metadata-only [`LazyTensorMap`] view of an eager
    /// [`TensorMap`] by reference — every entry becomes a
    /// [`LazyTensor::from_closure`] backed by a closure that *would*
    /// re-clone the bytes if asked, but only the metadata (shape,
    /// dtype, name) is needed for the calibrator-fingerprint
    /// downstream. The source `tensor_map` retains ownership and no
    /// bytes are allocated unless `materialize()` is called.
    ///
    /// **When to use over `from_eager`**: this method is the bridge
    /// when the caller wants to feed [`crate::calibrate::calibrator::Calibrator::calibrate`]
    /// a `LazyTensorMap` view (for the `model_fingerprint` cache key)
    /// without consuming or duplicating the source `tensor_map`. The
    /// fingerprint walks `iter()` (metadata-only) so the closure body
    /// is never invoked in the production calibrate path. ADR-014 P2
    /// iter-2 §S1: used by `cmd_convert` to drive the calibrator
    /// without consuming `tensor_map`.
    ///
    /// **Memory cost**: zero — closures capture nothing because the
    /// production calibrator never materialises this view. If a future
    /// caller does materialise (e.g. a calibrator that itself reads
    /// weight bytes), the closure surfaces a typed
    /// [`MaterializeError::Transform`] rather than silently allocating
    /// — that's a contract change, not a runtime path.
    pub fn from_eager_borrowed(tensor_map: &TensorMap) -> Self {
        let mut out = Self::new();
        for (_, tref) in tensor_map.tensors.iter() {
            let meta = LazyMeta::new(tref.name.clone(), tref.shape.clone(), tref.dtype);
            let name_for_err = tref.name.clone();
            out.insert(LazyTensor::from_closure(meta, move || {
                Err(MaterializeError::Transform {
                    name: name_for_err.clone(),
                    reason: "from_eager_borrowed view is metadata-only; \
                             source tensor_map owns the bytes (ADR-014 P2 iter-2 §S1)"
                        .to_string(),
                })
            }));
        }
        out
    }

    /// Materialise every tensor and produce an eager [`TensorMap`].
    ///
    /// **Bridge for P0**. ADR-014 Decision 2 specifies this as the
    /// compatibility shim that lets pre-P1 callers (eager Phase 1.x
    /// transforms, the existing GGUF/safetensors backends) continue to
    /// see byte-identical input while the new lazy primitive is the
    /// source of truth. P1 lifts the Phase 1.x transforms onto
    /// `LazyTensorMap`, P2 does the same for the quantize loop, and
    /// `materialize_all()` becomes used only by tests at that point.
    ///
    /// The byte-identical regression test
    /// (`tests/lazy_tensor.rs::test_lazy_safetensors_byte_identical_to_eager`)
    /// uses this method to compare the lazy reader against the
    /// pre-ADR-014 eager reader.
    pub fn materialize_all(self) -> Result<TensorMap, MaterializeError> {
        let mut out = TensorMap::new();
        for (_, lazy) in self.inner.into_iter() {
            let tref = lazy.materialize()?;
            out.insert(tref);
        }
        Ok(out)
    }
}
