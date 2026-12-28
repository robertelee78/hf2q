//! ADR-017 §B-dense.2 follow-up — `KvSpillDescriptor`: cached shape config
//! for the KV-persist hook bridge between `Engine` and the
//! `Gemma4DenseSpillFactory`.
//!
//! ## Why this lives in `serve::api`
//!
//! The `Engine` worker thread owns the `MlxModelWeights` (with its
//! `dense_kvs`, per-layer `head_dim` / `num_kv_heads` / `layer_type`,
//! and the `sliding_window` model parameter). The `KvCacheSpill` hook
//! cannot see those internals across the worker-thread boundary —
//! `Engine::spawn` moves the `LoadedModel` into the worker before any
//! external code can read it.
//!
//! `KvSpillDescriptor` snapshots the immutable KV-cache shape at spawn
//! time (synchronous, before the move into the worker thread) so that
//! the hook factory can read it without round-tripping through the
//! request channel. This mirrors the pattern already used for
//! `hidden_size`, `vocab_size`, and `eos_token_ids` on `EngineInner`
//! (see `engine.rs` lines 506-510, populated at `Engine::spawn` lines
//! 1200-1202).
//!
//! ## Scope
//!
//! This descriptor describes ONLY Gemma 4 dense F32/F16 K/V layouts.
//! Qwen3.5/3.6 hybrid (DeltaNet + full-attn) state is a separate
//! shape and lives in a future B-hybrid descriptor.
//!
//! ## Read-only on `MlxModelWeights`
//!
//! `from_gemma_loaded_model` reads `weights.layers[i]` shape fields and
//! the model-level `sliding_window`. It does NOT mutate the weights and
//! does NOT touch `forward_mlx.rs` — the only references it keeps are
//! the read-only shape fields (`head_dim: usize`, `num_kv_heads: usize`,
//! `layer_type: LayerType`) plus the model-level `sliding_window`.

use crate::serve::config::LayerType;

/// K/V element dtype tag — wraps `mlx_native::DType` to keep this
/// module's surface independent of the mlx-native crate's full DType
/// enum (we only ever store F32 or F16 in the dense KV path).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDType {
    /// 4-byte float per element (default).
    F32,
    /// 2-byte float per element (`HF2Q_F16_KV=1`).
    F16,
}

impl KvDType {
    /// Number of bytes per element.
    pub fn elem_bytes(self) -> usize {
        match self {
            KvDType::F32 => 4,
            KvDType::F16 => 2,
        }
    }

    /// Convert to the mlx-native DType. The two valid dense KV dtypes
    /// round-trip cleanly; other DTypes would not.
    pub fn to_mlx_dtype(self) -> mlx_native::DType {
        match self {
            KvDType::F32 => mlx_native::DType::F32,
            KvDType::F16 => mlx_native::DType::F16,
        }
    }
}

/// Cached KV-cache shape config for one Gemma 4 model. Captured by
/// `Engine::spawn` from the `MlxModelWeights` before the move into the
/// worker thread; read-only thereafter.
///
/// The fields here are sufficient to drive
/// `crate::serve::kv_persist::families::gemma4_dense::Gemma4DenseConfig`
/// construction without round-tripping through the worker channel.
#[derive(Debug, Clone)]
pub struct KvSpillDescriptor {
    /// Sliding-window size (drives ring-buffer capacity for
    /// `LayerType::Sliding` layers). Equals `MlxModelWeights.sliding_window`.
    pub sliding_window: usize,
    /// Default budget for full-attention layer linear capacity at
    /// restore-before-prefill time. Used by the factory to seed the
    /// `Gemma4DenseConfig.max_decode_tokens` field. Mirrors the
    /// engine's per-request `params.max_tokens` upper bound (today
    /// 512 by default; tracked here as the spill-side static budget).
    pub max_decode_tokens: usize,
    /// Number of attention layers — equals `weights.layers.len()`.
    pub num_layers: usize,
    /// Per-layer attention type. Length == `num_layers`.
    pub layer_types: Vec<LayerType>,
    /// Per-layer KV-head count. Length == `num_layers`. For Gemma 4
    /// sliding layers this is `num_key_value_heads`; for full-attn
    /// layers it's `num_global_key_value_heads`.
    pub nkv_heads: Vec<usize>,
    /// Per-layer head dim. Length == `num_layers`. For Gemma 4 sliding
    /// layers this is `head_dim` (256); for full-attn layers it's
    /// `global_head_dim` (512).
    pub head_dim: Vec<usize>,
    /// Shared dtype across all K/V layers (Gemma 4 uses one dtype for
    /// the whole cache: F32 by default, F16 under `HF2Q_F16_KV=1`).
    pub kv_dtype: KvDType,

    /// ADR-017 §F4 — per-load provenance bits used to derive the
    /// per-`(repo, quant)` `ModelFingerprint` namespace key. Captured
    /// at `Engine::spawn` from `serve::provenance::detect(&gguf)` and
    /// the GGUF-embedded `tokenizer.chat_template`.
    ///
    /// The on-disk semantic: an `Hf2q`-stamped GGUF (per ADR-005
    /// iter-211 metadata keys `hf2q.producer_version` /
    /// `hf2q.source_sha256` / `hf2q.mmproj_sha256`) yields the strict
    /// `(repo, quant, producer_version, source_sha256,
    /// tokenizer_chat_template_hash)` fingerprint; an `External` GGUF
    /// (foreign quant, no provenance keys) falls back to the legacy
    /// `(repo, quant, "", "", "")` fingerprint to preserve existing
    /// cache hits. This fallback is a documented permanent semantic,
    /// NOT a stub — operators that quantize through hf2q get the
    /// strict namespace; operators serving foreign GGUFs keep the
    /// pre-iter-211 behaviour.
    pub provenance: KvSpillProvenance,
}

/// ADR-017 §F4 — provenance bits captured at engine spawn time and
/// threaded through to `family_model_fp`. Stored on
/// [`KvSpillDescriptor`] (not on a separate engine accessor) so the
/// per-family hook factories can build a complete `ModelFingerprint`
/// from a single descriptor read without round-tripping through the
/// worker channel.
///
/// All three fields are empty strings for `External` GGUFs (foreign
/// quants). For `Hf2q` GGUFs they carry the verbatim
/// `hf2q.producer_version`, lowercase-hex `hf2q.source_sha256`, and
/// the lowercase-hex SHA-256 of the GGUF's `tokenizer.chat_template`
/// string.
///
/// The chat-template hash is computed even when `producer_version`
/// and `source_sha256` are empty (External case), but the fallback
/// branch in `BlockPrefixCacheSpiller::family_model_fp` ignores it
/// and uses the legacy three-empty-string fingerprint to preserve
/// pre-iter-211 cache hits.
#[derive(Debug, Clone, Default)]
pub struct KvSpillProvenance {
    /// Verbatim `hf2q.producer_version` (e.g. `"hf2q 0.1.0"`). Empty
    /// string for External GGUFs.
    pub producer_version: String,
    /// Lowercase-hex `hf2q.source_sha256` of the canonical source-
    /// shard manifest. Empty string for External GGUFs.
    pub source_sha256: String,
    /// Lowercase-hex SHA-256 of the GGUF's `tokenizer.chat_template`
    /// string. Empty string when no chat template is present (matches
    /// the existing `Engine.chat_template` behaviour: `Arc<String>`
    /// initialized to `""` in some test paths). Always populated for
    /// loaded production GGUFs because the loader either reads the
    /// metadata key or substitutes a fallback template.
    pub tokenizer_chat_template_hash: String,
}

impl KvSpillProvenance {
    /// Returns `true` iff at least one of the hf2q-origin fields
    /// (`producer_version` / `source_sha256`) is non-empty. Used by
    /// `BlockPrefixCacheSpiller::family_model_fp` to decide between
    /// the strict fingerprint (Hf2q origin) and the legacy fallback
    /// (External origin).
    ///
    /// The chat-template hash is intentionally NOT inspected here —
    /// External GGUFs may still have a non-empty chat_template string
    /// (the engine reads `tokenizer.chat_template` regardless of
    /// origin), but we want External GGUFs to map onto the legacy
    /// `(repo, quant, "", "", "")` fingerprint for backwards-compat.
    pub fn is_hf2q(&self) -> bool {
        !self.producer_version.is_empty() || !self.source_sha256.is_empty()
    }

    /// Compute a chat-template hash via lowercase-hex SHA-256. Returns
    /// the empty string for an empty template (matches the existing
    /// pre-iter-211 fingerprint behaviour where no template lived in
    /// the namespace key).
    pub fn hash_chat_template(template: &str) -> String {
        if template.is_empty() {
            return String::new();
        }
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(template.as_bytes());
        // Lowercase-hex matches `compute_model_fingerprint`'s input
        // expectations and `serve::provenance::detect`'s SHA-256
        // normalization for `source_sha256` / `mmproj_sha256`.
        let mut s = String::with_capacity(64);
        for b in digest.iter() {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

impl KvSpillDescriptor {
    /// Construct a descriptor from a Gemma 4 `MlxModelWeights` snapshot.
    ///
    /// `max_decode_tokens` is the default per-request decode budget the
    /// engine plans for; the factory uses this to size the linear-
    /// capacity for full-attention layers when a restore fires before
    /// the first prefill (see `gemma4_dense.rs:367-372`).
    ///
    /// `kv_dtype` reflects the operator-time `HF2Q_F16_KV` env at
    /// spawn time. The descriptor is captured ONCE at spawn (not per-
    /// request) so toggling the env mid-process doesn't re-shape the
    /// descriptor. This matches `forward_prefill.rs:259-260` which
    /// reads the env once into `INVESTIGATION_ENV.f16_kv` at module
    /// init via `LazyLock`.
    ///
    /// `provenance` is captured by the caller from
    /// `serve::provenance::detect(&gguf)` and the GGUF-embedded
    /// `tokenizer.chat_template`. ADR-017 §F4 — drives the
    /// `ModelFingerprint` namespace key; see [`KvSpillProvenance`]
    /// for the External-fallback semantic.
    pub fn from_gemma_loaded_model(
        weights: &crate::inference::models::gemma4::MlxModelWeights,
        max_decode_tokens: usize,
        kv_dtype: KvDType,
        provenance: KvSpillProvenance,
    ) -> Self {
        let num_layers = weights.layers.len();
        let mut layer_types = Vec::with_capacity(num_layers);
        let mut nkv_heads = Vec::with_capacity(num_layers);
        let mut head_dim = Vec::with_capacity(num_layers);
        for layer in &weights.layers {
            layer_types.push(layer.layer_type);
            nkv_heads.push(layer.num_kv_heads);
            head_dim.push(layer.head_dim);
        }
        Self {
            sliding_window: weights.sliding_window,
            max_decode_tokens,
            num_layers,
            layer_types,
            nkv_heads,
            head_dim,
            kv_dtype,
            provenance,
        }
    }
}
