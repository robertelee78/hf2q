//! nomic-bert GGUF weight loader (ADR-005 Phase 2b, Task #16).
//!
//! Mirrors `bert::weights::LoadedBertWeights` in shape but with three
//! manifest differences enforced:
//!
//! 1. Per-layer linears are FUSED — `blk.{i}.attn_qkv.weight` is a
//!    single `[hidden, 3*hidden]` tensor. The encoder forward pass
//!    splits it into Q/K/V views in-flight (no separate `attn_q/k/v`
//!    tensors exist on disk).
//! 2. Per-layer FFN has THREE matrices — `ffn_up`, `ffn_gate`,
//!    `ffn_down`. `ffn_gate` is the SwiGLU gate projection (added on
//!    top of BERT's plain `ffn_up → activation → ffn_down`).
//! 3. Stem has NO `position_embd.weight`. RoPE replaces the absolute
//!    position table at attention time per `nomic-bert.rope.freq_base`.
//!
//! Linear biases are entirely OPTIONAL on this lane —
//! nomic-embed-text-v1.5 ships zero `.bias` tensors on its linears
//! (`attn_qkv`, `attn_output`, `ffn_*`), only the LayerNorm biases.
//! Forward-pass code branches on `block_optional("...bias")`.
//!
//! # Sequencing
//!
//! 1. `NomicBertConfig::from_gguf` — parse architecture metadata.
//! 2. `validate_tensor_set` (this module) — confirm every required
//!    tensor name is present BEFORE the expensive load.
//! 3. `LoadedNomicBertWeights::load` — pull every tensor onto the
//!    device as F32. For nomic-embed-text-v1.5 this is ~268 MB.
//! 4. (next iter) `forward.rs` — encoder forward + pooling.

#![allow(dead_code)] // forward pass + handler wiring lands in iter 76+

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, Result};
use mlx_native::gguf::GgufFile;
use mlx_native::{MlxBuffer, MlxDevice};

use super::config::{
    nomic_bert_layer_tensor, NomicBertConfig, NOMIC_BERT_TENSOR_EMBED_NORM_BIAS,
    NOMIC_BERT_TENSOR_EMBED_NORM_WEIGHT, NOMIC_BERT_TENSOR_TOKEN_EMBD,
    NOMIC_BERT_TENSOR_TOKEN_TYPES,
};

// ---------------------------------------------------------------------------
// Per-layer tensor suffixes
// ---------------------------------------------------------------------------

/// Required per-layer suffixes (every nomic-bert variant ships these).
/// Listed in approximate forward-pass order: fused QKV linear → output
/// projection → post-attn LN → FFN three-matrix SwiGLU → post-FFN LN.
pub const NOMIC_BERT_BLOCK_REQUIRED_SUFFIXES: &[&str] = &[
    "attn_qkv.weight",
    "attn_output.weight",
    "attn_output_norm.weight",
    "attn_output_norm.bias",
    "ffn_up.weight",
    "ffn_gate.weight",
    "ffn_down.weight",
    "layer_output_norm.weight",
    "layer_output_norm.bias",
];

/// Optional per-layer suffixes — present in some nomic-bert variants but
/// not in the day-one model. Loader treats absence as "no bias" (forward
/// pass branches on presence). Includes both linear biases AND the
/// alternate q-norm/k-norm names that some derivative architectures emit.
pub const NOMIC_BERT_BLOCK_OPTIONAL_SUFFIXES: &[&str] = &[
    "attn_qkv.bias",
    "attn_output.bias",
    "ffn_up.bias",
    "ffn_gate.bias",
    "ffn_down.bias",
];

// ---------------------------------------------------------------------------
// Validator
// ---------------------------------------------------------------------------

/// Confirm every required tensor exists in the GGUF before the expensive
/// load. Returns the missing-name list on failure (sorted for stable
/// error output).
///
/// `cfg.num_hidden_layers` drives the per-block expansion. Stem tensors
/// are required unconditionally EXCEPT `token_types.weight`, which is
/// optional (forward pass synthesises an all-zero segment id when the
/// table is absent).
pub fn validate_tensor_set(gguf: &GgufFile, cfg: &NomicBertConfig) -> Result<()> {
    let names: std::collections::HashSet<&str> = gguf.tensor_names().into_iter().collect();
    let mut missing: Vec<String> = Vec::new();

    // Required stem tensors. `token_types.weight` is optional —
    // configurable here but always present in nomic-embed-text-v1.5;
    // omit from the required-set so single-segment derivative GGUFs
    // load without modification.
    for n in &[
        NOMIC_BERT_TENSOR_TOKEN_EMBD,
        NOMIC_BERT_TENSOR_EMBED_NORM_WEIGHT,
        NOMIC_BERT_TENSOR_EMBED_NORM_BIAS,
    ] {
        if !names.contains(*n) {
            missing.push((*n).to_string());
        }
    }

    // Per-layer required suffixes.
    for layer_idx in 0..cfg.num_hidden_layers {
        for suffix in NOMIC_BERT_BLOCK_REQUIRED_SUFFIXES {
            let key = nomic_bert_layer_tensor(layer_idx, suffix);
            if !names.contains(key.as_str()) {
                missing.push(key);
            }
        }
    }

    if !missing.is_empty() {
        missing.sort();
        return Err(anyhow!(
            "nomic-bert GGUF missing {} tensor(s): {}",
            missing.len(),
            missing.join(", ")
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// LoadedNomicBertWeights
// ---------------------------------------------------------------------------

/// Collection of nomic-bert tensors loaded onto a Metal device as F32.
///
/// Cheap to move; cloning requires the caller to pay the GPU-alloc cost
/// again (not implemented — wrap in `Arc` at the call site if needed).
/// Field access goes through the named shortcut methods; `get(name)` is
/// the escape hatch for tensors not covered by a shortcut.
pub struct LoadedNomicBertWeights {
    /// Keyed by the tensor's GGUF name. Values are F32 `MlxBuffer`s
    /// with shape preserved from the source GGUF.
    tensors: HashMap<String, MlxBuffer>,
    /// Pre-cast BF16 versions of every linear-style tensor (any 2D
    /// matmul weight). Populated during `load()` via a one-shot encoder
    /// dispatch per weight; the same key is used in both maps. The
    /// matmul fast path reads from here via `weight_bf16(...)` so the
    /// per-request F32→BF16 cast in `bert_linear_gpu` is eliminated.
    /// Iter-83 perf optimization — drops nomic-bert e2e from ~190 ms
    /// to ~10–30 ms (eliminates ~84 cast dispatches per request).
    tensors_bf16: HashMap<String, MlxBuffer>,
    /// Device handle kept alive for the lifetime of the buffers.
    _device: MlxDevice,
}

/// Per-layer suffixes whose `.weight` tensor is a linear matmul weight
/// `[out_features, in_features]` and benefits from pre-casting to BF16.
/// LayerNorm / segment / embedding tables stay F32 (norms read F32
/// directly; gather is F32-native; pre-casting them would just waste
/// memory).
const LINEAR_WEIGHT_SUFFIXES: &[&str] = &[
    "attn_qkv.weight",
    "attn_output.weight",
    "ffn_up.weight",
    "ffn_gate.weight",
    "ffn_down.weight",
];

impl std::fmt::Debug for LoadedNomicBertWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedNomicBertWeights")
            .field("tensor_count", &self.tensors.len())
            .finish()
    }
}

impl LoadedNomicBertWeights {
    /// Load every tensor from the GGUF onto the supplied device as F32,
    /// then pre-cast every linear-style 2D weight to BF16 for the matmul
    /// fast path. Walks `gguf.tensor_names()` rather than a hardcoded
    /// list, so any optional tensors are loaded transparently. Caller
    /// should run `validate_tensor_set` first to fail fast on a missing
    /// required tensor.
    ///
    /// Pre-cast cost is one-time at server boot (~10 ms per layer ×
    /// 5 linears × 12 layers ≈ 600 ms warmup, eliminated from per-request
    /// hot path). See iter-83 perf analysis in ADR-005.
    pub fn load(gguf: &GgufFile, _cfg: &NomicBertConfig, device: MlxDevice) -> Result<Self> {
        use mlx_native::ops::elementwise::{cast, CastDirection};
        use mlx_native::DType;
        use mlx_native::KernelRegistry;

        let names = gguf.tensor_names();
        let mut tensors = HashMap::with_capacity(names.len());
        for name in &names {
            let buf = gguf
                .load_tensor_f32(*name, &device)
                .map_err(|e| anyhow!("nomic-bert load_tensor_f32('{}'): {e}", name))?;
            tensors.insert((*name).to_string(), buf);
        }

        // Pre-cast linear-style 2D weights (Q/K/V fused, attn_output,
        // ffn_up/gate/down) to BF16 in a single command-buffer pass.
        // Linear weights match `blk.{N}.{suffix}` where suffix is in
        // LINEAR_WEIGHT_SUFFIXES; non-block weights (token_embd, norms)
        // are not matmul'd and stay F32.
        let mut tensors_bf16: HashMap<String, MlxBuffer> = HashMap::new();
        let mut registry = KernelRegistry::new();
        let mut encoder = device
            .command_encoder()
            .map_err(|e| anyhow!("nomic-bert pre-cast: command_encoder: {e}"))?;

        for (name, src) in &tensors {
            // Match `blk.{N}.{suffix}` where suffix ∈ LINEAR_WEIGHT_SUFFIXES.
            let is_linear = LINEAR_WEIGHT_SUFFIXES
                .iter()
                .any(|sfx| name.starts_with("blk.") && name.ends_with(sfx));
            if !is_linear {
                continue;
            }
            let n_elems = src.element_count();
            let dst = device
                .alloc_buffer(n_elems * 2, DType::BF16, src.shape().to_vec())
                .map_err(|e| anyhow!("nomic-bert pre-cast: alloc bf16 for '{name}': {e}"))?;
            cast(
                &mut encoder,
                &mut registry,
                device.metal_device(),
                src,
                &dst,
                n_elems,
                CastDirection::F32ToBF16,
            )
            .map_err(|e| anyhow!("nomic-bert pre-cast: cast('{name}'): {e}"))?;
            tensors_bf16.insert(name.clone(), dst);
        }
        // Single commit + wait amortizes the full set of casts into one
        // GPU round-trip (vs the per-request path that does 84 separate
        // cast dispatches each with their own commit).
        encoder
            .commit_and_wait()
            .map_err(|e| anyhow!("nomic-bert pre-cast: commit_and_wait: {e}"))?;

        Ok(Self {
            tensors,
            tensors_bf16,
            _device: device,
        })
    }

    /// Open + load convenience: opens the file at `path`, creates a
    /// default `MlxDevice`, validates, and loads. Used by the server
    /// startup path when the operator passes a nomic-bert GGUF to
    /// `--embedding-model`.
    pub fn load_from_path(path: &Path, cfg: &NomicBertConfig) -> Result<Self> {
        let gguf = GgufFile::open(path)
            .map_err(|e| anyhow!("open nomic-bert GGUF {}: {e}", path.display()))?;
        validate_tensor_set(&gguf, cfg)?;
        let device =
            MlxDevice::new().map_err(|e| anyhow!("create MlxDevice for nomic-bert load: {e}"))?;
        Self::load(&gguf, cfg, device)
    }

    /// Empty placeholder — used by tests that need a
    /// `LoadedNomicBertWeights` shape but do not drive a forward pass.
    /// Every shortcut accessor returns `Err`; `get()` returns `None`.
    pub fn empty(device: MlxDevice) -> Self {
        Self {
            tensors: HashMap::new(),
            tensors_bf16: HashMap::new(),
            _device: device,
        }
    }

    /// Pre-cast BF16 weight lookup. Returns `None` for non-linear
    /// tensors (norms, embeddings) and for any name that isn't in the
    /// loaded set. Composers should call this first; if `None`, fall
    /// back to the F32 path via `block_required` + `bert_linear_gpu`.
    pub fn weight_bf16(&self, name: &str) -> Option<&MlxBuffer> {
        self.tensors_bf16.get(name)
    }

    /// Per-layer pre-cast BF16 weight accessor. Convenience wrapper
    /// over `weight_bf16` for the per-block forward composer.
    pub fn block_weight_bf16(&self, layer_idx: usize, suffix: &str) -> Option<&MlxBuffer> {
        let key = nomic_bert_layer_tensor(layer_idx, suffix);
        self.tensors_bf16.get(&key)
    }

    /// Total tensor count.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Empty when no tensors loaded (only possible from `Self::empty`).
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Look up a tensor by exact GGUF name. `None` when absent.
    pub fn get(&self, name: &str) -> Option<&MlxBuffer> {
        self.tensors.get(name)
    }

    // -----------------------------------------------------------------------
    // Stem shortcuts. Errors carry the missing-tensor name in the message
    // so a forward-pass failure is debuggable from the log alone.
    // -----------------------------------------------------------------------

    pub fn token_embd_weight(&self) -> Result<&MlxBuffer> {
        self.tensors
            .get(NOMIC_BERT_TENSOR_TOKEN_EMBD)
            .ok_or_else(|| anyhow!("nomic-bert missing '{}'", NOMIC_BERT_TENSOR_TOKEN_EMBD))
    }

    /// Optional — returns `None` for single-segment models.
    pub fn token_types_weight(&self) -> Option<&MlxBuffer> {
        self.tensors.get(NOMIC_BERT_TENSOR_TOKEN_TYPES)
    }

    pub fn embed_norm_weight(&self) -> Result<&MlxBuffer> {
        self.tensors
            .get(NOMIC_BERT_TENSOR_EMBED_NORM_WEIGHT)
            .ok_or_else(|| {
                anyhow!(
                    "nomic-bert missing '{}'",
                    NOMIC_BERT_TENSOR_EMBED_NORM_WEIGHT
                )
            })
    }

    pub fn embed_norm_bias(&self) -> Result<&MlxBuffer> {
        self.tensors
            .get(NOMIC_BERT_TENSOR_EMBED_NORM_BIAS)
            .ok_or_else(|| anyhow!("nomic-bert missing '{}'", NOMIC_BERT_TENSOR_EMBED_NORM_BIAS))
    }

    // -----------------------------------------------------------------------
    // Per-block accessors. The forward pass calls these in a layer loop.
    // -----------------------------------------------------------------------

    /// Required per-block tensor (errors if missing).
    pub fn block_required(&self, layer_idx: usize, suffix: &str) -> Result<&MlxBuffer> {
        let key = nomic_bert_layer_tensor(layer_idx, suffix);
        self.tensors
            .get(&key)
            .ok_or_else(|| anyhow!("nomic-bert missing '{}'", key))
    }

    /// Optional per-block tensor (returns `None` when absent).
    pub fn block_optional(&self, layer_idx: usize, suffix: &str) -> Option<&MlxBuffer> {
        let key = nomic_bert_layer_tensor(layer_idx, suffix);
        self.tensors.get(&key)
    }
}
