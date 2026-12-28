//! BERT GGUF weight loader (ADR-005 Phase 2b, Task #13).
//!
//! Reads every tensor from a parsed `GgufFile` onto the Metal device as
//! F32 buffers, dequantizing Q-type tensors on the CPU first via
//! `mlx_native::gguf::GgufFile::load_tensor_f32`. Mirrors the Phase 2c
//! `LoadedMmprojWeights` pattern: arch-agnostic walk of
//! `gguf.tensor_names()`, per-tensor `MlxBuffer`s keyed by GGUF name,
//! shortcut accessors for the stem + per-block tensors that the encoder
//! forward pass needs.
//!
//! # Sequencing
//!
//! 1. `BertConfig::from_gguf` — parse architecture metadata (hidden
//!    size, layer count, pooling, etc.). Cheap.
//! 2. `validate_tensor_set` (this module) — confirm every required
//!    tensor name is present BEFORE the expensive load. Saves operators
//!    from waiting through a multi-GB load only to fail on a missing
//!    `blk.5.attn_q.weight`.
//! 3. `LoadedBertWeights::load` — pull every tensor onto the device as
//!    F32. Total cost dominated by file read + dequant; ~50–500 MB
//!    depending on the model.
//! 4. (future iter) `bert_forward.rs` — encoder forward pass + pooling.
//!
//! # Day-one supported models (per ADR-005 Phase 2b)
//!
//! - `nomic-embed-text-v1.5` (137M params, hidden=768, layers=12)
//! - `mxbai-embed-large-v1` (335M params, hidden=1024, layers=24)
//! - `bge-small-en-v1.5` (33M params, hidden=384, layers=12)
//!
//! All three share the peer's `bert.*` GGUF metadata convention and
//! the per-layer tensor names below. Variants (e.g. nomic's RoPE-based
//! version of BERT, or mxbai's v2 with longer context) are validated as
//! day-one models surface; the loader is structured so adding a new BERT
//! variant is a tensor-set diff, not a rewrite.
//!
//! # Optional tensors
//!
//! Some BERTs lack `token_types.weight` (single-segment models) or
//! `attn_*.bias` (bias-free variants). The validator below treats those
//! as **optional** — `validate_tensor_set` does not flag them missing —
//! and the accessor returns `None` (not `Err`) so the forward pass can
//! branch on presence. The required minimum is the LayerNorm + linear
//! weight set that every BERT variant ships.

#![allow(dead_code)] // forward pass + handler wiring lands in iter 56+

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, Result};
use mlx_native::gguf::GgufFile;
use mlx_native::{MlxBuffer, MlxDevice};

use super::config::{
    bert_layer_tensor, BertConfig, TENSOR_EMBED_NORM_BIAS, TENSOR_EMBED_NORM_WEIGHT,
    TENSOR_POS_EMBD, TENSOR_TOKEN_EMBD, TENSOR_TOKEN_TYPES,
};

// ---------------------------------------------------------------------------
// Per-layer tensor suffixes
// ---------------------------------------------------------------------------

/// Required per-layer suffixes (every BERT variant ships these). The
/// validator + loader use this list to confirm the GGUF is complete
/// before dispatching the forward pass.
///
/// Listed in approximate forward-pass order:
///   QKV linear weights → output projection → post-attn LN →
///   FFN up/down → post-FFN LN.
pub const BERT_BLOCK_REQUIRED_SUFFIXES: &[&str] = &[
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_output_norm.weight",
    "attn_output_norm.bias",
    "ffn_up.weight",
    "ffn_down.weight",
    "layer_output_norm.weight",
    "layer_output_norm.bias",
];

/// Optional per-layer suffixes — present in *most* BERT variants but
/// some bias-free / fused variants drop them. Loader treats absence as
/// "no bias" (forward pass branches on presence).
pub const BERT_BLOCK_OPTIONAL_SUFFIXES: &[&str] = &[
    "attn_q.bias",
    "attn_k.bias",
    "attn_v.bias",
    "attn_output.bias",
    "ffn_up.bias",
    "ffn_down.bias",
];

// ---------------------------------------------------------------------------
// Validator
// ---------------------------------------------------------------------------

/// Confirm every required tensor exists in the GGUF before the
/// expensive load. Returns the missing-name list on failure (sorted for
/// stable error output).
///
/// `cfg.num_hidden_layers` drives the per-block expansion. Stem tensors
/// (`token_embd.weight`, `position_embd.weight`, `token_embd_norm.*`)
/// are required unconditionally; `token_types.weight` is treated as
/// optional because some encoders lack a segment table.
pub fn validate_tensor_set(gguf: &GgufFile, cfg: &BertConfig) -> Result<()> {
    let names: std::collections::HashSet<&str> = gguf.tensor_names().into_iter().collect();
    let mut missing: Vec<String> = Vec::new();

    // Required stem tensors.
    for n in &[
        TENSOR_TOKEN_EMBD,
        TENSOR_POS_EMBD,
        TENSOR_EMBED_NORM_WEIGHT,
        TENSOR_EMBED_NORM_BIAS,
    ] {
        if !names.contains(*n) {
            missing.push((*n).to_string());
        }
    }

    // Per-layer required suffixes.
    for layer_idx in 0..cfg.num_hidden_layers {
        for suffix in BERT_BLOCK_REQUIRED_SUFFIXES {
            let key = bert_layer_tensor(layer_idx, suffix);
            if !names.contains(key.as_str()) {
                missing.push(key);
            }
        }
    }

    if !missing.is_empty() {
        missing.sort();
        return Err(anyhow!(
            "BERT GGUF missing {} tensor(s): {}",
            missing.len(),
            missing.join(", ")
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// LoadedBertWeights
// ---------------------------------------------------------------------------

/// Collection of BERT tensors loaded onto a Metal device as F32.
///
/// Cheap to move; cloning requires the caller to pay the GPU-alloc cost
/// again (not implemented here — wrap in `Arc` at the call site if
/// cheap-cloning is needed). Field access goes through the named
/// shortcut methods; `get(name)` is the escape hatch for tensors not
/// covered by a shortcut.
pub struct LoadedBertWeights {
    /// Keyed by the tensor's GGUF name. Values are F32 `MlxBuffer`s
    /// with shape preserved from the source GGUF.
    tensors: HashMap<String, MlxBuffer>,
    /// Device handle kept alive for the lifetime of the buffers. Held
    /// for RAII even though public accessors go through `tensors`.
    _device: MlxDevice,
}

impl std::fmt::Debug for LoadedBertWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedBertWeights")
            .field("tensor_count", &self.tensors.len())
            .finish()
    }
}

impl LoadedBertWeights {
    /// Load every tensor from the GGUF onto the supplied device as F32.
    /// Arch-agnostic — walks `gguf.tensor_names()` rather than driving
    /// off a hardcoded list, so optional tensors and any extra
    /// debug-only tensors a producer might emit are loaded transparently.
    /// Caller should run `validate_tensor_set` first to fail fast on a
    /// missing required tensor.
    pub fn load(gguf: &GgufFile, _cfg: &BertConfig, device: MlxDevice) -> Result<Self> {
        let names = gguf.tensor_names();
        let mut tensors = HashMap::with_capacity(names.len());
        for name in &names {
            let buf = gguf
                .load_tensor_f32(*name, &device)
                .map_err(|e| anyhow!("BERT load_tensor_f32('{}'): {e}", name))?;
            tensors.insert((*name).to_string(), buf);
        }
        Ok(Self {
            tensors,
            _device: device,
        })
    }

    /// Open + load convenience: opens the file at `path`, creates a
    /// default `MlxDevice`, validates, and loads. Used by the server
    /// startup path when the operator passes `--embedding-model X.gguf`.
    pub fn load_from_path(path: &Path, cfg: &BertConfig) -> Result<Self> {
        let gguf =
            crate::inference::gguf_storage::open(path).map_err(|e| anyhow!("open BERT GGUF {}: {e}", path.display()))?;
        validate_tensor_set(&gguf, cfg)?;
        let device =
            MlxDevice::new().map_err(|e| anyhow!("create MlxDevice for BERT load: {e}"))?;
        Self::load(&gguf, cfg, device)
    }

    /// Empty placeholder — used by tests that need a `LoadedBertWeights`
    /// shape but do not drive a forward pass. Every shortcut accessor
    /// returns `Err` on this instance; `get()` returns `None`.
    pub fn empty(device: MlxDevice) -> Self {
        Self {
            tensors: HashMap::new(),
            _device: device,
        }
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
            .get(TENSOR_TOKEN_EMBD)
            .ok_or_else(|| anyhow!("BERT missing '{}'", TENSOR_TOKEN_EMBD))
    }

    pub fn position_embd_weight(&self) -> Result<&MlxBuffer> {
        self.tensors
            .get(TENSOR_POS_EMBD)
            .ok_or_else(|| anyhow!("BERT missing '{}'", TENSOR_POS_EMBD))
    }

    /// Optional — returns `None` when the model has no segment table.
    pub fn token_types_weight(&self) -> Option<&MlxBuffer> {
        self.tensors.get(TENSOR_TOKEN_TYPES)
    }

    pub fn embed_norm_weight(&self) -> Result<&MlxBuffer> {
        self.tensors
            .get(TENSOR_EMBED_NORM_WEIGHT)
            .ok_or_else(|| anyhow!("BERT missing '{}'", TENSOR_EMBED_NORM_WEIGHT))
    }

    pub fn embed_norm_bias(&self) -> Result<&MlxBuffer> {
        self.tensors
            .get(TENSOR_EMBED_NORM_BIAS)
            .ok_or_else(|| anyhow!("BERT missing '{}'", TENSOR_EMBED_NORM_BIAS))
    }

    // -----------------------------------------------------------------------
    // Per-block accessors. The forward pass calls these in a layer loop.
    // -----------------------------------------------------------------------

    /// Required per-block tensor (errors if missing).
    pub fn block_required(&self, layer_idx: usize, suffix: &str) -> Result<&MlxBuffer> {
        let key = bert_layer_tensor(layer_idx, suffix);
        self.tensors
            .get(&key)
            .ok_or_else(|| anyhow!("BERT missing '{}'", key))
    }

    /// Optional per-block tensor (returns `None` when absent — e.g. a
    /// bias-free model, or `attn_q.bias` on a fused-attention variant).
    pub fn block_optional(&self, layer_idx: usize, suffix: &str) -> Option<&MlxBuffer> {
        let key = bert_layer_tensor(layer_idx, suffix);
        self.tensors.get(&key)
    }
}
