//! Input module — owns all external model I/O.
//!
//! Nothing outside this module touches raw model files directly.
//! Sub-modules:
//! - `config_parser`: HF config.json -> ModelMetadata
//! - `safetensors`: Streaming mmap shard reader -> TensorMap
//! - `hf_download`: HF Hub download (Epic 3)
//! - `integrity`: Per-shard SHA-256 verification against HF's `x-linked-etag`
//!   (ADR-005 Phase 3 item 3/4)

pub mod config_parser;
pub mod hf_download;
pub mod hf_reference;
pub mod integrity;
pub mod safetensors;
pub(crate) mod transfer_estimate;


use std::path::Path;

use thiserror::Error;

use crate::ir::{ModelMetadata, TensorMap};
use crate::progress::ProgressReporter;

/// Errors from input operations.
#[derive(Error, Debug)]
pub enum InputError {
    #[error("Input directory does not exist: {path}")]
    DirectoryNotFound { path: String },

    #[error("No config.json found in {path}")]
    NoConfig { path: String },

    #[allow(dead_code)]
    #[error("No safetensors files found in {path}")]
    NoSafetensors { path: String },

    #[error("Config parse error: {0}")]
    ConfigParse(#[from] config_parser::ConfigParseError),

    #[error("Safetensors read error: {0}")]
    SafetensorsRead(#[from] safetensors::SafetensorsError),

    #[error("HF download error: {0}")]
    HfDownload(#[from] hf_download::DownloadError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Read a model from a local directory: parse config and load tensor map.
pub fn read_model(
    input_dir: &Path,
    progress: &ProgressReporter,
) -> Result<(ModelMetadata, TensorMap), InputError> {
    if !input_dir.exists() {
        return Err(InputError::DirectoryNotFound {
            path: input_dir.display().to_string(),
        });
    }

    let config_path = input_dir.join("config.json");
    if !config_path.exists() {
        return Err(InputError::NoConfig {
            path: input_dir.display().to_string(),
        });
    }

    // Parse model metadata from config.json
    let metadata = config_parser::parse_config(&config_path)?;

    // Load tensors from safetensors files
    let tensor_map = safetensors::read_tensors(input_dir, progress)?;

    Ok((metadata, tensor_map))
}

/// Detect the actual (de-padded) vocabulary size from `tokenizer.json`.
///
/// HF safetensors often pad the embedding tensor to a multiple of 64 / 128
/// for hardware-friendly shapes (e.g. Qwen3.6-27B emits `vocab_size: 248320`
/// in `config.json` while the tokenizer only owns 248044 unique token ids).
/// The peer's loader compares the embedding tensor's row count against the
/// emitted `tokenizer.ggml.tokens` array length and rejects mismatches with
///
/// > tensor 'token_embd.weight' has wrong shape; expected H, T, got H, P
///
/// where T is the de-padded count and P is the padded one.
///
/// Returns `Ok(Some(true_vocab))` when `tokenizer.json` is parseable and the
/// max token id + 1 differs from `metadata.vocab_size`.  Returns `Ok(None)`
/// when there's no padding to remove (or no tokenizer.json — caller decides
/// whether absence is fatal).
pub fn detect_padded_vocab(
    input_dir: &Path,
    metadata: &ModelMetadata,
) -> Result<Option<u64>, InputError> {
    let tokenizer_path = input_dir.join("tokenizer.json");
    if !tokenizer_path.exists() {
        return Ok(None);
    }

    let raw = std::fs::read_to_string(&tokenizer_path)?;
    let parsed: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };

    // tokenizer.json schema: { "model": { "vocab": { "<token>": <id>, ... } }, "added_tokens": [...] }
    let model_section = match parsed.get("model") {
        Some(v) => v,
        None => return Ok(None),
    };
    let vocab_obj = match model_section.get("vocab").and_then(|v| v.as_object()) {
        Some(o) => o,
        None => return Ok(None),
    };

    // The de-padded vocab MUST match what the GGUF emit puts into
    // `tokenizer.ggml.tokens` — the peer's loader compares the embedding
    // row count against that array.  `src/backends/gguf.rs::emit_vocab_kv`
    // currently sizes that array from `vocab_obj` only (max id + 1 over
    // the base vocab map), NOT including `added_tokens`.  For the
    // Qwen3.6-27B + apex MoE this gives 248044 (vocab) vs the union of
    // 248070 (vocab ∪ added_tokens, ids 248044..248069 are the 26 chat
    // special tokens).  The peer expects 248044, so this routine returns
    // the same.
    //
    // **Known follow-up:** extending the GGUF emit to also include
    // added_tokens (and bumping the embedding to match, 248070 rows) is
    // the strictly-correct end state — it would preserve the trained
    // embeddings for the 26 chat special tokens (currently those rows in
    // safetensors are dropped during truncation).  Tracked separately;
    // this routine returns 248044 to keep the convert + load contract
    // consistent with current emit code.
    let mut max_id: u64 = 0;
    let mut any_token: bool = false;
    for (_, id) in vocab_obj.iter() {
        if let Some(n) = id.as_u64() {
            any_token = true;
            if n > max_id {
                max_id = n;
            }
        }
    }
    if !any_token {
        return Ok(None);
    }
    let true_vocab = max_id + 1;

    if true_vocab < metadata.vocab_size {
        Ok(Some(true_vocab))
    } else {
        Ok(None)
    }
}

/// Truncate `model.embed_tokens.weight` and `lm_head.weight` to the actual
/// (de-padded) vocab row count — matches the standard `convert_hf_to_gguf.py`
/// behaviour for padded vocabularies (e.g. Qwen3.5-family) and prevents the
/// `tensor 'token_embd.weight' has wrong shape` rejection at peer load.
///
/// Mutates `metadata.vocab_size` to the de-padded value so downstream
/// metadata emission is consistent.
///
/// Returns the number of tensors truncated (0, 1, or 2 — embed and/or lm_head).
///
/// # Sovereignty
///
/// Pure-Rust truncation; reads tokenizer.json from the source `input_dir`
/// only, never consults peer output to "verify" the padding.
pub fn truncate_padded_vocab(
    tensor_map: &mut TensorMap,
    metadata: &mut ModelMetadata,
    true_vocab: u64,
) -> usize {
    use crate::ir::DType;

    // ADR-012 Bug 6 (2026-04-26): detect the actual padded row count from
    // one of the embed tensors rather than relying solely on
    // `metadata.vocab_size`.  This makes the helper idempotent and lets
    // it work on the P9b re-read path where `metadata.vocab_size` was
    // already de-padded by the first-pass call but the freshly-re-read
    // `tensor_map` still has the padded safetensors rows (e.g. 248320 for
    // Qwen3.6-27B with `metadata.vocab_size==248044`).  Falls back to
    // `metadata.vocab_size` when no embed tensor is present so callers
    // that only want a metadata-level de-pad still see the post-call
    // invariant `metadata.vocab_size == true_vocab` (preserves the
    // existing `truncate_padded_vocab_skips_when_no_embed_present` test
    // contract).
    let original_vocab = ["model.embed_tokens.weight", "lm_head.weight"]
        .iter()
        .find_map(|k| {
            tensor_map
                .tensors
                .get(*k)
                .and_then(|t| t.shape.first().map(|&r| r as u64))
        })
        .unwrap_or(metadata.vocab_size);
    if true_vocab >= original_vocab {
        return 0;
    }

    let embed_keys = ["model.embed_tokens.weight", "lm_head.weight"];
    let mut truncated = 0usize;

    for &key in &embed_keys {
        let Some(tensor) = tensor_map.tensors.get_mut(key) else {
            continue;
        };
        // Expected shape [vocab_size, hidden_size] in row-major safetensors order.
        if tensor.shape.len() != 2 {
            continue;
        }
        let rows = tensor.shape[0] as u64;
        let cols = tensor.shape[1];
        if rows != original_vocab {
            continue; // not actually padded along axis 0; skip
        }
        let elem_bytes = match tensor.dtype {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::U8 => 1,
            _ => continue, // unknown layout; safer to skip than corrupt
        };
        let new_rows = true_vocab as usize;
        let new_byte_len = new_rows * cols * elem_bytes;
        if new_byte_len > tensor.data.len() {
            continue; // shouldn't happen if shape matches, but be defensive
        }
        // ADR-014 P13 step 2 (iter-79): rebuild via slice-to-Vec instead of
        // in-place `.truncate()` so the same code works whether
        // `tensor.data` is `Vec<u8>` (today) or `Arc<[u8]>` (post-iter-80+
        // P13 migration).  `tensor.data[..new_byte_len].to_vec()` allocates
        // a new Vec sized exactly for the de-padded slice.
        let truncated_data: Vec<u8> = tensor.data[..new_byte_len].to_vec();
        tensor.data = std::sync::Arc::new(truncated_data);
        tensor.shape[0] = new_rows;
        truncated += 1;
        tracing::info!(
            tensor = key,
            from_rows = original_vocab,
            to_rows = new_rows,
            "ADR-012 vocab-pad fix: truncated embedding to de-padded vocab"
        );
    }

    metadata.vocab_size = true_vocab;
    truncated
}
