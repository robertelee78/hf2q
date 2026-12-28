//! ADR-037 Phase E3b — EAGLE-3 drafter weights schema + safetensors loader.
//!
//! Strict manifest-based loader: every tensor's name + dtype + shape is
//! validated against [`Eagle3DrafterConfig`] at load time. No fallback,
//! no stub. Mirrors the pattern shipped at
//! `src/inference/spec_decode/dflash/weights.rs` (DFlash drafter).
//!
//! ## Tensor inventory
//!
//! The manifest is config-driven — these gates control conditional
//! tensors:
//!
//! | Config flag                | Tensors gated                          |
//! |----------------------------|----------------------------------------|
//! | always present             | `embed_tokens.weight`, `fc.weight`,    |
//! |                            | `norm.weight`, `layers.0.input_lay…`,  |
//! |                            | `layers.0.hidden_norm.weight`,         |
//! |                            | `layers.0.post_attention_lay…`, all    |
//! |                            | self_attn projections, mlp projections |
//! | `norm_before_fc = true`    | `input_norm.weight` `[fc_input_size]` |
//! | `fc_norm = true`           | `fc_norm.{i}.weight` × `num_aux`,      |
//! |                            | shape `[target_hidden_size]`           |
//! | `use_qk_norm = true`       | `layers.0.self_attn.{q,k}_norm.weight` |
//! |                            | shape `[head_dim]`                     |
//! | `attention_bias = true`    | `{q,k,v,o}_proj.bias`                  |
//! | `tie_lm_head = false`      | `lm_head.weight`                       |
//! | `include_draft_id_mapping  | `draft_id_to_target_id` I64            |
//! |  = true`                   |                                        |
//!
//! ## First-layer Q/K/V input width contract
//!
//! Per vLLM `llama_eagle3.py:53`, the EAGLE-3 first decoder layer has
//! `qkv_input_size = 2 * hidden_size` (concat of `input_layernorm(embeds)`
//! + `hidden_norm(hidden_states)`). The `q_proj` / `k_proj` / `v_proj`
//! tensors therefore have **second-dim = 2 * hidden_size** — NOT
//! `hidden_size` like in a normal transformer layer. Tests verify this
//! invariant (`adr_037_e3b_layer0_qkv_input_width_is_2x_hidden`).
//!
//! ## Why we expect SEPARATE q/k/v/gate/up tensors (not stacked)
//!
//! vLLM stacks QKV + gate/up IN MEMORY for efficiency (peer line 254-260),
//! but the SAFETENSORS files published from EAGLE-3 training carry
//! separate tensors. Our loader expects the published format.

use super::config::Eagle3DrafterConfig;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum Eagle3WeightsError {
    #[error("eagle3 weights IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("eagle3 weights safetensors error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error("eagle3 weights: missing tensor `{0}`")]
    Missing(String),
    #[error("eagle3 weights: tensor `{name}` has dtype {actual:?}, expected {expected:?}")]
    Dtype {
        name: String,
        actual: Dtype,
        expected: Dtype,
    },
    #[error("eagle3 weights: tensor `{name}` has shape {actual:?}, expected {expected:?}")]
    Shape {
        name: String,
        actual: Vec<usize>,
        expected: Vec<usize>,
    },
    #[error("eagle3 weights: unexpected extra tensor `{0}` not in manifest")]
    Extra(String),
    #[error("eagle3 weights: invalid config: {0}")]
    Config(String),
}

/// Default dtype for floating tensors (BF16 per EAGLE-3 paper +
/// vLLM default training).
pub const EAGLE3_FLOAT_DTYPE: Dtype = Dtype::BF16;

/// Dtype for the integer `draft_id_to_target_id` mapping (I64 per
/// vLLM line 333 `torch.zeros(... dtype=torch.long)`).
pub const EAGLE3_DRAFT_ID_DTYPE: Dtype = Dtype::I64;

/// A single expected tensor in the manifest.
#[derive(Debug, Clone)]
pub struct ExpectedTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

impl ExpectedTensor {
    fn float(name: impl Into<String>, shape: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            shape,
            dtype: EAGLE3_FLOAT_DTYPE,
        }
    }
    fn int_i64(name: impl Into<String>, shape: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            shape,
            dtype: EAGLE3_DRAFT_ID_DTYPE,
        }
    }
}

/// Build the full expected-tensor manifest from a validated config.
///
/// The manifest must match the safetensors file exactly — no missing,
/// no extra tensors (strict mode per mantra "no fallback").
///
/// Order is stable so tests + downstream consumers can rely on
/// `manifest[i]` indexing. The ordering follows the natural
/// "globals → layer-internals (alphabetical) → trailing-globals"
/// pattern from DFlash for consistency.
pub fn expected_manifest(cfg: &Eagle3DrafterConfig) -> Vec<ExpectedTensor> {
    let h = cfg.hidden_size;
    let fc_in = cfg.fc_input_size();
    let qkv_in = cfg.qkv_input_width();
    let qh_dh = cfg.q_proj_out();
    let kh_dh = cfg.kv_proj_out();
    let dh = cfg.head_dim;
    let inter = cfg.intermediate_size;
    let th = cfg.target_hidden_size;
    let num_aux = cfg.num_aux_hidden_states;

    // Capacity: ~3 leading globals + (optional input_norm) +
    // (optional fc_norm × num_aux) + ~10 layer tensors + (optional
    // 2 qk_norms) + (optional 4 biases) + 2 trailing globals +
    // (optional lm_head) + (optional draft_id_to_target_id).
    let est = 3 + 1 + num_aux + 10 + 2 + 4 + 2 + 1 + 1;
    let mut m = Vec::with_capacity(est);

    // === Leading globals ===
    // embed_tokens is OPTIONAL — vLLM peer (llama_eagle3.py:449-450)
    // treats missing EAGLE embed weights as valid and shares the
    // target's embedding table. Codex /cfa E3 Major (2026-05-22).
    if cfg.has_own_embed_tokens {
        m.push(ExpectedTensor::float(
            "embed_tokens.weight",
            vec![cfg.vocab_size, h],
        ));
    }
    m.push(ExpectedTensor::float("fc.weight", vec![h, fc_in]));

    // Optional: input_norm (single RMSNorm over fc_input_size).
    if cfg.norm_before_fc {
        m.push(ExpectedTensor::float("input_norm.weight", vec![fc_in]));
    }

    // Optional: per-aux RMSNorms each [target_hidden_size]. Indexed
    // by capture position, NOT target layer ID.
    if cfg.fc_norm {
        for i in 0..num_aux {
            m.push(ExpectedTensor::float(
                format!("fc_norm.{i}.weight"),
                vec![th],
            ));
        }
    }

    // === The single layer (layers.0) ===
    // Layer norms (all hidden_size unless specified).
    m.push(ExpectedTensor::float(
        "layers.0.input_layernorm.weight",
        vec![h],
    ));
    m.push(ExpectedTensor::float(
        "layers.0.hidden_norm.weight",
        vec![h],
    ));
    m.push(ExpectedTensor::float(
        "layers.0.post_attention_layernorm.weight",
        vec![h],
    ));

    // Self-attention projections. NOTE: q/k/v input width is
    // 2*hidden_size for the EAGLE-3 first layer (concat input).
    m.push(ExpectedTensor::float(
        "layers.0.self_attn.q_proj.weight",
        vec![qh_dh, qkv_in],
    ));
    m.push(ExpectedTensor::float(
        "layers.0.self_attn.k_proj.weight",
        vec![kh_dh, qkv_in],
    ));
    m.push(ExpectedTensor::float(
        "layers.0.self_attn.v_proj.weight",
        vec![kh_dh, qkv_in],
    ));
    m.push(ExpectedTensor::float(
        "layers.0.self_attn.o_proj.weight",
        vec![h, qh_dh],
    ));

    // Optional Q/K head-norm (Qwen-style). Per-head_dim.
    if cfg.use_qk_norm {
        m.push(ExpectedTensor::float(
            "layers.0.self_attn.q_norm.weight",
            vec![dh],
        ));
        m.push(ExpectedTensor::float(
            "layers.0.self_attn.k_norm.weight",
            vec![dh],
        ));
    }

    // Optional attention biases.
    if cfg.attention_bias {
        m.push(ExpectedTensor::float(
            "layers.0.self_attn.q_proj.bias",
            vec![qh_dh],
        ));
        m.push(ExpectedTensor::float(
            "layers.0.self_attn.k_proj.bias",
            vec![kh_dh],
        ));
        m.push(ExpectedTensor::float(
            "layers.0.self_attn.v_proj.bias",
            vec![kh_dh],
        ));
        m.push(ExpectedTensor::float(
            "layers.0.self_attn.o_proj.bias",
            vec![h],
        ));
    }

    // MLP — SwiGLU (gate / up / down).
    m.push(ExpectedTensor::float(
        "layers.0.mlp.gate_proj.weight",
        vec![inter, h],
    ));
    m.push(ExpectedTensor::float(
        "layers.0.mlp.up_proj.weight",
        vec![inter, h],
    ));
    m.push(ExpectedTensor::float(
        "layers.0.mlp.down_proj.weight",
        vec![h, inter],
    ));

    // === Trailing globals ===
    m.push(ExpectedTensor::float("norm.weight", vec![h]));

    if !cfg.tie_lm_head {
        m.push(ExpectedTensor::float(
            "lm_head.weight",
            vec![cfg.draft_vocab_size, h],
        ));
    }

    if cfg.include_draft_id_mapping {
        m.push(ExpectedTensor::int_i64(
            "draft_id_to_target_id",
            vec![cfg.draft_vocab_size],
        ));
    }

    m
}

/// Memmapped safetensors file. Mirrors DFlash's `DFlashWeightsFile`.
pub struct Eagle3WeightsFile {
    _mmap: memmap2::Mmap,
    bytes: &'static [u8],
}

impl Eagle3WeightsFile {
    /// Memmap a safetensors file. The mapping is read-only and lives
    /// as long as `self`.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, Eagle3WeightsError> {
        let file = std::fs::File::open(path.as_ref())?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        // SAFETY: we keep `_mmap` alive on this struct, so the slice
        // is valid for the lifetime of `self`. Borrowers via
        // `Eagle3Weights::load` get a constrained lifetime tied to
        // the &self borrow.
        let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(mmap.as_ptr(), mmap.len()) };
        Ok(Self { _mmap: mmap, bytes })
    }

    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }
}

/// View into a loaded EAGLE-3 safetensors file, validated against config.
///
/// `tensors[i]` corresponds to `manifest[i]` — same order, 1:1.
#[derive(Debug)]
pub struct Eagle3Weights<'data> {
    pub manifest: Vec<ExpectedTensor>,
    pub tensors: Vec<TensorView<'data>>,
}

impl<'data> Eagle3Weights<'data> {
    /// Parse + validate the safetensors file bytes against the
    /// expected-tensor manifest derived from `cfg`. Strict: every
    /// expected tensor MUST be present with the expected dtype + shape;
    /// no extra tensors allowed.
    ///
    /// Codex /cfa E3 Major (2026-05-22): vLLM EAGLE-3 checkpoints
    /// sometimes use `d2t` as the safetensors key for the draft→target
    /// vocab mapping and `t2d` for the inverse. Per vLLM
    /// `llama_eagle3.py:415-419`, `d2t` is canonically renamed to
    /// `draft_id_to_target_id` and `t2d` is skipped. We apply the
    /// same normalization here so vLLM-format checkpoints load
    /// without manual remapping.
    pub fn load(bytes: &'data [u8], cfg: &Eagle3DrafterConfig) -> Result<Self, Eagle3WeightsError> {
        // Codex /cfa E3 Major (2026-05-22): defensive cfg.validate()
        // at the loader entry. Without this, an invalid config silently
        // builds a wrong manifest and surfaces as confusing
        // Missing/Shape errors at load time.
        cfg.validate()
            .map_err(|e| Eagle3WeightsError::Config(e.to_string()))?;

        let st = SafeTensors::deserialize(bytes)?;
        let manifest = expected_manifest(cfg);

        // Apply vLLM EAGLE-3 name normalization: d2t → draft_id_to_target_id;
        // t2d skipped. verifier_lm_head.weight / verifier_norm.weight are in
        // `_keys_to_ignore_on_save` per Speculators eagle3/core.py — skip them
        // silently (ADR-038 §3.4.3, AC-G4-4.3).
        let resolve_name = |incoming: &str| -> Option<String> {
            if incoming == "t2d"
                || incoming == "verifier_lm_head.weight"
                || incoming == "verifier_norm.weight"
            {
                None // skipped — not an error
            } else if incoming == "d2t" {
                Some("draft_id_to_target_id".to_string())
            } else {
                Some(incoming.to_string())
            }
        };

        // Build name set for the "no extras" check.
        let expected_names: std::collections::HashSet<&str> =
            manifest.iter().map(|t| t.name.as_str()).collect();
        for name in st.names() {
            let name_str: &str = name;
            match resolve_name(name_str) {
                None => continue, // skipped tensor — not an error
                Some(canonical) => {
                    if !expected_names.contains(canonical.as_str()) {
                        return Err(Eagle3WeightsError::Extra(name.to_string()));
                    }
                }
            }
        }

        // For lookup, build a map from canonical → raw safetensors name.
        let mut canonical_to_raw: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        for raw_name in st.names() {
            let raw: &str = raw_name;
            if let Some(canonical) = resolve_name(raw) {
                canonical_to_raw.insert(canonical, raw.to_string());
            }
        }

        let mut tensors = Vec::with_capacity(manifest.len());
        for exp in &manifest {
            let raw_name = canonical_to_raw
                .get(exp.name.as_str())
                .ok_or_else(|| Eagle3WeightsError::Missing(exp.name.clone()))?;
            let view = st.tensor(raw_name).map_err(|e| match e {
                safetensors::SafeTensorError::TensorNotFound(_) => {
                    Eagle3WeightsError::Missing(exp.name.clone())
                }
                other => Eagle3WeightsError::Safetensors(other),
            })?;
            if view.dtype() != exp.dtype {
                return Err(Eagle3WeightsError::Dtype {
                    name: exp.name.clone(),
                    actual: view.dtype(),
                    expected: exp.dtype,
                });
            }
            let actual: Vec<usize> = view.shape().to_vec();
            if actual != exp.shape {
                return Err(Eagle3WeightsError::Shape {
                    name: exp.name.clone(),
                    actual,
                    expected: exp.shape.clone(),
                });
            }
            tensors.push(view);
        }

        Ok(Self { manifest, tensors })
    }

    /// Look up a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorView<'data>> {
        self.manifest
            .iter()
            .position(|t| t.name == name)
            .map(|i| &self.tensors[i])
    }

    /// Total bytes occupied by all tensor data (excludes header).
    pub fn total_data_bytes(&self) -> usize {
        self.tensors.iter().map(|t| t.data().len()).sum()
    }
}
