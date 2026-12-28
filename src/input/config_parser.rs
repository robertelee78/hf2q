//! HuggingFace config.json parser.
//!
//! Parses arbitrary HF model configurations using serde_json::Value.
//! No hardcoded model families — handles any config.json structure.
//!
//! ADR-012 Decision 2: extended with 18 Qwen3.5-family fields (all Option<T>).
//! Chesterton's fence: all new fields default to None — Gemma4 parsing is
//! byte-identical before and after this change.

use std::path::Path;

use serde_json::Value;
use thiserror::Error;
use tracing::warn;

use crate::ir::{ModelMetadata, RopeParameters};

pub(crate) mod qwen4;

/// Errors from config parsing.
#[derive(Error, Debug)]
pub enum ConfigParseError {
    #[error("Failed to read config file '{path}': {source}")]
    ReadError {
        path: String,
        source: std::io::Error,
    },

    #[error("Failed to parse config JSON from '{path}': {source}")]
    JsonError {
        path: String,
        source: serde_json::Error,
    },

    #[error("Config missing required field: {field}")]
    MissingField { field: String },

    #[error("Config field '{field}' has invalid value '{value}': {reason}")]
    InvalidFieldValue {
        field: String,
        value: String,
        reason: String,
    },
}

/// Parse a HuggingFace config.json into ModelMetadata.
///
/// This parser handles arbitrary architectures by:
/// 1. Looking for standard fields in the top-level config
/// 2. Falling back to nested text_config (for multimodal models like Gemma4)
/// 3. Warning on missing optional fields rather than failing
pub fn parse_config(config_path: &Path) -> Result<ModelMetadata, ConfigParseError> {
    let content =
        std::fs::read_to_string(config_path).map_err(|e| ConfigParseError::ReadError {
            path: config_path.display().to_string(),
            source: e,
        })?;

    let config: Value =
        serde_json::from_str(&content).map_err(|e| ConfigParseError::JsonError {
            path: config_path.display().to_string(),
            source: e,
        })?;

    parse_config_value(&config, config_path)
}

/// Parse a config.json Value into ModelMetadata.
fn parse_config_value(
    config: &Value,
    config_path: &Path,
) -> Result<ModelMetadata, ConfigParseError> {
    let deepseek41 =
        crate::core::model_arch::deepseek41_target(config).map_err(|(field, reason)| {
            let value = field.split('.').fold(config, |object, key| &object[key]);
            ConfigParseError::InvalidFieldValue {
                field: field.to_owned(),
                value: value.to_string(),
                reason: reason.to_owned(),
            }
        })?;
    // Architecture name — required
    let architecture =
        extract_architecture(config).ok_or_else(|| ConfigParseError::MissingField {
            field: "architectures".to_string(),
        })?;

    let model_type = extract_string(config, "model_type").unwrap_or_else(|| "unknown".to_string());

    // For multimodal models (like Gemma4), the text config is nested
    let text_config = config.get("text_config");
    let primary = if deepseek41 {
        text_config.filter(|value| value.is_object()).ok_or_else(|| ConfigParseError::MissingField {
            field: "text_config".to_string(),
        })?
    } else {
        text_config.unwrap_or(config)
    };

    let hidden_size = extract_u64(primary, "hidden_size").unwrap_or_else(|| {
        warn!("config.json missing hidden_size — defaulting to 0");
        0
    });

    let num_layers = extract_u64(primary, "num_hidden_layers").unwrap_or_else(|| {
        warn!("config.json missing num_hidden_layers — defaulting to 0");
        0
    }) as u32;

    let num_attention_heads = extract_u64(primary, "num_attention_heads").unwrap_or_else(|| {
        warn!("config.json missing num_attention_heads — defaulting to 0");
        0
    }) as u32;

    let num_kv_heads = extract_u64(primary, "num_key_value_heads").map(|v| v as u32);

    let vocab_size = extract_u64(primary, "vocab_size").unwrap_or_else(|| {
        warn!("config.json missing vocab_size — defaulting to 0");
        0
    });

    let dtype = extract_string(primary, "dtype")
        .or_else(|| extract_string(config, "dtype"))
        .unwrap_or_else(|| {
            warn!("config.json missing dtype — defaulting to 'float16'");
            "float16".to_string()
        });

    let layer_types = extract_layer_types(primary);

    let num_experts = extract_u64(primary, "num_experts")
        .or_else(|| extract_u64(primary, "n_routed_experts"))
        .map(|v| v as u32);
    let top_k_experts = extract_u64(primary, "top_k_experts")
        .or_else(|| extract_u64(primary, "num_experts_per_tok"))
        .map(|v| v as u32);

    let intermediate_size = extract_u64(primary, "intermediate_size");

    // Count shards by looking at the directory
    let shard_count = count_shards(config_path);

    // Estimate parameter count from the index.json or config
    let param_count = estimate_param_count(config_path, config);

    // --- ADR-012 Decision 2: Qwen3.5-family extended fields ---
    // All are Option<T> with None defaults — Gemma4 AST is unchanged.

    // Explicit layer_types from JSON (preferred over interval derivation).
    // Note: extract_layer_types() above returns Vec (used for the legacy field).
    // Here we separately capture the raw JSON array — None means absent from JSON.
    let explicit_layer_types = extract_explicit_layer_types(primary);

    let full_attention_interval = extract_u64(primary, "full_attention_interval").map(|v| v as u32);

    let attn_output_gate = extract_bool(primary, "attn_output_gate");

    // head_dim: explicitly parsed — never derived. Decoupled from hidden_size/num_heads.
    let head_dim = extract_u64(primary, "head_dim").map(|v| v as u32);

    let partial_rotary_factor = extract_f64(primary, "partial_rotary_factor").map(|v| v as f32);

    // Nested rope_parameters object
    let rope_parameters = extract_rope_parameters(primary);

    // Linear-attention (Gated DeltaNet) kernel dimensions
    let linear_conv_kernel_dim = extract_u64(primary, "linear_conv_kernel_dim").map(|v| v as u32);
    let linear_key_head_dim = extract_u64(primary, "linear_key_head_dim").map(|v| v as u32);
    let linear_num_key_heads = extract_u64(primary, "linear_num_key_heads").map(|v| v as u32);
    let linear_value_head_dim = extract_u64(primary, "linear_value_head_dim").map(|v| v as u32);
    let linear_num_value_heads = extract_u64(primary, "linear_num_value_heads").map(|v| v as u32);

    // mamba_ssm_dtype: validated enum-like — only three accepted values.
    let mamba_ssm_dtype = extract_mamba_ssm_dtype(primary)?;

    // MoE sizing
    let moe_intermediate_size = extract_u64(primary, "moe_intermediate_size").map(|v| v as u32);
    let shared_expert_intermediate_size =
        extract_u64(primary, "shared_expert_intermediate_size").map(|v| v as u32);

    // MTP fields
    let mtp_num_hidden_layers = extract_u64(primary, "mtp_num_hidden_layers").map(|v| v as u32);
    let mtp_use_dedicated_embeddings = extract_bool(primary, "mtp_use_dedicated_embeddings");

    // Router fields
    let output_router_logits = extract_bool(primary, "output_router_logits");
    let router_aux_loss_coef = extract_f64(primary, "router_aux_loss_coef").map(|v| v as f32);

    Ok(ModelMetadata {
        architecture,
        model_type,
        param_count,
        hidden_size,
        num_layers,
        layer_types,
        num_attention_heads,
        num_kv_heads,
        vocab_size,
        dtype,
        shard_count,
        num_experts,
        top_k_experts,
        intermediate_size,
        raw_config: config.clone(),
        // ADR-012 P1 fields
        explicit_layer_types,
        full_attention_interval,
        attn_output_gate,
        head_dim,
        partial_rotary_factor,
        rope_parameters,
        linear_conv_kernel_dim,
        linear_key_head_dim,
        linear_num_key_heads,
        linear_value_head_dim,
        linear_num_value_heads,
        mamba_ssm_dtype,
        moe_intermediate_size,
        shared_expert_intermediate_size,
        mtp_num_hidden_layers,
        mtp_use_dedicated_embeddings,
        output_router_logits,
        router_aux_loss_coef,
    })
}

/// Validate that all required Qwen3.5-MoE fields are present, returning an error
/// identifying the first missing field by name. Called by P2+ when arch == "qwen35moe".
///
/// ADR-012 Decision 2: "missing required-for-qwen35moe fields … returns an error
/// with a clear message identifying the missing field — not silent zero-filling."
/// Shared qwen35-family field validator (both dense and MoE).
///
/// Checks every hparam the linear-attention transforms need. The MoE
/// variant calls this PLUS `validate_required_qwen35moe_extra_fields`.
fn validate_required_qwen35_common_fields(
    metadata: &ModelMetadata,
) -> Result<(), ConfigParseError> {
    macro_rules! require {
        ($field:expr, $name:literal) => {
            if $field.is_none() {
                return Err(ConfigParseError::MissingField {
                    field: $name.to_string(),
                });
            }
        };
    }

    require!(metadata.rope_parameters, "rope_parameters");
    if let Some(ref rp) = metadata.rope_parameters {
        if rp.mrope_section.is_empty() {
            return Err(ConfigParseError::MissingField {
                field: "rope_parameters.mrope_section".to_string(),
            });
        }
    }

    require!(metadata.full_attention_interval, "full_attention_interval");
    require!(metadata.head_dim, "head_dim");
    require!(metadata.linear_conv_kernel_dim, "linear_conv_kernel_dim");
    require!(metadata.linear_key_head_dim, "linear_key_head_dim");
    require!(metadata.linear_num_key_heads, "linear_num_key_heads");
    require!(metadata.linear_value_head_dim, "linear_value_head_dim");
    require!(metadata.linear_num_value_heads, "linear_num_value_heads");
    require!(metadata.mamba_ssm_dtype, "mamba_ssm_dtype");
    require!(metadata.mtp_num_hidden_layers, "mtp_num_hidden_layers");

    Ok(())
}

/// Dense-variant field validator — subset of MoE requirements.
///
/// Dense Qwen3.5 does not use `moe_intermediate_size` or
/// `shared_expert_intermediate_size`. Calling the MoE validator on a
/// dense model produces a false-positive "missing field" error.
pub fn validate_required_qwen35_fields(metadata: &ModelMetadata) -> Result<(), ConfigParseError> {
    validate_required_qwen35_common_fields(metadata)
}

pub fn validate_required_qwen35moe_fields(
    metadata: &ModelMetadata,
) -> Result<(), ConfigParseError> {
    validate_required_qwen35_common_fields(metadata)?;

    macro_rules! require {
        ($field:expr, $name:literal) => {
            if $field.is_none() {
                return Err(ConfigParseError::MissingField {
                    field: $name.to_string(),
                });
            }
        };
    }
    require!(metadata.moe_intermediate_size, "moe_intermediate_size");
    require!(
        metadata.shared_expert_intermediate_size,
        "shared_expert_intermediate_size"
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// Extraction helpers
// ---------------------------------------------------------------------------

/// Extract the architecture name from config.
fn extract_architecture(config: &Value) -> Option<String> {
    config
        .get("architectures")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

/// Extract a string field.
fn extract_string(config: &Value, field: &str) -> Option<String> {
    config
        .get(field)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

/// Extract a u64 field.
fn extract_u64(config: &Value, field: &str) -> Option<u64> {
    config.get(field).and_then(|v| v.as_u64())
}

/// Extract a bool field.
fn extract_bool(config: &Value, field: &str) -> Option<bool> {
    config.get(field).and_then(|v| v.as_bool())
}

/// Extract an f64 field.
fn extract_f64(config: &Value, field: &str) -> Option<f64> {
    config.get(field).and_then(|v| v.as_f64())
}

/// Extract layer types from config (legacy path used for `layer_types` in ModelMetadata).
///
/// Returns a Vec<String> because the existing field is `Vec<String>`.
/// If the JSON contains an explicit array, use that; otherwise derive.
fn extract_layer_types(config: &Value) -> Vec<String> {
    if let Some(types) = config.get("layer_types").and_then(|v| v.as_array()) {
        return types
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect();
    }

    // If no explicit layer_types, generate a default list
    let num_layers = extract_u64(config, "num_hidden_layers").unwrap_or(0) as usize;
    if num_layers > 0 {
        // Check for MoE indicators
        let has_moe = config
            .get("enable_moe_block")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            || config
                .get("num_experts")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
                > 1;

        let layer_type = if has_moe {
            "moe_attention"
        } else {
            "attention"
        };
        return vec![layer_type.to_string(); num_layers];
    }

    Vec::new()
}

/// Extract the explicit layer_types array as Option<Vec<String>>.
///
/// Returns None when the field is absent (Gemma4 path — None preserves existing AST).
/// Returns Some(...) only when the JSON explicitly contains "layer_types".
fn extract_explicit_layer_types(config: &Value) -> Option<Vec<String>> {
    config
        .get("layer_types")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
}

/// Extract nested rope config.
///
/// Accepts EITHER of two HF config formats (some models ship one,
/// some the other — both are "valid" HF; Qwen3.6 uses `rope_parameters`,
/// older models use `rope_scaling`):
///
///   - `rope_parameters` (Qwen3.6 / Qwen3.5-MoE convention) — nested
///     object with explicit `rope_theta`, `mrope_section`, etc.
///   - `rope_scaling` (older Qwen / Llama convention) — same nested
///     object shape but keyed under a different name; `type` field
///     maps to our `rope_type` field. `rope_theta` may live on the
///     parent config rather than inside the object.
///
/// Returns None when neither is present (Gemma4, LLaMA, etc.).
/// Per mantra (Chesterton's fence): the caller in P2+ was silently
/// missing rope metadata emission when configs used `rope_scaling`;
/// this accepts both forms to eliminate that silent fallback.
fn extract_rope_parameters(config: &Value) -> Option<RopeParameters> {
    let (obj, is_scaling_form) = match config.get("rope_parameters").and_then(|v| v.as_object()) {
        Some(o) => (o, false),
        None => match config.get("rope_scaling").and_then(|v| v.as_object()) {
            Some(o) => (o, true),
            None => return None,
        },
    };

    let mrope_interleaved = obj
        .get("mrope_interleaved")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let mrope_section = obj
        .get("mrope_section")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().map(|n| n as u32))
                .collect::<Vec<u32>>()
        })
        .unwrap_or_default();

    // `rope_theta` can live inside the nested object (preferred) OR
    // on the parent config (legacy `rope_scaling` form). Check both.
    let rope_theta = obj
        .get("rope_theta")
        .and_then(|v| v.as_f64())
        .or_else(|| config.get("rope_theta").and_then(|v| v.as_f64()))
        .unwrap_or(0.0);

    // Rope type naming: `rope_type` in the new form, `type` in the
    // legacy `rope_scaling` form.
    let rope_type = obj
        .get("rope_type")
        .or_else(|| {
            if is_scaling_form {
                obj.get("type")
            } else {
                None
            }
        })
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let partial_rotary_factor = obj
        .get("partial_rotary_factor")
        .and_then(|v| v.as_f64())
        .or_else(|| config.get("partial_rotary_factor").and_then(|v| v.as_f64()))
        .unwrap_or(0.0) as f32;

    Some(RopeParameters {
        mrope_interleaved,
        mrope_section,
        rope_theta,
        rope_type,
        partial_rotary_factor,
    })
}

/// Extract and validate `mamba_ssm_dtype`.
///
/// Accepted values: "float32", "bfloat16", "float16".
/// Returns Ok(None) when absent. Returns Err when present but invalid.
/// Silent acceptance of arbitrary strings is a broken window (ADR-012 mantra).
fn extract_mamba_ssm_dtype(config: &Value) -> Result<Option<String>, ConfigParseError> {
    match config.get("mamba_ssm_dtype") {
        None => Ok(None),
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| ConfigParseError::InvalidFieldValue {
                    field: "mamba_ssm_dtype".to_string(),
                    value: v.to_string(),
                    reason: "must be a string".to_string(),
                })?;
            match s {
                "float32" | "bfloat16" | "float16" => Ok(Some(s.to_string())),
                other => Err(ConfigParseError::InvalidFieldValue {
                    field: "mamba_ssm_dtype".to_string(),
                    value: other.to_string(),
                    reason: "must be one of: float32, bfloat16, float16".to_string(),
                }),
            }
        }
    }
}

/// Count safetensors shards in the model directory.
fn count_shards(config_path: &Path) -> u32 {
    let dir = match config_path.parent() {
        Some(d) => d,
        None => return 0,
    };

    // Check for sharded model (index.json)
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        if let Ok(content) = std::fs::read_to_string(&index_path) {
            if let Ok(index) = serde_json::from_str::<Value>(&content) {
                if let Some(weight_map) = index.get("weight_map").and_then(|v| v.as_object()) {
                    let mut shard_names: Vec<String> = weight_map
                        .values()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect();
                    shard_names.sort();
                    shard_names.dedup();
                    return shard_names.len() as u32;
                }
            }
        }
    }

    // Check for single shard
    if dir.join("model.safetensors").exists() {
        return 1;
    }

    // Count any .safetensors files
    let count = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter(|e| {
                    e.path()
                        .extension()
                        .map(|ext| ext == "safetensors")
                        .unwrap_or(false)
                })
                .count()
        })
        .unwrap_or(0);

    count as u32
}

/// Estimate total parameter count.
fn estimate_param_count(config_path: &Path, _config: &Value) -> u64 {
    let dir = match config_path.parent() {
        Some(d) => d,
        None => return 0,
    };

    // Try to read from index.json metadata
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        if let Ok(content) = std::fs::read_to_string(&index_path) {
            if let Ok(index) = serde_json::from_str::<Value>(&content) {
                if let Some(total_params) = index
                    .get("metadata")
                    .and_then(|m| m.get("total_parameters"))
                    .and_then(|v| v.as_u64())
                {
                    return total_params;
                }
                // Fallback: estimate from total_size (assume bf16 = 2 bytes per param)
                if let Some(total_size) = index
                    .get("metadata")
                    .and_then(|m| m.get("total_size"))
                    .and_then(|v| v.as_u64())
                {
                    return total_size / 2;
                }
            }
        }
    }

    0
}

/// Format model metadata for human-readable terminal display.
pub fn format_info(metadata: &ModelMetadata) -> String {
    use crate::progress::format_param_count;

    let mut lines = Vec::new();

    lines.push(format!(
        "  Architecture: {}",
        console::style(&metadata.architecture).bold()
    ));
    lines.push(format!("  Model type:   {}", metadata.model_type));
    lines.push(format!(
        "  Parameters:   {}",
        format_param_count(metadata.param_count)
    ));
    lines.push(format!("  Hidden size:  {}", metadata.hidden_size));
    lines.push(format!("  Layers:       {}", metadata.num_layers));

    // ADR-012 Decision 2 contract: use resolved_layer_types() rather than
    // the raw `layer_types` field for diagnostics. For Qwen3.5 configs that
    // supply only `full_attention_interval` (no explicit per-layer
    // enumeration), the raw field is the parser placeholder `["attention"; N]`
    // — a misleading display that hides the actual hybrid layer mix.
    let mut unique_types: Vec<String> = metadata.resolved_layer_types();
    unique_types.sort();
    unique_types.dedup();
    if !unique_types.is_empty() {
        lines.push(format!("  Layer types:  {}", unique_types.join(", ")));
    }

    lines.push(format!("  Attn heads:   {}", metadata.num_attention_heads));
    if let Some(kv) = metadata.num_kv_heads {
        lines.push(format!("  KV heads:     {}", kv));
    }
    lines.push(format!("  Vocab size:   {}", metadata.vocab_size));
    lines.push(format!("  Dtype:        {}", metadata.dtype));
    lines.push(format!("  Shards:       {}", metadata.shard_count));

    if let Some(experts) = metadata.num_experts {
        lines.push(format!("  Experts:      {}", experts));
    }
    if let Some(top_k) = metadata.top_k_experts {
        lines.push(format!("  Top-k:        {}", top_k));
    }
    if let Some(ffn) = metadata.intermediate_size {
        lines.push(format!("  FFN size:     {}", ffn));
    }

    if metadata.is_moe() {
        lines.push(format!(
            "  Type:         {} (Mixture of Experts)",
            console::style("MoE").yellow().bold()
        ));
    }

    lines.join("\n")
}
