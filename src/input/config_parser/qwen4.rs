//! The one Qwen4 graph hf2q has, and the check that a config describes it.

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

use crate::arch::entries::qwen4exp::ENTRY;

pub(crate) const LAYERS: usize = 40;
pub(crate) const PLE_LAYER: usize = 1;
pub(crate) const VISION_LAYERS: usize = 27;
pub(crate) const TABLE_PARTS: usize = 128;
pub(crate) const PART_ROWS: usize = 1_250_028;
pub(crate) const ROTARY_DIM: u32 = 64;
pub(crate) const IMAGE_ID: u32 = 248056;
pub(crate) const VIDEO_ID: u32 = 248057;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layer {
    DeltaNet,
    Qsa,
}

pub(crate) type Plan = [Layer; LAYERS + 1];

/// The appended native MTP is indexed attention, not another linear layer
/// or a fourth decoder group. The two index spaces meet at GGUF block 40.
pub(crate) fn plan() -> Plan {
    std::array::from_fn(|i| {
        if i == LAYERS || (i + 1) % 4 == 0 {
            Layer::Qsa
        } else {
            Layer::DeltaNet
        }
    })
}

/// The config of the published checkpoint.
fn contract() -> Value {
    let mut root = json!({
        "architectures": [ENTRY.hf_architecture], "model_type": ENTRY.model_type,
        "transformers_version": "5.26.0.dev0",
        "language_model_only": false, "tie_word_embeddings": false,
        "vision_start_token_id": 248053, "vision_end_token_id": 248054,
        "image_token_id": IMAGE_ID, "video_token_id": VIDEO_ID,
    });
    let mut text = json!({
        "initializer_range": 0.02, "router_aux_loss_coef": 0.001, "use_cache": true,
        "model_type": "qwen4_moe_text", "dtype": "bfloat16", "vocab_size": 248320,
        "bos_token_id": 248044, "eos_token_id": 248044, "pad_token_id": null,
        "hidden_size": 2048, "hidden_act": "silu", "num_hidden_layers": LAYERS,
        "tie_word_embeddings": false, "hc_count": 4, "hc_lowrank": 256,
        "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
        "full_attention_interval": 4, "attention_bias": false, "attention_dropout": 0.0,
        "max_position_embeddings": 1048576, "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6, "output_gate_type": "sigmoid",
        "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
        "indexer_budget": 2048, "indexer_compress_ratio": 4,
        "rope_parameters": {
            "mrope_interleaved": true, "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"
        }
    });
    let recurrent = json!({
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32, "mamba_ssm_dtype": "float32",
        "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512, "output_router_logits": false,
        "ple_layer_ids": [PLE_LAYER + 1], "ple_embed_dim": 2048, "ple_conv_kernel_size": 4,
        "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 10000000,
        "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": TABLE_PARTS,
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
        "mtp": {
            "hybrid": true, "num_hidden_layers": 1, "layer_types": ["full_attention"],
            "mtp_use_hidden_state_from_layer": null, "rope_theta": 10000000
        }
    });
    if let (Value::Object(text), Value::Object(fields)) = (&mut text, recurrent) {
        text.extend(fields);
    }
    text["layer_types"] = plan()[..LAYERS].iter().map(|layer| match layer {
        Layer::DeltaNet => Value::from("linear_attention"),
        Layer::Qsa => Value::from("full_attention"),
    }).collect::<Vec<_>>().into();
    root["text_config"] = text;
    root["vision_config"] = json!({
        "initializer_range": 0.02,
        "model_type": "qwen4_moe_vision", "depth": VISION_LAYERS, "hidden_size": 1152,
        "hidden_act": "gelu_pytorch_tanh", "in_channels": 3, "intermediate_size": 4304,
        "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 2048,
        "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2,
        "deepstack_visual_indexes": []
    });
    root
}

/// Fields of the published config that do not change what is computed, or
/// that the tensors and the tokenizer settle.
const NOT_CHECKED: [&str; 12] = [
    "transformers_version", "language_model_only", "initializer_range", "router_aux_loss_coef",
    "use_cache", "output_router_logits", "attention_dropout", "dtype", "mamba_ssm_dtype",
    "bos_token_id", "pad_token_id", "vision_config",
];

/// JSON may spell the same number as 4 or 4.0.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Array(a), Value::Array(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b)),
        _ => a == b || matches!((a.as_f64(), b.as_f64()), (Some(a), Some(b)) if a == b),
    }
}

/// Every field that is present must describe the graph hf2q has. Tools that
/// save a model leave out fields with the default value; those are listed in
/// `missing`. Fields hf2q does not know are ignored.
fn compare(scope: &str, actual: &Value, expected: &Value, missing: &mut Vec<String>) -> Result<()> {
    let (Value::Object(actual), Value::Object(expected)) = (actual, expected) else {
        ensure!(same(actual, expected), "hf2q implements Qwen4 with {scope} = {expected}, but config.json has {actual}");
        return Ok(());
    };
    for (key, value) in expected.iter().filter(|(key, _)| !NOT_CHECKED.contains(&key.as_str())) {
        let name = if scope.is_empty() { key.clone() } else { format!("{scope}.{key}") };
        match actual.get(key) {
            Some(field) => compare(&name, field, value, missing)?,
            None => missing.push(name),
        }
    }
    Ok(())
}

/// Check that a config names this architecture.
pub(crate) fn identify(raw: &[u8]) -> Result<Value> {
    let root: Value = serde_json::from_slice(raw).context("Qwen4 config.json")?;
    let model_type = root["model_type"].as_str().unwrap_or("missing");
    let names = root["architectures"].as_array().map(Vec::as_slice).unwrap_or_default();
    ensure!(model_type == ENTRY.model_type && names.iter().any(|name| name == ENTRY.hf_architecture),
        "expected {} / {}, got {} / {model_type}", ENTRY.hf_architecture, ENTRY.model_type, root["architectures"]);
    Ok(root)
}

/// Check that a config describes this architecture. Returns the fields it
/// leaves out. The draft and vision parts count only when they are converted.
pub(crate) fn check(raw: &[u8], draft: bool, vision: bool) -> Result<Vec<String>> {
    let root = identify(raw)?;
    let mut contract = contract();
    let mut missing = Vec::new();
    if vision {
        let part = contract["vision_config"].take();
        compare("vision_config", &root["vision_config"], &part, &mut missing)
            .context("--text-only converts the text model alone")?;
    }
    // The RoPE base and other settings show in no tensor.
    ensure!(root["text_config"].is_object(), "config.json has no text_config, which says how the model computes");
    if let (false, Some(text)) = (draft, contract["text_config"].as_object_mut()) {
        text.retain(|key, _| !key.starts_with("mtp"));
    }
    contract["architectures"] = root["architectures"].clone();
    compare("", &root, &contract, &mut missing)?;
    Ok(missing)
}
