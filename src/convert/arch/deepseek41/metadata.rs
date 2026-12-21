//! Upstream deepseek41 metadata; text_config is the only text authority.

use crate::backends::gguf::types::MetaValue;
use crate::convert::model_card::{
    emit_general_postlude, emit_general_prelude, get_model_id_components, ModelCard, SamplingConfig,
};
use serde_json::Value;
use std::path::Path;

fn u32_req(config: &Value, key: &str) -> Result<u32, String> {
    config
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| format!("deepseek_v41 text_config requires u32 `{key}`"))
}

fn f32_req(config: &Value, key: &str) -> Result<f32, String> {
    let value = config
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("deepseek_v41 text_config requires number `{key}`"))?
        as f32;
    if !value.is_finite() {
        return Err(format!("deepseek_v41 `{key}` is not finite F32"));
    }
    Ok(value)
}

pub fn u32_array(config: &Value, key: &str) -> Result<Vec<u32>, String> {
    config
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("deepseek_v41 requires array `{key}`"))?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| format!("deepseek_v41 `{key}` requires u32 entries"))
        })
        .collect()
}

pub fn text_config(wrapper: &Value) -> Result<&Value, String> {
    wrapper
        .get("text_config")
        .filter(|value| value.is_object())
        .ok_or_else(|| "deepseek_v41 requires object `text_config`".into())
}

pub fn build_metadata(
    wrapper: &Value,
    model_dir: &Path,
    file_type: u32,
    model_card: Option<&ModelCard>,
    sampling: Option<&SamplingConfig>,
    basename: Option<&str>,
) -> Result<Vec<(String, MetaValue)>, String> {
    let config = text_config(wrapper)?;
    let layers = u32_req(config, "num_hidden_layers")?;
    let ratios = u32_array(config, "compress_ratios")?;
    let nextn = config
        .get("num_nextn_predict_layers")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    if ratios.len() != layers as usize + nextn
        || ratios[..layers as usize]
            .iter()
            .any(|ratio| !matches!(ratio, 0 | 1 | 2))
        || ratios[layers as usize..].iter().any(|&ratio| ratio != 0)
    {
        return Err("deepseek_v41 compress_ratios must cover base and excluded draft layers (base 0/1/2, draft zero)".into());
    }
    if config
        .get("num_hash_layers")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        != 0
    {
        return Err("deepseek_v41 requires hash_layer_count=0".into());
    }
    if config
        .get("gate_temp")
        .and_then(Value::as_f64)
        .unwrap_or(1.0)
        != 1.0
    {
        return Err("deepseek_v41 requires gate_temp=1".into());
    }
    if config.get("scoring_func").and_then(Value::as_str) != Some("sqrtsoftplus") {
        return Err("deepseek_v41 requires scoring_func=sqrtsoftplus".into());
    }
    let raw_name = wrapper
        .get("_name_or_path")
        .and_then(Value::as_str)
        .or(basename)
        .unwrap_or("DeepSeek-V4.1");
    let ids = get_model_id_components(raw_name);
    let display_name = ids.name.clone().unwrap_or_else(|| raw_name.into());
    let mut output =
        emit_general_prelude("deepseek41", display_name, &ids, None, model_card, sampling);
    // A text-only export of a vision-capable checkpoint still owns its VL
    // routing biases. Only a source explicitly without vision omits them.
    if wrapper.get("vision_enabled") == Some(&Value::Bool(false)) {
        if wrapper.get("vision_config").is_some() {
            return Err("vision-disabled deepseek_v41 cannot declare vision_config".into());
        }
        output.push(("deepseek41.vision_enabled".into(), MetaValue::Bool(false)));
    }
    for (key, source) in [
        ("block_count", "num_hidden_layers"),
        ("context_length", "max_position_embeddings"),
        ("embedding_length", "hidden_size"),
        ("attention.head_count", "num_attention_heads"),
        ("attention.head_count_kv", "num_key_value_heads"),
        ("attention.key_length", "head_dim"),
        ("attention.value_length", "head_dim"),
        ("expert_count", "n_routed_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_shared_count", "n_shared_experts"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("rope.dimension_count", "qk_rope_head_dim"),
        ("attention.q_lora_rank", "q_lora_rank"),
        ("attention.sliding_window", "sliding_window"),
        ("attention.indexer.head_count", "index_n_heads"),
        ("attention.indexer.key_length", "index_head_dim"),
        ("attention.indexer.top_k", "index_topk"),
        ("attention.output_group_count", "o_groups"),
        ("attention.output_lora_rank", "o_lora_rank"),
        ("hyper_connection.count", "hc_mult"),
        ("hyper_connection.sinkhorn_iterations", "hc_sinkhorn_iters"),
    ] {
        output.push((
            format!("deepseek41.{key}"),
            MetaValue::U32(u32_req(config, source)?),
        ));
    }
    for (key, source) in [
        ("attention.layer_norm_rms_epsilon", "rms_norm_eps"),
        ("expert_weights_scale", "routed_scaling_factor"),
        ("attention.compress_rope_freq_base", "compress_rope_theta"),
        ("hyper_connection.epsilon", "hc_eps"),
        ("rope.freq_base", "rope_theta"),
    ] {
        output.push((
            format!("deepseek41.{key}"),
            MetaValue::F32(f32_req(config, source)?),
        ));
    }
    output.extend([
        (
            "deepseek41.expert_weights_norm".into(),
            MetaValue::Bool(
                config
                    .get("norm_topk_prob")
                    .and_then(Value::as_bool)
                    .ok_or("deepseek_v41 requires bool norm_topk_prob")?,
            ),
        ),
        ("deepseek41.expert_gating_func".into(), MetaValue::U32(4)),
        ("deepseek41.hash_layer_count".into(), MetaValue::U32(0)),
        // Unlike V4/0731, upstream preserves the entire 43-entry array,
        // and does NOT emit embedding_length_out for deepseek41.
        (
            "deepseek41.attention.compress_ratios".into(),
            MetaValue::ArrayU32(ratios),
        ),
    ]);
    for key in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
        output.push((
            format!("deepseek41.{key}"),
            MetaValue::ArrayF32(vec![f32_req(config, "swiglu_limit")?; layers as usize]),
        ));
    }
    for (key, source) in [
        ("attention.kv_source_layers", "kv_source_layer_ids"),
        ("attention.indexer.source_layers", "index_source_layer_ids"),
    ] {
        let values = u32_array(config, source)?;
        if values.iter().any(|&layer| layer >= layers) {
            return Err(format!("deepseek_v41 {source} has out-of-range layer"));
        }
        if !values.is_empty() {
            output.push((format!("deepseek41.{key}"), MetaValue::ArrayU32(values)));
        }
    }
    if config
        .get("candidate_source_layer_id")
        .and_then(Value::as_i64)
        .unwrap_or(-1)
        >= 0
    {
        for (key, source) in [
            ("candidate_source_layer", "candidate_source_layer_id"),
            ("candidate_top_k_blocks", "candidate_topk_blocks"),
            ("candidate_block_size", "candidate_block_size"),
        ] {
            let value = u32_req(config, source)?;
            let value = if key == "candidate_source_layer" {
                MetaValue::I32(i32::try_from(value).map_err(|_| "candidate layer exceeds I32")?)
            } else {
                MetaValue::U32(value)
            };
            output.push((format!("deepseek41.attention.indexer.{key}"), value));
        }
    }
    if let Some(rope) = config.get("rope_scaling") {
        if rope
            .get("rope_type")
            .or_else(|| rope.get("type"))
            .and_then(Value::as_str)
            == Some("yarn")
        {
            output.push((
                "deepseek41.rope.scaling.type".into(),
                MetaValue::String("yarn".into()),
            ));
            for (key, source) in [
                ("factor", "factor"),
                ("yarn_beta_fast", "beta_fast"),
                ("yarn_beta_slow", "beta_slow"),
                ("yarn_ext_factor", "extrapolation_factor"),
                ("yarn_attn_factor", "attention_factor"),
            ] {
                if rope.get(source).is_some() {
                    output.push((
                        format!("deepseek41.rope.scaling.{key}"),
                        MetaValue::F32(f32_req(rope, source)?),
                    ));
                }
            }
            if rope.get("original_max_position_embeddings").is_some() {
                output.push((
                    "deepseek41.rope.scaling.original_context_length".into(),
                    MetaValue::U32(u32_req(rope, "original_max_position_embeddings")?),
                ));
            }
        }
    }
    let layer_ids = config
        .get("engram_layer_ids")
        .map(|_| u32_array(config, "engram_layer_ids"))
        .transpose()?
        .unwrap_or_default();
    if !layer_ids.is_empty() {
        if layer_ids.windows(2).any(|w| w[0] >= w[1])
            || layer_ids.iter().any(|&layer| layer >= layers)
        {
            return Err(
                "deepseek_v41 Engram layer IDs must be strictly increasing base-layer IDs".into(),
            );
        }
        let ngram = u32_req(config, "engram_max_ngram_size")?;
        let heads = u32_req(config, "engram_n_heads")?;
        let (_, sizes) = super::engram::buckets(
            layer_ids.len(),
            ngram,
            heads,
            u32_req(config, "engram_vocab_size")?,
        )?;
        let embeddings = u32_array(config, "engram_num_embeddings")?;
        let per_layer = (ngram as usize - 1).checked_mul(heads as usize)
            .ok_or("Engram bucket count overflow")?;
        if embeddings.len() != layer_ids.len() {
            return Err("deepseek_v41 Engram capacities must cover every layer".into());
        }
        let capacities: Vec<u64> = embeddings.iter().map(|&rows| u64::from(rows)).collect();
        let (offsets, padded) = super::engram::table_offsets(&capacities, &sizes, per_layer)?;
        if padded {
            // Only padded sources need this extension. Existing equal-capacity
            // metadata and all hash/multiplier identities remain unchanged.
            output.push(("deepseek41.engram.table_rows_per_layer".into(),
                MetaValue::ArrayU32(embeddings)));
        }
        let compressed_vocab = u32_req(config, "engram_compressed_vocab_size")?;
        if compressed_vocab == 0 {
            return Err("deepseek_v41 compressed vocabulary must be positive".into());
        }
        let token_map = super::engram::compressed_token_map(
            &model_dir.join("tokenizer.json"),
            u32_req(config, "vocab_size")?,
            compressed_vocab,
        )?;
        let multipliers = super::engram::multipliers(&layer_ids, ngram as usize, compressed_vocab);
        output.extend([
            (
                "deepseek41.ple.layers".into(),
                MetaValue::ArrayU32(layer_ids),
            ),
            ("deepseek41.ple.ngram_size".into(), MetaValue::U32(ngram)),
            (
                "deepseek41.ple.heads_per_ngram".into(),
                MetaValue::U32(heads),
            ),
            (
                "deepseek41.embedding_length_per_layer_input".into(),
                MetaValue::U32(u32_req(config, "engram_head_dim")?),
            ),
            (
                "deepseek41.ple.layer_multipliers".into(),
                MetaValue::ArrayU64(multipliers),
            ),
            (
                "deepseek41.ple.head_offsets".into(),
                MetaValue::ArrayU64(offsets),
            ),
            (
                "deepseek41.ple.head_vocab_sizes".into(),
                MetaValue::ArrayU64(sizes.into_iter().map(u64::from).collect()),
            ),
            (
                "deepseek41.engram.pad_token_id".into(),
                MetaValue::U32(u32_req(config, "engram_pad_token_id")?),
            ),
            (
                "deepseek41.engram.token_map".into(),
                MetaValue::ArrayI32(
                    token_map
                        .into_iter()
                        .map(|value| {
                            i32::try_from(value).map_err(|_| "Engram token map exceeds I32")
                        })
                        .collect::<Result<_, _>>()?,
                ),
            ),
        ]);
    }
    output.extend(emit_general_postlude(file_type));
    Ok(output)
}
