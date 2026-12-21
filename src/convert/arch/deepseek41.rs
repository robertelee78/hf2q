//! DeepSeek-V4.1 text conversion contract.
//!
//! Reference: the pinned peer at 3c809f44383bcebc318b8cddd8c6d11aaa861e9b,
//! conversion/deepseek41.py. The runtime uses the native encoder, not Jinja.

pub mod engram;
pub mod metadata;
pub(crate) mod dspark;

use super::qwen35moe::MappedTensor;

/// Flash-1214 template at checkpoint 1589ebaad349c28fa53ee02584ff0b48c1728522.
/// Embedded for external GGUF consumers only; never evaluated by conversion.
pub const CHAT_TEMPLATE: &str = include_str!("deepseek41/chat_template.jinja");

/// Known companion namespaces, excluded from the base artifact and counted.
pub fn is_vision_tensor(name: &str) -> bool {
    name.starts_with("vision.") || name.starts_with("aligner.") || name.starts_with("image_")
}

pub fn layer_suffix(name: &str) -> Option<(usize, &str)> {
    let (raw, suffix) = name.strip_prefix("layers.")?.split_once('.')?;
    let layer: usize = raw.parse().ok()?;
    (layer.to_string() == raw).then_some((layer, suffix))
}

/// The table is concatenated in configured Engram-layer order by the driver.
pub fn is_engram_table(name: &str) -> bool {
    matches!(layer_suffix(name), Some((_, "engram.embed.weight")))
}

/// Fail closed on the V4-only tensor families. Sharing common mappings does
/// not admit hash routing, old compressor position embeddings, or hc_head.
pub fn map_tensor_name(name: &str) -> Option<MappedTensor> {
    if matches!(name, "embed.weight" | "norm.weight" | "head.weight") {
        return super::deepseek4::map_tensor_name(name);
    }
    let (layer, suffix) = layer_suffix(name)?;
    let extra = match suffix {
        "attn.indexer.wk.weight" => Some("indexer.attn_k.weight"),
        "attn.indexer.k_norm.weight" => Some("indexer.k_norm.weight"),
        "engram.wkv.weight" => Some("engram_kv.weight"),
        "engram.q_weight" => Some("engram_gate.weight"),
        "engram.embed.weight" => {
            return Some(MappedTensor::Direct("per_layer_token_embd.weight".into()))
        }
        "ffn.gate.bias_vl" => Some("exp_probs_b_vl.bias"),
        _ => None,
    };
    if let Some(suffix) = extra {
        return Some(MappedTensor::Direct(format!("blk.{layer}.{suffix}")));
    }
    if suffix == "ffn.gate.tid2eid"
        || suffix == "attn.compressor.ape"
        || suffix.starts_with("attn.indexer.compressor.")
        || suffix.starts_with("nextn.")
    {
        return None;
    }
    super::deepseek4::map_tensor_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v41_maps_new_families_and_refuses_v4_only_names() {
        for (source, target) in [
            ("layers.14.engram.q_weight", "blk.14.engram_gate.weight"),
            ("layers.14.engram.wkv.weight", "blk.14.engram_kv.weight"),
            (
                "layers.20.attn.indexer.wk.weight",
                "blk.20.indexer.attn_k.weight",
            ),
            (
                "layers.20.attn.indexer.k_norm.weight",
                "blk.20.indexer.k_norm.weight",
            ),
            ("layers.0.ffn.gate.bias_vl", "blk.0.exp_probs_b_vl.bias"),
        ] {
            assert!(
                matches!(map_tensor_name(source), Some(MappedTensor::Direct(n)) if n == target)
            );
        }
        for name in [
            "hc_head_fn",
            "layers.0.ffn.gate.tid2eid",
            "layers.2.attn.compressor.ape",
            "layers.2.attn.indexer.compressor.wkv.weight",
            "layers.01.engram.q_weight",
            "layers.1.engram.unknown",
        ] {
            assert!(map_tensor_name(name).is_none(), "{name}");
        }
    }
}
