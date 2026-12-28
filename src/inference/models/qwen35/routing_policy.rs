//! Per-model GGML routing policy for Qwen text models (#729).
//!
//! ADR-044 qualifies the width-four decode route (`dense_decode_mvn = false`,
//! `dense_decode_mv_ext = true`) for Qwen3.8 geometry only. Match the loaded
//! configuration and tensor directory, never a filename or parent directory.
//! Tokenizer identity is a drafter compatibility constraint, not a numeric
//! kernel constraint, and is not read here.
//!
//! The policy is stored on the model and frozen into its kernel registries.
//! Explicit `HF2Q_DECODE_MVN` / `HF2Q_DECODE_MV_EXT` values win independently;
//! resolving one model never changes another model's policy or the environment.

use mlx_native::gguf::GgufFile;
use mlx_native::GgmlRoutingPolicy;

use super::Qwen35Config;
use crate::inference::spec_decode::dflash2::schema::QWEN38_TARGET_GEOMETRY;

/// Operator override for the exact multi-column Q4_K/Q6_K matvec route.
pub(crate) const DECODE_MVN_ENV: &str = "HF2Q_DECODE_MVN";
/// Operator override for the weight-amortized `mul_mv_ext` route.
pub(crate) const DECODE_MV_EXT_ENV: &str = "HF2Q_DECODE_MV_EXT";

/// Why the loaded numeric geometry is outside the qualified Qwen3.8 default.
/// Storage admission remains the native dispatcher's per-product decision.
fn qwen38_refusal(gguf: &GgufFile, config: &Qwen35Config) -> Option<&'static str> {
    let pinned = &QWEN38_TARGET_GEOMETRY;
    if gguf.metadata_string("general.architecture") != Some(pinned.architecture.as_ref())
        || config.variant.key_prefix() != pinned.architecture.as_ref()
    {
        return Some("architecture differs from the qualified Qwen3.8 geometry");
    }
    if config.moe.is_some() {
        return Some("MoE configuration is not the qualified dense Qwen3.8 geometry");
    }
    macro_rules! dimension {
        ($loaded:ident, $qualified:ident) => {
            if config.$loaded != pinned.$qualified {
                return Some(concat!(
                    stringify!($loaded),
                    " differs from the qualified Qwen3.8 geometry"
                ));
            }
        };
    }
    dimension!(hidden_size, hidden_size);
    dimension!(num_hidden_layers, layers);
    dimension!(vocab_size, vocab_size);
    dimension!(num_attention_heads, attention_heads);
    dimension!(num_key_value_heads, attention_kv_heads);
    dimension!(head_dim, head_dim);
    dimension!(linear_num_key_heads, linear_key_heads);
    dimension!(linear_num_value_heads, linear_value_heads);
    dimension!(linear_key_head_dim, linear_key_head_dim);
    dimension!(linear_value_head_dim, linear_value_head_dim);
    dimension!(full_attention_interval, full_attention_interval);
    if config.intermediate_size != Some(pinned.intermediate_size) {
        return Some("intermediate_size differs from the qualified Qwen3.8 geometry");
    }
    let embedding = gguf.tensor_info("token_embd.weight");
    if embedding.map(|tensor| tensor.shape.as_slice()) != Some(pinned.embedding_shape.as_slice()) {
        return Some("embedding shape differs from the qualified Qwen3.8 geometry");
    }
    let head = gguf.tensor_info("output.weight").or(embedding);
    if head.map(|tensor| tensor.shape.as_slice()) != Some(pinned.head_shape.as_slice()) {
        return Some("output head shape differs from the qualified Qwen3.8 geometry");
    }
    None
}

/// Header-only admission for the qualified native Q8 DFlash2 verifier route.
/// Small state/norm tensors and the optional MTP block are not target products.
pub(super) fn qwen38_q8_dflash2_mma_admitted(gguf: &GgufFile, config: &Qwen35Config) -> bool {
    use super::Qwen35LayerKind;

    if qwen38_refusal(gguf, config).is_some() || config.layer_types.len() != 64 {
        return false;
    }
    let q8 = |name: &str, shape: [usize; 2]| {
        gguf.tensor_info(name)
            .is_some_and(|info| info.ggml_type == mlx_native::GgmlType::Q8_0 && info.shape == shape)
    };
    if !q8("token_embd.weight", [248_320, 5120]) || !q8("output.weight", [248_320, 5120]) {
        return false;
    }
    for (i, kind) in config.layer_types.iter().enumerate() {
        let full = i % 4 == 3;
        if *kind
            != if full {
                Qwen35LayerKind::FullAttention
            } else {
                Qwen35LayerKind::LinearAttention
            }
        {
            return false;
        }
        for (stem, shape) in [
            ("ffn_gate", [17408, 5120]),
            ("ffn_up", [17408, 5120]),
            ("ffn_down", [5120, 17408]),
        ] {
            if !q8(&format!("blk.{i}.{stem}.weight"), shape) {
                return false;
            }
        }
        let projections: &[(&str, [usize; 2])] = if full {
            &[
                ("attn_q", [12288, 5120]),
                ("attn_k", [1024, 5120]),
                ("attn_v", [1024, 5120]),
                ("attn_output", [5120, 6144]),
            ]
        } else {
            &[
                ("attn_qkv", [10240, 5120]),
                ("attn_gate", [6144, 5120]),
                ("ssm_alpha", [48, 5120]),
                ("ssm_beta", [48, 5120]),
                ("ssm_out", [5120, 6144]),
            ]
        };
        for (stem, shape) in projections {
            if !q8(&format!("blk.{i}.{stem}.weight"), *shape) {
                return false;
            }
        }
    }
    true
}

/// Resolve ordinary target routing from the loaded header and parsed config.
/// This default is independent of whether a speculative drafter is selected.
pub fn resolve_qwen_ggml_routing_policy(
    gguf: &GgufFile,
    config: &Qwen35Config,
) -> GgmlRoutingPolicy {
    let refusal = qwen38_refusal(gguf, config);
    let policy = resolve_with(
        refusal.is_none(),
        mlx_native::ggml_routing_policy_from_environment(),
        |key| std::env::var_os(key).is_some(),
    );
    tracing::info!(
        qualified_geometry = refusal.is_none(),
        reason = refusal.unwrap_or("qualified Qwen3.8 numeric geometry"),
        dense_decode_mvn = policy.dense_decode_mvn,
        dense_decode_mv_ext = policy.dense_decode_mv_ext,
        "Qwen ordinary decode default resolved"
    );
    policy
}

fn resolve_with(
    qualified: bool,
    environment: GgmlRoutingPolicy,
    operator_set: impl Fn(&str) -> bool,
) -> GgmlRoutingPolicy {
    let mut policy = environment;
    if qualified {
        if !operator_set(DECODE_MVN_ENV) {
            policy.dense_decode_mvn = false;
        }
        if !operator_set(DECODE_MV_EXT_ENV) {
            policy.dense_decode_mv_ext = true;
        }
    }
    policy
}
