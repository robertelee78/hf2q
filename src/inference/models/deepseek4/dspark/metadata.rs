use mlx_native::gguf::{GgufFile, MetadataValue};

use super::{ArtifactRole, DsparkLoadError};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DsparkStorage {
    Bf16,
    Q8_0,
}

/// The fixed, independently catalogued V4.1-1017 drafter geometry. Production
/// loading never accepts a caller-supplied geometry or an architecture fallback.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DsparkConfig {
    pub stages: usize,
    pub context_length: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub feed_forward_size: usize,
    pub attention_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub q_lora_rank: usize,
    pub output_lora_rank: usize,
    pub output_groups: usize,
    pub sliding_window: usize,
    pub experts: usize,
    pub experts_per_token: usize,
    pub shared_experts: usize,
    pub hyper_connections: usize,
    pub sinkhorn_iterations: usize,
    pub block_size: usize,
    /// Attention INPUT layers, not layer outputs (official Transformer.forward).
    pub target_layers: [u32; 3],
    pub noise_token_id: u32,
    pub markov_rank: usize,
}

impl DsparkConfig {
    pub fn reference() -> Self {
        Self {
            stages: 3,
            context_length: 1_048_576,
            hidden_size: 5120,
            vocab_size: 129_280,
            feed_forward_size: 2304,
            attention_heads: 64,
            kv_heads: 1,
            head_dim: 512,
            rope_dim: 64,
            q_lora_rank: 1280,
            output_lora_rank: 1024,
            output_groups: 8,
            sliding_window: 128,
            experts: 128,
            experts_per_token: 3,
            shared_experts: 1,
            hyper_connections: 4,
            sinkhorn_iterations: 20,
            block_size: 5,
            target_layers: [37, 38, 39],
            noise_token_id: 128_799,
            markov_rank: 256,
        }
    }
}

/// SHA256 of compact UTF-8 JSON arrays, with unescaped Unicode and no trailing
/// newline. This describes actual token-map contents; it is NOT payload or Hub
/// authentication, and is never read from a model's self-declared digest key.
/// Target-only dimensions are separate from the three-stage drafter geometry.
/// Keeping them in this private contract permits explicit converted S1/B3
/// fixtures without changing the fixed production 1017 entrypoints.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct TargetGeometry {
    pub layers: usize,
    pub experts: usize,
    pub experts_per_token: usize,
}

pub(super) struct Contract {
    pub config: DsparkConfig,
    pub target: TargetGeometry,
}

impl Contract {
    pub fn reference() -> Self {
        Self {
            config: DsparkConfig::reference(),
            target: TargetGeometry {
                layers: 40,
                experts: 384,
                experts_per_token: 6,
            },
        }
    }
}

pub(super) fn mismatch(
    role: ArtifactRole,
    field: impl Into<String>,
    expected: impl Into<String>,
    actual: impl Into<String>,
) -> DsparkLoadError {
    let field = field.into();
    let expected = expected.into();
    let actual = actual.into();
    match role {
        ArtifactRole::Target => DsparkLoadError::TargetMismatch {
            field,
            expected,
            actual,
        },
        ArtifactRole::Drafter => DsparkLoadError::Metadata {
            field,
            expected,
            actual,
        },
    }
}

pub(super) fn expect_string(
    gguf: &GgufFile,
    role: ArtifactRole,
    key: &str,
    expected: &str,
) -> Result<(), DsparkLoadError> {
    let actual = gguf.metadata_string(key);
    if actual != Some(expected) {
        return Err(mismatch(role, key, expected, format!("{actual:?}")));
    }
    Ok(())
}

pub(super) fn expect_u32(
    gguf: &GgufFile,
    role: ArtifactRole,
    key: &str,
    expected: usize,
) -> Result<(), DsparkLoadError> {
    let actual = gguf.metadata_u32(key);
    if actual.map(|n| n as usize) != Some(expected) {
        return Err(mismatch(
            role,
            key,
            expected.to_string(),
            format!("{actual:?}"),
        ));
    }
    Ok(())
}

pub(super) fn expect_f32(
    gguf: &GgufFile,
    role: ArtifactRole,
    key: &str,
    expected: f32,
) -> Result<(), DsparkLoadError> {
    let actual = gguf.metadata_f32(key);
    if actual.map(f32::to_bits) != Some(expected.to_bits()) {
        return Err(mismatch(
            role,
            key,
            format!("{expected:?}"),
            format!("{actual:?}"),
        ));
    }
    Ok(())
}

pub(super) fn expect_bool(
    gguf: &GgufFile,
    role: ArtifactRole,
    key: &str,
    expected: bool,
) -> Result<(), DsparkLoadError> {
    if !matches!(gguf.metadata(key), Some(MetadataValue::Bool(actual)) if *actual == expected) {
        return Err(mismatch(
            role,
            key,
            expected.to_string(),
            format!("{:?}", gguf.metadata(key)),
        ));
    }
    Ok(())
}

fn expect_array(gguf: &GgufFile, key: &str, expected: &[u32]) -> Result<(), DsparkLoadError> {
    if !matches!(gguf.metadata(key), Some(MetadataValue::Array(actual))
        if actual.len() == expected.len() && actual.iter().zip(expected).all(|(a,b)| a.as_u32() == Some(*b)))
    {
        return Err(mismatch(
            ArtifactRole::Drafter,
            key,
            format!("{expected:?}"),
            format!("{:?}", gguf.metadata(key)),
        ));
    }
    Ok(())
}

pub(super) fn validate_drafter(
    gguf: &GgufFile,
    contract: &Contract,
) -> Result<DsparkStorage, DsparkLoadError> {
    let role = ArtifactRole::Drafter;
    let c = &contract.config;
    // Drafter loading supports one physical GGUF only. Pathless native header
    // constructors do not discover or validate split siblings, so every split
    // declaration must be refused even if its local tensor directory looks
    // complete. Target split resolution is a separate, path-aware boundary.
    if gguf.shard_count() != 1 {
        return Err(mismatch(
            role,
            "drafter.shard_count",
            "1",
            gguf.shard_count().to_string(),
        ));
    }
    for key in ["split.no", "split.count", "split.tensors.count"] {
        if gguf.metadata(key).is_some() {
            return Err(mismatch(
                role,
                key,
                "absent (single-file drafter)",
                "present",
            ));
        }
    }
    for (key, expected) in [
        ("general.architecture", "dflash"),
    ] {
        expect_string(gguf, role, key, expected)?;
    }
    // Read the stored type, not the label. The catalog then checks every tensor.
    let storage = match gguf.tensor_info("fc.weight").map(|info| info.ggml_type) {
        Some(mlx_native::GgmlType::Q8_0) => DsparkStorage::Q8_0,
        _ => DsparkStorage::Bf16,
    };
    for (key, expected) in [
        ("block_count", c.stages),
        ("context_length", c.context_length),
        ("embedding_length", c.hidden_size),
        ("feed_forward_length", c.feed_forward_size),
        ("attention.head_count", c.attention_heads),
        ("attention.head_count_kv", c.kv_heads),
        ("attention.key_length", c.head_dim),
        ("attention.value_length", c.head_dim),
        ("rope.dimension_count", c.rope_dim),
        ("attention.q_lora_rank", c.q_lora_rank),
        ("attention.sliding_window", c.sliding_window),
        ("expert_count", c.experts),
        ("expert_used_count", c.experts_per_token),
        ("expert_feed_forward_length", c.feed_forward_size),
        ("expert_shared_count", c.shared_experts),
        ("expert_gating_func", 4),
        ("attention.output_group_count", c.output_groups),
        ("attention.output_lora_rank", c.output_lora_rank),
        ("hyper_connection.count", c.hyper_connections),
        (
            "hyper_connection.sinkhorn_iterations",
            c.sinkhorn_iterations,
        ),
        ("block_size", c.block_size),
    ] {
        expect_u32(gguf, role, &format!("dflash.{key}"), expected)?;
    }
    for (key, value) in [
        ("rope.freq_base", 10_000.0),
        ("attention.layer_norm_rms_epsilon", 1e-20),
        ("expert_weights_scale", 1.5),
        ("hyper_connection.epsilon", 1e-6),
    ] {
        expect_f32(gguf, role, &format!("dflash.{key}"), value)?;
    }
    for key in [
        "expert_weights_norm",
        "hyper_connection.single_pass",
        "sample_from_anchor",
        "has_confidence_head",
    ] {
        expect_bool(gguf, role, &format!("dflash.{key}"), true)?;
    }
    expect_array(gguf, "dflash.attention.compress_ratios", &[0, 0, 0])?;
    expect_array(gguf, "dflash.target_layers", &c.target_layers)?;
    for key in ["dflash.swiglu_clamp_exp", "dflash.swiglu_clamp_shexp"] {
        if !matches!(gguf.metadata(key), Some(MetadataValue::Array(values))
            if values.len() == c.stages && values.iter().all(|v| v.as_f32().map(f32::to_bits) == Some(10.0_f32.to_bits())))
        {
            return Err(mismatch(
                role,
                key,
                "three F32 values of 10",
                format!("{:?}", gguf.metadata(key)),
            ));
        }
    }
    // The one token id that the drafter itself puts into its input. Everything
    // else it reads and writes are the target's ids, through the target's own
    // embedding and head, so the drafter's copy of the tokenizer is not used.
    expect_u32(
        gguf,
        role,
        "tokenizer.ggml.mask_token_id",
        c.noise_token_id as usize,
    )?;
    Ok(storage)
}
