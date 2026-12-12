use std::io::{self, Write};

use mlx_native::gguf::{GgufFile, MetadataValue};
use sha2::{Digest, Sha256};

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
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TokenMapIdentity {
    pub tokens_sha256: String,
    pub token_types_sha256: String,
    pub merges_sha256: String,
}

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
    pub token_map: TokenMapIdentity,
    pub merge_count: usize,
    pub padding_token_id: usize,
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
            token_map: TokenMapIdentity {
                tokens_sha256: "10c879b8e65a3c21128f204d8c24c65b11810c73f5af61aa7ead83500c99a90a"
                    .into(),
                token_types_sha256:
                    "27dd65ab4655b54229408b89f4d44e6205b239d59fc51b9b43365a86e74b5bb6".into(),
                merges_sha256: "fe3eb8a350aec6d895a4421e0efee87b5fc926cc3e929ff1700743f5f52298d7"
                    .into(),
            },
            merge_count: 127_741,
            padding_token_id: 1,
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

pub(super) fn validate_token_settings(
    gguf: &GgufFile,
    role: ArtifactRole,
    padding_token_id: usize,
) -> Result<(), DsparkLoadError> {
    expect_string(gguf, role, "tokenizer.ggml.model", "gpt2")?;
    // Both evidenced labels describe this exact token-map contract. The three
    // independently pinned array digests below are still mandatory; this is
    // not a generic tokenizer/architecture fallback.
    if !matches!(
        gguf.metadata_string("tokenizer.ggml.pre"),
        Some("deepseek-v3" | "joyai-llm")
    ) {
        return Err(mismatch(
            role,
            "tokenizer.ggml.pre",
            "deepseek-v3 or joyai-llm",
            format!("{:?}", gguf.metadata_string("tokenizer.ggml.pre")),
        ));
    }
    for (key, value) in [
        ("bos_token_id", 0),
        ("eos_token_id", 1),
        ("padding_token_id", padding_token_id),
    ] {
        expect_u32(gguf, role, &format!("tokenizer.ggml.{key}"), value)?;
    }
    for key in ["add_bos_token", "add_eos_token"] {
        expect_bool(gguf, role, &format!("tokenizer.ggml.{key}"), false)?;
    }
    Ok(())
}

pub(super) fn validate_drafter(
    gguf: &GgufFile,
    contract: &Contract,
) -> Result<(DsparkStorage, TokenMapIdentity), DsparkLoadError> {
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
        ("general.type", "model"),
        ("general.version", "1017"),
    ] {
        expect_string(gguf, role, key, expected)?;
    }
    let storage = match gguf.metadata_u32("general.file_type") {
        Some(38) => DsparkStorage::Bf16,
        Some(7) => DsparkStorage::Q8_0,
        actual => {
            return Err(mismatch(
                role,
                "general.file_type",
                "38 (BF16/MXFP4) or 7 (Q8_0/MXFP4)",
                format!("{actual:?}"),
            ))
        }
    };
    expect_u32(gguf, role, "general.quantization_version", 2)?;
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
    validate_token_settings(gguf, role, contract.padding_token_id)?;
    expect_u32(
        gguf,
        role,
        "tokenizer.ggml.mask_token_id",
        c.noise_token_id as usize,
    )?;
    let token_map = validate_token_map(gguf, contract, role)?;
    // Producer labels, names, tags, source/profile extensions and the unused
    // Jinja template are informational, not architecture compatibility or
    // authentication. The target owns encoding; every required semantic field
    // above and all three actual token-map contents remain checked.
    Ok((storage, token_map))
}

struct HashWriter(Sha256);
impl Write for HashWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn token_error(
    role: ArtifactRole,
    key: &str,
    expected: impl Into<String>,
    actual: impl Into<String>,
) -> DsparkLoadError {
    if role == ArtifactRole::Target {
        mismatch(role, key, expected, actual)
    } else {
        DsparkLoadError::TokenMap {
            field: key.into(),
            expected: expected.into(),
            actual: actual.into(),
        }
    }
}

fn array_digest(
    gguf: &GgufFile,
    key: &str,
    count: usize,
    strings: bool,
    role: ArtifactRole,
) -> Result<String, DsparkLoadError> {
    let Some(MetadataValue::Array(values)) = gguf.metadata(key) else {
        return Err(token_error(role, key, "array", "missing or non-array"));
    };
    if values.len() != count {
        return Err(token_error(
            role,
            key,
            format!("{count} elements"),
            format!("{} elements", values.len()),
        ));
    }
    let mut writer = HashWriter(Sha256::new());
    writer.write_all(b"[").expect("infallible hash writer");
    for (i, value) in values.iter().enumerate() {
        if i != 0 {
            writer.write_all(b",").expect("infallible hash writer");
        }
        if strings {
            let Some(value) = value.as_str() else {
                return Err(token_error(
                    role,
                    key,
                    "string elements",
                    format!("non-string at index {i}"),
                ));
            };
            serde_json::to_writer(&mut writer, value).expect("string serialization to hash writer");
        } else {
            let Some(value) = value.as_u32() else {
                return Err(token_error(
                    role,
                    key,
                    "nonnegative integer elements",
                    format!("invalid integer at index {i}"),
                ));
            };
            serde_json::to_writer(&mut writer, &value)
                .expect("integer serialization to hash writer");
        }
    }
    writer.write_all(b"]").expect("infallible hash writer");
    Ok(format!("{:x}", writer.0.finalize()))
}

pub(super) fn validate_token_map(
    gguf: &GgufFile,
    contract: &Contract,
    role: ArtifactRole,
) -> Result<TokenMapIdentity, DsparkLoadError> {
    let tokens_sha256 = array_digest(
        gguf,
        "tokenizer.ggml.tokens",
        contract.config.vocab_size,
        true,
        role,
    )?;
    let token_types_sha256 = array_digest(
        gguf,
        "tokenizer.ggml.token_type",
        contract.config.vocab_size,
        false,
        role,
    )?;
    let merges_sha256 = array_digest(
        gguf,
        "tokenizer.ggml.merges",
        contract.merge_count,
        true,
        role,
    )?;
    for (key, expected, actual) in [
        (
            "tokenizer.ggml.tokens",
            &contract.token_map.tokens_sha256,
            &tokens_sha256,
        ),
        (
            "tokenizer.ggml.token_type",
            &contract.token_map.token_types_sha256,
            &token_types_sha256,
        ),
        (
            "tokenizer.ggml.merges",
            &contract.token_map.merges_sha256,
            &merges_sha256,
        ),
    ] {
        if actual != expected {
            return Err(token_error(role, key, expected, actual));
        }
    }
    Ok(TokenMapIdentity {
        tokens_sha256,
        token_types_sha256,
        merges_sha256,
    })
}
