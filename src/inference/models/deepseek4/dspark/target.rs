use std::path::Path;

use mlx_native::gguf::GgufFile;
use mlx_native::ops::quantized_matmul_ggml::GgmlType;
use mlx_native::MlxDevice;

use super::catalog::validate_ranges;
use super::metadata::{
    expect_f32, expect_string, expect_u32, mismatch, validate_token_map, validate_token_settings,
    Contract, TargetGeometry,
};
use super::{
    ArtifactRole, DsparkConfig, DsparkLoadError, DsparkTensorRef, Tensor, TokenMapIdentity,
};

/// Real native target embedding/head owner, not a reloaded drafter copy.
///
/// Only the two selected tensors are mapped, each from the retained target FD.
/// Consumers of the target and drafter can use these SAME views. Constructing
/// this owner does not load, map, or qualify the rest of the target for forward
/// execution. There is intentionally no constructor accepting arbitrary buffers
/// claimed to be target weights, and no whole-target mapping path here.
pub struct DsparkTargetWeights {
    config: DsparkConfig,
    target_geometry: TargetGeometry,
    token_map: TokenMapIdentity,
    embedding: Tensor,
    head: Tensor,
    _device: MlxDevice,
}

impl DsparkTargetWeights {
    /// Bind only the loaded verifier's validated BF16 views, never a second
    /// mapping or caller-supplied embedding/head buffers.
    pub(in crate::inference::models::deepseek4) fn from_resident(
        gguf: &GgufFile,
        weights: &super::super::Deepseek4Weights,
        device: MlxDevice,
    ) -> anyhow::Result<Self> {
        let contract = Contract::reference();
        let token_map = validate_target(gguf, &contract)?;
        let view = |name| -> anyhow::Result<Tensor> {
            let matrix = weights.raw_matrix_ref(name)?;
            anyhow::ensure!(
                matrix.ggml_type == GgmlType::BF16,
                "expected resident BF16 {name}"
            );
            Ok(Tensor {
                packed: None,
                buffer: matrix
                    .buffer
                    .slice_view(0, matrix.shape.iter().product())
                    .with_shape(matrix.shape.to_vec())?,
                ggml_type: matrix.ggml_type,
            })
        };
        Ok(Self {
            config: contract.config,
            target_geometry: contract.target,
            token_map,
            embedding: view("token_embd.weight")?,
            head: view("output.weight")?,
            _device: device,
        })
    }

    pub fn load_path(path: &Path, device: MlxDevice) -> Result<Self, DsparkLoadError> {
        Self::load_path_with_contract(path, device, &Contract::reference())
    }

    fn load_path_with_contract(
        path: &Path,
        device: MlxDevice,
        contract: &Contract,
    ) -> Result<Self, DsparkLoadError> {
        // Use the same C5 descriptor/portable-manifest and native split-set
        // resolver as every other target consumer. Pathless from_file parsing
        // cannot discover siblings, even when the first member has tensors.
        let gguf = crate::inference::gguf_storage::open(path).map_err(|source| {
            DsparkLoadError::TargetResolution {
                path: path.into(),
                source,
            }
        })?;
        Self::load_with_contract(&gguf, device, contract)
    }

    pub fn load_selected_from_gguf(
        gguf: &GgufFile,
        device: MlxDevice,
    ) -> Result<Self, DsparkLoadError> {
        Self::load_with_contract(gguf, device, &Contract::reference())
    }

    #[cfg(test)]
    pub(super) fn load_synthetic(
        gguf: &GgufFile,
        device: MlxDevice,
        contract: &Contract,
    ) -> Result<Self, DsparkLoadError> {
        Self::load_with_contract(gguf, device, contract)
    }

    #[cfg(test)]
    pub(super) fn load_synthetic_path(
        path: &Path,
        device: MlxDevice,
        contract: &Contract,
    ) -> Result<Self, DsparkLoadError> {
        Self::load_path_with_contract(path, device, contract)
    }

    fn load_with_contract(
        gguf: &GgufFile,
        device: MlxDevice,
        contract: &Contract,
    ) -> Result<Self, DsparkLoadError> {
        let token_map = validate_target(gguf, contract)?;
        let load = |name: &str| {
            let info = gguf
                .tensor_info(name)
                .expect("validated selected target weight");
            gguf.load_tensor_mapped(name, &device)
                .map(|buffer| Tensor {
                    packed: None,
                    buffer,
                    ggml_type: info.ggml_type,
                })
                .map_err(|source| DsparkLoadError::Load {
                    role: ArtifactRole::Target,
                    name: name.into(),
                    source,
                })
        };
        let embedding = load("token_embd.weight")?;
        let head = load("output.weight")?;
        Ok(Self {
            config: contract.config.clone(),
            target_geometry: contract.target,
            token_map,
            embedding,
            head,
            _device: device,
        })
    }

    pub fn embedding(&self) -> DsparkTensorRef<'_> {
        self.embedding.view()
    }
    pub fn head(&self) -> DsparkTensorRef<'_> {
        self.head.view()
    }
    pub fn token_map_identity(&self) -> &TokenMapIdentity {
        &self.token_map
    }
    pub fn logical_bytes(&self) -> usize {
        self.embedding.buffer.data_byte_len() + self.head.buffer.data_byte_len()
    }

    pub(super) fn check_compatible(
        &self,
        contract: &Contract,
        token_map: &TokenMapIdentity,
        device: &MlxDevice,
    ) -> Result<(), DsparkLoadError> {
        if self.config != contract.config {
            return Err(mismatch(
                ArtifactRole::Target,
                "drafter contract",
                format!("{:?}", contract.config),
                format!("{:?}", self.config),
            ));
        }
        if self.target_geometry != contract.target {
            return Err(mismatch(
                ArtifactRole::Target,
                "target geometry",
                format!("{:?}", contract.target),
                format!("{:?}", self.target_geometry),
            ));
        }
        if self.token_map != *token_map {
            return Err(mismatch(
                ArtifactRole::Target,
                "token-map identity",
                format!("{token_map:?}"),
                format!("{:?}", self.token_map),
            ));
        }
        if self._device.registry_id() != device.registry_id() {
            return Err(DsparkLoadError::DeviceMismatch {
                target: self._device.registry_id(),
                drafter: device.registry_id(),
            });
        }
        Ok(())
    }
}

/// Header-only target compatibility. A matching header is structural evidence,
/// not source authentication and not a claim that V4.1 forward is implemented.
pub fn inspect_target(gguf: &GgufFile) -> Result<TokenMapIdentity, DsparkLoadError> {
    validate_target(gguf, &Contract::reference())
}

pub(super) fn validate_target(
    gguf: &GgufFile,
    contract: &Contract,
) -> Result<TokenMapIdentity, DsparkLoadError> {
    let role = ArtifactRole::Target;
    let c = &contract.config;
    expect_string(gguf, role, "general.architecture", "deepseek41")?;
    for (key, expected) in [
        ("block_count", contract.target.layers),
        ("context_length", c.context_length),
        ("embedding_length", c.hidden_size),
        ("attention.head_count", c.attention_heads),
        ("attention.head_count_kv", c.kv_heads),
        ("attention.key_length", c.head_dim),
        ("attention.value_length", c.head_dim),
        ("rope.dimension_count", c.rope_dim),
        ("attention.q_lora_rank", c.q_lora_rank),
        ("attention.sliding_window", c.sliding_window),
        ("attention.output_group_count", c.output_groups),
        ("attention.output_lora_rank", c.output_lora_rank),
        ("hyper_connection.count", c.hyper_connections),
        (
            "hyper_connection.sinkhorn_iterations",
            c.sinkhorn_iterations,
        ),
        ("expert_count", contract.target.experts),
        ("expert_used_count", contract.target.experts_per_token),
        ("expert_shared_count", c.shared_experts),
        ("expert_feed_forward_length", c.feed_forward_size),
        ("expert_gating_func", 4),
        ("hash_layer_count", 0),
    ] {
        expect_u32(gguf, role, &format!("deepseek41.{key}"), expected)?;
    }
    for (key, expected) in [
        ("rope.freq_base", 10_000.0),
        ("attention.layer_norm_rms_epsilon", 1e-20),
        ("hyper_connection.epsilon", 1e-6),
        ("expert_weights_scale", 1.5),
    ] {
        expect_f32(gguf, role, &format!("deepseek41.{key}"), expected)?;
    }
    super::metadata::expect_bool(gguf, role, "deepseek41.expert_weights_norm", true)?;
    validate_token_settings(gguf, role, contract.padding_token_id)?;
    let token_map = validate_token_map(gguf, contract, role)?;
    if c.target_layers
        .iter()
        .any(|layer| *layer as usize >= contract.target.layers)
    {
        return Err(mismatch(
            role,
            "target_layers",
            format!("layer indices below {}", contract.target.layers),
            format!("{:?}", c.target_layers),
        ));
    }
    let expected_shape = [c.vocab_size, c.hidden_size];
    for name in ["token_embd.weight", "output.weight"] {
        let info = gguf
            .tensor_info(name)
            .ok_or_else(|| mismatch(role, name, "native target weight", "missing"))?;
        if info.shape != expected_shape {
            return Err(mismatch(
                role,
                format!("{name}.shape"),
                format!("{expected_shape:?}"),
                format!("{:?}", info.shape),
            ));
        }
        // Preserve the actual native GGML representation. Integer lookup tables
        // are not embeddings/heads; all supported floating/packed matrix types
        // remain typed views rather than going through a new decoder.
        if !matches!(
            info.ggml_type,
            GgmlType::F32
                | GgmlType::F16
                | GgmlType::BF16
                | GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q8_0
                | GgmlType::Q2_K
                | GgmlType::Q3_K
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ2_XXS
                | GgmlType::IQ4_NL
                | GgmlType::IQ4_XS
                | GgmlType::MXFP4
                | GgmlType::MXFP8
                | GgmlType::F8_E4M3
        ) {
            return Err(mismatch(
                role,
                format!("{name}.storage"),
                "native floating/quantized matrix",
                format!("{:?}", info.ggml_type),
            ));
        }
        if gguf.is_tensor_excluded(name) {
            return Err(mismatch(role, name, "included target weight", "excluded"));
        }
    }
    validate_ranges(gguf, role)?;
    Ok(token_map)
}
