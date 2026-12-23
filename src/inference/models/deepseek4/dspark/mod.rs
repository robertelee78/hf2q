//! Native loading boundary for the two pinned V4.1-1017 DSpark artifacts.
//!
//! This is not a forward graph or serving-admission route. The complete drafter
//! directory and metadata are checked before mapping. Token-map hashes bind
//! actual header contents, not self-declared hashes; neither they nor a matching
//! architecture authenticate the weight payload. Artifact authentication belongs
//! to the source/store verification boundary.

mod catalog;
mod metadata;
mod target;

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use mlx_native::gguf::{GgufFile, GgufHeaderLimits};
use mlx_native::ops::deepseek41_served_linear::DeepSeek41DraftWeights;
use mlx_native::ops::quantized_matmul_ggml::GgmlType;
use mlx_native::{MlxBuffer, MlxDevice, MlxError};
use thiserror::Error;

pub use metadata::{DsparkConfig, DsparkStorage, TokenMapIdentity};
pub use target::{inspect_target, DsparkTargetWeights};

pub(crate) use catalog::validate_ranges;
use catalog::{tensor_specs, validate_catalog};
use metadata::{validate_drafter, Contract};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArtifactRole {
    Drafter,
    Target,
}

#[derive(Debug, Error)]
pub enum DsparkLoadError {
    #[error("DSpark target mismatch at {field}: expected {expected}, got {actual}")]
    TargetMismatch {
        field: String,
        expected: String,
        actual: String,
    },
    #[error("DSpark metadata {field}: expected {expected}, got {actual}")]
    Metadata {
        field: String,
        expected: String,
        actual: String,
    },
    #[error("DSpark token map {field}: expected {expected}, got {actual}")]
    TokenMap {
        field: String,
        expected: String,
        actual: String,
    },
    #[error("DSpark tensor '{name}' is missing")]
    MissingTensor { name: String },
    #[error("unexpected DSpark tensor '{name}'")]
    UnexpectedTensor { name: String },
    #[error("DSpark tensor '{name}' shape: expected {expected:?}, got {actual:?}")]
    TensorShape {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("DSpark tensor '{name}' storage: expected {expected:?}, got {actual:?}")]
    TensorType {
        name: String,
        expected: GgmlType,
        actual: GgmlType,
    },
    #[error("{role:?} tensor '{name}' has invalid storage: {reason}")]
    Storage {
        role: ArtifactRole,
        name: String,
        reason: String,
    },
    #[error("DSpark target device {target} differs from drafter device {drafter}")]
    DeviceMismatch { target: u64, drafter: u64 },
    #[error("resolve DSpark target artifact {path:?}: {source}")]
    TargetResolution {
        path: std::path::PathBuf,
        #[source]
        source: anyhow::Error,
    },
    #[error("open {role:?} GGUF: {source}")]
    Open {
        role: ArtifactRole,
        #[source]
        source: std::io::Error,
    },
    #[error("parse {role:?} GGUF header: {source}")]
    Header {
        role: ArtifactRole,
        #[source]
        source: MlxError,
    },
    #[error("load {role:?} tensor '{name}': {source}")]
    Load {
        role: ArtifactRole,
        name: String,
        #[source]
        source: MlxError,
    },
    #[error("DSpark tensor '{name}' is not loaded")]
    Lookup { name: String },
}

/// Native packed/dense view. No decoding, allocation, or buffer cloning occurs
/// when requesting a view. File-backed buffers are immutable kernel inputs.
#[derive(Clone, Copy)]
pub struct DsparkTensorRef<'a> {
    pub buffer: &'a MlxBuffer,
    pub ggml_type: GgmlType,
    pub shape: &'a [usize],
}

// One tap FC plus three stages of Q-A/B, O-A/B and shared gate/up/down.
// Each group stores 32 codes and one scale byte.
// Reserve the complete companion even when an individual bank stays dense.
pub(crate) const PACKED_DRAFT_BYTES: u64 = (5120 * 15360
    + 3 * (1280 * 5120 + 32768 * 1280 + 8192 * 4096 + 5120 * 8192 + 3 * 2304 * 5120))
    / 32
    * 33;

struct Tensor {
    packed: Option<DeepSeek41DraftWeights>,
    buffer: MlxBuffer,
    ggml_type: GgmlType,
}

impl Tensor {
    fn view(&self) -> DsparkTensorRef<'_> {
        DsparkTensorRef {
            buffer: &self.buffer,
            ggml_type: self.ggml_type,
            shape: self.buffer.shape(),
        }
    }
}

/// The owned 78 drafter views plus shared ownership of the real target views.
///
/// An owned target+drafter state can move into an engine worker without
/// self-reference or leaks. Arc clones retain the SAME immutable native weight
/// objects, not copied payloads. Native buffer ownership independently keeps
/// mappings alive after parsed GGUFs/pathnames have gone away.
pub struct DsparkWeights {
    config: DsparkConfig,
    storage: DsparkStorage,
    token_map: TokenMapIdentity,
    tensors: HashMap<String, Tensor>,
    target: Arc<DsparkTargetWeights>,
    logical_bytes: u64,
    mapped_bytes: usize,
    mapped_segments: usize,
    _device: MlxDevice,
}

impl DsparkWeights {
    pub fn load_path(
        path: &Path,
        target: Arc<DsparkTargetWeights>,
        device: MlxDevice,
    ) -> Result<Self, DsparkLoadError> {
        let gguf = open_header(path, ArtifactRole::Drafter)?;
        Self::load_from_gguf(&gguf, target, device)
    }

    pub fn load_from_gguf(
        gguf: &GgufFile,
        target: Arc<DsparkTargetWeights>,
        device: MlxDevice,
    ) -> Result<Self, DsparkLoadError> {
        Self::load_with_contract(gguf, target, device, &Contract::reference())
    }

    fn load_with_contract(
        gguf: &GgufFile,
        target: Arc<DsparkTargetWeights>,
        device: MlxDevice,
        contract: &Contract,
    ) -> Result<Self, DsparkLoadError> {
        let (storage, token_map) = validate_drafter(gguf, contract)?;
        // All compatibility/catalog/storage checks precede ANY drafter mapping.
        target.check_compatible(contract, &token_map, &device)?;
        let specs = tensor_specs(&contract.config, storage);
        validate_catalog(gguf, &specs)?;
        validate_ranges(gguf, ArtifactRole::Drafter)?;
        let mapped = gguf
            .map_tensor_data(&device)
            .map_err(|source| DsparkLoadError::Load {
                role: ArtifactRole::Drafter,
                name: "complete tensor data".into(),
                source,
            })?;
        let mut tensors = HashMap::with_capacity(specs.len());
        let mut logical_bytes = 0;
        let total_tensors = specs.len() as u64;
        use crate::serve::startup_progress::{load_tensors, LoadStage};
        load_tensors(LoadStage::CompanionLoad, 0, Some(total_tensors));
        for (index, spec) in specs.into_iter().enumerate() {
            // The same source matrices, requantized. Restore them so that every
            // drafter reaches the packed kernels.
            let restore = spec.ggml_type == GgmlType::Q8_0;
            let buffer =
                (if restore {
                    super::residency::restore_mxfp8(gguf, &spec.name, &device)
                } else {
                    mapped.load_tensor(&spec.name)
                })
                    .map_err(|source| DsparkLoadError::Load {
                        role: ArtifactRole::Drafter,
                        name: spec.name.clone(),
                        source,
                    })?;
            logical_bytes += buffer.data_byte_len() as u64;
            tensors.insert(
                spec.name,
                Tensor {
                    packed: None,
                    buffer,
                    ggml_type: if restore { GgmlType::BF16 } else { spec.ggml_type },
                },
            );
            let completed = index as u64 + 1;
            if completed % 16 == 0 || completed == total_tensors {
                load_tensors(LoadStage::CompanionLoad, completed, Some(total_tensors));
            }
        }
        Ok(Self {
            config: contract.config.clone(),
            storage: DsparkStorage::Bf16,
            token_map,
            tensors,
            target,
            logical_bytes,
            mapped_bytes: mapped.physical_byte_len(),
            mapped_segments: mapped.segment_count(),
            _device: device,
        })
    }

    pub(super) fn pack_projections(
        &mut self,
        registry: &mut mlx_native::KernelRegistry,
    ) -> anyhow::Result<()> {
        let mut pack = |name: &str| -> anyhow::Result<u64> {
            let tensor = self
                .tensors
                .get_mut(name)
                .ok_or_else(|| DsparkLoadError::Lookup {
                    name: name.to_owned(),
                })?;
            tensor.packed =
                DeepSeek41DraftWeights::try_pack(registry, &self._device, &tensor.buffer)?;
            Ok(tensor
                .packed
                .as_ref()
                .map_or(0, |bank| bank.byte_len() as u64))
        };
        use crate::serve::startup_progress::{load_tensors, LoadStage};
        let total_tensors = 1 + self.config.stages as u64 * 7;
        load_tensors(LoadStage::CompanionPreparation, 0, Some(total_tensors));
        let mut bytes = pack("fc.weight")?;
        let mut completed = 1;
        load_tensors(LoadStage::CompanionPreparation, completed, Some(total_tensors));
        for layer in 0..self.config.stages {
            for op in [
                "attn_q_a",
                "attn_q_b",
                "attn_output_a",
                "attn_output_b",
                "ffn_gate_shexp",
                "ffn_up_shexp",
                "ffn_down_shexp",
            ] {
                bytes += pack(&format!("blk.{layer}.{op}.weight"))?;
                completed += 1;
                load_tensors(LoadStage::CompanionPreparation, completed, Some(total_tensors));
            }
        }
        anyhow::ensure!(
            bytes <= PACKED_DRAFT_BYTES,
            "DSpark projection budget exceeded"
        );
        Ok(())
    }

    pub(super) fn packed_projection(&self, name: &str) -> Option<&DeepSeek41DraftWeights> {
        self.tensors.get(name)?.packed.as_ref()
    }

    pub fn config(&self) -> &DsparkConfig {
        &self.config
    }
    pub fn storage(&self) -> DsparkStorage {
        self.storage
    }
    pub fn token_map_identity(&self) -> &TokenMapIdentity {
        &self.token_map
    }
    pub fn logical_bytes(&self) -> u64 {
        self.logical_bytes
    }
    pub fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }
    pub fn mapped_segment_count(&self) -> usize {
        self.mapped_segments
    }

    pub fn tensor(&self, name: &str) -> Result<DsparkTensorRef<'_>, DsparkLoadError> {
        self.tensors
            .get(name)
            .map(Tensor::view)
            .ok_or_else(|| DsparkLoadError::Lookup { name: name.into() })
    }

    pub fn target_embedding(&self) -> DsparkTensorRef<'_> {
        self.target.embedding()
    }
    pub fn target_head(&self) -> DsparkTensorRef<'_> {
        self.target.head()
    }
}

/// Header-only inspection; it never maps or reads a tensor payload.
/// The supported production contract is fixed, not inferred from `dflash`.
pub fn inspect_drafter(gguf: &GgufFile) -> Result<(DsparkConfig, DsparkStorage), DsparkLoadError> {
    let contract = Contract::reference();
    let (storage, _) = validate_drafter(gguf, &contract)?;
    validate_catalog(gguf, &tensor_specs(&contract.config, storage))?;
    validate_ranges(gguf, ArtifactRole::Drafter)?;
    Ok((contract.config, storage))
}

/// Whether the first sixteen bytes of a GGUF announce as many tensors as a
/// DSpark drafter has. It costs one small read for every other file.
pub(crate) fn counts_like_a_drafter(head: &[u8]) -> bool {
    let tensors = tensor_specs(&DsparkConfig::reference(), DsparkStorage::Bf16).len() as u64;
    head.len() >= 16 && head[..4] == *b"GGUF" && head[8..16] == tensors.to_le_bytes()
}

pub(crate) fn open_header(path: &Path, role: ArtifactRole) -> Result<GgufFile, DsparkLoadError> {
    // Preserve native's canonical split-name classification while explicitly
    // refusing every drafter split member before pathless bounded parsing.
    // Metadata declarations are independently refused by validate_drafter.
    if role == ArtifactRole::Drafter
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_suffix(".gguf"))
            .is_some_and(|name| crate::inference::gguf_storage::model_name(name) != name)
    {
        return Err(metadata::mismatch(
            role,
            "drafter.storage",
            "single-file GGUF, not a canonical split member",
            "canonical split-member path",
        ));
    }
    let file = File::open(path).map_err(|source| DsparkLoadError::Open { role, source })?;
    // Exact reads from the retained descriptor. These are declared parser
    // budgets, not physical-memory or authentication claims.
    GgufFile::from_file_with_limits(
        file,
        GgufHeaderLimits {
            max_read_bytes: 64 * 1024 * 1024,
            max_declared_allocation_bytes: 64 * 1024 * 1024,
            max_metadata_entries: 4096,
            max_tensors: 16_384,
            max_string_bytes: 1024 * 1024,
            max_total_array_elements: 1_000_000,
            max_nesting_depth: 4,
        },
    )
    .map_err(|source| DsparkLoadError::Header { role, source })
}

/// Private converted B3 consumer seam: the frozen geometry is not inferred
/// from the artifact and is unreachable from production callers.
#[cfg(test)]
pub(crate) fn load_converted_b3(
    target_path: &Path,
    drafter_path: &Path,
    device: MlxDevice,
    token_map: TokenMapIdentity,
    merge_count: usize,
    padding_token_id: usize,
) -> Result<DsparkWeights, DsparkLoadError> {
    let mut config = DsparkConfig::reference();
    config.context_length = 16;
    config.hidden_size = 1024;
    config.vocab_size = 64;
    config.feed_forward_size = 512;
    config.q_lora_rank = 128;
    config.output_lora_rank = 64;
    config.experts = 8;
    config.markov_rank = 32;
    config.block_size = 2;
    config.target_layers = [5, 6, 7];
    config.noise_token_id = 0;
    let contract = Contract {
        config,
        target: metadata::TargetGeometry { layers: 8, experts: 16, experts_per_token: 6 },
        token_map,
        merge_count,
        padding_token_id,
    };
    let target = Arc::new(DsparkTargetWeights::load_synthetic_path(target_path, device.clone(), &contract)?);
    let drafter = open_header(drafter_path, ArtifactRole::Drafter)?;
    DsparkWeights::load_with_contract(&drafter, target, device, &contract)
}

#[cfg(test)]
mod real_artifact_tests;
#[cfg(test)]
mod tests;
