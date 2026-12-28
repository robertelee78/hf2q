//! Strict DFlash2 safetensors schema validation (ADR-067 D0).

use super::config::{DFlash2Config, DFLASH2_CONVOLUTION_STAGES};
use super::schema::{DFlash2CheckpointDescriptor, DFlash2SchemaError};
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use std::collections::HashSet;
use std::path::Path;

pub const DFLASH2_WEIGHT_DTYPE: Dtype = Dtype::BF16;
pub const OPTIONAL_MASK_EMBEDDING: &str = "mask_embedding";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlash2ExpectedTensor {
    pub name: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, thiserror::Error)]
pub enum DFlash2WeightsError {
    #[error("DFlash2 weights IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("DFlash2 safetensors error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error("DFlash2 tensor missing: {0}")]
    Missing(String),
    #[error("DFlash2 tensor not in the checkpoint schema: {0}")]
    Extra(String),
    #[error("DFlash2 tensor {name} has dtype {actual:?}, expected {expected:?}")]
    Dtype {
        name: String,
        actual: Dtype,
        expected: Dtype,
    },
    #[error("DFlash2 tensor {name} has shape {actual:?}, expected {expected:?}")]
    Shape {
        name: String,
        actual: Vec<usize>,
        expected: Vec<usize>,
    },
    #[error(transparent)]
    Schema(#[from] DFlash2SchemaError),
}

pub fn expected_manifest(cfg: &DFlash2Config) -> Vec<DFlash2ExpectedTensor> {
    let hidden = cfg.hidden_size;
    let intermediate = cfg.intermediate_size;
    let query = cfg.num_attention_heads * cfg.head_dim;
    let kv = cfg.num_key_value_heads * cfg.head_dim;
    let dynamic = cfg.dynamic_projection_width();
    let mut manifest = Vec::with_capacity(6 + cfg.num_hidden_layers * 15);

    manifest.push(DFlash2ExpectedTensor {
        name: "candidate_selector.hidden_projection.weight".into(),
        shape: vec![cfg.selector_rank, hidden],
    });
    manifest.push(DFlash2ExpectedTensor {
        name: "candidate_selector.predecessor_codebook".into(),
        shape: vec![cfg.vocab_size, cfg.selector_rank],
    });
    manifest.push(DFlash2ExpectedTensor {
        name: "candidate_selector.successor_codebook".into(),
        shape: vec![cfg.vocab_size, cfg.selector_rank],
    });
    manifest.push(DFlash2ExpectedTensor {
        name: "fc.weight".into(),
        shape: vec![hidden, cfg.fc_input_dim()],
    });
    manifest.push(DFlash2ExpectedTensor {
        name: "hidden_norm.weight".into(),
        shape: vec![hidden],
    });

    for layer in 0..cfg.num_hidden_layers {
        let prefix = format!("layers.{layer}");
        for stem in ["attention_conv", "mlp_conv"] {
            manifest.push(DFlash2ExpectedTensor {
                name: format!("{prefix}.{stem}.base_kernel"),
                shape: vec![DFLASH2_CONVOLUTION_STAGES, cfg.conv_kernel_size, hidden],
            });
            manifest.push(DFlash2ExpectedTensor {
                name: format!("{prefix}.{stem}.kernel_projection.weight"),
                shape: vec![dynamic, hidden],
            });
        }
        manifest.push(DFlash2ExpectedTensor {
            name: format!("{prefix}.input_layernorm.weight"),
            shape: vec![hidden],
        });
        manifest.push(DFlash2ExpectedTensor {
            name: format!("{prefix}.mlp.down_proj.weight"),
            shape: vec![hidden, intermediate],
        });
        manifest.push(DFlash2ExpectedTensor {
            name: format!("{prefix}.mlp.gate_proj.weight"),
            shape: vec![intermediate, hidden],
        });
        manifest.push(DFlash2ExpectedTensor {
            name: format!("{prefix}.mlp.up_proj.weight"),
            shape: vec![intermediate, hidden],
        });
        manifest.push(DFlash2ExpectedTensor {
            name: format!("{prefix}.post_attention_layernorm.weight"),
            shape: vec![hidden],
        });
        manifest.push(DFlash2ExpectedTensor {
            name: format!("{prefix}.self_attn.k_norm.weight"),
            shape: vec![cfg.head_dim],
        });
        manifest.push(DFlash2ExpectedTensor {
            name: format!("{prefix}.self_attn.k_proj.weight"),
            shape: vec![kv, hidden],
        });
        manifest.push(DFlash2ExpectedTensor {
            name: format!("{prefix}.self_attn.o_proj.weight"),
            shape: vec![hidden, query],
        });
        manifest.push(DFlash2ExpectedTensor {
            name: format!("{prefix}.self_attn.q_norm.weight"),
            shape: vec![cfg.head_dim],
        });
        manifest.push(DFlash2ExpectedTensor {
            name: format!("{prefix}.self_attn.q_proj.weight"),
            shape: vec![query, hidden],
        });
        manifest.push(DFlash2ExpectedTensor {
            name: format!("{prefix}.self_attn.v_proj.weight"),
            shape: vec![kv, hidden],
        });
    }

    manifest.push(DFlash2ExpectedTensor {
        name: "norm.weight".into(),
        shape: vec![hidden],
    });
    manifest
}

/// Required entries of the same manifest, without allocating names or shapes.
pub(crate) fn required_tensor_count(cfg: &DFlash2Config) -> Option<usize> {
    cfg.num_hidden_layers.checked_mul(15)?.checked_add(6)
}

/// Read-only mapped checkpoint owner. Views returned by [`Self::load`] cannot
/// outlive the mapping.
pub struct DFlash2WeightsFile {
    mmap: memmap2::Mmap,
}

impl DFlash2WeightsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, DFlash2WeightsError> {
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Self { mmap })
    }

    /// Check a download of the pinned file.
    pub fn open_verified(
        path: impl AsRef<Path>,
        descriptor: &DFlash2CheckpointDescriptor,
    ) -> Result<Self, DFlash2WeightsError> {
        let file = Self::open(path)?;
        descriptor.verify_weights_bytes(&file.mmap)?;
        Ok(file)
    }

    /// Every tensor that `cfg` calls for, with its shape and type, and no other.
    pub fn load(&self, cfg: &DFlash2Config) -> Result<DFlash2Weights<'_>, DFlash2WeightsError> {
        DFlash2Weights::load(&self.mmap, cfg)
    }
}

#[derive(Debug)]
pub struct DFlash2Weights<'data> {
    pub manifest: Vec<DFlash2ExpectedTensor>,
    pub tensors: Vec<TensorView<'data>>,
}

impl<'data> DFlash2Weights<'data> {
    fn load(bytes: &'data [u8], cfg: &DFlash2Config) -> Result<Self, DFlash2WeightsError> {
        let tensors = SafeTensors::deserialize(bytes)?;
        let mut manifest = expected_manifest(cfg);
        let mut expected_names: HashSet<&str> =
            manifest.iter().map(|tensor| tensor.name.as_str()).collect();
        expected_names.insert(OPTIONAL_MASK_EMBEDDING);
        for name in tensors.names() {
            if !expected_names.contains(name) {
                return Err(DFlash2WeightsError::Extra(name.to_string()));
            }
        }
        if tensors.tensor(OPTIONAL_MASK_EMBEDDING).is_ok() {
            manifest.push(DFlash2ExpectedTensor {
                name: OPTIONAL_MASK_EMBEDDING.into(),
                shape: vec![cfg.hidden_size],
            });
        }

        let mut views = Vec::with_capacity(manifest.len());
        for expected in &manifest {
            let view = tensors
                .tensor(&expected.name)
                .map_err(|error| match error {
                    safetensors::SafeTensorError::TensorNotFound(_) => {
                        DFlash2WeightsError::Missing(expected.name.clone())
                    }
                    other => DFlash2WeightsError::Safetensors(other),
                })?;
            if view.dtype() != DFLASH2_WEIGHT_DTYPE {
                return Err(DFlash2WeightsError::Dtype {
                    name: expected.name.clone(),
                    actual: view.dtype(),
                    expected: DFLASH2_WEIGHT_DTYPE,
                });
            }
            if view.shape() != expected.shape.as_slice() {
                return Err(DFlash2WeightsError::Shape {
                    name: expected.name.clone(),
                    actual: view.shape().to_vec(),
                    expected: expected.shape.clone(),
                });
            }
            views.push(view);
        }
        Ok(Self {
            manifest,
            tensors: views,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorView<'data>> {
        self.manifest
            .iter()
            .position(|tensor| tensor.name == name)
            .map(|index| &self.tensors[index])
    }

    pub fn total_data_bytes(&self) -> usize {
        self.tensors.iter().map(|tensor| tensor.data().len()).sum()
    }
}
