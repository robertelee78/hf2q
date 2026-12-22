//! ADR-066 F1. Header inspection binds a declared checkpoint to the selected
//! generation. Activation must also compare the retained shards' E5 digest.
use std::path::Path;

use anyhow::{ensure, Context, Result};
use mlx_native::gguf::GgufFile;

use super::envelope::{flash1017_checkpoint, Envelope, Target};
use crate::core::bounded_file::StableRegularFile;
use crate::inference::models::deepseek4::{resource_admission::ResourcePlan, ARCH_DEEPSEEK41};

// ADR-066-c9a-1214-lossless-results.json: the ordered text set, not a
// generation name or a claim of Hub provenance for a local conversion.
pub(crate) const AUDITED_TEXT: &str =
    "5371cf1051b889895dcae2ef1abea55d74336289daee7ac4daf7b90dfb574dbd";
const MAX_VECTOR_BYTES: u64 = 64 * 1024 * 1024;

mod binding;
mod policy;
pub(crate) use binding::BoundStandard;
pub(crate) use policy::AdmittedStandard;

#[derive(Debug)]
pub(crate) enum Policy {
    Native(Envelope),
    Standard(AdmittedStandard),
}

pub(crate) enum BoundPolicy {
    Native(super::BoundGlp),
    Standard(BoundStandard),
}

impl Policy {
    pub(crate) fn cache_identity(&self) -> &[u8; 32] {
        match self {
            Self::Native(envelope) => envelope.cache_identity(),
            Self::Standard(standard) => &standard.cache_identity,
        }
    }

    pub(crate) fn alpha(&self) -> f32 {
        match self {
            Self::Native(envelope) => envelope.alpha(),
            Self::Standard(standard) => standard.alpha,
        }
    }

    pub(crate) fn bind(self, device: &mlx_native::MlxDevice) -> Result<BoundPolicy> {
        match self {
            Self::Native(envelope) => Ok(BoundPolicy::Native(envelope.bind_flash1017(device)?)),
            Self::Standard(standard) => Ok(BoundPolicy::Standard(BoundStandard::bind(
                standard, device,
            )?)),
        }
    }

    pub(crate) fn report(&self) -> serde_json::Value {
        match self {
            Self::Standard(standard) => standard.report(),
            Self::Native(envelope) => {
                let vector = envelope.vector();
                let checkpoint = envelope.checkpoint();
                serde_json::json!({
                    "format": "native", "mode": match vector.mode {
                        super::GlpMode::Add => "add",
                        super::GlpMode::Project => "project",
                    },
                    "hook": vector.hook_point.as_str(), "derived_at": vector.derived_at,
                    "rank": vector.rank, "width": vector.width,
                    "coverage": vector.layers.keys().collect::<Vec<_>>(),
                    "alpha_default": vector.alpha_default, "effective_alpha": envelope.alpha(),
                    "content_sha256": vector.content_sha256,
                    "effective_policy_sha256": hex::encode(envelope.cache_identity()),
                    "checkpoint": {
                        "repository": checkpoint.repository, "revision": checkpoint.revision,
                        "name": checkpoint.name, "organization": checkpoint.organization,
                    },
                    "coordinates": envelope.coordinates(),
                })
            }
        }
    }
}

pub(crate) fn read_policy(path: &Path, alpha: Option<f32>, gguf: &GgufFile) -> Result<Policy> {
    VerifiedTarget::new(gguf)?.read_policy(path, alpha)
}

/// SHA-256 over `output_norm.weight` and then every layer's expert bias, as
/// little-endian F32. Publishers leave these small tensors unquantized, so they
/// name the checkpoint whoever made the file and however it is quantized.
const FLASH_1214_WEIGHTS: &str =
    "a2099d55909070dfe72146e91eb4799d2747de99831593845006e33be1dcce8c";

fn weights_digest(gguf: &GgufFile) -> Result<String> {
    use mlx_native::GgmlType;
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::FileExt;
    let mut digest = Sha256::new();
    let names = std::iter::once("output_norm.weight".to_owned())
        .chain((0..40).map(|layer| format!("blk.{layer}.exp_probs_b.bias")));
    for name in names {
        let info = gguf.tensor_info(&name).with_context(|| format!("missing {name}"))?;
        let shard = gguf.shard_info(info.shard_index).context("missing shard")?;
        let mut bytes = vec![0; info.byte_len];
        gguf.try_clone_shard_file(info.shard_index)?
            .read_exact_at(&mut bytes, shard.tensor_data_offset + info.offset as u64)?;
        match info.ggml_type {
            GgmlType::F32 => digest.update(&bytes),
            GgmlType::BF16 => {
                for value in bytes.chunks_exact(2) {
                    digest.update([0, 0, value[0], value[1]]);
                }
            }
            other => anyhow::bail!("{name} is stored as {other:?}, which hides its exact values"),
        }
    }
    Ok(hex::encode(digest.finalize()))
}

/// Calibration must use the same checkpoint check before capture as serving
/// uses on read.
pub(crate) struct VerifiedTarget {
    checkpoint: super::CheckpointIdentity,
    hidden: u32,
}

impl VerifiedTarget {
    /// Header/source-inventory admission only; never map model weights.
    pub(crate) fn for_model_path(path: &Path) -> Result<Self> {
        crate::serve::api::engine_deepseek41::glp_target(path)
    }

    /// The checkpoint is a property of the weights. Any publisher's vanilla
    /// file, in any quantization, can take the steering made for it.
    pub(crate) fn new(gguf: &GgufFile) -> Result<Self> {
        ensure!(
            weights_digest(gguf).context("identify this model for GLP")? == FLASH_1214_WEIGHTS,
            "these weights are not DeepSeek-V4.1-Flash-1214, so its GLP vector would not fit them"
        );
        Ok(Self { checkpoint: flash1017_checkpoint(), hidden: 5120 })
    }

    pub(crate) fn checkpoint(&self) -> &super::CheckpointIdentity {
        &self.checkpoint
    }

    pub(crate) fn read(&self, path: &Path, alpha: Option<f32>) -> Result<Envelope> {
        let bytes = read_bytes(path, MAX_VECTOR_BYTES)?;
        Envelope::read(&bytes, &self.target(), alpha).context("bind Flash-1214 GLP envelope")
    }

    fn target(&self) -> Target<'_> {
        Target {
            architecture: ARCH_DEEPSEEK41,
            checkpoint: &self.checkpoint,
            layers: 40,
            hidden: self.hidden,
            residual_streams: 4,
        }
    }

    pub(crate) fn read_policy(&self, path: &Path, alpha: Option<f32>) -> Result<Policy> {
        let resolved;
        let path = if path == Path::new("auto") {
            resolved = super::discovery::resolve_flash1214_auto(self)?;
            resolved.path.as_path()
        } else {
            path
        };
        let bytes = read_bytes(path, super::standard::MAX_FILE_BYTES as u64)?;
        super::discovery::validate_resolved_policy_bytes(path, &bytes)?;
        self.bind_policy_bytes(&bytes, alpha)
    }

    /// Inspection and serving bind exactly the bytes their caller retained.
    pub(crate) fn bind_policy_bytes(&self, bytes: &[u8], alpha: Option<f32>) -> Result<Policy> {
        ensure!(
            bytes.len() <= super::standard::MAX_FILE_BYTES,
            "Flash-1214 GLP exceeds byte budget"
        );
        if policy::native_namespace(bytes)? {
            ensure!(
                bytes.len() as u64 <= MAX_VECTOR_BYTES,
                "Flash-1214 native GLP exceeds 64 MiB"
            );
            Ok(Policy::Native(
                Envelope::read(bytes, &self.target(), alpha)
                    .context("bind Flash-1214 native GLP envelope")?,
            ))
        } else {
            Ok(Policy::Standard(
                AdmittedStandard::admit(bytes, self, alpha)
                    .context("bind Flash-1214 standard GLP fold policy")?,
            ))
        }
    }
}

fn read_bytes(path: &Path, cap: u64) -> Result<Vec<u8>> {
    let len = std::fs::metadata(path)
        .context("inspect Flash-1214 GLP file")?
        .len();
    ensure!(len <= cap, "Flash-1214 GLP exceeds byte budget");
    StableRegularFile::open_operator_path_exact(path, len)?
        .context("Flash-1214 GLP must be a regular file")?
        .read_bounded(cap)?
        .context("Flash-1214 GLP changed while reading")
}

/// Coefficients are encode-owned, not shared mutable model state. Until a
/// pooling proof exists, charge every covered layer across all held groups.
pub(crate) fn plan(
    policy: &Policy,
    plan: &mut ResourcePlan,
    max_rows: u64,
    slots: u32,
) -> Result<()> {
    let (resident, scratch) = match policy {
        Policy::Native(envelope) => {
            let vector = envelope.vector();
            let bytes = (vector.layers.len() as u64)
                .checked_mul(vector.width as u64)
                .and_then(|n| n.checked_mul(8))
                .context("Flash-1214 native GLP resident size overflow")?;
            (bytes, 0)
        }
        Policy::Standard(standard) => (
            standard.resident_bytes()?,
            standard.coefficient_bytes(max_rows, slots)?,
        ),
    };
    plan.resident_body_bytes = plan
        .resident_body_bytes
        .checked_add(resident)
        .context("Flash-1214 GLP resident size overflow")?;
    if let Some(bytes) = plan.prefill_scratch_bytes.as_mut() {
        *bytes = bytes
            .checked_add(scratch)
            .context("Flash-1214 GLP scratch size overflow")?;
    } else {
        // A conservative/fallback plan may lack the family's measured pool
        // figure; it still must retain the GLP-owned allocation commitment.
        plan.runtime_reserve_bytes = plan
            .runtime_reserve_bytes
            .checked_add(scratch)
            .context("Flash-1214 GLP fallback scratch size overflow")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
