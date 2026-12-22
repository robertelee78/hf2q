//! ADR-066 F1. Header inspection binds a declared checkpoint to the selected
//! generation. Activation must also compare the retained shards' E5 digest.
use std::path::Path;

use anyhow::{ensure, Context, Result};
use mlx_native::gguf::GgufFile;

use super::envelope::{flash1017_checkpoint, Envelope, Target};
use crate::core::{bounded_file::StableRegularFile, split_artifact::ResolvedSplitBundle};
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
    pub(crate) fn standard_file_sha256(&self) -> Option<&str> {
        match self {
            Self::Standard(standard) => Some(&standard.standard.file_sha256),
            Self::Native(_) => None,
        }
    }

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

pub(crate) fn read_policy(
    path: &Path,
    bundle: Option<&ResolvedSplitBundle>,
    alpha: Option<f32>,
    gguf: &GgufFile,
) -> Result<Policy> {
    let bundle = bundle.context(
        "--glp cannot yet confirm which checkpoint this GGUF came from; run it without --glp",
    )?;
    VerifiedTarget::new(bundle, gguf)?.read_policy(path, alpha)
}

/// Bound to the retained generation before loading its tensors. Calibration
/// must use the same checkpoint checks before capture as serving uses on read.
pub(crate) struct VerifiedTarget {
    checkpoint: super::CheckpointIdentity,
    hidden: u32,
}

impl VerifiedTarget {
    /// Header/source-inventory admission only; never map model weights.
    pub(crate) fn for_model_path(path: &Path) -> Result<Self> {
        crate::serve::api::engine_deepseek41::glp_target(path)
    }

    pub(crate) fn new(bundle: &ResolvedSplitBundle, gguf: &GgufFile) -> Result<Self> {
        let text = &bundle.manifest().text;
        let checkpoint = flash1017_checkpoint();
        let receipt = crate::serve::api::local_artifacts::split_conversion_receipt(bundle)?
            .context("Flash-1214 GLP needs a checkpoint-bound conversion receipt")?;
        receipt.source.verify_flash1214()?;
        if let Some(source) = receipt.source.as_remote() {
            let declared = super::source_identity::remote_checkpoint(source, gguf)?;
            checkpoint.validate_for(&declared)?;
        } else {
            ensure!(
                text.identity_sha256 == AUDITED_TEXT,
                "Flash-1214 GLP on a local snapshot requires the audited C9a text set"
            );
        }
        Ok(Self {
            checkpoint,
            hidden: u32::try_from(text.embedding_length)?,
        })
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
