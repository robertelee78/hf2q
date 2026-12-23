//! ADR-066 F1. Header inspection binds a declared checkpoint to the selected
//! generation. Activation must also compare the retained shards' E5 digest.
use anyhow::{ensure, Context, Result};

use super::envelope::{flash1017_checkpoint, Envelope, Target};
use crate::inference::models::deepseek4::{resource_admission::ResourcePlan, ARCH_DEEPSEEK41};

// ADR-066-c9a-1214-lossless-results.json: the ordered text set, not a
// generation name or a claim of Hub provenance for a local conversion.
pub(crate) const AUDITED_TEXT: &str =
    "5371cf1051b889895dcae2ef1abea55d74336289daee7ac4daf7b90dfb574dbd";
const MAX_VECTOR_BYTES: u64 = 64 * 1024 * 1024;

mod binding;
mod policy;
pub(crate) use binding::BoundStandard;
pub(crate) use policy::{native_namespace, AdmittedStandard};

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
                &standard, device,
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

pub(crate) const HIDDEN: u32 = 5120;

fn target(checkpoint: &super::CheckpointIdentity) -> Target<'_> {
    Target {
        architecture: ARCH_DEEPSEEK41,
        checkpoint,
        layers: 40,
        hidden: HIDDEN,
        residual_streams: 4,
    }
}

/// Read a file `hf2q calibrate` wrote for Flash-1214.
pub(crate) fn read_native(bytes: &[u8], alpha: Option<f32>) -> Result<Envelope> {
    ensure!(bytes.len() as u64 <= MAX_VECTOR_BYTES, "Flash-1214 native GLP exceeds 64 MiB");
    Envelope::read(bytes, &target(&flash1017_checkpoint()), alpha)
        .context("bind Flash-1214 native GLP envelope")
}

pub(crate) fn read_policy(bytes: &[u8], alpha: Option<f32>) -> Result<Policy> {
    if native_namespace(bytes)? {
        read_native(bytes, alpha).map(Policy::Native)
    } else {
        let model = super::standard::support::Geometry {
            architecture: ARCH_DEEPSEEK41.into(),
            layers: 40,
            hidden: HIDDEN,
            streams: 4,
        };
        AdmittedStandard::admit(bytes, alpha, &model)
            .map(Policy::Standard)
            .context("bind Flash-1214 GLP")
    }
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
