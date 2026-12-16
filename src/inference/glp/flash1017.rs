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

pub(crate) fn read(
    path: &Path,
    bundle: &ResolvedSplitBundle,
    alpha: Option<f32>,
    gguf: &GgufFile,
) -> Result<Envelope> {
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
    let len = std::fs::metadata(path).context("inspect Flash-1214 GLP file")?.len();
    ensure!(len <= MAX_VECTOR_BYTES, "Flash-1214 GLP exceeds 64 MiB");
    let bytes = StableRegularFile::open_operator_path_exact(path, len)?
        .context("Flash-1214 GLP must be a regular file")?
        .read_bounded(MAX_VECTOR_BYTES)?
        .context("Flash-1214 GLP changed while reading")?;
    let target = Target {
        architecture: ARCH_DEEPSEEK41,
        checkpoint: &checkpoint,
        layers: 40,
        hidden: u32::try_from(text.embedding_length)?,
        residual_streams: 4,
    };
    Envelope::read(&bytes, &target, alpha).context("bind Flash-1214 GLP envelope")
}

pub(crate) fn plan(envelope: &Envelope, plan: &mut ResourcePlan) -> Result<()> {
    // Activation keeps both reader directions and normalized device copies.
    let vector = envelope.vector();
    let bytes = (vector.layers.len() * vector.width * size_of::<f32>()) as u64;
    plan.resident_body_bytes = plan.resident_body_bytes.checked_add(2 * bytes)
        .context("Flash-1214 GLP resident size overflow")?;
    Ok(())
}
