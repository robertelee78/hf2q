//! ADR-066 F1. Header inspection binds a declared checkpoint to the selected
//! generation. Activation must also compare the retained shards' E5 digest.
use std::path::Path;

use anyhow::{ensure, Context, Result};
use mlx_native::gguf::GgufFile;

use super::envelope::{flash1017_checkpoint, Envelope, Target};
use crate::core::{bounded_file::StableRegularFile, split_artifact::ResolvedSplitBundle};
use crate::inference::models::deepseek4::{resource_admission::ResourcePlan, ARCH_DEEPSEEK41};

// ADR-066-c9a-lossless-results.json: the independently audited local conversion
// has no Hub receipt. This is the ordered text-set digest, NOT a filename,
// profile, generation UUID, or a claim that all local conversions are trusted.
const AUDITED_TEXT: &str = "942dc3b67b5cb54db2db160a7ae2244d9472f90ec1a88ae1c529ed317835678b";
const MAX_VECTOR_BYTES: u64 = 64 * 1024 * 1024;

pub(crate) fn read(
    path: &Path,
    bundle: &ResolvedSplitBundle,
    alpha: Option<f32>,
    gguf: &GgufFile,
) -> Result<Envelope> {
    let text = &bundle.manifest().text;
    let checkpoint = flash1017_checkpoint();
    let receipt = crate::serve::api::local_artifacts::split_conversion_receipt(bundle)?;
    if let Some(source) = receipt.as_ref().and_then(|r| r.source.as_remote()) {
        let declared = super::source_identity::remote_checkpoint(source, gguf)?;
        checkpoint.validate_for(&declared)?;
    } else {
        ensure!(
            text.identity_sha256 == AUDITED_TEXT,
            "Flash-1017 GLP needs the audited text set or a checkpoint-bound conversion receipt"
        );
    }
    let len = std::fs::metadata(path).context("inspect Flash-1017 GLP file")?.len();
    ensure!(len <= MAX_VECTOR_BYTES, "Flash-1017 GLP exceeds 64 MiB");
    let bytes = StableRegularFile::open_operator_path_exact(path, len)?
        .context("Flash-1017 GLP must be a regular file")?
        .read_bounded(MAX_VECTOR_BYTES)?
        .context("Flash-1017 GLP changed while reading")?;
    let target = Target {
        architecture: ARCH_DEEPSEEK41,
        checkpoint: &checkpoint,
        layers: 40,
        hidden: u32::try_from(text.embedding_length)?,
        residual_streams: 4,
    };
    Envelope::read(&bytes, &target, alpha).context("bind Flash-1017 GLP envelope")
}

pub(crate) fn plan(envelope: &Envelope, plan: &mut ResourcePlan) -> Result<()> {
    // Activation keeps both reader directions and normalized device copies.
    let vector = envelope.vector();
    let bytes = (vector.layers.len() * vector.width * size_of::<f32>()) as u64;
    plan.resident_body_bytes = plan.resident_body_bytes.checked_add(2 * bytes)
        .context("Flash-1017 GLP resident size overflow")?;
    Ok(())
}
