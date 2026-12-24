//! The descriptor is the sole public commit marker. The portable manifest
//! binds all GGUFs and an independently replayable source-to-value receipt.
use std::fs;
use std::io::Write;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use mlx_native::gguf::GgufFile;
use serde::Serialize;

use crate::convert::cli_driver::split_transaction::GenerationWorkspace;
use crate::core::provenance::{KEY_MMPROJ_SHA256, KEY_SOURCE_SHA256};
use crate::core::split_artifact::{
    is_split_document_path, text_set_identity, BundleFileRecord, SplitBundleManifest, SplitCompanionRecord, SplitCompanionRole,
    SplitTextSetRecord, MANIFEST_KIND, SPLIT_MANIFEST_FILE,
};
use crate::input::hf_download::check_conversion_output_preflight;

use super::catalog::{Catalog, Mapping, Profile, Quant};
use super::layout::{Layout, PROJECTOR};
use super::stream::{StoredTensor, Stream, CHUNK};
use super::{hf, ENTRY};

const RECEIPT: &str = "conversion.tensor-receipt.json";
const RECEIPT_BOUND: u64 = 2 << 20;
const PRODUCER: &str = concat!("hf2q ", env!("CARGO_PKG_VERSION"));

#[derive(Serialize)]
struct Receipt<'a> {
    schema: &'static str,
    /// The repository and commit, when hf2q downloaded or verified them.
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<&'a str>,
    source_files: &'a [BundleFileRecord],
    profile: &'a str,
    generation: &'a str,
    text_set_sha256: &'a str,
    projector: Option<&'a BundleFileRecord>,
    excluded_vision: Vec<&'a str>,
    i64_to_u64: Vec<(&'a str, &'static str)>,
    payload_chunk_bound: usize,
    tensors: &'a [StoredTensor],
}

fn receipt(
    origin: Option<&str>,
    catalog: &Catalog,
    manifest: &SplitBundleManifest,
    pins: &[BundleFileRecord],
    stream: &Stream,
) -> Result<Vec<u8>> {
    let projector = manifest.companions.first().map(|member| &member.file);
    let excluded_vision = if projector.is_none() {
        catalog
            .vision
            .iter()
            .flat_map(Mapping::sources)
            .map(|t| t.name.as_str())
            .collect()
    } else {
        Vec::new()
    };
    let i64_to_u64 = catalog
        .text
        .iter()
        .filter_map(|mapping| match mapping {
            Mapping::Control { source, control } => Some((source.name.as_str(), control.key())),
            _ => None,
        })
        .collect();
    let data = serde_json::to_vec(&Receipt {
        schema: "hf2q.qwen4.source-to-stored.v2",
        source: origin,
        source_files: pins,
        profile: &manifest.profile,
        generation: &manifest.generation,
        text_set_sha256: &manifest.text.identity_sha256,
        projector,
        excluded_vision,
        i64_to_u64,
        payload_chunk_bound: CHUNK,
        tensors: &stream.tensors,
    })?;
    ensure!(
        data.len() as u64 <= RECEIPT_BOUND,
        "Qwen4 receipt exceeds bound"
    );
    Ok(data)
}

/// `origin` is the REPO@COMMIT the source is known to come from.
/// Returns the size of the GGUF files it plans or writes.
pub(crate) fn convert(
    family: &str,
    root: &Path,
    quant: &str,
    output: &Path,
    origin: Option<&str>,
    text_only: bool,
    dry_run: bool,
) -> Result<u64> {
    ensure!(
        std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        "Qwen4 conversion is experimental; set HF2Q_UNSAFE_EXPERIMENTS=1"
    );
    let profile = match family {
        "qwen4exp" => Profile::B1,
        "qwen4exp-b2" => Profile::B2,
        _ => anyhow::bail!("unknown experimental family {family}"),
    };
    let quant = Quant::parse(quant)?;
    ensure!(
        root.is_dir(),
        "experimental Qwen4 requires a local HF checkpoint"
    );
    ensure!(
        is_split_document_path(output)
            && output.file_name().and_then(|s| s.to_str()) != Some(SPLIT_MANIFEST_FILE),
        "Qwen4 requires a new .hf2q.json descriptor, not a portable manifest path"
    );
    if !dry_run {
        ensure!(
            !output.try_exists()? && fs::symlink_metadata(output).is_err(),
            "no-clobber destination exists: {}",
            output.display()
        );
    }
    let mut source = hf::load(root, profile, !text_only)?;
    if !source.catalog.draft {
        eprintln!("hf2q convert: the source has no draft (MTP) block; converting the model without one");
    }
    let vision = !text_only && !source.catalog.vision.is_empty();
    if !text_only && !vision {
        eprintln!("hf2q convert: the source has no vision tensors; the model will not read pictures");
    }
    source.catalog.quantize(quant);
    let name = format!("{}-{}", profile.name(), quant.name());
    let title = output.file_name().and_then(|s| s.to_str())
        .and_then(|s| s.strip_suffix(".hf2q.json")).context("the output has no file name")?;
    // Recover an interrupted private stream before measuring available
    // storage. An old public generation is never implicitly overwritten.
    let workspace = if dry_run {
        None
    } else {
        if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        Some(GenerationWorkspace::create(output)?)
    };
    let generation = workspace
        .as_ref()
        .map(GenerationWorkspace::transaction_id)
        .unwrap_or("00000000-0000-0000-0000-000000000000");
    let mut layout = Layout::new(
        &source.catalog,
        title,
        quant,
        generation,
        PRODUCER,
        std::mem::take(&mut source.tokenizer),
        vision,
    )?;
    let mut bytes = 0;
    for member in layout.members() {
        bytes += member.bytes(&member.header()?)?;
    }
    let Some(workspace) = workspace else {
        eprintln!("hf2q convert dry-run: profile={} text-members={} paired-projector={} GGUF bytes={bytes} payload-chunk-bound={CHUNK}",
            name, layout.text.len(), vision);
        return Ok(bytes);
    };
    check_conversion_output_preflight(title, output, bytes + RECEIPT_BOUND + (1 << 20))?;
    let (pins, digest) = hf::hash(&mut source.shards.files, &source.small)?;
    layout.bind(KEY_SOURCE_SHA256, &digest)?;
    source.controls(&mut layout.text[0].fields)?;
    let mut stream = Stream::new();
    let mut members = Vec::new();
    let projector = if let Some(vision) = &layout.vision {
        let sealed = stream.write(&workspace, vision, &source)?;
        let record = sealed.record().clone();
        members.push(sealed);
        layout.bind(KEY_MMPROJ_SHA256, &record.sha256)?;
        Some(record)
    } else {
        None
    };
    let mut shards = Vec::with_capacity(layout.text.len());
    for member in &layout.text {
        let sealed = stream.write(&workspace, member, &source)?;
        shards.push(sealed.record().clone());
        members.push(sealed);
    }
    let identity_sha256 = text_set_identity(&shards)?;
    let embedding_length = u64::from(profile.hidden());
    let companions = projector
        .into_iter()
        .map(|file| SplitCompanionRecord {
            role: SplitCompanionRole::VisionProjector,
            architecture: "clip".into(),
            embedding_length,
            file,
            target_identity_sha256: identity_sha256.clone(),
        })
        .collect();
    let mut manifest = SplitBundleManifest {
        schema_version: 1,
        kind: MANIFEST_KIND.into(),
        generation: workspace.transaction_id().into(),
        profile: name.clone(),
        text: SplitTextSetRecord {
            architecture: ENTRY.arch.into(),
            embedding_length,
            identity_sha256,
            shards,
        },
        companions,
        evidence: Vec::new(),
    };
    let data = receipt(origin, &source.catalog, &manifest, &pins, &stream)?;
    workspace
        .create_stream(RECEIPT)?
        .write_all(&data)?;
    let sealed = workspace.seal_member(RECEIPT)?;
    manifest.evidence.push(sealed.record().clone());
    members.push(sealed);
    // The real native reader must agree on routing and tensor extents before
    // the descriptor can commit. Actual bytes already matched opaque seals.
    let text = GgufFile::open(&workspace.staged_path(&manifest.text.shards[0].name)?)?;
    verify_catalog(&layout.text, &text)?;
    if let Some(vision) = &layout.vision {
        let file = GgufFile::open(&workspace.staged_path(PROJECTOR)?)?;
        verify_catalog(std::slice::from_ref(vision), &file)?;
    }
    source.shards.check_stable()?;
    let rounded: Vec<_> = stream.tensors.iter().filter(|t| t.rounded != 0).collect();
    let prepared = workspace.prepare_manifest(manifest)?;
    let published = workspace.publish(prepared, members, None, true)?;
    for tensor in rounded {
        eprintln!("hf2q convert: {}: {} source values too small for the shared layout were rounded", tensor.name(), tensor.rounded);
    }
    eprintln!("hf2q convert: profile={} GGUF bytes={bytes} payload-chunk-bound={CHUNK} text-set-sha256={} descriptor={} manifest={}",
        name, published.text_set_identity(), published.descriptor_path().display(), published.manifest_path().display());
    Ok(bytes)
}

fn verify_catalog(members: &[super::layout::Member<'_>], file: &GgufFile) -> Result<()> {
    ensure!(
        file.shard_count() == members.len(),
        "wrong Qwen4 GGUF member count"
    );
    let mut count = 0;
    for (index, member) in members.iter().enumerate() {
        let mut cursor = 0;
        for output in &member.outputs {
            let tensor = output.tensor();
            let info = file
                .tensor_info(&tensor.name)
                .with_context(|| format!("missing {}", tensor.name))?;
            ensure!(
                info.shard_index == index
                    && info.shape == tensor.shape
                    && info.offset == cursor
                    && format!("{:?}", info.ggml_type) == format!("{:?}", tensor.ggml_type())
                    && info.byte_len == tensor.bytes(),
                "wrong Qwen4 payload layout for {}",
                tensor.name
            );
            cursor += (info.byte_len as u64).next_multiple_of(32);
            count += 1;
        }
        let shard = file.shard_info(index).context("missing Qwen4 shard")?;
        ensure!(
            shard.tensor_data_offset + cursor == shard.file_len,
            "wrong GGUF data extent"
        );
    }
    ensure!(count == file.tensor_count(), "unexpected Qwen4 tensor");
    Ok(())
}
