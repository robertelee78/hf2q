//! The descriptor is the sole public commit marker. The portable manifest
//! binds all GGUFs and an independently replayable source-to-value receipt.
use std::fs;
use std::io::Write;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use mlx_native::gguf::{GgufFile, GgufHeaderLimits};
use serde::Serialize;

use crate::convert::cli_driver::split_transaction::GenerationWorkspace;
use crate::core::provenance::{KEY_MMPROJ_SHA256, KEY_PRODUCER_VERSION};
use crate::core::qwen4_encoding::{verified_gguf_tokenizer, TOKENIZER_FILES};
use crate::core::split_artifact::filesystem::Identity;
use crate::core::split_artifact::{
    is_split_document_path, resolve_split_bundle, text_set_identity, BundleFileRecord,
    ResolvedSplitBundle, SplitBundleManifest, SplitCompanionRecord, SplitCompanionRole,
    SplitTextSetRecord, MANIFEST_KIND, SPLIT_MANIFEST_FILE,
};
use crate::input::hf_download::check_conversion_output_preflight;

use super::catalog::{Catalog, Mapping, Profile};
use super::layout::{Layout, PROJECTOR};
use super::stream::{StoredTensor, Stream, CHUNK};
use super::{hf, plan, ENTRY, REPOSITORY, REVISION};

const RECEIPT: &str = "conversion.tensor-receipt.json";
const RECEIPT_BOUND: u64 = 2 << 20;
const PRODUCER: &str = concat!("hf2q ", env!("CARGO_PKG_VERSION"));

#[derive(Serialize)]
struct Receipt<'a> {
    schema: &'static str,
    source: &'static str,
    source_files: &'a [BundleFileRecord],
    profile: &'static str,
    generation: &'a str,
    text_set_sha256: &'a str,
    projector: Option<&'a BundleFileRecord>,
    excluded_vision: Vec<&'a str>,
    i64_to_u64: Vec<(&'a str, &'static str)>,
    payload_chunk_bound: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    bf16: Option<&'a [StoredTensor]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tensors: Option<&'a [StoredTensor]>,
}

fn receipt(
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
    let packed = catalog.profile.packed();
    let data = serde_json::to_vec(&Receipt {
        schema: if packed {
            "hf2q.qwen4.source-to-stored.v2"
        } else {
            "hf2q.qwen4.source-to-stored.v1"
        },
        source: catalog.profile.pick(REVISION, "adr069-b2"),
        source_files: pins,
        profile: catalog.profile.name(),
        generation: &manifest.generation,
        text_set_sha256: &manifest.text.identity_sha256,
        projector,
        excluded_vision,
        i64_to_u64,
        payload_chunk_bound: CHUNK,
        bf16: (!packed).then_some(&stream.tensors),
        tensors: packed.then_some(&stream.tensors),
    })?;
    ensure!(
        data.len() as u64 <= RECEIPT_BOUND,
        "Qwen4 receipt exceeds bound"
    );
    Ok(data)
}

pub(crate) fn convert(
    family: &str,
    root: &Path,
    quant: &str,
    output: &Path,
    text_only: bool,
    dry_run: bool,
) -> Result<()> {
    ensure!(
        std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        "--experimental-family requires HF2Q_UNSAFE_EXPERIMENTS=1"
    );
    let profile = Profile::requested(family, quant)?;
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
    let mut source = hf::load(root, profile)?;
    let tokenizer = hf::tokenizer(root, profile)?;
    let pins = hf::pins(profile)?;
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
        generation,
        PRODUCER,
        tokenizer,
        (!text_only).then_some("0000000000000000000000000000000000000000000000000000000000000000"),
    )?;
    let mut bytes = 0;
    for member in layout.members() {
        bytes += member.bytes(&member.header()?)?;
    }
    let Some(workspace) = workspace else {
        eprintln!("hf2q convert dry-run: profile={} text-members={} paired-projector={} GGUF bytes={bytes} payload-chunk-bound={CHUNK}",
            profile.name(), layout.text.len(), !text_only);
        return Ok(());
    };
    check_conversion_output_preflight(REPOSITORY, output, bytes + RECEIPT_BOUND + (1 << 20))?;
    hf::verify_shards(&mut source.shards, &pins)?;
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
        profile: profile.name().into(),
        text: SplitTextSetRecord {
            architecture: ENTRY.arch.into(),
            embedding_length,
            identity_sha256,
            shards,
        },
        companions,
        evidence: Vec::new(),
    };
    let data = receipt(&source.catalog, &manifest, &pins, &stream)?;
    workspace
        .create_stream(RECEIPT, RECEIPT_BOUND)?
        .write_all(&data)?;
    let sealed = workspace.seal_member(RECEIPT)?;
    manifest.evidence.push(sealed.record().clone());
    members.push(sealed);
    // The real native reader must agree on routing and tensor extents before
    // the descriptor can commit. Actual bytes already matched opaque seals.
    let text = GgufFile::open(&workspace.staged_path(&manifest.text.shards[0].name)?)?;
    verify_catalog(&layout.text, &text)?;
    if let Some(vision) = &layout.vision {
        let file = GgufFile::from_file(super::open(&workspace.staged_path(PROJECTOR)?)?)?;
        verify_catalog(std::slice::from_ref(vision), &file)?;
    }
    source.check_stable()?;
    let prepared = workspace.prepare_manifest(manifest)?;
    let published = workspace.publish(prepared, members, None, true)?;
    eprintln!("hf2q convert: profile={} GGUF bytes={bytes} payload-chunk-bound={CHUNK} text-set-sha256={} descriptor={} manifest={}",
        profile.name(), published.text_set_identity(), published.descriptor_path().display(), published.manifest_path().display());
    Ok(())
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
                    && info.ggml_type == super::quant::native(output.codec)
                    && info.byte_len == output.bytes(),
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

fn open_set(bundle: &ResolvedSplitBundle) -> Result<VerifiedSet> {
    let manifest = bundle.manifest();
    let profile = Profile::from_name(&manifest.profile)?;
    ensure!(
        manifest.text.architecture == ENTRY.arch
            && manifest.text.embedding_length == u64::from(profile.hidden()),
        "wrong split architecture or geometry"
    );
    ensure!(
        manifest.evidence.len() == 1
            && manifest.evidence[0].name == RECEIPT
            && bundle.conversion_receipt_path().is_none(),
        "wrong Qwen4 evidence membership"
    );
    let projector = match manifest.companions.as_slice() {
        [] => None,
        [projector]
            if projector.role == SplitCompanionRole::VisionProjector
                && projector.architecture == "clip" =>
        {
            Some(&projector.file)
        }
        _ => anyhow::bail!("wrong Qwen4 companion"),
    };
    let mut names = std::collections::HashSet::from([SPLIT_MANIFEST_FILE]);
    names.extend(manifest.files().map(|record| record.name.as_str()));
    for entry in fs::read_dir(bundle.generation_dir())? {
        let name = entry?.file_name();
        ensure!(
            name.to_str().is_some_and(|s| names.remove(s)),
            "unexpected Qwen4 generation member {name:?}"
        );
    }
    ensure!(names.is_empty(), "missing Qwen4 generation member");
    let first = bundle.member(&manifest.text.shards[0].name)?;
    let header = GgufFile::from_file_with_limits(
        first.file.try_clone()?,
        GgufHeaderLimits {
            max_read_bytes: 6 << 20,
            max_declared_allocation_bytes: 16 << 20,
            max_metadata_entries: 128,
            max_tensors: 0,
            max_string_bytes: 5 << 20,
            max_total_array_elements: 512,
            max_nesting_depth: 1,
        },
    )?;
    let tokenizer = verified_gguf_tokenizer(&header)?
        .into_iter()
        .zip(TOKENIZER_FILES)
        .map(|(text, (_, key))| (key, text.to_owned()))
        .collect();
    let producer = header
        .metadata_string(KEY_PRODUCER_VERSION)
        .filter(|s| s.starts_with("hf2q ") && s.len() <= 128)
        .context("missing Qwen4 producer")?;
    let catalog = Catalog::for_profile(&plan(), profile)?;
    let layout = Layout::new(
        &catalog,
        &manifest.generation,
        producer,
        tokenizer,
        projector.map(|f| f.sha256.as_str()),
    )?;
    drop(header);
    ensure!(
        manifest.text.shards.len() == layout.text.len(),
        "wrong split count for Qwen4"
    );
    let mut stream = Stream::new();
    for (member, record) in layout
        .vision
        .iter()
        .chain(&layout.text)
        .zip(projector.into_iter().chain(&manifest.text.shards))
    {
        ensure!(record.name == member.name, "wrong Qwen4 split member order");
        let retained = bundle.member(&record.name)?;
        // This one-pass integrity scan precedes *every* placement. Caching
        // even the non-table shards competes with the admitted working set.
        VerifiedSet::prepare_table_reads(&retained.file)?;
        stream.verify(member, &retained.file, &record.sha256)?;
        retained.validate()?;
    }
    let evidence = bundle
        .member(RECEIPT)?
        .read_binding(&manifest.evidence[0], RECEIPT_BOUND)?;
    ensure!(
        evidence == receipt(&catalog, manifest, &hf::pins(profile)?, &stream)?,
        "Qwen4 stored tensor receipt mismatch"
    );
    // The native multi-file opener discovers siblings. Require every one
    // of its retained descriptors to be the snapshot we actually verified.
    let text = GgufFile::open(bundle.first_shard_path())?;
    verify_catalog(&layout.text, &text)?;
    for (index, record) in manifest.text.shards.iter().enumerate() {
        let file = text.try_clone_shard_file(index)?;
        ensure!(
            Identity::of(&file.metadata()?) == bundle.member(&record.name)?.identity,
            "Qwen4 shard substituted during verification: {}",
            record.name
        );
    }
    let vision = if let Some(member) = &layout.vision {
        let file = GgufFile::from_file(bundle.member(PROJECTOR)?.file.try_clone()?)?;
        verify_catalog(std::slice::from_ref(member), &file)?;
        bundle.member(PROJECTOR)?.validate()?;
        Some(file)
    } else {
        None
    };
    let mut identity = [0; 32];
    hex::decode_to_slice(&manifest.text.identity_sha256, &mut identity)?;
    Ok(VerifiedSet {
        text,
        projector: vision,
        identity,
        profile,
        digests: stream
            .tensors
            .into_iter()
            .map(StoredTensor::into_digest)
            .collect(),
    })
}

fn resolve(path: &Path) -> Result<ResolvedSplitBundle> {
    resolve_split_bundle(path)?
        .context("expected a Qwen4 descriptor or portable manifest, not a loose shard")
}

/// The checked descriptor snapshot is shared by the target and its consumers.
/// Only the complete text set identifies it; never hash or reopen a loose shard.
pub(crate) struct VerifiedSet {
    text: GgufFile,
    projector: Option<GgufFile>,
    identity: [u8; 32],
    pub(crate) profile: Profile,
    digests: std::collections::HashMap<String, String>,
}

impl VerifiedSet {
    /// The verifier and native table reader open separate descriptions.
    /// Neither scan should populate a second copy in the file cache.
    /// Already resident table pages may still be served and are charged by L1.
    pub(crate) fn prepare_table_reads(file: &fs::File) -> Result<()> {
        #[cfg(target_os = "macos")]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: the borrowed file owns a live descriptor for this call.
            if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
                return Err(std::io::Error::last_os_error()).context("Qwen4 member F_NOCACHE");
            }
        }
        Ok(())
    }

    pub fn open(path: &Path) -> Result<Self> {
        ensure!(
            crate::debug::INVESTIGATION_ENV.unsafe_experiments_acked,
            "experimental Qwen4 loading requires HF2Q_UNSAFE_EXPERIMENTS=1"
        );
        let set = open_set(&resolve(path)?)?;
        if set.profile.packed() {
            set.verify_quantized_payload()?;
        }
        Ok(set)
    }

    pub fn tensor_sha256(&self, name: &str) -> Option<&str> {
        self.digests.get(name).map(String::as_str)
    }

    pub fn text(&self) -> &GgufFile {
        &self.text
    }

    pub fn projector(&self) -> Option<&GgufFile> {
        self.projector.as_ref()
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }
}

#[cfg(test)]
pub(crate) fn open_paired(path: &Path) -> Result<(GgufFile, GgufFile)> {
    let bundle = resolve(path)?;
    ensure!(
        bundle.projector_path().is_some(),
        "Qwen4 text-only publication has no paired projector"
    );
    let set = open_set(&bundle)?;
    Ok((
        set.text,
        set.projector.context("missing Qwen4 paired projector")?,
    ))
}

pub(super) fn inspect(path: &Path) -> Result<String> {
    let bundle = resolve(path)?;
    let set = open_set(&bundle)?;
    if set.profile.packed() {
        set.verify_quantized_payload()?;
    }
    let manifest = bundle.manifest();
    Ok(format!("Experimental Qwen4 {}: verified {} text members, {} text/MTP tensors, {} projector tensors\nText-set SHA-256: {}\nVerified complete local membership and stored bytes; no runtime admission.",
        manifest.profile, set.text().shard_count(), set.text().tensor_count(), set.projector().map_or(0, GgufFile::tensor_count), manifest.text.identity_sha256))
}

#[cfg(test)]
mod replay;
