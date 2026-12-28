//! Exact-input provenance and atomic success receipts for conversion.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::convert::orchestrator::TensorChunkStats;
use crate::core::provenance::source_shard::{compute_source_bundle_sha256, SourceShard};
use crate::core::sha256::compute_file_sha256;
use crate::input::hf_reference::ResolvedHfModelReference;
use crate::input::integrity::VerifiedSourceManifest;
use crate::core::bounded_file::StableRegularFile;
use crate::quantize::imatrix::third_party::ImatrixInputReceipt;

mod flash1214;

pub const CONVERSION_RECEIPT_SCHEMA_VERSION: u32 = 3;

/// Hash of one finalized, retained conversion inode. Only the conversion
/// verifier can construct this; callers cannot supply a digest echo.
pub struct SealedConversionOutput {
    size: u64,
    sha256: String,
    device: u64,
    inode: u64,
    modified: std::time::SystemTime,
    changed: (i64, i64),
}

impl SealedConversionOutput {
    pub(crate) fn sha256(&self) -> &str { &self.sha256 }

    pub(crate) fn size(&self) -> u64 { self.size }

    pub(crate) fn verify_metadata(&self, metadata: &fs::Metadata) -> Result<(), ReceiptError> {
        use std::os::unix::fs::MetadataExt;
        if metadata.len() != self.size || metadata.dev() != self.device || metadata.ino() != self.inode
            || metadata.modified()? != self.modified
            || (metadata.ctime(), metadata.ctime_nsec()) != self.changed
        {
            return Err(std::io::Error::other("sealed conversion output inode changed").into());
        }
        Ok(())
    }
}

pub(crate) fn seal_conversion_output(file: &fs::File, before: &fs::Metadata) -> Result<SealedConversionOutput, ReceiptError> {
    use std::os::unix::fs::{FileExt, MetadataExt};
    use sha2::{Digest, Sha256};
    let metadata = before;
    let mut hash = Sha256::new();
    let mut scratch = vec![0; 1024 * 1024];
    let mut position = 0;
    while position < metadata.len() {
        let count = (metadata.len() - position).min(scratch.len() as u64) as usize;
        file.read_exact_at(&mut scratch[..count], position)?;
        hash.update(&scratch[..count]);
        position += count as u64;
    }
    let after = file.metadata()?;
    if after.len() != metadata.len()
        || after.dev() != metadata.dev() || after.ino() != metadata.ino()
        || after.modified()? != metadata.modified()?
        || (after.ctime(), after.ctime_nsec()) != (metadata.ctime(), metadata.ctime_nsec()) {
        return Err(std::io::Error::other("conversion output changed while sealing").into());
    }
    Ok(SealedConversionOutput {
        size: metadata.len(), sha256: hex::encode(hash.finalize()),
        device: metadata.dev(), inode: metadata.ino(),
        modified: metadata.modified()?,
        changed: (metadata.ctime(), metadata.ctime_nsec()),
    })
}

#[derive(Debug, thiserror::Error)]
pub enum ReceiptError {
    #[error("receipt I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("receipt JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("verified source manifest has no canonical LFS bundle SHA-256")]
    SourceBundleUnavailable,
    #[error("conversion receipt destination must differ from the artifact output")]
    InvalidDestination,
    #[error(
        "conversion receipts require an exact 40-hex converter commit; use the crates.io package or rebuild hf2q with GIT_COMMIT_SHA set"
    )]
    ConverterCommitUnavailable,
    #[error("local source snapshot: {0}")]
    LocalSource(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SourceFileReceipt {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_lfs_sha256: Option<String>,
}

/// Remote source identity passed into conversion only after verification.
#[derive(Debug, Clone)]
pub struct RemoteConversionSource {
    reference: ResolvedHfModelReference,
    source_sha256: String,
    files: Vec<SourceFileReceipt>,
}

impl RemoteConversionSource {
    pub fn reference(&self) -> &ResolvedHfModelReference {
        &self.reference
    }

    pub fn source_sha256(&self) -> &str {
        &self.source_sha256
    }

    pub fn from_verified(
        reference: ResolvedHfModelReference,
        local_dir: &Path,
        verified: &VerifiedSourceManifest,
    ) -> Result<Self, ReceiptError> {
        let source_shards: Vec<_> = verified
            .records()
            .iter()
            .map(SourceShard::from_integrity)
            .collect();
        let source_sha256 = compute_source_bundle_sha256(&source_shards)
            .ok_or(ReceiptError::SourceBundleUnavailable)?;
        let mut files = Vec::with_capacity(verified.records().len());
        for record in verified.records() {
            let sha256 = match &record.sha256 {
                Some(verified_lfs_sha) => verified_lfs_sha.to_ascii_lowercase(),
                None => compute_file_sha256(&local_dir.join(&record.filename))?,
            };
            files.push(SourceFileReceipt {
                path: record.filename.clone(),
                size: record.bytes,
                sha256,
                hf_lfs_sha256: record.sha256.as_ref().map(|sha| sha.to_ascii_lowercase()),
            });
        }
        files.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(Self {
            reference,
            source_sha256,
            files,
        })
    }

    pub(crate) fn from_planning_identity(
        reference: ResolvedHfModelReference,
        source_sha256: String,
    ) -> Result<Self, ReceiptError> {
        if source_sha256.len() != 64 || !source_sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(ReceiptError::SourceBundleUnavailable);
        }
        Ok(Self {
            reference,
            source_sha256: source_sha256.to_ascii_lowercase(),
            files: Vec::new(),
        })
    }

}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PeakChunkBoundReceipt {
    pub strategy: String,
    pub scope: String,
    pub max_chunk_elements: usize,
    pub max_input_f32_bytes: usize,
    pub max_f16_roundtrip_f32_bytes: usize,
    pub max_quantized_payload_bytes: usize,
    pub max_working_vec_bytes: usize,
}

impl Default for PeakChunkBoundReceipt {
    fn default() -> Self {
        Self {
            strategy: "row_aligned_tensor_chunks".into(),
            scope: "all_streamed_tensors".into(),
            max_chunk_elements: 0,
            max_input_f32_bytes: 0,
            max_f16_roundtrip_f32_bytes: 0,
            max_quantized_payload_bytes: 0,
            max_working_vec_bytes: 0,
        }
    }
}

impl PeakChunkBoundReceipt {
    pub fn observe(&mut self, stats: TensorChunkStats) {
        self.max_chunk_elements = self.max_chunk_elements.max(stats.max_chunk_elements);
        self.max_input_f32_bytes = self.max_input_f32_bytes.max(stats.max_input_f32_bytes);
        self.max_f16_roundtrip_f32_bytes = self
            .max_f16_roundtrip_f32_bytes
            .max(stats.max_f16_roundtrip_f32_bytes);
        self.max_quantized_payload_bytes = self
            .max_quantized_payload_bytes
            .max(stats.max_quantized_payload_bytes);
        self.max_working_vec_bytes = self.max_working_vec_bytes.max(stats.max_working_vec_bytes);
    }
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ConversionReceipt {
    pub schema_version: u32,
    pub source: SourceReceipt,
    pub converter: ConverterReceipt,
    pub quant_selector: String,
    pub output: OutputReceipt,
    pub excluded_dspark: ExcludedDsparkReceipt,
    #[serde(default)]
    pub excluded_vision: ExcludedDsparkReceipt,
    pub peak_chunk_bound: PeakChunkBoundReceipt,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imatrix: Option<ImatrixInputReceipt>,
}

/// The remote variant preserves the existing Hub receipt JSON shape. Strict
/// variant payloads reject ambiguous local/Hub mixtures instead of upgrading
/// local bytes into Hub authority.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum SourceReceipt {
    Remote(RemoteSourceReceipt),
    Local(LocalSourceReceipt),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RemoteSourceReceipt {
    pub original_reference: String,
    pub repository_id: String,
    pub repository_type: String,
    pub canonical_url: String,
    pub revision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    pub bundle_sha256: String,
    pub files: Vec<SourceFileReceipt>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LocalSourceReceipt {
    pub kind: LocalSourceKind,
    pub root: String,
    pub snapshot_sha256: String,
    pub files: Vec<SourceFileReceipt>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LocalSourceKind {
    LocalDirectory,
}

impl SourceReceipt {
    pub fn as_remote(&self) -> Option<&RemoteSourceReceipt> {
        match self {
            Self::Remote(source) => Some(source),
            Self::Local(_) => None,
        }
    }

    pub fn from_remote(remote: &RemoteConversionSource) -> Self {
        Self::Remote(RemoteSourceReceipt {
            original_reference: remote.reference.original().to_owned(),
            repository_id: remote.reference.repo_id().to_owned(),
            repository_type: remote.reference.repository_type().as_str().to_owned(),
            canonical_url: remote.reference.canonical_url().to_owned(),
            revision: remote.reference.revision().to_owned(),
            filename: remote.reference.filename().map(str::to_owned),
            bundle_sha256: remote.source_sha256.clone(),
            files: remote.files.clone(),
        })
    }

    pub fn from_local_directory(directory: &Path) -> Result<Self, ReceiptError> {
        snapshot_local_directory(directory, || {})
    }

    /// Must be called after conversion and before publishing its receipt.
    pub fn verify_local_directory(&self, directory: &Path) -> Result<(), ReceiptError> {
        match self {
            Self::Remote(_) => Ok(()),
            Self::Local(_) if self == &Self::from_local_directory(directory)? => Ok(()),
            Self::Local(_) => Err(local_source_error("source changed after admission")),
        }
    }
}

fn local_source_error(message: impl Into<String>) -> ReceiptError {
    ReceiptError::LocalSource(message.into())
}

const MAX_LOCAL_METADATA_BYTES: u64 = 16 * 1024 * 1024;
const LOCAL_METADATA_INPUTS: &[&str] = &[
    "config.json", "model.safetensors.index.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model",
    "generation_config.json", "chat_template.jinja", "preprocessor_config.json",
    "video_preprocessor_config.json", "processor_config.json", "merges.txt",
    "vocab.json", "modules.json", "README.md", "added_tokens.json",
];

/// Open each component relative to the retained root. Only the file itself may
/// be a link, as every file in a Hugging Face snapshot is; the retained link
/// and target identities detect replacement during hashing.
fn open_local_input(
    root_file: &fs::File,
    root: &Path,
    relative: &Path,
) -> Result<StableRegularFile, ReceiptError> {
    use rustix::fs::{openat, Mode, OFlags};
    use std::path::Component;
    let components: Vec<_> = relative.components().collect();
    if components.is_empty() || components.iter().any(|part| !matches!(part, Component::Normal(_))) {
        return Err(local_source_error("input path escapes the local root"));
    }
    let mut directory = root_file.try_clone()?;
    for component in &components[..components.len() - 1] {
        directory = fs::File::from(openat(
            &directory, component.as_os_str(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        ).map_err(std::io::Error::from)?);
    }
    let path = root.join(relative);
    if fs::symlink_metadata(&path)?.file_type().is_symlink() {
        let size = fs::metadata(&path)?.len();
        return StableRegularFile::open_operator_path_exact(&path, size)?
            .ok_or_else(|| local_source_error("input is not a stable regular file"));
    }
    let file = fs::File::from(openat(
        &directory, components.last().unwrap().as_os_str(),
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    ).map_err(std::io::Error::from)?);
    let size = file.metadata()?.len();
    StableRegularFile::from_walked_file(
        root_file.try_clone()?, root.to_path_buf(), relative.to_path_buf(),
        &root.join(relative), file, size,
    )?.ok_or_else(|| local_source_error("input is not a stable regular file"))
}

fn snapshot_local_directory(
    directory: &Path,
    after_hash: impl FnOnce(),
) -> Result<SourceReceipt, ReceiptError> {
    use std::collections::BTreeSet;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use sha2::{Digest, Sha256};

    let root = directory.canonicalize()?;
    let root_name = root.to_str().ok_or_else(|| local_source_error("non-UTF-8 source root"))?;
    let root_file = fs::OpenOptions::new().read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC).open(&root)?;
    let root_before = root_file.metadata()?;
    // Owned discovery parses only this immutable, bounded copy of the index.
    // Single-file discovery points to the actual input; hashes always open
    // original source paths through the retained, no-follow root namespace.
    let discovery = tempfile::tempdir()?;
    let mut paths = BTreeSet::new();
    let mut controls = Vec::new();
    for name in LOCAL_METADATA_INPUTS {
        let path = root.join(name);
        match fs::symlink_metadata(&path) {
            Ok(_) => {
                let mut input = open_local_input(&root_file, &root, Path::new(name))?;
                // Discovery and metadata parsing must not read an unbounded or
                // unstable control file, even before the streaming hash pass.
                if matches!(*name, "model.safetensors.index.json" | "modules.json") {
                    let bytes = input.read_bounded(MAX_LOCAL_METADATA_BYTES)?
                        .ok_or_else(|| local_source_error("unstable or oversized source metadata"))?;
                    if *name == "model.safetensors.index.json" {
                        fs::write(discovery.path().join(name), &bytes)?;
                    }
                    if *name == "modules.json" {
                        let modules: serde_json::Value = serde_json::from_slice(&bytes)?;
                        if let Some(pooling) = modules.as_array().and_then(|modules| modules.iter().find(|module|
                            module.get("type").and_then(|value| value.as_str()).is_some_and(|ty| ty.ends_with("Pooling"))
                        )) {
                            if let Some(path) = pooling.get("path").and_then(|value| value.as_str()) {
                                let relative = Path::new(path).join("config.json");
                                // Validate even missing nested paths: no escaped
                                // pooling path can silently enter the snapshot.
                                let nested = open_local_input(&root_file, &root, &relative)?;
                                controls.push(nested);
                                paths.insert(relative);
                            }
                        }
                    }
                }
                controls.push(input);
                paths.insert(PathBuf::from(name));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    if !paths.contains(Path::new("config.json")) {
        return Err(local_source_error("missing config.json"));
    }
    if !paths.contains(Path::new("model.safetensors.index.json"))
        && fs::symlink_metadata(root.join("model.safetensors")).is_ok()
    {
        std::os::unix::fs::symlink(
            root.join("model.safetensors"), discovery.path().join("model.safetensors"),
        )?;
    }
    let shards = crate::core::mlx_safetensors_loader::discover_shards(discovery.path())
        .map_err(|error| local_source_error(error.to_string()))?;
    if shards.is_empty() {
        return Err(local_source_error("source has no owned-converter shards"));
    }
    for shard in shards.values() {
        let relative = shard.strip_prefix(discovery.path())
            .map_err(|_| local_source_error("shard escapes the local root"))?;
        paths.insert(relative.to_path_buf());
    }
    let mut opened = Vec::with_capacity(paths.len());
    let mut files = Vec::with_capacity(paths.len());
    for relative in &paths {
        let path = relative.to_str().ok_or_else(|| local_source_error("non-UTF-8 input path"))?;
        let mut input = open_local_input(&root_file, &root, relative)?;
        let size = fs::metadata(root.join(relative))?.len();
        let sha256 = input.sha256()?.ok_or_else(|| local_source_error("input changed while hashing"))?;
        files.push(SourceFileReceipt { path: path.to_owned(), size, sha256, hf_lfs_sha256: None });
        opened.push(input);
    }
    after_hash();
    for input in controls.iter().chain(&opened) {
        if !input.is_stable()? {
            return Err(local_source_error("source changed during snapshot"));
        }
    }
    let root_after = fs::metadata(&root)?;
    if directory.canonicalize()? != root
        || (root_before.dev(), root_before.ino()) != (root_after.dev(), root_after.ino())
        || root_before.mtime() != root_after.mtime()
        || root_before.mtime_nsec() != root_after.mtime_nsec()
        || root_before.ctime() != root_after.ctime()
        || root_before.ctime_nsec() != root_after.ctime_nsec()
    {
        return Err(local_source_error("source directory changed during snapshot"));
    }
    // Domain-separated, length-framed content identity, deliberately distinct
    // from the Hub LFS bundle hash. Root is recorded separately, not hashed.
    let mut hash = Sha256::new();
    hash.update(b"hf2q.local-source.v1\0");
    for file in &files {
        hash.update((file.path.len() as u64).to_le_bytes());
        hash.update(file.path.as_bytes());
        hash.update(file.size.to_le_bytes());
        hash.update(file.sha256.as_bytes());
    }
    Ok(SourceReceipt::Local(LocalSourceReceipt {
        kind: LocalSourceKind::LocalDirectory, root: root_name.to_owned(),
        snapshot_sha256: hex::encode(hash.finalize()), files,
    }))
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ConverterReceipt {
    pub package: String,
    pub version: String,
    pub git_commit: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OutputReceipt {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ExcludedDsparkReceipt {
    pub tensor_count: usize,
    pub status: String,
}

impl Default for ExcludedDsparkReceipt {
    fn default() -> Self {
        // Legacy receipts did not observe this namespace. Zero is the schema
        // default, not newly measured evidence of its absence.
        Self { tensor_count: 0, status: "not_recorded".into() }
    }
}

pub fn receipt_path(output: &Path) -> PathBuf {
    let mut name = output.as_os_str().to_os_string();
    name.push(".receipt.json");
    PathBuf::from(name)
}

pub fn clear_stale_receipt(output: &Path) -> Result<(), ReceiptError> {
    clear_stale_receipt_at(&receipt_path(output))
}

fn clear_stale_receipt_at(path: &Path) -> Result<(), ReceiptError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub struct PreparedSuccessReceipt {
    temporary: tempfile::NamedTempFile,
    path: PathBuf,
}

pub fn require_converter_git_commit() -> Result<String, ReceiptError> {
    build_git_commit().ok_or(ReceiptError::ConverterCommitUnavailable)
}

pub fn prepare_success_receipt(
    artifact: &Path,
    output: &Path,
    remote: &RemoteConversionSource,
    converter_git_commit: &str,
    quant_selector: &str,
    excluded_dspark_count: usize,
    excluded_vision_count: usize,
    peak_chunk_bound: PeakChunkBoundReceipt,
    sealed_output: Option<&SealedConversionOutput>,
) -> Result<PreparedSuccessReceipt, ReceiptError> {
    prepare_success_receipt_at(
        artifact,
        output,
        &receipt_path(output),
        remote,
        converter_git_commit,
        quant_selector,
        excluded_dspark_count,
        excluded_vision_count,
        peak_chunk_bound,
        sealed_output,
    )
}

pub(crate) fn prepare_success_receipt_at(
    artifact: &Path,
    output: &Path,
    destination: &Path,
    remote: &RemoteConversionSource,
    converter_git_commit: &str,
    quant_selector: &str,
    excluded_dspark_count: usize,
    excluded_vision_count: usize,
    peak_chunk_bound: PeakChunkBoundReceipt,
    sealed_output: Option<&SealedConversionOutput>,
) -> Result<PreparedSuccessReceipt, ReceiptError> {
    prepare_success_receipt_with_source_at(
        artifact, output, destination, SourceReceipt::from_remote(remote),
        converter_git_commit, quant_selector, excluded_dspark_count,
        excluded_vision_count, peak_chunk_bound, sealed_output, None,
    )
}

pub(crate) fn prepare_success_receipt_with_source_at(
    artifact: &Path,
    output: &Path,
    destination: &Path,
    source: SourceReceipt,
    converter_git_commit: &str,
    quant_selector: &str,
    excluded_dspark_count: usize,
    excluded_vision_count: usize,
    peak_chunk_bound: PeakChunkBoundReceipt,
    sealed_output: Option<&SealedConversionOutput>,
    imatrix: Option<ImatrixInputReceipt>,
) -> Result<PreparedSuccessReceipt, ReceiptError> {
    if destination == output || destination == artifact {
        return Err(ReceiptError::InvalidDestination);
    }
    if converter_git_commit.len() != 40
        || !converter_git_commit
            .chars()
            .all(|character| character.is_ascii_hexdigit())
    {
        return Err(ReceiptError::ConverterCommitUnavailable);
    }
    let output_meta = fs::metadata(artifact)?;
    let output_sha256 = if let Some(sealed) = sealed_output {
        sealed.verify_metadata(&output_meta)?;
        sealed.sha256.clone()
    } else {
        compute_file_sha256(artifact)?
    };
    let receipt = ConversionReceipt {
        schema_version: CONVERSION_RECEIPT_SCHEMA_VERSION,
        source,
        converter: ConverterReceipt {
            package: env!("CARGO_PKG_NAME").to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            git_commit: converter_git_commit.to_ascii_lowercase(),
        },
        quant_selector: quant_selector.to_string(),
        output: OutputReceipt {
            path: output.display().to_string(),
            size: output_meta.len(),
            sha256: output_sha256,
        },
        excluded_dspark: ExcludedDsparkReceipt {
            tensor_count: excluded_dspark_count,
            status: if excluded_dspark_count == 0 {
                "none_detected".into()
            } else {
                "excluded_from_base_gguf".into()
            },
        },
        excluded_vision: ExcludedDsparkReceipt {
            tensor_count: excluded_vision_count,
            status: if excluded_vision_count == 0 { "none_detected" } else { "excluded_from_base_gguf" }.into(),
        },
        peak_chunk_bound,
        imatrix,
    };

    let path = destination.to_path_buf();
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer_pretty(&mut tmp, &receipt)?;
    tmp.write_all(b"\n")?;
    tmp.as_file().sync_all()?;
    Ok(PreparedSuccessReceipt {
        temporary: tmp,
        path,
    })
}

pub fn promote_success_receipt(
    prepared: PreparedSuccessReceipt,
    no_clobber: bool,
) -> Result<PathBuf, ReceiptError> {
    if no_clobber {
        crate::core::no_replace::persist_no_replace(
            prepared.temporary.into_temp_path(),
            &prepared.path,
        )
        .map_err(|error| error.error)?;
    } else {
        prepared
            .temporary
            .persist(&prepared.path)
            .map_err(|error| error.error)?;
    }
    Ok(prepared.path)
}

pub(crate) fn stage_success_receipt(
    prepared: PreparedSuccessReceipt,
    staging: &Path,
) -> Result<(), ReceiptError> {
    crate::core::no_replace::persist_no_replace(prepared.temporary.into_temp_path(), staging)
        .map_err(|error| error.error)?;
    Ok(())
}

fn build_git_commit() -> Option<String> {
    [
        option_env!("HF2Q_BUILD_GIT_SHA"),
        option_env!("GIT_COMMIT_SHA"),
        option_env!("VERGEN_GIT_SHA"),
        option_env!("GITHUB_SHA"),
    ]
    .into_iter()
    .flatten()
    .find(|sha| sha.len() == 40 && sha.chars().all(|c| c.is_ascii_hexdigit()))
    .map(|sha| sha.to_ascii_lowercase())
}
