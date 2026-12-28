//! HuggingFace Hub download integration (Epic 3).
//!
//! Downloads model files from Hugging Face Hub through the in-process
//! `hf-hub` client. Production never shells out to `hf` or
//! `huggingface-cli`.
//!
//! Token resolution order (Story 3.2):
//! 1. HF_TOKEN environment variable
//! 2. HUGGING_FACE_HUB_TOKEN environment variable (legacy)
//! 3. ~/.cache/huggingface/token file (hf-hub default)
//! 4. ~/.huggingface/token file (legacy path)
//!
//! Cache: Uses the standard hf-hub cache directory. Subsequent runs with
//! the same exact revision reuse verified blobs. `hf-hub` 1.x transparently
//! selects native Xet range reconstruction for Xet-backed Hub objects and
//! concurrent file transfers for bounded snapshots. GGUF files named one by
//! one use hf2q's own HTTPS ranges instead (`resume`), which continue from the
//! bytes on disk after an interruption.
//!
//! # Disk preflight (Decision 14)
//!
//! Before starting any download, the available disk space on the target
//! path is checked against per-model-class minimums:
//!
//! | Model class | Minimum free |
//! |---|---|
//! | Qwen3.5-MoE 35B (`qwen35moe`) | 150 GB |
//! | Qwen3.5 27B dense (`qwen35`) | 55 GB |
//! | Gemma-4 26B and other models | 100 GB |
//!
//! If the check fails the download is aborted with a user-actionable
//! error message that includes the specific path and shortfall.
//!
//! # Shard resumption
//!
//! Completed blobs are not re-downloaded. Transfers write to `.incomplete`
//! paths and publish cache blobs atomically only after the native Xet or HTTP
//! operation succeeds. After interruption, completed blobs are reused and
//! incomplete work is reconstructed safely by the selected transport.
//!
//! Manual test protocol: `Ctrl+C` mid-download → observe partial shard
//! in `~/.cache/huggingface/hub/models--*/snapshots/*/` → re-invoke
//! `hf2q` → verify only in-flight shard re-downloads, total wall-clock
//! is proportionally shorter.

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use thiserror::Error;
use tracing::{debug, info};

use crate::core::integrity::{verify_shard, IntegrityError, ShardIntegrity};
use crate::input::hf_reference::{HfModelReference, HfReferenceError, ResolvedHfModelReference};
use crate::input::transfer_estimate::{HostNetworkCounter, TransferEstimate, TransferEstimator};
use crate::progress::{HubDownloadObserver, HubDownloadSnapshot, ProgressReporter};

pub(crate) type HubRepo = hf_hub::HFRepositorySync<hf_hub::RepoTypeModel>;

pub(crate) struct HubApi {
    client: hf_hub::HFClientSync,
    metadata: reqwest::blocking::Client,
}

#[derive(Debug)]
struct HubFileMetadata {
    commit_hash: String,
    etag: String,
    file_size: u64,
    xet_hash: Option<String>,
}

struct HubMetadataResponse {
    status: reqwest::StatusCode,
    headers: reqwest::header::HeaderMap,
}

mod drafter;
pub(crate) use drafter::download_drafter;
mod gguf_probe;
mod resolution;
pub(crate) mod gguf_set;
mod catalog_wire;
mod resume;

use resolution::resolve_repository_info;
pub use resolution::ResolvedModelRepository;

const CANONICAL_HF_ENDPOINT: &str = "https://huggingface.co";
const DEFAULT_HF_REVISION: &str = "main";
const QWEN38_REPOSITORY_ID: &str = "Qwen/Qwen3.8-27B";
const QWEN38_ACCEPTED_REVISION: &str = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0";
const HF_SNAPSHOT_MAX_WORKERS: usize = 8;
pub(super) const MAX_HF_REPO_FILES: usize = 4096;
pub(super) const MAX_HF_SMALL_METADATA_BYTES: u64 = 16 * 1024 * 1024;
pub(super) const MAX_HF_TOKENIZER_BYTES: u64 = 512 * 1024 * 1024;

/// Minimum free disk space requirements by model class (Decision 14).
///
/// These constants encode:
/// - qwen35moe 35B: ~70 GB BF16 + ~73 GB DWQ intermediate peak + 10 GB margin = 153 GB → 150 GB floor
/// - qwen35 27B dense: ~28 GB BF16 + ~22 GB DWQ + 5 GB margin = 55 GB floor
/// - gemma4 26B (existing) + others: 100 GB conservative floor
const DISK_REQUIREMENT_QWEN35MOE_BYTES: u64 = 150 * 1024 * 1024 * 1024;
const DISK_REQUIREMENT_QWEN35_BYTES: u64 = 55 * 1024 * 1024 * 1024;
const DISK_REQUIREMENT_DEFAULT_BYTES: u64 = 100 * 1024 * 1024 * 1024;

/// Model class for disk preflight routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelClass {
    Qwen35Moe,
    Qwen35Dense,
    Other,
}

impl ModelClass {
    /// Detect model class from a HuggingFace repo ID.
    ///
    /// Heuristic: looks for well-known name fragments in the repo id
    /// (case-insensitive). Gemma and other classes fall through to
    /// `Other`, which uses the conservative 100 GB floor.
    pub fn from_repo_id(repo_id: &str) -> Self {
        let lower = repo_id.to_lowercase();
        // Order matters: check MoE first to avoid misclassifying as dense.
        // Repo IDs containing "-a3b", "-moe", or "35b-a" suggest MoE variant.
        if lower.contains("-a3b") || lower.contains("-moe") || lower.contains("35b-a") {
            return ModelClass::Qwen35Moe;
        }
        // Dense variant: "qwen3" (or "qwen35") with "27b" but no MoE markers.
        if (lower.contains("qwen3") || lower.contains("qwen35")) && lower.contains("27b") {
            return ModelClass::Qwen35Dense;
        }
        ModelClass::Other
    }

    /// Minimum free bytes required before download begins.
    pub fn min_free_bytes(self) -> u64 {
        match self {
            ModelClass::Qwen35Moe => DISK_REQUIREMENT_QWEN35MOE_BYTES,
            ModelClass::Qwen35Dense => DISK_REQUIREMENT_QWEN35_BYTES,
            ModelClass::Other => DISK_REQUIREMENT_DEFAULT_BYTES,
        }
    }

    /// Human-readable model label for error messages.
    pub fn label(self) -> &'static str {
        match self {
            ModelClass::Qwen35Moe => "Qwen3.5-MoE 35B",
            ModelClass::Qwen35Dense => "Qwen3.5 27B dense",
            ModelClass::Other => "model",
        }
    }
}

/// Errors from HF download operations.
#[derive(Error, Debug)]
pub enum DownloadError {
    #[error(
        "Failed to download from Hugging Face Hub: {reason}\n\
         \n\
         Troubleshooting:\n\
         - Check your network connection\n\
         - For gated models, ensure you have accepted the license at huggingface.co\n\
         - Set HF_TOKEN for private or gated repositories"
    )]
    DownloadFailed { reason: String },

    #[error(
        "Authentication failed for repository '{repo}'.\n\
         \n\
         This model may be gated or private. To access it:\n\
         1. Accept the model license at https://huggingface.co/{repo}\n\
         2. Set your token: export HF_TOKEN=hf_xxxx\n\
            Or create ~/.huggingface/token with your token\n\
         3. Retry the same hf2q command"
    )]
    AuthError { repo: String },

    #[error(
        "Repository not found: {repo}\n\
         \n\
         Check that the repository ID is correct (format: org/model-name).\n\
         Example: google/gemma-3-27b"
    )]
    RepoNotFound { repo: String },

    #[error(
        "No model files found in repository '{repo}'.\n\
         The repository exists but contains no safetensors files."
    )]
    NoModelFiles { repo: String },

    #[error(transparent)]
    InvalidReference(#[from] HfReferenceError),

    #[error(transparent)]
    Integrity(#[from] IntegrityError),

    #[error("invalid or unsupported Hugging Face repository inventory: {reason}")]
    InvalidRepositoryInventory { reason: String },

    #[error("hosted GGUF is incompatible with the production runtime: {reason}")]
    IncompatibleHostedGguf { reason: String },

    #[error("a file-specific Hugging Face URL cannot be converted as a model repository")]
    FileReferenceUnsupported,

    /// Disk preflight failure (Decision 14).
    ///
    /// Error message wording is load-bearing — integration tests assert
    /// against the exact phrasing. Do not change without updating tests.
    #[error(
        "{label} requires \u{2265}{required_gb} GB free in {path}; found {found_gb} GB, so {} GB is \
         missing. Free space or use another disk: --output for a converted model, HF_HUB_CACHE for downloads.",
        .required_gb.saturating_sub(*.found_gb)
    )]
    InsufficientDisk {
        label: String,
        required_gb: u64,
        found_gb: u64,
        path: String,
    },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Files we need to download from a model repo.
const REQUIRED_FILES: &[&str] = &["config.json"];

/// Files we want to download if present (non-fatal if missing).
const OPTIONAL_FILES: &[&str] = &[
    "README.md",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "merges.txt",
    "vocab.json",
    // Qwen4 publishes its vocabulary in this form, and what other engines
    // need in a folder of its own.
    "tiktoken.model",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/chat_template.jinja",
];

/// A completed native download bound to the exact Hub commit resolved before
/// any model payload was transferred.
#[derive(Debug)]
pub struct DownloadedModel {
    local_dir: PathBuf,
    reference: ResolvedHfModelReference,
    manifest: Vec<ShardIntegrity>,
}

/// Metadata-only view of one GGUF-like entry in a resolved Hub repository.
/// This is a deliberately narrow projection of the private repository
/// inventory: callers cannot select arbitrary source files through it.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct HubGgufArtifact {
    pub repository: String,
    pub revision: String,
    pub filename: String,
    pub bytes: u64,
    pub sha256: String,
    /// Filename-derived hint only. The GGUF header remains authoritative.
    pub quant_hint: Option<String>,
    pub role: String,
    pub selectable: bool,
    pub unavailable_reason: Option<String>,
}

impl HubGgufArtifact {
    /// Immutable model-pool/request identity. The strong object identity is
    /// included so a mutable branch or same-named replacement cannot alias an
    /// already resident engine.
    pub fn request_model(&self) -> String {
        format!(
            "hf://{}@{}/{}#{}",
            self.repository, self.revision, self.filename, self.sha256
        )
    }
}

#[derive(Clone, Debug, serde::Deserialize, PartialEq, Eq)]
pub struct HubGgufCatalog {
    pub schema_version: String,
    pub repository: String,
    pub revision: String,
    #[serde(default)]
    pub requires_projector: bool,
    /// Exact sum of the immutable safetensors shards selected by the native
    /// downloader. This is metadata-only admission evidence; no weight payload
    /// is transferred while building the catalog.
    #[serde(default)]
    pub source_weight_bytes: Option<u64>,
    #[serde(default)]
    pub source_uncached_weight_bytes: Option<u64>,
    pub artifacts: Vec<HubGgufArtifact>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeSourcePlan {
    pub repository: String,
    pub revision: String,
    pub total_weight_bytes: u64,
    pub uncached_weight_bytes: u64,
    pub total_metadata_bytes: u64,
    pub uncached_metadata_bytes: u64,
    pub requires_projector: bool,
    /// Fail-closed pre-payload upper bound for every GGUF byte emitted from
    /// this source inventory, including kept F32 roles and metadata.
    pub output_upper_bound_bytes: u64,
    metadata_records: Vec<ShardIntegrity>,
    weight_records: Vec<ShardIntegrity>,
    drafter_records: Vec<ShardIntegrity>,
    /// Not part of the bytes that must fit: the drafter is an extra.
    pub(crate) uncached_drafter_bytes: u64,
    /// Why the repository's drafter cannot be used, if that is known.
    pub(crate) drafter_problem: Option<String>,
}

impl NativeSourcePlan {
    pub fn uncached_source_bytes(&self) -> Result<u64, DownloadError> {
        self.uncached_weight_bytes
            .checked_add(self.uncached_metadata_bytes)
            .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
                reason: "uncached native source byte total overflowed u64".into(),
            })
    }
}

pub(crate) struct PreparedNativePlanningSource {
    _workspace: tempfile::TempDir,
    model_dir: PathBuf,
    source_plan: NativeSourcePlan,
    source_bundle_sha256: String,
}

impl PreparedNativePlanningSource {
    pub(crate) fn path(&self) -> &Path {
        &self.model_dir
    }

    pub(crate) fn source_plan(&self) -> &NativeSourcePlan {
        &self.source_plan
    }

    pub(crate) fn source_bundle_sha256(&self) -> &str {
        &self.source_bundle_sha256
    }
}

/// Build a private sparse, metadata-only view of one exact native source.
/// Every byte present in the sparse weights came from an identity-bound Hub
/// range response; tensor payload pages are holes and are never requested.
/// It lies in the system's temporary directory, not in the Hub cache: the cache
/// may be on exFAT, which has neither holes nor hard links, so the view would
/// take the size of the whole model there. The metadata files are small copies.
pub(crate) fn prepare_native_planning_source(
    reference: HfModelReference,
) -> Result<PreparedNativePlanningSource, DownloadError> {
    let mut source_plan = resolve_native_source_plan(reference)?;
    let cache_dir = resolve_hf_cache_dir();
    let workspace = tempfile::Builder::new()
        .prefix("hf2q-native-plan-")
        .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
        .tempdir()
        .map_err(download_failed)?;
    let model_dir = workspace.path().join("source");
    fs::create_dir(&model_dir).map_err(download_failed)?;

    for record in &source_plan.metadata_records {
        let snapshot = cached_hub_file_path(
            &cache_dir,
            &source_plan.repository,
            &source_plan.revision,
            &record.filename,
            record.bytes,
        )
        .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "staged native metadata `{}` disappeared before planning",
                record.filename
            ),
        })?;
        let blob = snapshot.canonicalize().map_err(download_failed)?;
        if !in_hub_cache(&cache_dir.join(hub_model_cache_folder(&source_plan.repository)), &blob) {
            return Err(DownloadError::InvalidRepositoryInventory {
                reason: format!(
                    "staged native metadata `{}` resolved outside its exact Hub blob namespace",
                    record.filename
                ),
            });
        }
        let destination = model_dir.join(&record.filename);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent).map_err(download_failed)?;
        }
        fs::copy(&blob, &destination).map_err(download_failed)?;
        verify_shard(
            &source_plan.repository,
            &source_plan.revision,
            &destination,
            record,
        )?;
    }

    for record in &source_plan.weight_records {
        write_planning_weight(&source_plan, record, &model_dir)?;
    }
    if let Err(error) = source_plan
        .drafter_records
        .iter()
        .try_for_each(|record| write_planning_weight(&source_plan, record, &model_dir))
    {
        source_plan.drafter_problem = Some(error.to_string());
        source_plan.uncached_drafter_bytes = 0;
    }

    let records = source_plan
        .metadata_records
        .iter()
        .chain(source_plan.weight_records.iter())
        .map(crate::core::provenance::SourceShard::from_integrity)
        .collect::<Vec<_>>();
    let source_bundle_sha256 = crate::core::provenance::compute_source_bundle_sha256(&records)
        .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
            reason: "native planning source has no strong bundle identity".into(),
        })?;
    Ok(PreparedNativePlanningSource {
        _workspace: workspace,
        model_dir,
        source_plan,
        source_bundle_sha256,
    })
}

/// Fetch one weight file's header and write it as a sparse file of full size.
fn write_planning_weight(
    source_plan: &NativeSourcePlan,
    record: &ShardIntegrity,
    model_dir: &Path,
) -> Result<(), DownloadError> {
    let sha256 =
        record
            .sha256
            .as_deref()
            .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
                reason: format!(
                    "native weight `{}` has no strong LFS SHA-256 identity",
                    record.filename
                ),
            })?;
    let identity = AuthenticatedHubFile {
        repository: &source_plan.repository,
        revision: &source_plan.revision,
        filename: &record.filename,
        bytes: record.bytes,
        sha256,
        kind: "safetensors",
    };
    let (prefix_length, header, header_end) = fetch_authenticated_safetensors_header(
        record.bytes,
        &record.filename,
        |start, end| fetch_authenticated_file_range(&identity, start, end),
    )?;
    let destination = model_dir.join(&record.filename);
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent).map_err(download_failed)?;
    }
    let mut sparse = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&destination)
        .map_err(download_failed)?;
    sparse.write_all(&prefix_length).map_err(download_failed)?;
    sparse.write_all(&header).map_err(download_failed)?;
    sparse.set_len(record.bytes).map_err(download_failed)?;
    sparse.sync_all().map_err(download_failed)?;
    ensure_sparse_planning_file(&destination, header_end, record.bytes)
}

fn authenticated_safetensors_header_end(
    length_prefix: &[u8],
    logical_bytes: u64,
    filename: &str,
) -> Result<u64, DownloadError> {
    let header_bytes = u64::from_le_bytes(length_prefix.try_into().map_err(|_| {
        DownloadError::InvalidRepositoryInventory {
            reason: format!("native weight `{filename}` has no safetensors length"),
        }
    })?);
    const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100_000_000;
    let header_end = 8_u64.checked_add(header_bytes).ok_or_else(|| {
        DownloadError::InvalidRepositoryInventory {
            reason: format!("native weight `{filename}` header length overflowed"),
        }
    })?;
    if header_bytes == 0
        || header_bytes > MAX_SAFETENSORS_HEADER_BYTES
        || header_end >= logical_bytes
    {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "native weight `{filename}` has invalid safetensors header length {header_bytes}"
            ),
        });
    }
    Ok(header_end)
}

fn fetch_authenticated_safetensors_header(
    logical_bytes: u64,
    filename: &str,
    mut fetch: impl FnMut(u64, u64) -> Result<Vec<u8>, DownloadError>,
) -> Result<(Vec<u8>, Vec<u8>, u64), DownloadError> {
    let length_prefix = fetch(0, 7)?;
    let header_end = authenticated_safetensors_header_end(&length_prefix, logical_bytes, filename)?;
    let header = fetch(8, header_end - 1)?;
    if header.len() as u64 != header_end - 8 {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!("native weight `{filename}` returned an incomplete safetensors header"),
        });
    }
    Ok((length_prefix, header, header_end))
}

#[cfg(unix)]
fn ensure_sparse_planning_file(
    path: &Path,
    authenticated_prefix_bytes: u64,
    logical_bytes: u64,
) -> Result<(), DownloadError> {
    use std::os::unix::fs::MetadataExt;

    let metadata = path.metadata().map_err(download_failed)?;
    let allocated = metadata.blocks().saturating_mul(512);
    let allowance = authenticated_prefix_bytes.saturating_add(64 * 1024 * 1024);
    if metadata.len() != logical_bytes || allocated > allowance {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "planning workspace does not preserve sparse allocation for {} (logical={logical_bytes}, allocated={allocated}, prefix={authenticated_prefix_bytes})",
                path.display()
            ),
        });
    }
    Ok(())
}

#[cfg(not(unix))]
fn ensure_sparse_planning_file(
    path: &Path,
    _authenticated_prefix_bytes: u64,
    _logical_bytes: u64,
) -> Result<(), DownloadError> {
    Err(DownloadError::InvalidRepositoryInventory {
        reason: format!(
            "native sparse planning is unavailable on this platform for {}",
            path.display()
        ),
    })
}

impl DownloadedModel {
    pub fn local_dir(&self) -> &Path {
        &self.local_dir
    }

    pub fn reference(&self) -> &ResolvedHfModelReference {
        &self.reference
    }

    pub fn manifest(&self) -> &[ShardIntegrity] {
        &self.manifest
    }

    pub fn into_parts(self) -> (PathBuf, ResolvedHfModelReference, Vec<ShardIntegrity>) {
        (self.local_dir, self.reference, self.manifest)
    }
}

/// Check that enough disk space is available before starting a download (Decision 14).
///
/// `target_path` is the directory where downloaded files will be written
/// (typically `~/.cache/huggingface/hub` or a custom `--cache-dir`).
/// If the path does not exist yet, the nearest existing ancestor is used.
///
/// Returns `Ok(())` when sufficient space is available.
/// Returns `Err(DownloadError::InsufficientDisk)` with an actionable message otherwise.
///
/// # Test seam
///
/// `available_bytes_override` is `Some(n)` in unit tests to inject a
/// fake free-space value without touching the filesystem.
pub fn check_disk_preflight(
    repo_id: &str,
    target_path: &std::path::Path,
    available_bytes_override: Option<u64>,
) -> Result<(), DownloadError> {
    let class = ModelClass::from_repo_id(repo_id);
    let required = class.min_free_bytes();

    let available = available_bytes_override
        .or_else(|| get_available_space_for_path(target_path))
        .unwrap_or(0);

    debug!(
        repo = %repo_id,
        class = ?class,
        required_gb = required / (1024 * 1024 * 1024),
        available_gb = available / (1024 * 1024 * 1024),
        "Disk preflight check"
    );

    if available < required {
        let path_str = target_path.display().to_string();
        return Err(DownloadError::InsufficientDisk {
            label: class.label().to_string(),
            required_gb: required / (1024 * 1024 * 1024),
            found_gb: available / (1024 * 1024 * 1024),
            path: path_str,
        });
    }

    Ok(())
}

/// Get available bytes for the filesystem containing `path`.
///
/// Walks to the nearest existing ancestor directory, then uses `sysinfo`
/// to find the matching mount point. `None` means capacity could not be
/// established and exact transfer admission must fail closed.
fn get_available_space_for_path(path: &std::path::Path) -> Option<u64> {
    let existing = existing_ancestor(path)?.canonicalize().ok()?;

    use sysinfo::Disks;
    let disks = Disks::new_with_refreshed_list();
    let mut best: Option<(usize, u64)> = None;
    for disk in disks.list() {
        let mount = disk.mount_point();
        if existing.starts_with(mount) {
            let len = mount.as_os_str().len();
            match best {
                Some((prev, _)) if len > prev => best = Some((len, disk.available_space())),
                None => best = Some((len, disk.available_space())),
                _ => {}
            }
        }
    }
    best.map(|(_, space)| space)
}

/// Download a model from HuggingFace Hub.
///
/// Returns the path to the local directory containing the downloaded model files.
/// Uses hf-hub crate cache — subsequent calls with the same repo skip re-download.
/// Completed blobs are not re-fetched on re-invocation. Interrupted Xet work
/// may reuse CAS/chunk state, but only completed blobs become snapshot entries.
pub fn download_model(
    repo_id: &str,
    progress: &ProgressReporter,
) -> Result<PathBuf, DownloadError> {
    let reference = HfModelReference::parse(repo_id, None)?;
    download_model_reference(reference, progress).map(|download| download.local_dir)
}

/// Resolve a parsed model reference to one immutable commit, then download the
/// exact source-format inventory required by conversion from that commit.
pub fn download_model_reference(
    reference: HfModelReference,
    progress: &ProgressReporter,
) -> Result<DownloadedModel, DownloadError> {
    if reference.filename().is_some() {
        return Err(DownloadError::FileReferenceUnsupported);
    }
    info!(repo = %reference.repo_id(), "Downloading model from Hugging Face Hub");

    // Resolve exact shard sizes and already-valid cache presence before the
    // first weight transfer. The old family-name floor rejected fully cached
    // models and could admit source bytes that left no room for conversion.
    let cache_dir = resolve_hf_cache_dir();
    let plan = resolve_native_source_plan(reference.clone())?;
    let uncached_source_bytes = plan.uncached_source_bytes()?;
    if uncached_source_bytes > 0 {
        check_exact_disk_preflight(
            format!("native source cache for {}", plan.repository),
            &cache_dir,
            uncached_source_bytes,
            None,
        )?;
    }
    download_via_hf_hub(plan, &cache_dir, progress)
}

/// Resolve one parsed model reference to an exact commit and bounded
/// repository inventory without transferring model payloads.
pub fn resolve_model_reference(
    reference: HfModelReference,
) -> Result<ResolvedModelRepository, DownloadError> {
    if reference.filename().is_some() {
        return Err(DownloadError::FileReferenceUnsupported);
    }
    let cache_dir = resolve_hf_cache_dir();
    let api = build_hub_api(&cache_dir, false)?;
    resolve_with_api(&api, reference)
}

/// Resolve the hosted GGUF choices for one repository without transferring
/// model payload. Every returned artifact is bound to the same exact commit
/// and a strong Hugging Face LFS identity.
pub fn resolve_hub_gguf_catalog(
    reference: HfModelReference,
) -> Result<HubGgufCatalog, DownloadError> {
    resolve_hub_gguf_catalog_within(reference, 20)
}

/// Give up when Hugging Face does not answer at all within `seconds`.
pub(crate) fn resolve_hub_gguf_catalog_within(
    reference: HfModelReference,
    seconds: u64,
) -> Result<HubGgufCatalog, DownloadError> {
    if reference.filename().is_some() {
        return Err(DownloadError::FileReferenceUnsupported);
    }
    check_hub(reference.repo_id(), seconds)?;
    let cache_dir = resolve_hf_cache_dir();
    let api = build_hub_api(&cache_dir, false)?;
    let (resolved, inventory) = resolve_with_api(&api, reference)?.into_download_parts();
    let repo = hub_model_repo(&api, resolved.repo_id());
    let requires_projector =
        resolve_repository_projector_requirement_best_effort(&api, &repo, &resolved, &inventory);
    let mut artifacts = Vec::new();
    let gguf_filenames = inventory.iter()
        .filter(|filename| filename.to_ascii_lowercase().ends_with(".gguf"))
        .collect::<Vec<_>>();
    // Bound choices, not physical members. A complete native split set is
    // one artifact; increasing the diagnostic quota cannot repair selection.
    let choices = gguf_filenames.iter().map(|name| {
        gguf_set::split_name(name).map(|(prefix, _, _)| prefix).unwrap_or(name.as_str())
    }).collect::<BTreeSet<_>>();
    if choices.len() > 128 {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!("repository exposes {} GGUF choices; diagnostic catalog limit is 128", choices.len()),
        });
    }
    for record in hosted_gguf_records(&resolved, &inventory)? {
        let filename = &record.filename;
        let bytes = record.bytes;
        let sha256 = record.sha256.ok_or_else(|| DownloadError::InvalidRepositoryInventory {
            reason: format!("GGUF artifact `{filename}` has no strong LFS SHA-256 identity"),
        })?;
        artifacts.push(HubGgufArtifact {
            repository: resolved.repo_id().to_owned(),
            revision: resolved.revision().to_owned(),
            filename: filename.clone(),
            bytes,
            sha256,
            quant_hint: None,
            role: String::new(),
            selectable: false,
            unavailable_reason: None,
        });
    }
    hub_gguf_catalog(resolved.repo_id(), resolved.revision(), requires_projector, artifacts)
}

fn hub_gguf_catalog(
    repository: &str,
    revision: &str,
    requires_projector: bool,
    mut artifacts: Vec<HubGgufArtifact>,
) -> Result<HubGgufCatalog, DownloadError> {
    // Side by side, so that a long list stays quick.
    for batch in artifacts.chunks_mut(16) {
        std::thread::scope(|scope| {
            for artifact in batch {
                scope.spawn(|| classify_by_contents(artifact));
            }
        });
    }
    // Part 1 of 2 without its part 2 is a model whose table lies elsewhere in
    // the repository, once for all quantizations. It is offered like one file.
    let names: BTreeSet<_> = artifacts.iter().map(|file| file.filename.clone()).collect();
    for artifact in &mut artifacts {
        if artifact.role == "text_model" && gguf_set::lacks_second_part(&artifact.filename, &names) {
            artifact.selectable = true;
            artifact.unavailable_reason = None;
        }
    }
    artifacts.sort_by(|left, right| left.filename.cmp(&right.filename));
    let catalog = HubGgufCatalog {
        schema_version: "hf2q.hub-gguf-catalog.v2".to_owned(),
        repository: repository.to_owned(),
        revision: revision.to_owned(),
        requires_projector,
        // Source shard HEADs are intentionally deferred until every hosted
        // candidate has been ruled out. Hosted is the fastest-startup path.
        source_weight_bytes: None,
        source_uncached_weight_bytes: None,
        artifacts,
    };
    gguf_set::catalog_sets(&catalog).map_err(download_failed)?;
    Ok(catalog)
}

fn list_files(folder: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => list_files(&entry.path(), files),
            _ => files.push(entry.path()),
        }
    }
}

/// The GGUF files of a repository that are complete in the local cache: those
/// of the revision that refs/main names, otherwise of the newest one that
/// `offers` what is asked for.
pub(crate) fn cached_gguf_catalog(
    repository: &str,
    offers: impl Fn(&HubGgufCatalog) -> bool,
) -> Option<HubGgufCatalog> {
    let folder = resolve_hf_cache_dir().join(hub_model_cache_folder(repository));
    let main = std::fs::read_to_string(folder.join("refs/main")).unwrap_or_default();
    let mut snapshots = std::fs::read_dir(folder.join("snapshots"))
        .ok()?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let revision = entry.file_name().into_string().ok()?;
            HfModelReference::parse(repository, Some(&revision)).ok()?.resolve(&revision).ok()?;
            Some((revision == main.trim(), entry.metadata().ok()?.modified().ok()?, revision))
        })
        .collect::<Vec<_>>();
    snapshots.sort();
    snapshots.into_iter().rev().find_map(|(_, _, revision)| {
        let root = folder.join("snapshots").join(&revision);
        let mut paths = Vec::new();
        list_files(&root, &mut paths);
        let artifacts = paths
            .into_iter()
            .filter_map(|path| {
                let filename = path.strip_prefix(&root).ok()?.to_str()?.to_owned();
                if !filename.to_ascii_lowercase().ends_with(".gguf") {
                    return None;
                }
                // The cache names a complete file by its SHA-256.
                let blob = std::fs::read_link(&path).ok()?;
                let sha256 = blob.file_name()?.to_str().filter(|name| {
                    name.len() == 64 && name.bytes().all(|byte| byte.is_ascii_hexdigit())
                })?;
                Some(HubGgufArtifact {
                    repository: repository.to_owned(),
                    revision: revision.clone(),
                    bytes: path.metadata().ok()?.len(),
                    sha256: sha256.to_owned(),
                    filename,
                    quant_hint: None,
                    role: String::new(),
                    selectable: false,
                    unavailable_reason: None,
                })
            })
            .collect::<Vec<_>>();
        if artifacts.is_empty() {
            return None;
        }
        hub_gguf_catalog(repository, &revision, false, artifacts).ok().filter(&offers)
    })
}

/// When Hugging Face last failed to answer. For a short while nothing asks it
/// again, so a start from the cache does not wait at every step.
static HUB_SILENT: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);

fn hub_answers() -> Result<(), DownloadError> {
    let silent = *HUB_SILENT.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if silent.is_some_and(|since| since.elapsed().as_secs() < 60) {
        return Err(download_failed("Hugging Face could not be reached"));
    }
    Ok(())
}

/// Ask Hugging Face for one small answer.
fn check_hub(repository: &str, seconds: u64) -> Result<(), DownloadError> {
    let mut request = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(seconds))
        .user_agent(concat!("hf2q/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(download_failed)?
        .get(format!("{CANONICAL_HF_ENDPOINT}/api/models/{repository}"));
    if let Some(token) = resolve_auth_token() {
        request = request.bearer_auth(token);
    }
    let failed = match request.send() {
        Ok(answer) if answer.status().is_server_error() || answer.status().as_u16() == 429 => {
            Some(format!("Hugging Face answered with HTTP {}", answer.status()))
        }
        Ok(_) => None,
        Err(error) => Some(format!("Hugging Face could not be reached: {error}")),
    };
    *HUB_SILENT.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) =
        failed.is_some().then(std::time::Instant::now);
    failed.map_or(Ok(()), |reason| Err(download_failed(reason)))
}

pub fn resolve_native_source_plan(
    reference: HfModelReference,
) -> Result<NativeSourcePlan, DownloadError> {
    resolve_native_source_plan_in(reference, &resolve_hf_cache_dir())
}

fn resolve_native_source_plan_in(
    reference: HfModelReference,
    cache_dir: &Path,
) -> Result<NativeSourcePlan, DownloadError> {
    if reference.filename().is_some() {
        return Err(DownloadError::FileReferenceUnsupported);
    }
    let api = build_hub_api(cache_dir, false)?;
    let (resolved, inventory) = resolve_with_api(&api, reference)?.into_download_parts();
    let repo = hub_model_repo(&api, resolved.repo_id());
    // Metadata is a bounded first stage: establish every exact extent and
    // admit the aggregate before the first cache write. Once staged it is
    // intentionally not counted again in the weight/output preflight; the
    // subsequent free-space measurement already reflects those bytes.
    let metadata_records =
        resolve_source_metadata_records(&api, &repo, &resolved, &inventory, cache_dir)?;
    let (total_metadata_bytes, _uncached_metadata_bytes) = checked_inventory_extents(
        metadata_records
            .iter()
            .map(|(_, record, cached)| (record.bytes, *cached)),
        "native source metadata",
    )?;
    admit_and_stage_native_metadata(
        resolved.repo_id(),
        cache_dir,
        &metadata_records,
        None,
        |records| stage_native_source_metadata(&repo, &resolved, records),
    )?;
    let config = inspect_repository_config(&api, &repo, &resolved, &inventory)?;
    let weight_records =
        resolve_source_weight_records(&api, &repo, &resolved, &inventory, cache_dir)?.ok_or_else(
            || DownloadError::InvalidRepositoryInventory {
                reason: "repository has no supported model.safetensors source inventory".into(),
            },
        )?;
    let (drafter_records, drafter_problem) =
        match drafter::records(&api, &repo, &resolved, &inventory, &config, &weight_records, cache_dir) {
            Ok(records) => (records, None),
            Err(error) => (Vec::new(), Some(error.to_string())),
        };
    let (total_weight_bytes, uncached_weight_bytes) = checked_inventory_extents(
        weight_records
            .iter()
            .map(|(_, record, cached)| (record.bytes, *cached)),
        "native source weights",
    )?;
    let requires_projector = config_requires_projector(&config);
    let output_upper_bound_bytes = native_output_upper_bound_bytes(total_weight_bytes, &config);
    Ok(NativeSourcePlan {
        repository: resolved.repo_id().to_owned(),
        revision: resolved.revision().to_owned(),
        total_weight_bytes,
        uncached_weight_bytes,
        total_metadata_bytes,
        uncached_metadata_bytes: 0,
        requires_projector,
        output_upper_bound_bytes,
        metadata_records: metadata_records
            .into_iter()
            .map(|(_, record, _)| record)
            .collect(),
        weight_records: weight_records
            .into_iter()
            .map(|(_, record, _)| record)
            .collect(),
        uncached_drafter_bytes: drafter_records
            .iter()
            .filter(|(.., cached)| !cached)
            .map(|(_, record, _)| record.bytes)
            .sum(),
        drafter_records: drafter_records
            .into_iter()
            .map(|(_, record, _)| record)
            .collect(),
        drafter_problem,
    })
}

fn resolve_source_metadata_records(
    api: &HubApi,
    repo: &HubRepo,
    resolved: &ResolvedHfModelReference,
    inventory: &BTreeSet<String>,
    cache_dir: &Path,
) -> Result<Vec<(String, ShardIntegrity, bool)>, DownloadError> {
    let filenames = initial_download_files(inventory)?;
    let mut records = Vec::with_capacity(filenames.len());
    for filename in filenames {
        let record = fetch_expected_file_metadata(api, repo, resolved, &filename)?;
        let cached = cached_hub_file_path(
            cache_dir,
            resolved.repo_id(),
            resolved.revision(),
            &filename,
            record.bytes,
        )
        .is_some();
        records.push((filename, record, cached));
    }
    Ok(records)
}

fn stage_native_source_metadata(
    repo: &HubRepo,
    resolved: &ResolvedHfModelReference,
    records: &[(String, ShardIntegrity, bool)],
) -> Result<(), DownloadError> {
    for (filename, record, _) in records {
        let path = download_file(
            repo,
            resolved.repo_id(),
            resolved.revision(),
            filename,
            None,
        )?;
        verify_shard(resolved.repo_id(), resolved.revision(), &path, record)?;
    }
    Ok(())
}

fn admit_and_stage_native_metadata(
    repository: &str,
    cache_dir: &Path,
    records: &[(String, ShardIntegrity, bool)],
    available_bytes_override: Option<u64>,
    stage: impl FnOnce(&[(String, ShardIntegrity, bool)]) -> Result<(), DownloadError>,
) -> Result<(), DownloadError> {
    let (_, uncached) = checked_inventory_extents(
        records
            .iter()
            .map(|(_, record, cached)| (record.bytes, *cached)),
        "native source metadata",
    )?;
    if uncached > 0 {
        check_exact_disk_preflight(
            format!("native source metadata for {repository}"),
            cache_dir,
            uncached,
            available_bytes_override,
        )?;
    }
    stage(records)
}

fn checked_inventory_extents(
    files: impl IntoIterator<Item = (u64, bool)>,
    label: &str,
) -> Result<(u64, u64), DownloadError> {
    let mut total = 0_u64;
    let mut uncached = 0_u64;
    for (bytes, cached) in files {
        total =
            total
                .checked_add(bytes)
                .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
                    reason: format!("{label} byte total overflowed u64"),
                })?;
        if !cached {
            uncached = uncached.checked_add(bytes).ok_or_else(|| {
                DownloadError::InvalidRepositoryInventory {
                    reason: format!("uncached {label} byte total overflowed u64"),
                }
            })?;
        }
    }
    Ok((total, uncached))
}

fn resolve_source_weight_records(
    api: &HubApi,
    repo: &HubRepo,
    resolved: &ResolvedHfModelReference,
    inventory: &BTreeSet<String>,
    cache_dir: &Path,
) -> Result<Option<Vec<(String, ShardIntegrity, bool)>>, DownloadError> {
    const INDEX: &str = "model.safetensors.index.json";
    const SINGLE: &str = "model.safetensors";

    let required = if inventory.contains(INDEX) {
        let record = fetch_expected_file_metadata(api, repo, resolved, INDEX)?;
        let path = download_file(repo, resolved.repo_id(), resolved.revision(), INDEX, None)?;
        verify_shard(resolved.repo_id(), resolved.revision(), &path, &record)?;
        let bytes = fs::read(&path)?;
        crate::input::integrity::required_weight_shards_from_bytes(&bytes, &path).map_err(
            |error| DownloadError::InvalidRepositoryInventory {
                reason: error.to_string(),
            },
        )?
    } else if inventory.contains(SINGLE) {
        vec![SINGLE.to_owned()]
    } else {
        return Ok(None);
    };

    let mut records = Vec::new();
    for filename in required {
        if !inventory.contains(&filename) {
            return Err(DownloadError::InvalidRepositoryInventory {
                reason: format!(
                    "safetensors index references `{filename}` outside the exact repository inventory"
                ),
            });
        }
        records.push(weight_record(api, repo, resolved, filename, cache_dir)?);
    }
    Ok((!records.is_empty()).then_some(records))
}

/// What the Hub says about one file, and whether it is already in the cache.
fn weight_record(
    api: &HubApi,
    repo: &HubRepo,
    resolved: &ResolvedHfModelReference,
    filename: String,
    cache_dir: &Path,
) -> Result<(String, ShardIntegrity, bool), DownloadError> {
    let record = fetch_expected_file_metadata(api, repo, resolved, &filename)?;
    let cached = cached_hub_file_path(
        cache_dir,
        resolved.repo_id(),
        resolved.revision(),
        &filename,
        record.bytes,
    )
    .is_some();
    Ok((filename, record, cached))
}

fn inspect_repository_config(
    api: &HubApi,
    repo: &HubRepo,
    resolved: &ResolvedHfModelReference,
    inventory: &BTreeSet<String>,
) -> Result<serde_json::Value, DownloadError> {
    const CONFIG: &str = "config.json";
    inspect_repository_config_with(inventory.contains(CONFIG), || {
        let record = fetch_expected_file_metadata(api, repo, resolved, CONFIG)?;
        let path = download_file(repo, resolved.repo_id(), resolved.revision(), CONFIG, None)?;
        verify_shard(resolved.repo_id(), resolved.revision(), &path, &record)?;
        let bytes = fs::read(&path)?;
        serde_json::from_slice(&bytes).map_err(|error| DownloadError::InvalidRepositoryInventory {
            reason: format!("exact config.json is invalid JSON: {error}"),
        })
    })
}

fn inspect_repository_config_with(
    config_present: bool,
    inspect: impl FnOnce() -> Result<serde_json::Value, DownloadError>,
) -> Result<serde_json::Value, DownloadError> {
    if !config_present {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: "native source repository has no exact config.json metadata".into(),
        });
    }
    inspect()
}

fn resolve_repository_projector_requirement_best_effort(
    api: &HubApi,
    repo: &HubRepo,
    resolved: &ResolvedHfModelReference,
    inventory: &BTreeSet<String>,
) -> bool {
    if !inventory.contains("config.json") {
        return false;
    }
    match inspect_repository_config(api, repo, resolved, inventory) {
        Ok(config) => config_requires_projector(&config),
        Err(error) => {
            tracing::warn!(
                repository = %resolved.repo_id(),
                revision = %resolved.revision(),
                error = %error,
                "could not inspect bounded exact-revision multimodal repository metadata"
            );
            false
        }
    }
}

fn config_requires_projector(config: &serde_json::Value) -> bool {
    config
        .get("vision_config")
        .is_some_and(serde_json::Value::is_object)
}

pub(crate) fn native_output_upper_bound_bytes(
    source_weight_bytes: u64,
    config: &serde_json::Value,
) -> u64 {
    // The converter's largest wire type is F32. Ordinary sources use at
    // least two bytes per element; FP8 uses one; MXFP4 packs two elements per
    // byte. Unknown quantized source encodings take the MXFP4 worst case.
    let quantization = config.get("quantization_config");
    let method = quantization
        .and_then(|value| {
            value
                .get("quant_method")
                .or_else(|| value.get("quant_type"))
        })
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let expansion = if quantization.is_none() {
        2_u64
    } else if method.contains("mxfp4") || method.contains("fp4") {
        8
    } else if method.contains("fp8") || method.contains("float8") {
        4
    } else {
        8
    };
    // Tokenizer/metadata inputs are independently capped (512 MiB tokenizer,
    // 16 MiB per small metadata file). Two GiB covers their GGUF encoding,
    // tensor table, synthesized tensors, and alignment without relying on a
    // quant-ratio estimate.
    const NON_WEIGHT_ALLOWANCE: u64 = 2 * 1024 * 1024 * 1024;
    source_weight_bytes
        .saturating_mul(expansion)
        .saturating_add(NON_WEIGHT_ALLOWANCE)
}

/// Authenticate and parse only the selected GGUF's bounded header prefix
/// before transferring its tensor payload. The Hugging Face redirect is
/// bound to the exact catalog commit, LFS digest, and total bytes; bearer
/// credentials are never forwarded to the signed cross-origin CDN URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubGgufHeaderCompatibility {
    pub architecture: String,
    pub requires_projector: bool,
    pub quant: crate::serve::quant_select::QuantType,
    /// Most weights take 16 or 32 bits each.
    pub full_precision: bool,
    /// What a set keeps in memory, if that was worked out.
    pub resident_bytes: Option<u64>,
}

/// Whether `general.file_type` names F32, F16 or BF16.
fn is_full_precision(file_type: Option<u32>) -> bool {
    matches!(file_type, Some(0 | 1 | 32))
}

pub fn validate_hub_gguf_header_compatibility(
    artifact: &HubGgufArtifact,
) -> Result<HubGgufHeaderCompatibility, DownloadError> {
    const INITIAL_PREFIX_BYTES: u64 = 1024 * 1024;
    const MAX_PREFIX_BYTES: u64 = 64 * 1024 * 1024;
    let mut prefix = Vec::new();
    let mut fetched = 0_u64;
    let mut target = INITIAL_PREFIX_BYTES.min(artifact.bytes);
    let mut last_parse_error = None;

    while fetched < artifact.bytes && fetched < MAX_PREFIX_BYTES {
        let end = target.min(artifact.bytes).saturating_sub(1);
        let bytes = fetch_authenticated_hub_range(artifact, fetched, end)?;
        prefix.extend_from_slice(&bytes);
        fetched = end.saturating_add(1);

        match gguf_probe::parse_bounded_header(&prefix, artifact.bytes) {
            Ok(header) => {
                validate_probed_gguf_header(&header, artifact)?;
                let resident_bytes = validate_runtime_hosted_file(&prefix, artifact.bytes, Some(artifact))?;
                return Ok(HubGgufHeaderCompatibility {
                    architecture: header.architecture,
                    requires_projector: header.requires_projector,
                    quant: crate::serve::quant_select::QuantType::from_gguf_file_type(header.file_type.unwrap_or(1024))
                        .unwrap_or(crate::serve::quant_select::QuantType::OTHER),
                    full_precision: is_full_precision(header.file_type),
                    resident_bytes,
                });
            }
            Err(error) => last_parse_error = Some(error),
        }
        if fetched >= MAX_PREFIX_BYTES || fetched >= artifact.bytes {
            break;
        }
        target = target
            .saturating_mul(2)
            .min(MAX_PREFIX_BYTES)
            .min(artifact.bytes);
    }
    Err(DownloadError::IncompatibleHostedGguf {
        reason: format!(
            "selected GGUF `{}` header did not parse within the {} MiB authenticated preflight cap: {}",
            artifact.filename,
            MAX_PREFIX_BYTES / (1024 * 1024),
            last_parse_error.unwrap_or_else(|| "no header bytes returned".into())
        ),
    })
}

/// Apply the hosted GGUF admission contract to exact-size bytes the operator
/// already owns. This is a bounded structural/runtime check, not an immutable
/// payload proof: callers that publish or copy the bytes must separately bind
/// the complete SHA-256. No Hub range request is performed here.
pub fn validate_local_hub_gguf_compatibility(
    path: &Path,
    artifact: &HubGgufArtifact,
) -> Result<HubGgufHeaderCompatibility, DownloadError> {
    let retained = crate::core::bounded_file::StableRegularFile::open_exact(path, artifact.bytes)
        .map_err(download_failed)?
        .ok_or_else(|| DownloadError::IncompatibleHostedGguf {
            reason: "owned GGUF changed or is not an exact-size regular file".to_owned(),
        })?;
    validate_retained_local_hub_gguf_compatibility(&retained, artifact)
}

pub(crate) fn validate_retained_local_hub_gguf_compatibility(
    retained: &crate::core::bounded_file::StableRegularFile,
    artifact: &HubGgufArtifact,
) -> Result<HubGgufHeaderCompatibility, DownloadError> {
    use std::io::Read;

    const MAX_PREFIX_BYTES: u64 = 64 * 1024 * 1024;
    let mut prefix = Vec::new();
    retained
        .try_clone()
        .map_err(download_failed)?
        .take(MAX_PREFIX_BYTES.min(artifact.bytes))
        .read_to_end(&mut prefix)
        .map_err(download_failed)?;
    let header = gguf_probe::parse_bounded_header(&prefix, artifact.bytes).map_err(|reason| {
        DownloadError::IncompatibleHostedGguf {
            reason: format!(
                "owned GGUF `{}` header did not parse within the {} MiB local preflight cap: {reason}",
                artifact.filename,
                MAX_PREFIX_BYTES / (1024 * 1024)
            ),
        }
    })?;
    validate_probed_gguf_header(&header, artifact)?;
    let gguf =
        mlx_native::gguf::GgufFile::from_file(retained.try_clone().map_err(download_failed)?)
            .map_err(anyhow::Error::from)
            .and_then(|gguf| match retained.canonical_path_for_identity()? {
                Some(path) => crate::inference::gguf_storage::join_local_engram(gguf, &path),
                None => Ok(gguf),
            })
            .and_then(|gguf| Ok(crate::inference::gguf_storage::prepare(gguf)?))
            .map_err(|error| DownloadError::IncompatibleHostedGguf {
                reason: format!("owned GGUF does not parse with the runtime reader: {error}"),
            })?;
    crate::inference::gguf_contract::validate_hosted(&gguf)
        .map_err(|error| DownloadError::IncompatibleHostedGguf { reason: format!("{error:#}") })?;
    if !retained.is_stable().map_err(download_failed)? {
        return Err(DownloadError::IncompatibleHostedGguf {
            reason: "owned GGUF changed during local admission".to_owned(),
        });
    }
    Ok(HubGgufHeaderCompatibility {
        architecture: header.architecture,
        requires_projector: header.requires_projector,
        quant: crate::serve::quant_select::QuantType::from_gguf_file_type(header.file_type.unwrap_or(1024))
            .unwrap_or(crate::serve::quant_select::QuantType::OTHER),
        full_precision: is_full_precision(header.file_type),
        resident_bytes: None,
    })
}

fn fetch_authenticated_hub_range(
    artifact: &HubGgufArtifact,
    start: u64,
    end: u64,
) -> Result<Vec<u8>, DownloadError> {
    // From the cache if the file is there.
    gguf_set::admission::fetch(
        &AuthenticatedHubFile {
            repository: &artifact.repository,
            revision: &artifact.revision,
            filename: &artifact.filename,
            bytes: artifact.bytes,
            sha256: &artifact.sha256,
            kind: "GGUF",
        },
        start,
        end + 1,
    )
    .map_err(|error| error.downcast().unwrap_or_else(download_failed))
}

struct AuthenticatedHubFile<'a> {
    repository: &'a str,
    revision: &'a str,
    filename: &'a str,
    bytes: u64,
    sha256: &'a str,
    kind: &'static str,
}

/// Address of one file at one revision, with every path part escaped.
fn resolve_url(
    repository: &str,
    revision: &str,
    filename: &str,
) -> Result<reqwest::Url, DownloadError> {
    let mut url = reqwest::Url::parse(CANONICAL_HF_ENDPOINT).map_err(download_failed)?;
    url.path_segments_mut()
        .map_err(|_| DownloadError::DownloadFailed {
            reason: "canonical Hugging Face endpoint cannot accept path segments".into(),
        })?
        .pop_if_empty()
        .extend(repository.split('/'))
        .push("resolve")
        .push(revision)
        .extend(filename.split('/'));
    Ok(url)
}

/// Whether a resolved file belongs to the cached repository: it lies in the
/// repository's folder, which may be a link to another drive, or in the
/// `blobs` folder beside it that newer `hf` versions share between
/// repositories. `repository_cache` is the path inside the cache.
pub(crate) fn in_hub_cache(repository_cache: &Path, blob: &Path) -> bool {
    [repository_cache.to_path_buf(), repository_cache.with_file_name("blobs")]
        .iter()
        .any(|root| root.canonicalize().is_ok_and(|root| blob.starts_with(root)))
}

/// Refuse a cache snapshot with a link that leads out of the cache. Any other
/// directory is the user's own, and may link wherever they like.
pub(crate) fn check_snapshot_links(directory: &Path) -> std::io::Result<()> {
    let named = std::path::absolute(directory)?;
    let resolved = directory.canonicalize()?;
    let repository = [&named, &resolved].into_iter().find_map(|directory| {
        directory
            .ancestors()
            .find(|path| {
                path.file_name().is_some_and(|name| name.to_string_lossy().starts_with("models--"))
            })
            .filter(|path| directory.starts_with(path.join("snapshots")))
    });
    let Some(repository) = repository else {
        return Ok(());
    };
    let mut pending = vec![resolved.clone()];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                pending.push(entry.path());
            } else if entry.path().canonicalize().is_ok_and(|file| !in_hub_cache(repository, &file)) {
                return Err(std::io::Error::other(format!(
                    "{} links to a file outside the Hugging Face cache",
                    entry.path().display()
                )));
            }
        }
    }
    Ok(())
}

/// Whether `blob` is the file this repository's cache holds under `sha256`.
fn is_hub_blob(cache_dir: &Path, repository: &str, sha256: &str, blob: &Path) -> bool {
    let repository_cache = cache_dir.join(hub_model_cache_folder(repository));
    in_hub_cache(&repository_cache, blob)
        && repository_cache.join("blobs").join(sha256).canonicalize().is_ok_and(|entry| entry == blob)
}

/// The file of this machine's Hub cache behind `path`, when its bytes are not
/// the ones that its name promises.
pub(crate) fn corrupt_blob(path: &Path, actual: &str) -> Option<PathBuf> {
    let blob = path.canonicalize().ok()?;
    let cache = resolve_hf_cache_dir().canonicalize().ok()?;
    let name = blob.file_name()?.to_str()?;
    let hub_blob = blob.starts_with(cache)
        && blob.parent()?.file_name()? == "blobs"
        && name.len() == 64
        && name.bytes().all(|byte| byte.is_ascii_hexdigit());
    (hub_blob && !name.eq_ignore_ascii_case(actual)).then_some(blob)
}

/// Part of a download: remove a damaged Hub cache file, so that the next start
/// downloads it again. Any other file is left alone.
fn discard_corrupt_blob(path: &Path, actual: &str) -> bool {
    let Some(blob) = corrupt_blob(path, actual) else {
        return false;
    };
    if std::fs::remove_file(&blob).is_err() {
        return false;
    }
    if path.is_symlink() {
        let _ = std::fs::remove_file(path);
    }
    true
}

fn fetch_authenticated_file_range(
    artifact: &AuthenticatedHubFile<'_>,
    start: u64,
    end: u64,
) -> Result<Vec<u8>, DownloadError> {
    use reqwest::header::{AUTHORIZATION, CONTENT_RANGE, LOCATION, RANGE};
    use std::io::Read;
    use std::time::Duration;

    hub_answers()?;
    let url = resolve_url(artifact.repository, &artifact.revision, &artifact.filename)?;
    let client = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(60))
        .user_agent(concat!("hf2q/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(download_failed)?;
    let range = format!("bytes={start}-{end}");
    let mut request = client.get(url).header(RANGE, &range);
    if let Some(token) = resolve_auth_token() {
        request = request.header(AUTHORIZATION, format!("Bearer {token}"));
    }
    let response = request.send().map_err(download_failed)?;
    let status = response.status();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        return Err(DownloadError::AuthError {
            repo: artifact.repository.to_owned(),
        });
    }
    if status == reqwest::StatusCode::NOT_FOUND {
        return Err(DownloadError::RepoNotFound {
            repo: artifact.repository.to_owned(),
        });
    }
    validate_authenticated_range_identity(response.headers(), artifact)?;

    let response = if status.is_redirection() {
        let location = response
            .headers()
            .get(LOCATION)
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
                reason: format!(
                    "exact {} range response omitted its signed redirect",
                    artifact.kind
                ),
            })?;
        let signed = reqwest::Url::parse(location).map_err(|error| {
            DownloadError::InvalidRepositoryInventory {
                reason: format!("exact {} range redirect is invalid: {error}", artifact.kind),
            }
        })?;
        let host = signed.host_str().unwrap_or_default();
        let trusted_hf_delivery_host = host == "huggingface.co"
            || host.ends_with(".huggingface.co")
            || host == "hf.co"
            || host.ends_with(".hf.co");
        if signed.scheme() != "https"
            || !trusted_hf_delivery_host
            || !signed.username().is_empty()
            || signed.password().is_some()
            || signed.fragment().is_some()
        {
            return Err(DownloadError::InvalidRepositoryInventory {
                reason: format!(
                    "exact {} range redirect is not a credential-free trusted Hugging Face HTTPS URL",
                    artifact.kind
                ),
            });
        }
        // Deliberately build a fresh request without Authorization. The
        // signed CDN URL is already capability-bearing and cross-origin.
        client
            .get(signed)
            .header(RANGE, &range)
            .send()
            .map_err(download_failed)?
    } else {
        response
    };
    if response.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "exact {} range returned HTTP {}, expected 206 Partial Content",
                artifact.kind,
                response.status()
            ),
        });
    }
    let expected_len = end
        .checked_sub(start)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
            reason: format!("{} range length overflow", artifact.kind),
        })?;
    let expected_content_range = format!("bytes {start}-{end}/{}", artifact.bytes);
    if response
        .headers()
        .get(CONTENT_RANGE)
        .and_then(|value| value.to_str().ok())
        != Some(expected_content_range.as_str())
    {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "exact {} range response did not bind `{expected_content_range}`",
                artifact.kind
            ),
        });
    }
    let mut bytes = Vec::with_capacity(expected_len as usize);
    response
        .take(expected_len.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(download_failed)?;
    if bytes.len() as u64 != expected_len {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "exact {} range returned {} bytes, expected {expected_len}",
                artifact.kind,
                bytes.len()
            ),
        });
    }
    Ok(bytes)
}

fn validate_authenticated_range_identity(
    headers: &reqwest::header::HeaderMap,
    artifact: &AuthenticatedHubFile<'_>,
) -> Result<(), DownloadError> {
    let text = |name: &'static str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
                reason: format!("exact {} range response omitted `{name}`", artifact.kind),
            })
    };
    let commit = text("x-repo-commit")?;
    let bytes = text("x-linked-size")?.parse::<u64>().map_err(|_| {
        DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "exact {} range response has invalid x-linked-size",
                artifact.kind
            ),
        }
    })?;
    let etag = text("x-linked-etag")?
        .trim()
        .trim_start_matches("W/")
        .trim_matches('"');
    if !commit.eq_ignore_ascii_case(&artifact.revision)
        || bytes != artifact.bytes
        || !etag.eq_ignore_ascii_case(&artifact.sha256)
    {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "exact {} range identity changed (commit={commit}, bytes={bytes}, sha256={etag})",
                artifact.kind
            ),
        });
    }
    Ok(())
}

fn validate_probed_gguf_header(
    header: &gguf_probe::ProbedGgufHeader,
    artifact: &HubGgufArtifact,
) -> Result<(), DownloadError> {
    let arch = header.architecture.as_str();
    if crate::inference::gguf_contract::runtime_contract(arch)
        .is_none()
    {
        return Err(DownloadError::IncompatibleHostedGguf {
            reason: format!(
                "selected GGUF `{}` is a {arch:?} model, which this build cannot run",
                artifact.filename
            ),
        });
    }
    // general.file_type is a label. Never compare it with a filename.
    if header.tensor_count == 0 || header.tensor_data_offset >= artifact.bytes {
        return Err(DownloadError::IncompatibleHostedGguf {
            reason: format!(
                "selected GGUF `{}` has no bounded tensor payload",
                artifact.filename
            ),
        });
    }
    Ok(())
}

/// The repository of `source` may publish a separate table.
fn validate_runtime_hosted_file(
    prefix: &[u8],
    logical_bytes: u64,
    source: Option<&HubGgufArtifact>,
) -> Result<Option<u64>, DownloadError> {
    use std::io::Write;
    let mut file = tempfile::tempfile().map_err(download_failed)?;
    file.write_all(prefix).map_err(download_failed)?;
    // The reader checks extents, and tells type 43 layouts apart, by length.
    file.set_len(logical_bytes).map_err(download_failed)?;
    let unreadable = |error: String| DownloadError::IncompatibleHostedGguf {
        reason: format!("bounded GGUF prefix does not parse with runtime reader: {error}"),
    };
    let gguf = mlx_native::gguf::GgufFile::from_file(file)
        .map_err(|error| unreadable(error.to_string()))?;
    let directory = tempfile::tempdir().map_err(download_failed)?;
    let gguf = match source {
        Some(file) => {
            let missing = missing_bytes(&resolve_hf_cache_dir(), file);
            gguf_set::admission::join_hosted_engram(
                gguf, &file.repository, &file.revision, &file.filename, missing, directory.path(),
            )
                .map_err(|error| unreadable(format!("{error:#}")))?.0
        }
        None => crate::inference::gguf_storage::prepare(gguf)
            .map_err(|error| unreadable(error.to_string()))?,
    };
    crate::inference::gguf_contract::validate_hosted(&gguf)
        .map_err(|error| DownloadError::IncompatibleHostedGguf { reason: format!("{error:#}") })?;
    Ok(crate::inference::gguf_storage::body_bytes(&gguf).ok())
}

fn download_failed(error: impl std::fmt::Display) -> DownloadError {
    DownloadError::DownloadFailed {
        reason: error.to_string(),
    }
}

/// Download and authenticate exactly one artifact previously returned by
/// [`resolve_hub_gguf_catalog`]. No source weights or sibling GGUFs are read.
pub fn download_hub_gguf(artifact: &HubGgufArtifact) -> Result<PathBuf, DownloadError> {
    if !artifact.selectable || artifact.role != "text_model" {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!("GGUF artifact `{}` is not selectable", artifact.filename),
        });
    }
    // Explicit file retrieval bypasses the managed resolver; it still must
    // not let an unbound monolith impersonate a locked split architecture.
    validate_repo_filename(&artifact.filename)?;
    if !hosted_gguf_identity_valid_for_role(artifact, "text_model") {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: "hosted GGUF identity is incomplete or malformed".to_owned(),
        });
    }
    HfModelReference::parse(&artifact.repository, Some(&artifact.revision))?
        .resolve(&artifact.revision)?;
    let prefix = gguf_set::admission::check_single(&AuthenticatedHubFile {
        repository: &artifact.repository,
        revision: &artifact.revision,
        filename: &artifact.filename,
        bytes: artifact.bytes,
        sha256: &artifact.sha256,
        kind: "GGUF",
    })?;
    let table = hosted_table(artifact)?;
    if let Some(table) = &table {
        gguf_set::name_table(&artifact.repository, &artifact.revision, table);
    }
    let bar = ProgressReporter::new().bytes_bar(artifact.bytes, "Downloading hosted GGUF");
    let download = download_hub_artifact(artifact, "text_model", &mut |update| {
        bar.set_position(update.completed_bytes);
    })?;
    prefix.verify(&download.retained).map_err(download_failed)?;
    if let Some(table) = &table {
        gguf_set::download_table(&artifact.repository, &artifact.revision, table, &mut |_| {})
            .map_err(download_failed)?;
    }
    Ok(download.snapshot_path)
}

/// Foreground-safe progress from one hosted Hub payload transfer.
///
/// `completed_bytes` are bytes hf-hub reports as written. Rate, ETA, and the
/// buffering/stalled state come from hf2q's [`TransferEstimator`], not from
/// Xet's raw 10-second completion rate (issue #249).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HubTransferProgress {
    pub completed_bytes: u64,
    pub total_bytes: u64,
    pub elapsed_ms: u64,
    pub complete: bool,
    pub(crate) estimate: TransferEstimate,
}

/// Download a hosted text artifact while keeping terminal ownership with the
/// caller. The native Xet handler writes only output-agnostic atomics; this
/// synchronous foreground loop coalesces those updates before invoking the
/// caller's potentially stateful startup renderer or IPC publisher.
pub(crate) fn download_hub_gguf_with_progress(
    artifact: &HubGgufArtifact,
    progress: &mut dyn FnMut(HubTransferProgress),
) -> Result<DownloadedHubArtifact, DownloadError> {
    if !artifact.selectable || artifact.role != "text_model" {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!("GGUF artifact `{}` is not selectable", artifact.filename),
        });
    }
    let table = hosted_table(artifact)?;
    if let Some(table) = &table {
        gguf_set::name_table(&artifact.repository, &artifact.revision, table);
    }
    let model = download_hub_artifact(artifact, "text_model", progress)?;
    if let Some(table) = &table {
        gguf_set::download_table(&artifact.repository, &artifact.revision, table, progress)
            .map_err(download_failed)?;
    }
    Ok(model)
}

/// What transfers of these files, given by name, bytes and SHA-256, still have
/// to add to the disk.
fn missing_files<'a>(
    repository: &str, revision: &str, files: impl IntoIterator<Item = (&'a str, u64, &'a str)>,
) -> u64 {
    let cache_dir = resolve_hf_cache_dir();
    files.into_iter()
        .filter(|(name, ..)| cached_pinned_file(repository, revision, name).is_none())
        .map(|(filename, bytes, sha256)| {
            bytes - resume::Partial { cache_dir: &cache_dir, repository, revision, filename, bytes, sha256 }.written()
        })
        .sum()
}

/// The Engram table this file needs from its repository, with room for both.
fn hosted_table(artifact: &HubGgufArtifact) -> Result<Option<gguf_set::SetMember>, DownloadError> {
    let table = gguf_set::admission::single_table(&AuthenticatedHubFile {
        repository: &artifact.repository,
        revision: &artifact.revision,
        filename: &artifact.filename,
        bytes: artifact.bytes,
        sha256: &artifact.sha256,
        kind: "GGUF",
    })
    .map_err(download_failed)?;
    if let Some(table) = &table {
        let cache_dir = resolve_hf_cache_dir();
        let needed = missing_bytes(&cache_dir, artifact)
            + missing_files(&artifact.repository, &artifact.revision, [table.parts()]);
        check_artifact_disk_preflight(&artifact.repository, &cache_dir, needed)?;
    }
    Ok(table)
}

pub(crate) fn download_hub_companion_with_progress(
    artifact: &HubGgufArtifact,
    progress: &mut dyn FnMut(HubTransferProgress),
) -> Result<DownloadedHubArtifact, DownloadError> {
    if artifact.role != "companion" || artifact.selectable {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "GGUF artifact `{}` is not a projector companion",
                artifact.filename
            ),
        });
    }
    download_hub_artifact(artifact, "companion", progress)
}

pub(crate) struct DownloadedHubArtifact {
    pub(crate) snapshot_path: PathBuf,
    pub(crate) blob_path: PathBuf,
    pub(crate) retained: crate::core::bounded_file::StableRegularFile,
}

fn download_hub_artifact(
    artifact: &HubGgufArtifact,
    expected_role: &str,
    progress: &mut dyn FnMut(HubTransferProgress),
) -> Result<DownloadedHubArtifact, DownloadError> {
    validate_repo_filename(&artifact.filename)?;
    if !hosted_gguf_identity_valid_for_role(artifact, expected_role) {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: "hosted GGUF identity is incomplete or malformed".to_owned(),
        });
    }
    let cache_dir = resolve_hf_cache_dir();
    let api = build_hub_api(&cache_dir, true)?;
    let repo = hub_model_repo(&api, &artifact.repository);
    let resolved = HfModelReference::parse(&artifact.repository, Some(&artifact.revision))?
        .resolve(&artifact.revision)?;
    let record = fetch_expected_file_metadata(&api, &repo, &resolved, &artifact.filename)?;
    if record.bytes != artifact.bytes || record.sha256.as_deref() != Some(artifact.sha256.as_str())
    {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "GGUF artifact `{}` changed after catalog resolution",
                artifact.filename
            ),
        });
    }
    let path = match cached_hub_artifact_path_in(&cache_dir, artifact) {
        Some(path) => path,
        // Resumes from the bytes on disk, and one dead connection does not hold
        // up the rest. It also checks the space.
        None => download_pinned_file_with_progress(
            &artifact.repository,
            &artifact.revision,
            &artifact.filename,
            Some(artifact.bytes),
            Some(&artifact.sha256),
            progress,
        )?,
    };
    authenticate_hub_artifact(&cache_dir, artifact, &path, &record).map_err(|error| match error {
        // Gone from the cache, or the next try would find it again.
        DownloadError::Integrity(IntegrityError::ShardMismatch { actual, .. })
            if discard_corrupt_blob(&path, &actual) =>
        {
            DownloadError::DownloadFailed {
                reason: format!(
                    "`{}` does not match the Hub's checksum; the damaged copy was removed from the cache, start again to download it",
                    artifact.filename
                ),
            }
        }
        error => error,
    })
}

fn authenticate_hub_artifact(
    cache_dir: &Path,
    artifact: &HubGgufArtifact,
    snapshot_path: &Path,
    record: &ShardIntegrity,
) -> Result<DownloadedHubArtifact, DownloadError> {
    let mut retained = crate::core::bounded_file::StableRegularFile::open_operator_path_exact(
        snapshot_path,
        record.bytes,
    )
    .map_err(download_failed)?
    .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
        reason: format!(
            "downloaded hosted artifact `{}` is not a stable exact-size cache file",
            artifact.filename
        ),
    })?;
    let blob_path = retained
        .canonical_path_for_identity()
        .map_err(download_failed)?
        .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "downloaded hosted artifact `{}` has no stable cache blob identity",
                artifact.filename
            ),
        })?;
    if !is_hub_blob(cache_dir, &artifact.repository, &artifact.sha256, &blob_path) {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "downloaded hosted artifact `{}` resolved outside its authenticated repository blob store",
                artifact.filename
            ),
        });
    }
    let actual_sha256 = retained.sha256().map_err(download_failed)?.ok_or_else(|| {
        DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "downloaded hosted artifact `{}` changed during digest verification",
                artifact.filename
            ),
        }
    })?;
    if !actual_sha256.eq_ignore_ascii_case(&artifact.sha256) {
        return Err(DownloadError::Integrity(IntegrityError::ShardMismatch {
            repo: artifact.repository.clone(),
            revision: artifact.revision.clone(),
            filename: artifact.filename.clone(),
            expected: artifact.sha256.clone(),
            actual: actual_sha256,
            local_path: snapshot_path.display().to_string(),
        }));
    }
    if !retained.is_stable().map_err(download_failed)? {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "downloaded hosted artifact `{}` changed after digest verification",
                artifact.filename
            ),
        });
    }
    Ok(DownloadedHubArtifact {
        snapshot_path: snapshot_path.to_path_buf(),
        blob_path,
        retained,
    })
}

/// Foreground coalescer: turns observer snapshots into smoothed progress.
///
/// It republishes at least once per second even when hf-hub sends nothing,
/// so idle/stalled timers and the host-network activity indicator stay live.
struct HubTransferPublisher {
    started: Instant,
    last_sequence: u64,
    last_published: Option<Instant>,
    estimator: TransferEstimator,
    host_network: Option<HostNetworkCounter>,
    host_sampled: Option<(Instant, Option<u64>)>,
}

impl HubTransferPublisher {
    const REPUBLISH_INTERVAL: Duration = Duration::from_secs(1);
    const HOST_SAMPLE_INTERVAL: Duration = Duration::from_secs(1);

    fn new(started: Instant) -> Self {
        Self {
            started,
            last_sequence: 0,
            last_published: None,
            estimator: TransferEstimator::new(),
            host_network: None,
            host_sampled: None,
        }
    }

    fn host_received_total(&mut self, now: Instant) -> Option<u64> {
        if let Some((at, total)) = self.host_sampled {
            if now.duration_since(at) < Self::HOST_SAMPLE_INTERVAL {
                return total;
            }
        }
        let total = self
            .host_network
            .get_or_insert_with(HostNetworkCounter::new)
            .total_received();
        self.host_sampled = Some((now, total));
        total
    }

    fn poll(
        &mut self,
        observer: &HubDownloadObserver,
        progress: &mut dyn FnMut(HubTransferProgress),
    ) {
        let snapshot = observer.snapshot();
        if snapshot.sequence == 0 || snapshot.total_bytes == 0 {
            return;
        }
        let now = Instant::now();
        let changed = snapshot.sequence != self.last_sequence;
        let republish_due = self
            .last_published
            .is_none_or(|at| now.duration_since(at) >= Self::REPUBLISH_INTERVAL);
        let host_total = self.host_received_total(now);
        let elapsed = now.duration_since(self.started);
        let estimate = self.estimator.observe(
            elapsed,
            snapshot.completed_bytes,
            snapshot.total_bytes,
            host_total,
        );
        if !changed && !republish_due && !snapshot.complete {
            return;
        }
        self.last_sequence = snapshot.sequence;
        self.last_published = Some(now);
        progress(hub_transfer_progress(snapshot, elapsed, estimate));
    }
}

fn hub_transfer_progress(
    snapshot: HubDownloadSnapshot,
    elapsed: Duration,
    estimate: TransferEstimate,
) -> HubTransferProgress {
    HubTransferProgress {
        completed_bytes: snapshot.completed_bytes.min(snapshot.total_bytes),
        total_bytes: snapshot.total_bytes,
        elapsed_ms: elapsed.as_millis().min(u128::from(u64::MAX)) as u64,
        complete: snapshot.complete,
        estimate,
    }
}

/// Return exact-revision Hub-cache bytes for a catalog-bound GGUF without
/// performing metadata or payload I/O. Size is checked here. Serve/chat may
/// admit the retained file structurally in place; publication and copying
/// still require callers to bind the complete digest.
pub(crate) fn cached_hub_gguf_path(artifact: &HubGgufArtifact) -> Option<PathBuf> {
    cached_hub_artifact_path_in(&resolve_hf_cache_dir(), artifact)
}

/// Retain a managed final-leaf link only when it still targets the active
/// standard Hub cache's exact repository blob and exact-revision snapshot.
/// This is a cheap repeat-start check: the blob name is the authenticated LFS
/// SHA-256 already recorded in the regular managed sidecar, so no model-sized
/// rehash is needed after first publication.
pub(crate) fn retain_managed_hub_cache_link(
    path: &Path,
    repository: &str,
    revision: &str,
    hub_filename: &str,
    bytes: u64,
    sha256: &str,
) -> Result<Option<crate::core::bounded_file::StableRegularFile>, DownloadError> {
    retain_managed_hub_cache_link_in(
        &resolve_hf_cache_dir(),
        path,
        repository,
        revision,
        hub_filename,
        bytes,
        sha256,
    )
}

pub(crate) fn retain_managed_hub_cache_link_in(
    cache_dir: &Path,
    path: &Path,
    repository: &str,
    revision: &str,
    hub_filename: &str,
    bytes: u64,
    sha256: &str,
) -> Result<Option<crate::core::bounded_file::StableRegularFile>, DownloadError> {
    validate_repo_filename(hub_filename)?;
    if revision.len() != 40
        || !revision.bytes().all(|byte| byte.is_ascii_hexdigit())
        || sha256.len() != 64
        || !sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: "managed Hub cache link has malformed immutable identity".into(),
        });
    }
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {}
        Ok(_) => return Ok(None),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    }
    let Some(retained) =
        crate::core::bounded_file::StableRegularFile::open_operator_path_exact(path, bytes)
            .map_err(download_failed)?
    else {
        return Ok(None);
    };
    let Some(blob_path) = retained
        .canonical_path_for_identity()
        .map_err(download_failed)?
    else {
        return Ok(None);
    };
    if !is_hub_blob(cache_dir, repository, sha256, &blob_path) {
        return Ok(None);
    }
    let Some(snapshot_path) =
        cached_hub_file_path(cache_dir, repository, revision, hub_filename, bytes)
    else {
        return Ok(None);
    };
    let Some(snapshot) = crate::core::bounded_file::StableRegularFile::open_operator_path_exact(
        &snapshot_path,
        bytes,
    )
    .map_err(download_failed)?
    else {
        return Ok(None);
    };
    Ok((retained.identity() == snapshot.identity()
        && retained.is_stable().map_err(download_failed)?
        && snapshot.is_stable().map_err(download_failed)?)
    .then_some(retained))
}

/// Recognize only the dangling link spelling hf2q itself publishes for one
/// immutable repository blob. This permits a cleared Hub cache to be repaired
/// by redownload without treating an arbitrary or retargeted symlink as a
/// cache miss.
pub(crate) fn managed_hub_cache_link_is_expected_dangling(
    path: &Path,
    repository: &str,
    sha256: &str,
) -> Result<bool, DownloadError> {
    managed_hub_cache_link_is_expected_dangling_in(
        &resolve_hf_cache_dir(),
        path,
        repository,
        sha256,
    )
}

pub(crate) fn managed_hub_cache_link_is_expected_dangling_in(
    cache_dir: &Path,
    path: &Path,
    repository: &str,
    sha256: &str,
) -> Result<bool, DownloadError> {
    if sha256.len() != 64 || !sha256.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Ok(false);
    }
    HfModelReference::parse(repository, None)?;
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {}
        Ok(_) => return Ok(false),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    }
    match fs::metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Ok(_) => return Ok(false),
        Err(error) => return Err(error.into()),
    }
    let target = fs::read_link(path)?;
    let cache_authority = match cache_dir.canonicalize() {
        Ok(path) => path,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && cache_dir.is_absolute() => {
            cache_dir.to_path_buf()
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            std::env::current_dir()?.join(cache_dir)
        }
        Err(error) => return Err(error.into()),
    };
    let expected = cache_authority
        .join(hub_model_cache_folder(repository))
        .join("blobs")
        .join(sha256);
    // The shared blob folder names files by another hash. A redownload is checked
    // against `sha256`, so any missing file in it may be fetched again.
    Ok(target == expected || target.starts_with(cache_authority.join("blobs")))
}

fn cached_hub_artifact_path_in(cache_dir: &Path, artifact: &HubGgufArtifact) -> Option<PathBuf> {
    cached_hub_file_path(
        cache_dir,
        &artifact.repository,
        &artifact.revision,
        &artifact.filename,
        artifact.bytes,
    )
}

fn cached_hub_file_path(
    cache_dir: &Path,
    repository: &str,
    revision: &str,
    filename: &str,
    bytes: u64,
) -> Option<PathBuf> {
    if validate_repo_filename(filename).is_err()
        || HfModelReference::parse(repository, Some(revision)).is_err()
    {
        return None;
    }
    let direct_snapshot = (revision.len() == 40
        && revision.bytes().all(|byte| byte.is_ascii_hexdigit()))
    .then(|| {
        cache_dir
            .join(hub_model_cache_folder(repository))
            .join("snapshots")
            .join(revision)
            .join(filename)
    })
    .filter(|path| path.exists());
    let path = direct_snapshot?;
    let metadata = path.metadata().ok()?;
    (metadata.is_file() && metadata.len() == bytes).then_some(path)
}

fn hosted_gguf_identity_valid_for_role(artifact: &HubGgufArtifact, expected_role: &str) -> bool {
    // The catalog judged the role by the contents. The name still tells a
    // member of a split set, which is no model of its own.
    let (_, inferred_quant, _) = classify_hub_gguf(&artifact.filename);
    artifact.filename.to_ascii_lowercase().ends_with(".gguf")
        && artifact.bytes > 0
        && artifact.revision.len() == 40
        && artifact
            .revision
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
        && artifact.sha256.len() == 64
        && artifact.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
        && inferred_quant.as_ref().is_none_or(|hint| artifact.quant_hint.as_ref() == Some(hint))
        && artifact.role == expected_role
        && match expected_role {
            "text_model" => {
                artifact.selectable
                    && artifact.unavailable_reason.is_none()
            }
            "companion" => {
                !artifact.selectable
                    && artifact.quant_hint.is_none()
                    && artifact.unavailable_reason.is_some()
            }
            _ => false,
        }
}

/// Exact-byte disk preflight for materializing a hosted artifact outside the
/// hf-hub cache (for example into the canonical XDG data directory).
pub fn check_hub_artifact_destination(
    repo_id: &str,
    destination: &Path,
    artifact_bytes: u64,
) -> Result<(), DownloadError> {
    check_artifact_disk_preflight(repo_id, destination, artifact_bytes)
}

/// Preflight an exact native-conversion output plan on the destination
/// filesystem before creating or streaming the temporary GGUF.
pub fn check_conversion_output_preflight(
    repo_id: &str,
    destination: &Path,
    planned_output_bytes: u64,
) -> Result<(), DownloadError> {
    check_exact_disk_preflight(
        format!("native hf2q conversion for {repo_id}"),
        destination,
        planned_output_bytes,
        None,
    )
}

/// Preflight the complete native fallback before source weight transfer. The
/// source cache and managed output may share a filesystem; in that case their
/// remaining extents are admitted as one aggregate instead of independently.
pub fn check_native_source_conversion_plan(
    plan: &NativeSourcePlan,
    destination: &Path,
    planned_output_bytes: u64,
) -> Result<(), DownloadError> {
    let cache_dir = resolve_hf_cache_dir();
    let shared = same_filesystem(&cache_dir, destination);
    let (cache_extent, destination_extent) = native_source_conversion_extents(
        plan.uncached_source_bytes()?,
        planned_output_bytes,
        shared,
    )?;
    if shared {
        check_exact_disk_preflight(
            format!("native source plus hf2q conversion for {}", plan.repository),
            destination,
            destination_extent,
            None,
        )
    } else {
        if cache_extent > 0 {
            check_exact_disk_preflight(
                format!("native source cache for {}", plan.repository),
                &cache_dir,
                cache_extent,
                None,
            )?;
        }
        check_exact_disk_preflight(
            format!("native hf2q conversion for {}", plan.repository),
            destination,
            destination_extent,
            None,
        )
    }
}

fn native_source_conversion_extents(
    uncached_source_bytes: u64,
    planned_output_bytes: u64,
    shared_filesystem: bool,
) -> Result<(u64, u64), DownloadError> {
    if shared_filesystem {
        let aggregate = uncached_source_bytes
            .checked_add(planned_output_bytes)
            .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
                reason: "native source plus output disk plan overflowed u64".into(),
            })?;
        Ok((0, aggregate))
    } else {
        Ok((uncached_source_bytes, planned_output_bytes))
    }
}

/// Preflight the complete hosted-artifact plan before payload transfer.
/// The Hub cache is the sole model-sized allocation. Managed publication is a
/// tiny symlink even when its destination is on another filesystem.
pub fn check_hub_artifact_plan(
    artifact: &HubGgufArtifact,
    _destination: &Path,
) -> Result<(), DownloadError> {
    let cache_dir = resolve_hf_cache_dir();
    let missing = missing_bytes(&cache_dir, artifact);
    if missing > 0 {
        check_artifact_disk_preflight(&artifact.repository, &cache_dir, missing)?;
    }
    Ok(())
}

/// What a transfer still has to add to the disk: an interrupted one resumes.
fn missing_bytes(cache_dir: &Path, artifact: &HubGgufArtifact) -> u64 {
    if cached_hub_artifact_path_in(cache_dir, artifact).is_some() {
        return 0;
    }
    let partial = resume::Partial {
        cache_dir,
        repository: &artifact.repository,
        revision: &artifact.revision,
        filename: &artifact.filename,
        bytes: artifact.bytes,
        sha256: &artifact.sha256,
    };
    artifact.bytes - partial.written()
}

/// Admit a text GGUF and its selected projector as one disk transaction before
/// either payload is transferred. Only uncached Hub bytes are model-sized;
/// managed destinations receive tiny authenticated symlinks.
pub fn check_hub_artifact_pair_plan(
    text: &HubGgufArtifact,
    text_destination: &Path,
    projector: Option<(&HubGgufArtifact, &Path)>,
) -> Result<(), DownloadError> {
    check_hub_artifact_pair_plan_from_state(
        text,
        text_destination,
        false,
        projector.map(|(artifact, destination)| (artifact, destination, false)),
    )
}

pub fn check_hub_artifact_pair_plan_from_state(
    text: &HubGgufArtifact,
    text_destination: &Path,
    text_destination_exact: bool,
    projector: Option<(&HubGgufArtifact, &Path, bool)>,
) -> Result<(), DownloadError> {
    let Some((projector, _projector_destination, projector_destination_exact)) = projector else {
        return if text_destination_exact {
            Ok(())
        } else {
            check_hub_artifact_plan(text, text_destination)
        };
    };
    let cache_dir = resolve_hf_cache_dir();
    let text_uncached = if text_destination_exact {
        0
    } else {
        missing_bytes(&cache_dir, text)
    };
    let projector_uncached = if projector_destination_exact {
        0
    } else {
        missing_bytes(&cache_dir, projector)
    };
    let cache_required = text_uncached
        .checked_add(projector_uncached)
        .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
            reason: "hosted text plus projector cache plan overflowed u64".into(),
        })?;
    if cache_required > 0 {
        check_artifact_disk_preflight(&text.repository, &cache_dir, cache_required)?;
    }
    Ok(())
}

/// Preflight materializing an already-local text artifact and optional
/// projector into their explicit destinations as one copy plan. Same-device
/// clones consume no model-sized extent; cross-device copies are charged
/// together when they land on one filesystem.
pub fn check_local_artifact_pair_plan(
    repository: &str,
    text_source: &Path,
    text_destination: &Path,
    text_bytes: u64,
    text_destination_exact: bool,
    projector: Option<(&Path, &Path, u64, bool)>,
) -> Result<(), DownloadError> {
    check_local_artifact_pair_plan_with_devices(
        repository,
        text_source,
        source_device_id(text_source),
        text_destination,
        text_bytes,
        text_destination_exact,
        projector.map(|(source, destination, bytes, exact)| {
            (source, source_device_id(source), destination, bytes, exact)
        }),
    )
}

pub fn check_local_artifact_pair_plan_with_devices(
    repository: &str,
    text_source: &Path,
    text_source_device: Option<u64>,
    text_destination: &Path,
    text_bytes: u64,
    text_destination_exact: bool,
    projector: Option<(&Path, Option<u64>, &Path, u64, bool)>,
) -> Result<(), DownloadError> {
    let text_copy = (!text_destination_exact
        && !same_filesystem_authority(text_source, text_source_device, text_destination))
    .then_some(text_bytes)
    .unwrap_or(0);
    let Some((
        projector_source,
        projector_source_device,
        projector_destination,
        projector_bytes,
        projector_destination_exact,
    )) = projector
    else {
        if text_copy > 0 {
            check_exact_disk_preflight(
                format!("local text artifact for {repository}"),
                text_destination,
                text_copy,
                None,
            )?;
        }
        return Ok(());
    };
    let projector_copy = (!projector_destination_exact
        && !same_filesystem_authority(
            projector_source,
            projector_source_device,
            projector_destination,
        ))
    .then_some(projector_bytes)
    .unwrap_or(0);
    if same_filesystem(text_destination, projector_destination) {
        let required = text_copy.checked_add(projector_copy).ok_or_else(|| {
            DownloadError::InvalidRepositoryInventory {
                reason: "local text plus projector destination plan overflowed u64".into(),
            }
        })?;
        if required > 0 {
            check_exact_disk_preflight(
                format!("local text/projector pair for {repository}"),
                text_destination,
                required,
                None,
            )?;
        }
    } else {
        if text_copy > 0 {
            check_exact_disk_preflight(
                format!("local text artifact for {repository}"),
                text_destination,
                text_copy,
                None,
            )?;
        }
        if projector_copy > 0 {
            check_exact_disk_preflight(
                format!("local projector artifact for {repository}"),
                projector_destination,
                projector_copy,
                None,
            )?;
        }
    }
    Ok(())
}

/// Preflight an already-retained local adoption plan against the exact
/// destination directory descriptors that publication will use.
pub fn check_local_artifact_pair_plan_with_authorities(
    repository: &str,
    text_source_device: Option<u64>,
    text_destination: &Path,
    text_destination_device: Option<u64>,
    text_destination_available: Option<u64>,
    text_bytes: u64,
    text_destination_exact: bool,
    projector: Option<(Option<u64>, &Path, Option<u64>, Option<u64>, u64, bool)>,
) -> Result<(), DownloadError> {
    let text_copy = (!text_destination_exact
        && text_source_device
            .zip(text_destination_device)
            .is_none_or(|(source, destination)| source != destination))
    .then_some(text_bytes)
    .unwrap_or(0);
    let Some((
        projector_source_device,
        projector_destination,
        projector_destination_device,
        projector_destination_available,
        projector_bytes,
        projector_destination_exact,
    )) = projector
    else {
        if text_copy > 0 {
            check_exact_disk_capacity(
                format!("local text artifact for {repository}"),
                text_destination,
                text_copy,
                text_destination_available,
            )?;
        }
        return Ok(());
    };
    let projector_copy = (!projector_destination_exact
        && projector_source_device
            .zip(projector_destination_device)
            .is_none_or(|(source, destination)| source != destination))
    .then_some(projector_bytes)
    .unwrap_or(0);
    if text_destination_device
        .zip(projector_destination_device)
        .is_some_and(|(text, projector)| text == projector)
    {
        let required = text_copy.checked_add(projector_copy).ok_or_else(|| {
            DownloadError::InvalidRepositoryInventory {
                reason: "local text plus projector authority plan overflowed u64".into(),
            }
        })?;
        if required > 0 {
            check_exact_disk_capacity(
                format!("local text/projector pair for {repository}"),
                text_destination,
                required,
                text_destination_available.or(projector_destination_available),
            )?;
        }
    } else {
        if text_copy > 0 {
            check_exact_disk_capacity(
                format!("local text artifact for {repository}"),
                text_destination,
                text_copy,
                text_destination_available,
            )?;
        }
        if projector_copy > 0 {
            check_exact_disk_capacity(
                format!("local projector artifact for {repository}"),
                projector_destination,
                projector_copy,
                projector_destination_available,
            )?;
        }
    }
    Ok(())
}

/// Preflight adopting an already-local text GGUF and downloading an exact
/// hosted projector as one disk transaction. This mixed source plan is
/// deliberately separate from [`check_hub_artifact_pair_plan`]: the local
/// text bytes must never be charged as a Hub download, while the projector
/// cache extent must not be omitted merely because the text is already local.
pub fn check_local_text_hosted_projector_plan(
    repository: &str,
    text_source: &Path,
    text_destination: &Path,
    text_bytes: u64,
    text_destination_exact: bool,
    projector: &HubGgufArtifact,
    projector_destination: &Path,
    projector_destination_exact: bool,
) -> Result<(), DownloadError> {
    check_local_text_hosted_projector_plan_with_device(
        repository,
        text_source,
        source_device_id(text_source),
        text_destination,
        text_bytes,
        text_destination_exact,
        projector,
        projector_destination,
        projector_destination_exact,
    )
}

pub fn check_local_text_hosted_projector_plan_with_device(
    repository: &str,
    text_source: &Path,
    text_source_device: Option<u64>,
    text_destination: &Path,
    text_bytes: u64,
    text_destination_exact: bool,
    projector: &HubGgufArtifact,
    _projector_destination: &Path,
    projector_destination_exact: bool,
) -> Result<(), DownloadError> {
    let cache_dir = resolve_hf_cache_dir();
    let text_copy = (!text_destination_exact
        && !same_filesystem_authority(text_source, text_source_device, text_destination))
    .then_some(text_bytes)
    .unwrap_or(0);
    let projector_uncached = if projector_destination_exact {
        0
    } else {
        missing_bytes(&cache_dir, projector)
    };
    let cache_and_text_share = same_filesystem(&cache_dir, text_destination);
    let (cache_required, text_required) =
        local_text_hosted_projector_extents(text_copy, projector_uncached, cache_and_text_share)?;
    if cache_required > 0 {
        check_exact_disk_preflight(
            format!("hosted projector cache for {repository}"),
            &cache_dir,
            cache_required,
            None,
        )?;
    }
    if text_required > 0 {
        check_exact_disk_preflight(
            format!("local text plus hosted projector for {repository}"),
            text_destination,
            text_required,
            None,
        )?;
    }
    Ok(())
}

pub fn check_local_text_hosted_projector_plan_with_authorities(
    repository: &str,
    text_source_device: Option<u64>,
    text_destination: &Path,
    text_destination_device: Option<u64>,
    text_destination_available: Option<u64>,
    text_bytes: u64,
    text_destination_exact: bool,
    projector: &HubGgufArtifact,
    _projector_destination: &Path,
    _projector_destination_device: Option<u64>,
    _projector_destination_available: Option<u64>,
    projector_destination_exact: bool,
) -> Result<(), DownloadError> {
    let cache_dir = resolve_hf_cache_dir();
    let cache_device = source_device_id(&cache_dir);
    let cache_available = get_available_space_for_path(&cache_dir);
    let text_copy = (!text_destination_exact
        && text_source_device
            .zip(text_destination_device)
            .is_none_or(|(source, destination)| source != destination))
    .then_some(text_bytes)
    .unwrap_or(0);
    let projector_uncached = if projector_destination_exact {
        0
    } else {
        missing_bytes(&cache_dir, projector)
    };
    let cache_and_text_share = cache_device
        .zip(text_destination_device)
        .is_some_and(|(cache, text)| cache == text);
    let (cache_required, text_required) =
        local_text_hosted_projector_extents(text_copy, projector_uncached, cache_and_text_share)?;
    if cache_required > 0 {
        check_exact_disk_capacity(
            format!("hosted projector cache for {repository}"),
            &cache_dir,
            cache_required,
            cache_available,
        )?;
    }
    if text_required > 0 {
        check_exact_disk_capacity(
            format!("local text plus hosted projector for {repository}"),
            text_destination,
            text_required,
            text_destination_available,
        )?;
    }
    Ok(())
}

/// Preflight downloading an exact hosted text GGUF while adopting an already
/// local projector. The retained projector source consumes no Hub-cache
/// extent, and all real allocations are aggregated by destination device.
pub fn check_hosted_text_local_projector_plan(
    text: &HubGgufArtifact,
    text_destination: &Path,
    text_destination_exact: bool,
    projector_source: &Path,
    projector_destination: &Path,
    projector_bytes: u64,
    projector_destination_exact: bool,
) -> Result<(), DownloadError> {
    check_hosted_text_local_projector_plan_with_device(
        text,
        text_destination,
        text_destination_exact,
        projector_source,
        source_device_id(projector_source),
        projector_destination,
        projector_bytes,
        projector_destination_exact,
    )
}

pub fn check_hosted_text_local_projector_plan_with_device(
    text: &HubGgufArtifact,
    _text_destination: &Path,
    text_destination_exact: bool,
    projector_source: &Path,
    projector_source_device: Option<u64>,
    projector_destination: &Path,
    projector_bytes: u64,
    projector_destination_exact: bool,
) -> Result<(), DownloadError> {
    let cache_dir = resolve_hf_cache_dir();
    let cache_extent = if text_destination_exact {
        0
    } else {
        missing_bytes(&cache_dir, text)
    };
    let projector_extent = (!projector_destination_exact
        && !same_filesystem_authority(
            projector_source,
            projector_source_device,
            projector_destination,
        ))
    .then_some(projector_bytes)
    .unwrap_or(0);
    let (cache_required, projector_required) = hosted_text_local_projector_extents(
        cache_extent,
        projector_extent,
        same_filesystem(&cache_dir, projector_destination),
    )?;
    if cache_required > 0 {
        check_exact_disk_preflight(
            format!("hosted text cache for {}", text.repository),
            &cache_dir,
            cache_required,
            None,
        )?;
    }
    if projector_required > 0 {
        check_exact_disk_preflight(
            format!("local projector destination for {}", text.repository),
            projector_destination,
            projector_required,
            None,
        )?;
    }
    Ok(())
}

fn local_text_hosted_projector_extents(
    text_copy: u64,
    projector_uncached: u64,
    cache_and_text_share_filesystem: bool,
) -> Result<(u64, u64), DownloadError> {
    if cache_and_text_share_filesystem {
        Ok((
            projector_uncached.checked_add(text_copy).ok_or_else(|| {
                DownloadError::InvalidRepositoryInventory {
                    reason: "local text plus hosted projector cache plan overflowed u64".into(),
                }
            })?,
            0,
        ))
    } else {
        Ok((projector_uncached, text_copy))
    }
}

fn hosted_text_local_projector_extents(
    text_uncached: u64,
    projector_copy: u64,
    cache_and_projector_share_filesystem: bool,
) -> Result<(u64, u64), DownloadError> {
    if cache_and_projector_share_filesystem {
        Ok((
            text_uncached.checked_add(projector_copy).ok_or_else(|| {
                DownloadError::InvalidRepositoryInventory {
                    reason: "hosted text plus local projector cache plan overflowed u64".into(),
                }
            })?,
            0,
        ))
    } else {
        Ok((text_uncached, projector_copy))
    }
}

#[cfg(unix)]
fn same_filesystem(left: &Path, right: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;

    existing_ancestor(left)
        .and_then(|left| left.metadata().ok())
        .zip(existing_ancestor(right).and_then(|right| right.metadata().ok()))
        .is_some_and(|(left, right)| left.dev() == right.dev())
}

#[cfg(unix)]
fn source_device_id(path: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;

    existing_ancestor(path)
        .and_then(|path| path.metadata().ok())
        .map(|metadata| metadata.dev())
}

#[cfg(not(unix))]
fn source_device_id(_path: &Path) -> Option<u64> {
    None
}

fn same_filesystem_authority(
    fallback_source: &Path,
    source_device: Option<u64>,
    destination: &Path,
) -> bool {
    source_device
        .zip(source_device_id(destination))
        .map_or_else(
            || same_filesystem(fallback_source, destination),
            |(source, destination)| source == destination,
        )
}

#[cfg(not(unix))]
fn same_filesystem(_left: &Path, _right: &Path) -> bool {
    false
}

fn existing_ancestor(path: &Path) -> Option<PathBuf> {
    let path = std::path::absolute(path).ok()?;
    path.ancestors().find(|path| path.exists()).map(Path::to_path_buf)
}

pub(crate) fn is_drafter(filename: &str) -> bool {
    let name = filename.rsplit('/').next().unwrap_or(filename).to_ascii_lowercase();
    name.ends_with(".gguf") && (name.starts_with("dspark") || name.contains("-dspark"))
}

/// Size and SHA-256 of every GGUF in a repository, from one request.
fn hosted_gguf_records(
    resolved: &ResolvedHfModelReference,
    inventory: &BTreeSet<String>,
) -> Result<Vec<ShardIntegrity>, DownloadError> {
    use std::io::Read;

    #[derive(serde::Deserialize)]
    struct Listing {
        sha: String,
        siblings: Vec<Sibling>,
    }
    #[derive(serde::Deserialize)]
    struct Sibling {
        rfilename: String,
        lfs: Option<Lfs>,
    }
    #[derive(serde::Deserialize)]
    struct Lfs {
        sha256: String,
        size: u64,
    }
    const MAX_LISTING_BYTES: u64 = 16 * 1024 * 1024;

    let mut url = reqwest::Url::parse(CANONICAL_HF_ENDPOINT).map_err(download_failed)?;
    url.path_segments_mut()
        .map_err(|()| download_failed("canonical Hugging Face endpoint cannot accept path segments"))?
        .extend(["api", "models"])
        .extend(resolved.repo_id().split('/'))
        .extend(["revision", resolved.revision()]);
    url.query_pairs_mut().append_pair("blobs", "true");
    // Follows the redirect of a renamed repository; the token never leaves the host.
    let mut request = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(60))
        .user_agent(concat!("hf2q/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(download_failed)?
        .get(url);
    if let Some(token) = resolve_auth_token() {
        request = request.bearer_auth(token);
    }
    let response = request.send().map_err(download_failed)?;
    match response.status() {
        reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN => {
            return Err(DownloadError::AuthError { repo: resolved.repo_id().to_owned() });
        }
        reqwest::StatusCode::NOT_FOUND => {
            return Err(DownloadError::RepoNotFound { repo: resolved.repo_id().to_owned() });
        }
        status if !status.is_success() => {
            return Err(download_failed(format!("the file list was answered with HTTP {status}")));
        }
        _ => {}
    }
    let mut body = Vec::new();
    response.take(MAX_LISTING_BYTES).read_to_end(&mut body).map_err(download_failed)?;
    let listing: Listing = serde_json::from_slice(&body).map_err(download_failed)?;
    let mut files: std::collections::HashMap<_, _> =
        listing.siblings.into_iter().map(|file| (file.rfilename, file.lfs)).collect();
    inventory
        .iter()
        .filter(|filename| filename.to_ascii_lowercase().ends_with(".gguf"))
        .map(|filename| {
            let lfs = files.remove(filename).flatten().ok_or_else(|| {
                DownloadError::InvalidRepositoryInventory {
                    reason: format!("GGUF artifact `{filename}` has no strong LFS SHA-256 identity"),
                }
            })?;
            validate_file_metadata(filename, resolved.revision(), &listing.sha, &lfs.sha256, lfs.size)
        })
        .collect()
}

/// Files of a repository large enough to be an Engram table, those nearest to
/// `model` first, then the largest.
fn large_files(repository: &str, revision: &str, model: &str, least: u64) -> anyhow::Result<Vec<gguf_set::SetMember>> {
    let reference = HfModelReference::parse(repository, Some(revision))?;
    let api = build_hub_api(&resolve_hf_cache_dir(), false)?;
    let (resolved, inventory) = resolve_with_api(&api, reference)?.into_download_parts();
    let mut files = Vec::new();
    for record in hosted_gguf_records(&resolved, &inventory)? {
        if let Some(sha256) = record.sha256.filter(|_| record.bytes >= least) {
            files.push(gguf_set::SetMember { filename: record.filename, bytes: record.bytes, sha256 });
        }
    }
    files.sort_by_cached_key(|file| {
        crate::inference::gguf_storage::table_order(model, &file.filename, 0, file.bytes)
    });
    Ok(files)
}

/// The drafter of a repository, unquantized if offered. Its tensors decide; a
/// name only says where to look first. Only headers are read, and a file that
/// cannot be read is passed over.
fn find_drafter(
    api: &HubApi,
    repo: &HubRepo,
    resolved: &ResolvedHfModelReference,
    inventory: &BTreeSet<String>,
) -> Option<String> {
    let drafter_size = |filename: &String| {
        let record = fetch_expected_file_metadata(api, repo, resolved, filename).ok()?;
        let file = AuthenticatedHubFile {
            repository: resolved.repo_id(),
            revision: resolved.revision(),
            filename,
            bytes: record.bytes,
            sha256: record.sha256.as_deref()?,
            kind: "GGUF",
        };
        gguf_set::admission::is_dspark(&file).ok()?.then_some(record.bytes)
    };
    let (mut named, unnamed): (Vec<_>, Vec<_>) = inventory
        .iter()
        .filter(|name| {
            name.to_ascii_lowercase().ends_with(".gguf") && gguf_set::split_name(name).is_none()
        })
        .partition(|name| is_drafter(name));
    named.sort_by_key(|name| (!name.to_ascii_lowercase().contains("bf16"), name.len()));
    named
        .into_iter()
        .find(|name| drafter_size(name).is_some())
        // The larger one is unquantized.
        .or_else(|| {
            let sizes = unnamed.into_iter().filter_map(|name| Some((drafter_size(name)?, name)));
            sizes.max().map(|(_, name)| name)
        })
        .cloned()
}

/// Fetch the drafter a publisher ships beside a model, unquantized if offered.
/// `None` means that the repository has none.
pub(crate) fn fetch_drafter(
    repository: &str,
    revision: &str,
    progress: &mut dyn FnMut(HubTransferProgress),
) -> Result<Option<PathBuf>, DownloadError> {
    let reference = HfModelReference::parse(repository, Some(revision)).map_err(download_failed)?;
    let api = build_hub_api(&resolve_hf_cache_dir(), false)?;
    let (resolved, inventory) = resolve_with_api(&api, reference)?.into_download_parts();
    let repo = hub_model_repo(&api, resolved.repo_id());
    let Some(filename) = find_drafter(&api, &repo, &resolved, &inventory) else {
        return Ok(None);
    };
    let record = fetch_expected_file_metadata(&api, &repo, &resolved, &filename)?;
    fetch_companion(resolved.repo_id(), resolved.revision(), &filename, &record, progress).map(Some)
}

/// One file that belongs to a model, from the cache or the Hub, checked by
/// its published SHA-256.
pub(crate) fn fetch_companion(
    repository: &str,
    revision: &str,
    filename: &str,
    record: &ShardIntegrity,
    progress: &mut dyn FnMut(HubTransferProgress),
) -> Result<PathBuf, DownloadError> {
    let path = match cached_pinned_file(repository, revision, filename) {
        Some(path) => path,
        None => download_pinned_file_with_progress(
            repository,
            revision,
            filename,
            Some(record.bytes),
            record.sha256.as_deref(),
            progress,
        )
        .map_err(download_failed)?,
    };
    let actual = crate::core::bounded_file::StableRegularFile::open_operator_path_exact(&path, record.bytes)
        .map_err(download_failed)?
        .map(|mut file| file.sha256())
        .transpose()
        .map_err(download_failed)?
        .flatten();
    if actual.is_none() || actual != record.sha256 {
        if let Some(actual) = &actual {
            discard_corrupt_blob(&path, actual);
        }
        return Err(DownloadError::DownloadFailed {
            reason: format!("`{filename}` does not match its published SHA-256"),
        });
    }
    Ok(path)
}

/// The projector to use with a model of a repository, by the headers of the
/// files there. A name only says where to look first. The outer error is a
/// failed lookup. The inner result is the repository's answer: `None` when no
/// projector fits, an error when it cannot be told which one belongs here.
pub(crate) fn find_projector(
    repository: &str,
    revision: &str,
    text: &mlx_native::gguf::GgufFile,
    expected_sha256: Option<&str>,
) -> anyhow::Result<anyhow::Result<Option<(String, ShardIntegrity)>>> {
    // A start without a network must not wait for what a model can do without.
    anyhow::ensure!(
        hub_answers().and_then(|()| check_hub(repository, 5)).is_ok(),
        "the Hugging Face Hub cannot be reached"
    );
    let reference = HfModelReference::parse(repository, Some(revision))?;
    let api = build_hub_api(&resolve_hf_cache_dir(), false)?;
    let (resolved, inventory) = resolve_with_api(&api, reference)?.into_download_parts();
    let repo = hub_model_repo(&api, resolved.repo_id());
    let (named, unnamed): (Vec<_>, Vec<_>) = inventory
        .into_iter()
        .filter(|name| {
            name.to_ascii_lowercase().ends_with(".gguf") && gguf_set::split_name(name).is_none()
        })
        .partition(|name| name.to_ascii_lowercase().contains("mmproj"));
    let directory = tempfile::tempdir()?;
    let look = |(index, filename): (usize, String)| -> anyhow::Result<Option<_>> {
        let record = fetch_expected_file_metadata(&api, &repo, &resolved, &filename)?;
        let Some(sha256) = record.sha256.as_deref() else {
            return Ok(None);
        };
        if expected_sha256.is_some_and(|expected| !sha256.eq_ignore_ascii_case(expected)) {
            return Ok(None);
        }
        // The path keeps the file's name, which an error may have to show.
        let name = Path::new(&filename).file_name().unwrap_or_default();
        let path = directory.path().join(index.to_string()).join(name);
        let file = AuthenticatedHubFile {
            repository: resolved.repo_id(),
            revision: resolved.revision(),
            filename: &filename,
            bytes: record.bytes,
            sha256,
            kind: "GGUF",
        };
        let projector = gguf_set::admission::projector_header(&file, &path)?;
        Ok(projector.then_some((path, (filename, record))))
    };
    for names in [named, unnamed] {
        let mut headers = std::collections::BTreeMap::new();
        let names: Vec<_> = names.into_iter().enumerate().collect();
        // Side by side: the Hub takes seconds for each answer.
        for batch in names.chunks(16) {
            let found = std::thread::scope(|scope| {
                let look = &look;
                let threads: Vec<_> = (batch.iter().cloned())
                    .map(|name| scope.spawn(move || look(name)))
                    .collect();
                (threads.into_iter())
                    .map(|thread| thread.join().expect("a header read does not panic"))
                    .collect::<anyhow::Result<Vec<_>>>()
            })?;
            headers.extend(found.into_iter().flatten());
        }
        let paths = headers.keys().cloned().collect();
        match crate::inference::vision::beside::choose_header(paths, text) {
            Ok(Some(best)) => return Ok(Ok(headers.remove(&best))),
            Ok(None) => {}
            Err(different) => return Ok(Err(different)),
        }
    }
    Ok(Ok(None))
}

/// What a file of a repository is. The tensors in its header decide. A file
/// whose header cannot be read now stays on offer: the load decides.
fn classify_by_contents(artifact: &mut HubGgufArtifact) {
    let (mut role, mut quant_hint, mut reason) = classify_hub_gguf(&artifact.filename);
    if gguf_set::split_name(&artifact.filename).is_none() {
        match gguf_set::admission::not_a_model(&AuthenticatedHubFile {
            repository: &artifact.repository,
            revision: &artifact.revision,
            filename: &artifact.filename,
            bytes: artifact.bytes,
            sha256: &artifact.sha256,
            kind: "GGUF",
        }) {
            Ok(Some(part)) => (role, quant_hint, reason) = ("companion", None, Some(part.to_owned())),
            Ok(None) => {
                let name = artifact.filename.to_ascii_lowercase();
                (role, quant_hint, reason) =
                    ("text_model", infer_filename_quant(name.trim_end_matches(".gguf")), None);
            }
            Err(error) => tracing::warn!(
                "{} is unverified, its header could not be read: {error:#}",
                artifact.filename
            ),
        }
    }
    artifact.selectable = reason.is_none() && role == "text_model";
    artifact.role = role.to_owned();
    artifact.quant_hint = quant_hint;
    artifact.unavailable_reason = reason;
}

pub(crate) fn classify_hub_gguf(filename: &str) -> (&'static str, Option<String>, Option<String>) {
    let lower = filename.to_ascii_lowercase();
    let basename = lower.rsplit('/').next().unwrap_or(&lower);
    if basename.starts_with("mmproj") || basename.contains("-mmproj") {
        return (
            "companion",
            None,
            Some("vision projector companion; not a text model".to_owned()),
        );
    }
    let stem = basename.strip_suffix(".gguf").unwrap_or(basename);
    if gguf_set::split_name(basename).is_some() {
        return (
            "text_model",
            infer_filename_quant(stem),
            Some("complete split-set member; individual members are not selectable".to_owned()),
        );
    }
    let quant_hint = infer_filename_quant(stem);
    ("text_model", quant_hint, None)
}

fn infer_filename_quant(stem: &str) -> Option<String> {
    let stem = stem.strip_suffix("-00001-of-00001").unwrap_or(stem);
    ["q2_k", "q3_k_m", "q4_k_m", "q5_k_m", "q6_k", "q8_0"]
        .into_iter()
        .find(|quant| stem.ends_with(quant))
        .map(|quant| quant.to_ascii_uppercase())
}

fn check_artifact_disk_preflight(
    repo_id: &str,
    cache_dir: &Path,
    artifact_bytes: u64,
) -> Result<(), DownloadError> {
    check_exact_disk_preflight(
        format!("hosted GGUF from {repo_id}"),
        cache_dir,
        artifact_bytes,
        None,
    )
}

fn check_exact_disk_preflight(
    label: String,
    destination: &Path,
    artifact_bytes: u64,
    available_bytes_override: Option<u64>,
) -> Result<(), DownloadError> {
    if artifact_bytes == 0 {
        return Ok(());
    }
    let available = available_bytes_override.or_else(|| get_available_space_for_path(destination));
    check_exact_disk_capacity(label, destination, artifact_bytes, available)
}

fn check_exact_disk_capacity(
    label: String,
    destination: &Path,
    artifact_bytes: u64,
    available_bytes: Option<u64>,
) -> Result<(), DownloadError> {
    if artifact_bytes == 0 {
        return Ok(());
    }
    let required = artifact_bytes.saturating_add(2 * 1024 * 1024 * 1024);
    let available = available_bytes.unwrap_or(0);
    if available < required {
        return Err(DownloadError::InsufficientDisk {
            label,
            required_gb: required.div_ceil(1_000_000_000),
            found_gb: available / 1_000_000_000,
            path: destination.display().to_string(),
        });
    }
    Ok(())
}

/// Download model files using the hf-hub crate.
fn download_via_hf_hub(
    plan: NativeSourcePlan,
    cache_dir: &Path,
    progress: &ProgressReporter,
) -> Result<DownloadedModel, DownloadError> {
    let api = build_hub_api(cache_dir, true)?;
    let resolved =
        HfModelReference::parse(&plan.repository, Some(&plan.revision))?.resolve(&plan.revision)?;
    let repo = hub_model_repo(&api, resolved.repo_id());

    debug!(
        metadata_files = plan.metadata_records.len(),
        weight_files = plan.weight_records.len(),
        revision = resolved.revision(),
        max_workers = HF_SNAPSHOT_MAX_WORKERS,
        "Downloading bounded exact-revision model snapshot through native Xet"
    );
    let mut downloaded_path = None;
    let mut manifest = Vec::with_capacity(plan.metadata_records.len() + plan.weight_records.len());
    for record in &plan.metadata_records {
        let local = cached_hub_file_path(
            cache_dir,
            resolved.repo_id(),
            resolved.revision(),
            &record.filename,
            record.bytes,
        )
        .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "staged native metadata `{}` disappeared before payload transfer",
                record.filename
            ),
        })?;
        bind_snapshot_parent(
            &mut downloaded_path,
            &local,
            &record.filename,
            resolved.revision(),
        )?;
        verify_shard(resolved.repo_id(), resolved.revision(), &local, record)?;
        manifest.push(record.clone());
    }
    let model_dir = downloaded_path
        .clone()
        .ok_or_else(|| DownloadError::DownloadFailed {
            reason: "No model metadata files were downloaded".to_owned(),
        })?;
    let weight_filenames = plan
        .weight_records
        .iter()
        .map(|record| record.filename.clone())
        .collect::<Vec<_>>();
    download_selected_snapshot(
        &repo,
        resolved.repo_id(),
        resolved.revision(),
        &weight_filenames,
        progress,
    )?;

    let pb = progress.bar(plan.weight_records.len() as u64, "Verifying model weights");
    for record in &plan.weight_records {
        let local_path = cached_hub_file_path(
            cache_dir,
            resolved.repo_id(),
            resolved.revision(),
            &record.filename,
            record.bytes,
        )
        .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "selected snapshot omitted required weight `{}`",
                record.filename
            ),
        })?;
        bind_snapshot_parent(
            &mut downloaded_path,
            &local_path,
            &record.filename,
            resolved.revision(),
        )?;
        verify_shard(resolved.repo_id(), resolved.revision(), &local_path, record)?;
        manifest.push(record.clone());
        pb.inc(1);
    }

    pb.finish_with_message(format!("Selected {} exact source files", manifest.len()));

    info!(path = %model_dir.display(), "Model downloaded to cache");

    manifest.sort_by(|left, right| left.filename.cmp(&right.filename));
    Ok(DownloadedModel {
        local_dir: model_dir,
        reference: resolved,
        manifest,
    })
}

fn download_selected_snapshot(
    repo: &HubRepo,
    repo_id: &str,
    revision: &str,
    filenames: &[String],
    progress: &ProgressReporter,
) -> Result<PathBuf, DownloadError> {
    if filenames.is_empty() {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: "bounded snapshot selected no model payload files".to_owned(),
        });
    }
    let allow_patterns = exact_hub_allow_patterns(filenames)?;
    info!(
        repo = repo_id,
        revision,
        selected_files = filenames.len(),
        max_workers = HF_SNAPSHOT_MAX_WORKERS,
        "Starting concurrent Hugging Face snapshot download through native Xet"
    );
    let snapshot = repo
        .snapshot_download()
        .revision(revision.to_owned())
        .allow_patterns(allow_patterns)
        .max_workers(HF_SNAPSHOT_MAX_WORKERS)
        .progress(progress.hub_download("Downloading model weights"))
        .send()
        .map_err(|error| map_hub_download_error(error, repo_id, "selected snapshot"))?;
    if snapshot.file_name().and_then(|name| name.to_str()) != Some(revision) {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "selected snapshot resolved to `{}` instead of exact commit `{revision}`",
                snapshot.display()
            ),
        });
    }
    Ok(snapshot)
}

fn exact_hub_allow_patterns(filenames: &[String]) -> Result<Vec<String>, DownloadError> {
    let mut patterns = Vec::with_capacity(filenames.len());
    for filename in filenames {
        validate_repo_filename(filename)?;
        patterns.push(globset::escape(filename));
    }
    Ok(patterns)
}

pub(crate) fn hub_model_repo(api: &HubApi, repo_id: &str) -> HubRepo {
    let (owner, name) = hf_hub::split_id(repo_id);
    api.client.model(owner.to_owned(), name.to_owned())
}

/// Bounded model listing for optional artifacts; it transfers no model files.
pub(crate) fn search_hub_model_repos(
    api: &HubApi,
    search: &str,
    limit: usize,
) -> Result<Vec<String>, DownloadError> {
    api.client
        .list_models()
        .search(search)
        .limit(limit)
        .send()
        .map(|models| models.into_iter().map(|model| model.id).collect())
        .map_err(|error| map_hub_repository_error(error, search))
}

fn hub_model_cache_folder(repo_id: &str) -> String {
    format!("models--{}", repo_id.replace('/', "--"))
}

fn map_hub_repository_error(error: hf_hub::HFError, repo_id: &str) -> DownloadError {
    match error {
        hf_hub::HFError::AuthRequired { .. } | hf_hub::HFError::Forbidden { .. } => {
            DownloadError::AuthError {
                repo: repo_id.to_owned(),
            }
        }
        hf_hub::HFError::RepoNotFound { .. } | hf_hub::HFError::RevisionNotFound { .. } => {
            DownloadError::RepoNotFound {
                repo: repo_id.to_owned(),
            }
        }
        error => DownloadError::DownloadFailed {
            reason: format!("Failed to get repository info: {error}"),
        },
    }
}

fn map_hub_download_error(error: hf_hub::HFError, repo_id: &str, operation: &str) -> DownloadError {
    match error {
        hf_hub::HFError::AuthRequired { .. } | hf_hub::HFError::Forbidden { .. } => {
            DownloadError::AuthError {
                repo: repo_id.to_owned(),
            }
        }
        error => DownloadError::DownloadFailed {
            reason: format!("Failed to download {operation}: {error}"),
        },
    }
}

pub(crate) fn build_hub_api(cache_dir: &Path, _progress: bool) -> Result<HubApi, DownloadError> {
    hub_answers()?;
    let token = resolve_auth_token();
    debug!(has_token = token.is_some(), "Auth token resolution");

    // Pin the official endpoint even when HF_ENDPOINT is set in the process.
    // hf-hub 1.x builds its default reqwest client with no connect or overall
    // timeout and retries transient (including timeout) errors up to 5 times,
    // so an exact-revision metadata query on a stalled connection hangs the
    // startup path indefinitely — and with it the manual-download local
    // fallback, which only fires once the hub query returns an error. Bound
    // the client (15s connect / 60s overall, matching the file-metadata
    // client below) and cap retries so a stalled hub degrades to the local
    // artifact instead of spinning forever. The User-Agent rides on the
    // injected client because hf-hub applies its default headers only to the
    // no-redirect client it builds itself.
    let timed_hub_client = reqwest_hub::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(60))
        .user_agent(concat!("hf2q/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(download_failed)?;
    let mut builder = hf_hub::HFClient::builder()
        .client(timed_hub_client)
        .retry_max_attempts(2)
        .endpoint(CANONICAL_HF_ENDPOINT)
        .cache_dir(cache_dir)
        .user_agent(concat!("hf2q/", env!("CARGO_PKG_VERSION")));
    if let Some(token) = token {
        builder = builder.token(token);
    }
    let client = builder
        .build_sync()
        .map_err(|error| DownloadError::DownloadFailed {
            reason: format!("Failed to initialize Hugging Face API client: {error}"),
        })?;
    let metadata = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(60))
        .user_agent(concat!("hf2q/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(download_failed)?;
    Ok(HubApi { client, metadata })
}

fn resolve_with_api(
    api: &HubApi,
    reference: HfModelReference,
) -> Result<ResolvedModelRepository, DownloadError> {
    if reference.filename().is_some() {
        return Err(DownloadError::FileReferenceUnsupported);
    }
    let requested_revision = reference
        .requested_revision()
        .unwrap_or_else(|| default_revision_for(reference.repo_id()))
        .to_owned();
    let lookup_repo = hub_model_repo(api, reference.repo_id());
    let repo_info = lookup_repo
        .info()
        .revision(requested_revision.clone())
        .send()
        .map_err(|error| map_hub_repository_error(error, reference.repo_id()))?;
    let returned_sha = repo_info
        .sha
        .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
            reason: "repository lookup omitted its resolved commit".to_owned(),
        })?;
    let siblings = repo_info
        .siblings
        .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
            reason: "repository lookup omitted its file inventory".to_owned(),
        })?;
    resolve_repository_info(
        reference,
        &requested_revision,
        &returned_sha,
        siblings.iter().map(|sibling| sibling.rfilename.as_str()),
    )
}

fn fetch_expected_file_metadata(
    api: &HubApi,
    _repo: &HubRepo,
    resolved: &ResolvedHfModelReference,
    filename: &str,
) -> Result<ShardIntegrity, DownloadError> {
    let metadata = fetch_hub_file_metadata(api, resolved, filename)?;
    require_native_xet_payload(filename, metadata.xet_hash.as_deref())?;
    debug!(
        repo = resolved.repo_id(),
        revision = resolved.revision(),
        filename,
        transport = if metadata.xet_hash.is_some() {
            "xet"
        } else {
            "http"
        },
        "Authenticated immutable Hugging Face file metadata"
    );
    validate_file_metadata(
        filename,
        resolved.revision(),
        &metadata.commit_hash,
        &metadata.etag,
        metadata.file_size,
    )
}

fn require_native_xet_payload(filename: &str, xet_hash: Option<&str>) -> Result<(), DownloadError> {
    if !filename.ends_with(".safetensors") {
        return Ok(());
    }
    let valid_xet_hash = xet_hash
        .is_some_and(|hash| hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()));
    if valid_xet_hash {
        Ok(())
    } else {
        Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "model payload `{filename}` is not available through native Hugging Face Xet"
            ),
        })
    }
}

pub(crate) fn fetch_selected_hub_integrity(
    repo_id: &str,
    revision: &str,
    filenames: &[String],
) -> Result<Vec<ShardIntegrity>, DownloadError> {
    let reference = HfModelReference::parse(repo_id, Some(revision))?;
    let api = build_hub_api(&resolve_hf_cache_dir(), false)?;
    let (resolved, _) = resolve_with_api(&api, reference)?.into_download_parts();
    let repo = hub_model_repo(&api, repo_id);
    filenames
        .iter()
        .map(|filename| fetch_expected_file_metadata(&api, &repo, &resolved, filename))
        .collect()
}

fn fetch_hub_file_metadata(
    api: &HubApi,
    resolved: &ResolvedHfModelReference,
    filename: &str,
) -> Result<HubFileMetadata, DownloadError> {
    use reqwest::header::AUTHORIZATION;

    let token = resolve_auth_token();
    fetch_hub_file_metadata_with(resolved, filename, |url| {
        let mut request = api.metadata.head(url.clone());
        if let Some(token) = token.as_deref() {
            request = request.header(AUTHORIZATION, format!("Bearer {token}"));
        }
        let response = request
            .send()
            .map_err(|error| DownloadError::DownloadFailed {
                reason: format!("Failed to fetch immutable metadata for `{filename}`: {error}"),
            })?;
        Ok(HubMetadataResponse {
            status: response.status(),
            headers: response.headers().clone(),
        })
    })
}

fn fetch_hub_file_metadata_with(
    resolved: &ResolvedHfModelReference,
    filename: &str,
    mut fetch: impl FnMut(&reqwest::Url) -> Result<HubMetadataResponse, DownloadError>,
) -> Result<HubFileMetadata, DownloadError> {
    use reqwest::header::{CONTENT_LENGTH, ETAG, LOCATION};

    const MAX_METADATA_REDIRECTS: usize = 4;

    validate_repo_filename(filename)?;
    let mut url = reqwest::Url::parse(CANONICAL_HF_ENDPOINT).map_err(download_failed)?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|_| DownloadError::DownloadFailed {
                reason: "canonical Hugging Face endpoint cannot accept path segments".into(),
            })?;
        segments.pop_if_empty();
        segments.extend(resolved.repo_id().split('/'));
        segments.push("resolve");
        segments.push(resolved.revision());
        segments.extend(filename.split('/'));
    }
    let canonical = reqwest::Url::parse(CANONICAL_HF_ENDPOINT).map_err(download_failed)?;
    let mut immutable_identity: Option<(String, String)> = None;
    let mut xet_hash: Option<String> = None;
    let mut visited = BTreeSet::new();

    for redirect_count in 0..=MAX_METADATA_REDIRECTS {
        if !visited.insert(url.as_str().to_owned()) {
            return Err(DownloadError::InvalidRepositoryInventory {
                reason: format!("metadata for `{filename}` entered a redirect loop"),
            });
        }
        let response = fetch(&url)?;
        let status = response.status;
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(DownloadError::AuthError {
                repo: resolved.repo_id().to_owned(),
            });
        }
        if status == reqwest::StatusCode::NOT_FOUND {
            return Err(DownloadError::RepoNotFound {
                repo: resolved.repo_id().to_owned(),
            });
        }
        if !status.is_success() && !status.is_redirection() {
            return Err(DownloadError::DownloadFailed {
                reason: format!(
                    "Failed to fetch immutable metadata for `{filename}`: HTTP {status} at {url}"
                ),
            });
        }

        let headers = &response.headers;
        let text = |name: &'static str| {
            headers
                .get(name)
                .and_then(|value| value.to_str().ok())
                .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
                    reason: format!("metadata for `{filename}` omitted `{name}`"),
                })
        };
        let commit_hash = text("x-repo-commit")?.to_owned();
        let etag = headers
            .get("x-linked-etag")
            .or_else(|| headers.get(ETAG))
            .and_then(|value| value.to_str().ok())
            .map(|value| {
                value
                    .trim()
                    .trim_start_matches("W/")
                    .trim_matches('"')
                    .to_owned()
            })
            .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
                reason: format!("metadata for `{filename}` omitted its immutable ETag"),
            })?;
        match immutable_identity.as_ref() {
            Some((expected_commit, expected_etag))
                if !expected_commit.eq_ignore_ascii_case(&commit_hash)
                    || !expected_etag.eq_ignore_ascii_case(&etag) =>
            {
                return Err(DownloadError::InvalidRepositoryInventory {
                    reason: format!(
                        "metadata redirect for `{filename}` changed immutable identity"
                    ),
                });
            }
            None => immutable_identity = Some((commit_hash, etag)),
            Some(_) => {}
        }
        if let Some(value) = headers
            .get("x-xet-hash")
            .and_then(|value| value.to_str().ok())
        {
            match xet_hash.as_deref() {
                Some(expected) if !expected.eq_ignore_ascii_case(value) => {
                    return Err(DownloadError::InvalidRepositoryInventory {
                        reason: format!(
                            "metadata redirect for `{filename}` changed immutable Xet identity"
                        ),
                    });
                }
                None => xet_hash = Some(value.to_owned()),
                Some(_) => {}
            }
        }

        let linked_size = headers.get("x-linked-size");
        if let Some(value) = linked_size {
            let file_size = value
                .to_str()
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
                    reason: format!("metadata for `{filename}` has an invalid `x-linked-size`"),
                })?;
            let (commit_hash, etag) = immutable_identity
                .clone()
                .expect("metadata identity is set before size resolution");
            return Ok(HubFileMetadata {
                commit_hash,
                etag,
                file_size,
                xet_hash,
            });
        }
        if status.is_success() {
            let file_size = headers
                .get(CONTENT_LENGTH)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse::<u64>().ok())
                .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
                    reason: format!("metadata for `{filename}` omitted its byte length"),
                })?;
            let (commit_hash, etag) = immutable_identity
                .clone()
                .expect("metadata identity is set before size resolution");
            return Ok(HubFileMetadata {
                commit_hash,
                etag,
                file_size,
                xet_hash,
            });
        }
        if redirect_count == MAX_METADATA_REDIRECTS {
            return Err(DownloadError::InvalidRepositoryInventory {
                reason: format!(
                    "metadata for `{filename}` exceeded {MAX_METADATA_REDIRECTS} redirects"
                ),
            });
        }

        // A redirect response's Content-Length describes the redirect body,
        // not the immutable file. Small Git-backed Hub metadata omits
        // x-linked-size on its first 307, so follow only the credential-safe
        // same-origin cache URL and require identity continuity at the target.
        let location = headers
            .get(LOCATION)
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| DownloadError::InvalidRepositoryInventory {
                reason: format!("metadata redirect for `{filename}` omitted `location`"),
            })?;
        let target =
            url.join(location)
                .map_err(|error| DownloadError::InvalidRepositoryInventory {
                    reason: format!("metadata redirect for `{filename}` is invalid: {error}"),
                })?;
        let same_origin = target.scheme() == "https"
            && target.host_str() == canonical.host_str()
            && target.port_or_known_default() == canonical.port_or_known_default()
            && target.username().is_empty()
            && target.password().is_none()
            && target.fragment().is_none();
        if !same_origin {
            return Err(DownloadError::InvalidRepositoryInventory {
                reason: format!(
                    "metadata redirect for `{filename}` is not a credential-safe same-origin Hugging Face HTTPS URL"
                ),
            });
        }
        url = target;
    }

    unreachable!("bounded metadata redirect loop always returns")
}

pub(super) fn validate_file_metadata(
    filename: &str,
    expected_revision: &str,
    returned_revision: &str,
    etag: &str,
    size: u64,
) -> Result<ShardIntegrity, DownloadError> {
    validate_repo_filename(filename)?;
    if returned_revision.len() != 40
        || !returned_revision
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
        || !returned_revision.eq_ignore_ascii_case(expected_revision)
    {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "metadata for `{filename}` returned commit `{returned_revision}` instead of `{expected_revision}`"
            ),
        });
    }
    if size == 0 {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!("metadata for `{filename}` reported an empty file"),
        });
    }
    if let Some(cap) = metadata_size_cap(filename) {
        if size > cap {
            return Err(DownloadError::InvalidRepositoryInventory {
                reason: format!("metadata file `{filename}` is {size} bytes; limit is {cap}"),
            });
        }
    }
    let record = ShardIntegrity::from_metadata(filename, etag, size);
    let has_supported_identity = record.sha256.is_some()
        || (record.hf_etag.len() == 40
            && record.hf_etag.bytes().all(|byte| byte.is_ascii_hexdigit()));
    if !has_supported_identity {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!("metadata for `{filename}` has no supported immutable identity"),
        });
    }
    if (filename.ends_with(".safetensors") || filename.ends_with(".gguf")) && !record.is_lfs {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!("model payload `{filename}` has no strong LFS SHA-256 identity"),
        });
    }
    Ok(record)
}

pub(super) fn metadata_size_cap(filename: &str) -> Option<u64> {
    if filename.ends_with(".safetensors") || filename.ends_with(".gguf") {
        None
    } else if matches!(
        filename,
        "tokenizer.json" | "tokenizer.model" | "merges.txt" | "vocab.json"
    ) {
        Some(MAX_HF_TOKENIZER_BYTES)
    } else {
        Some(MAX_HF_SMALL_METADATA_BYTES)
    }
}

pub(super) fn default_revision_for(repo_id: &str) -> &'static str {
    if repo_id == QWEN38_REPOSITORY_ID {
        QWEN38_ACCEPTED_REVISION
    } else {
        DEFAULT_HF_REVISION
    }
}

pub(crate) fn validate_repo_inventory<'a>(
    filenames: impl IntoIterator<Item = &'a str>,
) -> Result<BTreeSet<String>, DownloadError> {
    let mut inventory = BTreeSet::new();
    for filename in filenames {
        if inventory.len() == MAX_HF_REPO_FILES {
            return Err(DownloadError::InvalidRepositoryInventory {
                reason: format!("more than {MAX_HF_REPO_FILES} files"),
            });
        }
        validate_repo_filename(filename)?;
        if !inventory.insert(filename.to_owned()) {
            return Err(DownloadError::InvalidRepositoryInventory {
                reason: format!("duplicate file `{filename}`"),
            });
        }
    }
    Ok(inventory)
}

fn validate_repo_filename(filename: &str) -> Result<(), DownloadError> {
    let path = Path::new(filename);
    let component_count = path.components().count();
    let valid = !filename.is_empty()
        && filename.len() <= crate::input::hf_reference::MAX_HF_FILENAME_BYTES
        && component_count <= crate::input::hf_reference::MAX_HF_FILENAME_COMPONENTS
        && !filename.contains('\\')
        && filename.is_ascii()
        && filename.bytes().all(|byte| !byte.is_ascii_control())
        && !path.is_absolute()
        && path
            .components()
            .all(|component| matches!(component, Component::Normal(_)));
    if valid {
        Ok(())
    } else {
        Err(DownloadError::InvalidRepositoryInventory {
            reason: format!("unsafe file path `{filename}`"),
        })
    }
}

pub(super) fn initial_download_files(
    inventory: &BTreeSet<String>,
) -> Result<Vec<String>, DownloadError> {
    for required in REQUIRED_FILES {
        if !inventory.contains(*required) {
            return Err(DownloadError::InvalidRepositoryInventory {
                reason: format!("required file `{required}` is absent"),
            });
        }
    }
    let has_index = inventory.contains("model.safetensors.index.json");
    if !has_index && !inventory.contains("model.safetensors") {
        return Err(DownloadError::NoModelFiles {
            repo: "selected model repository".to_owned(),
        });
    }

    let mut files = REQUIRED_FILES
        .iter()
        .map(|filename| (*filename).to_owned())
        .collect::<Vec<_>>();
    if has_index {
        files.push("model.safetensors.index.json".to_owned());
    }
    files.extend(
        OPTIONAL_FILES
            .iter()
            .filter(|filename| inventory.contains(**filename))
            .map(|filename| (*filename).to_owned()),
    );
    Ok(files)
}

pub(crate) fn download_file(
    repo: &HubRepo,
    repo_id: &str,
    revision: &str,
    filename: &str,
    progress: Option<hf_hub::progress::Progress>,
) -> Result<PathBuf, DownloadError> {
    let request = repo
        .download_file()
        .filename(filename.to_owned())
        .revision(revision.to_owned());
    let result = match progress {
        Some(progress) => request.progress(progress).send(),
        None => request.send(),
    };
    result.map_err(|error| map_hub_download_error(error, repo_id, &format!("`{filename}`")))
}

/// Snapshot path of one file of a repository pinned at an exact revision,
/// when the standard Hub cache already holds it. Path resolution only: the
/// caller authenticates the bytes.
pub(crate) fn cached_pinned_file(repository: &str, revision: &str, filename: &str) -> Option<PathBuf> {
    validate_repo_filename(filename).ok()?;
    HfModelReference::parse(repository, Some(revision)).ok()?;
    let path = snapshot_dir(repository, revision).join(filename);
    path.is_file().then_some(path)
}

/// Where the Hub cache keeps a revision, whether it is there or not.
pub(crate) fn snapshot_dir(repository: &str, revision: &str) -> PathBuf {
    resolve_hf_cache_dir()
        .join(hub_model_cache_folder(repository))
        .join("snapshots")
        .join(revision)
}

/// Download one file of a repository pinned at an exact revision into the
/// standard Hub cache, publishing coalesced progress to the caller. Returns
/// the snapshot path. `expected_bytes` gates the transfer on free disk
/// space; the caller authenticates the bytes afterwards.
pub(crate) fn download_pinned_file_with_progress(
    repository: &str,
    revision: &str,
    filename: &str,
    expected_bytes: Option<u64>,
    expected_sha256: Option<&str>,
    progress: &mut dyn FnMut(HubTransferProgress),
) -> Result<PathBuf, DownloadError> {
    validate_repo_filename(filename)?;
    HfModelReference::parse(repository, Some(revision))?;
    let cache_dir = resolve_hf_cache_dir();
    let partial = expected_bytes.zip(expected_sha256).map(|(bytes, sha256)| resume::Partial {
        cache_dir: &cache_dir,
        repository,
        revision,
        filename,
        bytes,
        sha256,
    });
    if let Some(bytes) = expected_bytes {
        std::fs::create_dir_all(&cache_dir).map_err(download_failed)?;
        check_exact_disk_preflight(
            format!("pinned `{filename}` from {repository}"),
            &cache_dir,
            // Bytes already on disk need no new space.
            bytes - partial.as_ref().map_or(0, resume::Partial::written),
            None,
        )?;
    }
    let api = build_hub_api(&cache_dir, true)?;
    let repo = hub_model_repo(&api, repository);
    let mut failures = 0;
    let mut reached = 0;
    let path = loop {
        // Keep what an earlier run, or the last attempt, already wrote. The Hub
        // client then only links the finished file into the snapshot, unless
        // another hf2q has done that.
        let result = match &partial {
            Some(partial) => partial.finish(progress).and_then(|_lock| {
                match cached_pinned_file(repository, revision, filename) {
                    Some(path) if path.canonicalize().ok() == partial.blob().canonicalize().ok() => Ok(path),
                    _ => transfer_pinned_file(&repo, repository, revision, filename, progress),
                }
            }),
            None => transfer_pinned_file(&repo, repository, revision, filename, progress),
        };
        let error = match result {
            Ok(path) => break path,
            Err(error) => error,
        };
        let written = partial.as_ref().map_or(0, resume::Partial::written);
        failures = if written > reached { 1 } else { failures + 1 };
        reached = reached.max(written);
        if partial.is_none() || failures > 3 {
            return Err(error);
        }
        tracing::warn!("{error}; retrying `{filename}` with {written} bytes on disk");
        std::thread::sleep(Duration::from_secs(5 * failures));
    };
    let mut snapshot = None;
    bind_snapshot_parent(&mut snapshot, &path, filename, revision)?;
    Ok(path)
}

fn transfer_pinned_file(
    repo: &HubRepo,
    repository: &str,
    revision: &str,
    filename: &str,
    progress: &mut dyn FnMut(HubTransferProgress),
) -> Result<PathBuf, DownloadError> {
    let observer = HubDownloadObserver::new();
    let handler = observer.progress();
    std::thread::scope(|scope| {
        let transfer =
            scope.spawn(|| download_file(repo, repository, revision, filename, Some(handler)));
        let mut publisher = HubTransferPublisher::new(Instant::now());
        loop {
            publisher.poll(&observer, progress);
            if transfer.is_finished() {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let result = transfer.join().map_err(|_| DownloadError::DownloadFailed {
            reason: "native Hugging Face download worker panicked".to_owned(),
        })?;
        publisher.poll(&observer, progress);
        result
    })
}

pub(super) fn bind_snapshot_parent(
    selected: &mut Option<PathBuf>,
    local_file: &Path,
    filename: &str,
    expected_revision: &str,
) -> Result<(), DownloadError> {
    let mut snapshot = local_file.to_path_buf();
    for _ in Path::new(filename).components() {
        if !snapshot.pop() {
            return Err(DownloadError::InvalidRepositoryInventory {
                reason: format!("download path for `{filename}` has no snapshot parent"),
            });
        }
    }
    if snapshot.file_name().and_then(|name| name.to_str()) != Some(expected_revision) {
        return Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "downloaded `{filename}` resolved outside exact snapshot `{expected_revision}`"
            ),
        });
    }
    match selected {
        Some(existing) if existing != &snapshot => Err(DownloadError::InvalidRepositoryInventory {
            reason: format!(
                "downloaded files crossed snapshots `{}` and `{}`",
                existing.display(),
                snapshot.display()
            ),
        }),
        Some(_) => Ok(()),
        None => {
            *selected = Some(snapshot);
            Ok(())
        }
    }
}

/// Resolve an HF auth token from available sources (Story 3.2).
///
/// Resolution order:
/// 1. HF_TOKEN environment variable
/// 2. HUGGING_FACE_HUB_TOKEN environment variable (legacy)
/// 3. The token file: HF_TOKEN_PATH, HF_HOME/token or ~/.cache/huggingface/token
/// 4. Legacy token path (~/.huggingface/token)
pub(crate) fn resolve_auth_token() -> Option<String> {
    let hf_token = std::env::var("HF_TOKEN").ok();
    let legacy_env_token = std::env::var("HUGGING_FACE_HUB_TOKEN").ok();
    let home = home_dir();
    let folder = |name| std::env::var_os(name).filter(|value| !value.is_empty()).map(PathBuf::from);
    let cache_token = folder("HF_TOKEN_PATH")
        .or_else(|| folder("HF_HOME").map(|home| home.join("token")))
        .or_else(|| home.as_ref().map(|home| home.join(".cache").join("huggingface").join("token")));
    let legacy_token = home
        .as_ref()
        .map(|home| home.join(".huggingface").join("token"));

    let resolved = resolve_auth_token_from_inputs(
        hf_token.as_deref(),
        legacy_env_token.as_deref(),
        cache_token.as_deref(),
        legacy_token.as_deref(),
    );
    match resolved {
        Some((token, AuthTokenSource::HfTokenEnv)) => {
            debug!("Using HF_TOKEN from environment");
            Some(token)
        }
        Some((token, AuthTokenSource::LegacyEnv)) => {
            debug!("Using HUGGING_FACE_HUB_TOKEN from environment");
            Some(token)
        }
        Some((token, AuthTokenSource::CacheFile)) => {
            if let Some(path) = cache_token.as_ref() {
                debug!(path = %path.display(), "Using token from cache directory");
            }
            Some(token)
        }
        Some((token, AuthTokenSource::LegacyFile)) => {
            if let Some(path) = legacy_token.as_ref() {
                debug!(path = %path.display(), "Using token from legacy path");
            }
            Some(token)
        }
        None => {
            debug!("No HuggingFace auth token found");
            None
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AuthTokenSource {
    HfTokenEnv,
    LegacyEnv,
    CacheFile,
    LegacyFile,
}

/// Pure auth resolver used by the production environment wrapper and tests.
///
/// Process environment variables are global mutable state. Passing their
/// captured values and the candidate token paths into this helper keeps the
/// precedence contract deterministic without making parallel tests mutate
/// `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`.
fn resolve_auth_token_from_inputs(
    hf_token: Option<&str>,
    legacy_env_token: Option<&str>,
    cache_token_path: Option<&std::path::Path>,
    legacy_token_path: Option<&std::path::Path>,
) -> Option<(String, AuthTokenSource)> {
    if let Some(token) = hf_token.filter(|token| !token.is_empty()) {
        return Some((token.to_owned(), AuthTokenSource::HfTokenEnv));
    }
    if let Some(token) = legacy_env_token.filter(|token| !token.is_empty()) {
        return Some((token.to_owned(), AuthTokenSource::LegacyEnv));
    }
    if let Some(token) = cache_token_path.and_then(read_token_file) {
        return Some((token, AuthTokenSource::CacheFile));
    }
    legacy_token_path
        .and_then(read_token_file)
        .map(|token| (token, AuthTokenSource::LegacyFile))
}

/// Read a token from a file, returning None if the file doesn't exist or is empty.
fn read_token_file(path: &std::path::Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Resolve the hf-hub cache directory.
///
/// Resolution order (mirrors hf-hub's own logic):
/// 1. `HF_HUB_CACHE` env var
/// 2. `HF_HOME` env var + `/hub`
/// 3. `XDG_CACHE_HOME` env var + `/huggingface/hub`
/// 4. `~/.cache/huggingface/hub`
pub(crate) fn resolve_hf_cache_dir() -> PathBuf {
    let hf_hub_cache = std::env::var("HF_HUB_CACHE").ok();
    let hf_home = std::env::var("HF_HOME").ok();
    let xdg_cache_home = std::env::var("XDG_CACHE_HOME").ok();
    let home = home_dir();
    resolve_hf_cache_dir_from_inputs(
        hf_hub_cache.as_deref(),
        hf_home.as_deref(),
        xdg_cache_home.as_deref(),
        home.as_deref(),
    )
}

/// Canonical Hugging Face cache root used by bounded read-only local
/// inventory. This performs path resolution only and creates nothing.
pub(crate) fn hf_hub_cache_dir() -> PathBuf {
    resolve_hf_cache_dir()
}

/// Pure cache-path resolver used by the production environment wrapper and
/// deterministic tests. Keeping process-global environment access outside
/// this function prevents parallel unit tests from changing one another's
/// inputs.
fn resolve_hf_cache_dir_from_inputs(
    hf_hub_cache: Option<&str>,
    hf_home: Option<&str>,
    xdg_cache_home: Option<&str>,
    home: Option<&std::path::Path>,
) -> PathBuf {
    if let Some(value) = hf_hub_cache.filter(|value| !value.is_empty()) {
        return PathBuf::from(value);
    }
    if let Some(value) = hf_home.filter(|value| !value.is_empty()) {
        return PathBuf::from(value).join("hub");
    }
    if let Some(value) = xdg_cache_home.filter(|value| !value.is_empty()) {
        return PathBuf::from(value).join("huggingface").join("hub");
    }
    home.map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"))
        .join(".cache")
        .join("huggingface")
        .join("hub")
}

/// Get the user's home directory.
fn home_dir() -> Option<PathBuf> {
    std::env::var("HOME")
        .ok()
        .map(PathBuf::from)
        .or_else(|| std::env::var("USERPROFILE").ok().map(PathBuf::from))
}
