//! Bounded local hf2q artifact discovery for diagnostic chat.
//!
//! Receipt/cache entries retain their existing digest authority. Split documents
//! describe only unverified local membership: their declared hashes never
//! become payload authentication, cache identity, or diagnostic activation.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use crate::convert::receipt::{ConversionReceipt, SourceReceipt, CONVERSION_RECEIPT_SCHEMA_VERSION};
use crate::core::split_artifact::{
    is_private_split_directory, is_split_document_path, resolve_split_bundle, ResolvedSplitBundle,
    SPLIT_MANIFEST_FILE,
};
use crate::serve::cache::{cache_model_path, CacheManifest, ModelEntry, QuantEntry};
use crate::serve::quant_select::QuantType;

mod verification;

pub use verification::{verify_local_artifact, LocalVerificationReceipt, LocalVerificationRequest};

const RECEIPT_SUFFIX: &str = ".gguf.receipt.json";
const MAX_ROOTS: usize = 9;
const MAX_RECEIPT_BYTES: u64 = 1024 * 1024;
const MAX_SCAN_DEPTH: usize = 6;
const MAX_DIRECTORY_ENTRIES: usize = 4096;
const MAX_RECEIPTS: usize = 512;
const MAX_CANDIDATES: usize = 512;
const MAX_WARNINGS: usize = 32;
const MAX_PUBLIC_NAME_CHARS: usize = 255;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LocalArtifactProvenance {
    ConversionReceipt,
    ManagedCache,
    UnverifiedSplit,
}

impl LocalArtifactProvenance {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConversionReceipt => "local_receipt",
            Self::ManagedCache => "local_cache",
            Self::UnverifiedSplit => "unverified-local",
        }
    }

    const fn precedence(self) -> u8 {
        match self {
            Self::ConversionReceipt => 0,
            Self::ManagedCache => 1,
            Self::UnverifiedSplit => 2,
        }
    }
}

/// Server-private paths and digest authority. Split entries have no file SHA.
#[derive(Clone, Debug)]
pub struct LocalGgufArtifact {
    pub repository: String,
    pub revision: String,
    pub filename: String,
    pub root: PathBuf,
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: Option<String>,
    pub quant_hint: String,
    pub quant: Option<QuantType>,
    pub selectable: bool,
    pub unavailable_reason: Option<String>,
    pub provenance: LocalArtifactProvenance,
    pub(crate) split_bundle: Option<Arc<ResolvedSplitBundle>>,
}

#[derive(Clone, Debug, Default)]
pub struct LocalArtifactCatalog {
    pub artifacts: Vec<LocalGgufArtifact>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
struct LocalArtifactRoot {
    /// Absolute lexical path. It may not exist at server startup; every scan
    /// resolves and validates it without following a symlink root.
    path: PathBuf,
}

#[derive(Clone, Debug, Default)]
pub struct LocalArtifactInventory {
    roots: Vec<LocalArtifactRoot>,
}

impl LocalArtifactInventory {
    /// Track the server startup directory's `models/` plus explicitly
    /// configured roots. A conventional root may be created after startup;
    /// explicit roots must already be safe directories so typos fail loudly.
    pub fn for_serve(explicit_roots: &[PathBuf]) -> Result<Self> {
        if explicit_roots.len() + 2 > MAX_ROOTS {
            bail!("at most {} local model roots may be configured", MAX_ROOTS);
        }
        let cwd = std::env::current_dir().context("resolve server working directory")?;
        let mut roots = vec![
            LocalArtifactRoot {
                path: lexical_absolute(&cwd.join("models"), &cwd)?,
            },
            LocalArtifactRoot {
                path: lexical_absolute(&crate::model_spec::managed_model_root()?, &cwd)?,
            },
        ];
        for path in explicit_roots {
            let absolute = lexical_absolute(path, &cwd)?;
            validate_existing_root(&absolute)?;
            roots.push(LocalArtifactRoot { path: absolute });
        }
        roots.sort_by(|left, right| left.path.cmp(&right.path));
        roots.dedup_by(|left, right| left.path == right.path);
        Ok(Self { roots })
    }

    #[cfg(test)]
    fn for_test(roots: Vec<PathBuf>) -> Self {
        let cwd = std::env::current_dir().unwrap();
        Self {
            roots: roots
                .into_iter()
                .map(|path| LocalArtifactRoot {
                    path: lexical_absolute(&path, &cwd).unwrap(),
                })
                .collect(),
        }
    }

    /// Discover one repository, or every repository when `repository` is
    /// `None`. The cache snapshot must come from the server's canonical cache
    /// root; cache entries outside that layout are rejected.
    pub fn discover(
        &self,
        repository: Option<&str>,
        cache: Option<(&Path, &CacheManifest)>,
    ) -> LocalArtifactCatalog {
        let mut artifacts = BTreeMap::<String, LocalGgufArtifact>::new();
        let mut conflicts = BTreeSet::<String>::new();
        let mut warnings = Vec::new();
        if let Some((root, manifest)) = cache {
            for model in manifest.models.values() {
                if repository.is_none_or(|expected| expected == model.repo_id) {
                    discover_cache_model(
                        root,
                        model,
                        &mut artifacts,
                        &mut conflicts,
                        &mut warnings,
                    );
                }
            }
        }
        for root in &self.roots {
            discover_receipts(
                root,
                repository,
                &mut artifacts,
                &mut conflicts,
                &mut warnings,
            );
            if artifacts.len() >= MAX_CANDIDATES {
                push_warning(&mut warnings, "local artifact candidate limit reached");
                break;
            }
        }
        let mut artifacts = artifacts.into_values().collect::<Vec<_>>();
        artifacts.sort_by(|left, right| {
            (!left.selectable)
                .cmp(&(!right.selectable))
                .then_with(|| {
                    left.provenance
                        .precedence()
                        .cmp(&right.provenance.precedence())
                })
                .then_with(|| left.repository.cmp(&right.repository))
                .then_with(|| left.quant_hint.cmp(&right.quant_hint))
                .then_with(|| left.bytes.cmp(&right.bytes))
                .then_with(|| left.filename.cmp(&right.filename))
        });
        LocalArtifactCatalog {
            artifacts,
            warnings,
        }
    }
}

fn lexical_absolute(path: &Path, cwd: &Path) -> Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    bail!("local model root escapes the filesystem root");
                }
            }
            Component::Normal(value) => normalized.push(value),
        }
    }
    if !normalized.is_absolute() {
        bail!("local model root did not resolve to an absolute path");
    }
    Ok(normalized)
}

fn validate_existing_root(path: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path)
        .with_context(|| format!("inspect local model root {}", path.display()))?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        bail!(
            "local model root must be a non-symlink directory: {}",
            path.display()
        );
    }
    Ok(())
}

fn canonical_scan_root(root: &LocalArtifactRoot) -> Option<PathBuf> {
    let metadata = fs::symlink_metadata(&root.path).ok()?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return None;
    }
    root.path.canonicalize().ok()
}
/// Discovery-only classification shared by cache, inventory, and completion.
/// No declared digest is promoted into an authenticated file identity.
#[derive(Default)]
pub(crate) struct SplitDirectoryArtifacts {
    pub(crate) bundles: Vec<(PathBuf, Arc<ResolvedSplitBundle>)>,
    governed: BTreeSet<PathBuf>,
    manifest_claimed: bool,
}

impl SplitDirectoryArtifacts {
    pub(crate) fn governs(&self, path: &Path) -> bool {
        let payload = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| {
                name.strip_suffix(".receipt.json")
                    .or_else(|| name.strip_suffix(".hf2q.json"))
            })
            .map(|name| path.with_file_name(name));
        self.governed.contains(path)
            || payload.as_ref().is_some_and(|path| self.governed.contains(path))
            // A broken claimed portable set must not expose its partial native
            // members. Do not use any unvalidated document-provided filenames.
            || (self.manifest_claimed
                && (canonical_split_shard(path).is_some()
                    || payload.as_deref().is_some_and(|path| canonical_split_shard(path).is_some())
                    || path.file_name().is_some_and(|name| name == "mmproj.gguf")
                    || payload.as_deref().and_then(Path::file_name).is_some_and(|name| name == "mmproj.gguf")))
    }
}

pub(crate) fn is_private_split_path(path: &Path) -> bool {
    path.components()
        .any(|component| is_private_split_directory(component.as_os_str()))
}

fn canonical_split_shard(path: &Path) -> Option<u32> {
    let stem = path.file_name()?.to_str()?.strip_suffix(".gguf")?;
    let (prefix, count) = stem.rsplit_once("-of-")?;
    let (name, ordinal) = prefix.rsplit_once('-')?;
    if name.is_empty()
        || ordinal.len() != 5
        || count.len() != 5
        || !ordinal
            .bytes()
            .chain(count.bytes())
            .all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let ordinal = ordinal.parse::<u32>().ok()?;
    let count = count.parse::<u32>().ok()?;
    (ordinal > 0 && ordinal <= count && count <= 65535).then_some(ordinal)
}

pub(crate) fn is_nonfirst_split_shard(path: &Path) -> bool {
    canonical_split_shard(path).is_some_and(|ordinal| ordinal > 1)
}

pub(crate) fn split_directory_artifacts(directory: &Path) -> SplitDirectoryArtifacts {
    let mut result = SplitDirectoryArtifacts::default();
    if is_private_split_path(directory) {
        return result;
    }
    let Ok(entries) = fs::read_dir(directory) else {
        return result;
    };
    let mut documents = entries
        .take(MAX_DIRECTORY_ENTRIES)
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .filter(|path| is_split_document_path(path))
        .collect::<Vec<_>>();
    let portable_manifest = directory.join(SPLIT_MANIFEST_FILE);
    result.manifest_claimed = fs::symlink_metadata(&portable_manifest).is_ok();
    // A complete set can contain more members than the directory scan limit.
    // Its canonical manifest must govern them regardless of enumeration order.
    if result.manifest_claimed && !documents.contains(&portable_manifest) {
        documents.push(portable_manifest);
    }
    documents.sort();
    let mut manifests = BTreeSet::new();
    for document in documents {
        let Ok(Some(bundle)) = resolve_split_bundle(&document) else {
            continue;
        };
        if !manifests.insert(bundle.manifest_path().to_path_buf()) {
            continue;
        }
        let parent = bundle.generation_dir();
        for shard in &bundle.manifest().text.shards {
            result.governed.insert(parent.join(&shard.name));
        }
        for companion in &bundle.manifest().companions {
            result.governed.insert(parent.join(&companion.file.name));
        }
        for evidence in &bundle.manifest().evidence {
            result.governed.insert(parent.join(&evidence.name));
        }
        if let Some(receipt) = bundle.conversion_receipt_path() {
            result.governed.insert(receipt.to_path_buf());
        }
        result.bundles.push((document, Arc::new(bundle)));
    }
    result
}

/// Stable discovery identity across descriptor replacement or portable member
/// count changes. This is a local endpoint key, never a content digest.
pub(crate) fn split_bundle_inventory_key(bundle: &ResolvedSplitBundle) -> &Path {
    match bundle.generation_dir().parent() {
        Some(logical)
            if logical
                .parent()
                .and_then(Path::file_name)
                .is_some_and(|name| name == crate::core::split_artifact::SPLIT_GENERATIONS_DIR) =>
        {
            logical
        }
        _ => bundle.manifest_path(),
    }
}

/// A source claim applies only to this exact selected manifest, not to
/// whatever generation a public descriptor may point to after discovery.
pub(crate) fn split_conversion_receipt(
    bundle: &ResolvedSplitBundle,
) -> Result<Option<ConversionReceipt>> {
    bundle
        .conversion_receipt_path()
        .map(|path| -> Result<ConversionReceipt> {
            let bytes =
                crate::core::bounded_file::read_bounded_regular_nofollow(path, MAX_RECEIPT_BYTES)?
                    .context("split conversion receipt is not a bounded regular file")?;
            let receipt: ConversionReceipt = serde_json::from_slice(&bytes)?;
            match &receipt.source {
                SourceReceipt::Remote(_) => validate_receipt_identity(&receipt)?,
                SourceReceipt::Local(_) => validate_converter_output_identity(&receipt)?,
            }
            if receipt.schema_version != CONVERSION_RECEIPT_SCHEMA_VERSION {
                bail!("unsupported split conversion receipt schema");
            }
            let manifest_bytes = crate::core::bounded_file::read_bounded_regular_nofollow(
                bundle.manifest_path(),
                crate::core::split_artifact::MAX_MANIFEST_BYTES,
            )?
            .context("split manifest changed after discovery")?;
            let current_manifest: crate::core::split_artifact::SplitBundleManifest =
                serde_json::from_slice(&manifest_bytes)?;
            use sha2::{Digest, Sha256};
            if &current_manifest != bundle.manifest()
                || receipt.output.size != manifest_bytes.len() as u64
                || receipt.output.sha256 != hex::encode(Sha256::digest(&manifest_bytes))
            {
                bail!("split conversion receipt no longer binds the selected manifest");
            }
            Ok(receipt)
        })
        .transpose()
}

fn inspect_split_bundle(
    root: &Path,
    document: &Path,
    bundle: Arc<ResolvedSplitBundle>,
    expected_repository: Option<&str>,
) -> Result<Option<LocalGgufArtifact>> {
    if !bundle.manifest_path().starts_with(root) {
        bail!("split artifact escapes configured model root");
    }
    let receipt = split_conversion_receipt(&bundle)?;
    if expected_repository.is_some_and(|expected| {
        receipt
            .as_ref()
            .is_none_or(|receipt| receipt.source.as_remote().is_none_or(|source| source.repository_id != expected))
    }) {
        return Ok(None);
    }
    let bytes = bundle
        .manifest()
        .text
        .shards
        .iter()
        .try_fold(0_u64, |total, shard| {
            total
                .checked_add(shard.bytes)
                .context("split model size overflow")
        })?;
    let filename = document
        .file_name()
        .and_then(|name| name.to_str())
        .context("split document filename is not UTF-8")?
        .to_owned();
    let (repository, revision) = receipt
        .as_ref()
        .and_then(|receipt| receipt.source.as_remote())
        .map(|source| (source.repository_id.clone(), source.revision.clone()))
        .unwrap_or_else(|| ("?".into(), "?".into()));
    Ok(Some(LocalGgufArtifact {
        repository,
        revision,
        filename,
        root: root.to_path_buf(),
        path: bundle.first_shard_path().to_path_buf(),
        bytes,
        sha256: None,
        quant_hint: bundle.manifest().profile.clone(),
        quant: None,
        selectable: false,
        unavailable_reason: Some(
            "Unverified local split GGUF; diagnostic serving is not supported".into(),
        ),
        provenance: LocalArtifactProvenance::UnverifiedSplit,
        split_bundle: Some(bundle),
    }))
}

fn discover_receipts(
    root: &LocalArtifactRoot,
    repository: Option<&str>,
    artifacts: &mut BTreeMap<String, LocalGgufArtifact>,
    conflicts: &mut BTreeSet<String>,
    warnings: &mut Vec<String>,
) {
    let Some(canonical_root) = canonical_scan_root(root) else {
        return;
    };
    if is_private_split_path(&canonical_root) {
        return;
    }
    let mut queue = VecDeque::from([(canonical_root.clone(), 0usize)]);
    let mut visited = 0usize;
    let mut receipts = 0usize;
    while let Some((directory, depth)) = queue.pop_front() {
        if visited >= MAX_DIRECTORY_ENTRIES || receipts >= MAX_RECEIPTS {
            push_warning(warnings, "local receipt scan reached its bounded limit");
            break;
        }
        let Ok(read_dir) = fs::read_dir(&directory) else {
            continue;
        };
        let mut entries = read_dir
            .filter_map(std::result::Result::ok)
            .collect::<Vec<_>>();
        entries.sort_by_key(|entry| entry.file_name());
        let split = split_directory_artifacts(&directory);
        for (document, bundle) in &split.bundles {
            if artifacts.len() >= MAX_CANDIDATES {
                push_warning(warnings, "local artifact candidate limit reached");
                return;
            }
            match inspect_split_bundle(&canonical_root, document, Arc::clone(bundle), repository) {
                Ok(Some(artifact)) => insert_artifact(artifacts, conflicts, artifact, warnings),
                Ok(None) => {}
                Err(error) => {
                    tracing::debug!(%error, "ignored invalid split artifact receipt");
                }
            }
        }
        for entry in entries {
            if is_private_split_directory(&entry.file_name()) {
                continue;
            }
            visited += 1;
            if visited > MAX_DIRECTORY_ENTRIES {
                break;
            }
            let Ok(metadata) = fs::symlink_metadata(entry.path()) else {
                continue;
            };
            if metadata.file_type().is_symlink() {
                continue;
            }
            if metadata.is_dir() {
                if depth < MAX_SCAN_DEPTH {
                    queue.push_back((entry.path(), depth + 1));
                }
                continue;
            }
            if split.governs(&entry.path())
                || entry
                    .path()
                    .file_name()
                    .and_then(|name| name.to_str())
                    .and_then(|name| name.strip_suffix(".receipt.json"))
                    .is_some_and(|name| is_nonfirst_split_shard(Path::new(name)))
            {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !metadata.is_file() || !name.ends_with(RECEIPT_SUFFIX) {
                continue;
            }
            receipts += 1;
            if metadata.len() > MAX_RECEIPT_BYTES {
                push_warning(warnings, "ignored an oversized local conversion receipt");
                continue;
            }
            match inspect_receipt(&canonical_root, &entry.path(), repository) {
                Ok(Some(artifact)) => insert_artifact(artifacts, conflicts, artifact, warnings),
                Ok(None) => {}
                Err(error) => {
                    tracing::debug!(receipt = %entry.path().display(), %error, "ignored invalid local artifact receipt");
                    push_warning(warnings, "ignored an invalid local conversion receipt");
                }
            }
            if artifacts.len() >= MAX_CANDIDATES {
                return;
            }
        }
    }
}

fn inspect_receipt(
    root: &Path,
    receipt_path: &Path,
    expected_repository: Option<&str>,
) -> Result<Option<LocalGgufArtifact>> {
    let bytes =
        crate::core::bounded_file::read_bounded_regular_nofollow(receipt_path, MAX_RECEIPT_BYTES)
            .context("read receipt")?
            .context("receipt is not one stable bounded regular file")?;
    let receipt: ConversionReceipt =
        serde_json::from_slice(&bytes).context("invalid JSON/schema")?;
    let Some(source) = receipt.source.as_remote() else {
        return Ok(None);
    };
    if receipt.schema_version != CONVERSION_RECEIPT_SCHEMA_VERSION
        || expected_repository.is_some_and(|expected| expected != source.repository_id)
    {
        return Ok(None);
    }
    validate_receipt_identity(&receipt)?;
    let receipt_name = receipt_path
        .file_name()
        .and_then(|name| name.to_str())
        .context("receipt filename is not UTF-8")?;
    let artifact_name = receipt_name
        .strip_suffix(".receipt.json")
        .context("receipt does not name a sibling GGUF")?;
    validate_public_name(artifact_name)?;
    let artifact_path = receipt_path.with_file_name(artifact_name);
    let metadata = fs::symlink_metadata(&artifact_path).context("sibling GGUF is missing")?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        bail!("sibling GGUF must be a non-symlink regular file");
    }
    if metadata.len() != receipt.output.size {
        bail!("sibling GGUF size no longer matches receipt");
    }
    let canonical = artifact_path
        .canonicalize()
        .context("canonicalize sibling GGUF")?;
    if !canonical.starts_with(root) {
        bail!("sibling GGUF escapes configured model root");
    }

    // `output.path` is deliberately not dereferenced: receipts are movable
    // beside their exact digest-bound GGUF. The sibling filename, root
    // containment, size, and deferred SHA authority define activation.
    let receipt_quant = QuantType::from_canonical_str(&receipt.quant_selector).ok();
    let quant_hint = bounded_quant_hint(&receipt.quant_selector)?;
    let (quant, selectable, unavailable_reason) = match receipt_quant {
        Some(expected) => {
            let header = crate::inference::gguf_storage::open(&canonical)
                .context("cannot parse supported GGUF header")?;
            crate::core::provenance::artifact_identity::require_file_authority(&header)?;
            crate::inference::gguf_storage::plan(&header)
                .context("cannot plan supported GGUF storage")?;
            let actual = header
                .metadata_u32("general.file_type")
                .and_then(quant_from_file_type);
            if actual != Some(expected) {
                bail!("receipt quant does not match GGUF header");
            }
            (Some(expected), true, None)
        }
        None => (
            None,
            false,
            Some("GGUF quant is not supported by the current mlx-native diagnostic loader".into()),
        ),
    };
    Ok(Some(LocalGgufArtifact {
        repository: source.repository_id.clone(),
        revision: source.revision.to_ascii_lowercase(),
        filename: artifact_name.to_owned(),
        root: root.to_path_buf(),
        path: canonical,
        bytes: receipt.output.size,
        sha256: Some(receipt.output.sha256.to_ascii_lowercase()),
        quant_hint,
        quant,
        selectable,
        unavailable_reason,
        provenance: LocalArtifactProvenance::ConversionReceipt,
        split_bundle: None,
    }))
}

fn validate_converter_output_identity(receipt: &ConversionReceipt) -> Result<()> {
    if receipt.converter.package != "hf2q" {
        bail!("receipt is not an hf2q conversion receipt");
    }
    if !is_hex(&receipt.converter.git_commit, 40) || !is_hex(&receipt.output.sha256, 64) {
        bail!("receipt contains malformed immutable identity");
    }
    Ok(())
}

pub(crate) fn validate_receipt_identity(receipt: &ConversionReceipt) -> Result<()> {
    validate_converter_output_identity(receipt)?;
    let source = receipt.source.as_remote()
        .context("local source snapshots cannot authorize a Hugging Face checkpoint")?;
    if source.repository_type != "model"
        || !crate::serve::auto_pipeline::looks_like_hf_repo_id(&source.repository_id)
    {
        bail!("receipt is not an hf2q Hugging Face model-conversion receipt");
    }
    if !is_hex(&source.revision, 40)
        || !is_hex(&source.bundle_sha256, 64)
    {
        bail!("receipt contains malformed immutable identity");
    }
    Ok(())
}

fn discover_cache_model(
    cache_root: &Path,
    model: &ModelEntry,
    artifacts: &mut BTreeMap<String, LocalGgufArtifact>,
    conflicts: &mut BTreeSet<String>,
    warnings: &mut Vec<String>,
) {
    if model.repo_id.is_empty()
        || !crate::serve::auto_pipeline::looks_like_hf_repo_id(&model.repo_id)
    {
        return;
    }
    let Ok(canonical_root) = cache_root.canonicalize() else {
        return;
    };
    if is_private_split_path(&canonical_root) {
        return;
    }
    for (quant_name, entry) in &model.quantizations {
        let Ok(quant) = QuantType::from_canonical_str(quant_name) else {
            continue;
        };
        if !entry.quant_type.eq_ignore_ascii_case(quant.as_str()) || !is_hex(&entry.sha256, 64) {
            continue;
        }
        let Ok(expected) = cache_model_path(&canonical_root, &model.repo_id, quant) else {
            continue;
        };
        let Ok(metadata) = fs::symlink_metadata(&entry.gguf_path) else {
            continue;
        };
        if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() != entry.bytes
        {
            push_warning(warnings, "ignored a stale managed-cache artifact");
            continue;
        }
        let Ok(canonical) = entry.gguf_path.canonicalize() else {
            continue;
        };
        let legacy =
            crate::serve::cache::legacy_cache_model_path(&canonical_root, &model.repo_id, quant);
        if canonical != expected && canonical != legacy {
            push_warning(
                warnings,
                "ignored a managed-cache artifact outside canonical layout",
            );
            continue;
        }
        if canonical == legacy && !legacy_cache_authority_matches(&legacy, model, quant_name, entry)
        {
            push_warning(
                warnings,
                "ignored a legacy cache artifact without matching repository and quant companions",
            );
            continue;
        }
        let Ok(header) = crate::inference::gguf_storage::open(&canonical) else {
            continue;
        };
        if crate::core::provenance::artifact_identity::require_file_authority(&header).is_err() {
            push_warning(warnings, "ignored a split set without whole-set managed authority");
            continue;
        }
        if crate::inference::gguf_storage::plan(&header).is_err() {
            push_warning(warnings, "ignored a managed-cache artifact with invalid storage");
            continue;
        }
        if header
            .metadata_u32("general.file_type")
            .and_then(quant_from_file_type)
            != Some(quant)
        {
            continue;
        }
        insert_artifact(
            artifacts,
            conflicts,
            LocalGgufArtifact {
                repository: model.repo_id.clone(),
                revision: bounded_cache_revision(&model.revision),
                filename: "model.gguf".into(),
                root: canonical_root.clone(),
                path: canonical,
                bytes: entry.bytes,
                sha256: Some(entry.sha256.to_ascii_lowercase()),
                quant_hint: quant.as_str().to_owned(),
                quant: Some(quant),
                selectable: true,
                unavailable_reason: None,
                provenance: LocalArtifactProvenance::ManagedCache,
                split_bundle: None,
            },
            warnings,
        );
    }
}

fn legacy_cache_authority_matches(
    artifact: &Path,
    model: &ModelEntry,
    quant_name: &str,
    entry: &QuantEntry,
) -> bool {
    const MAX_CACHE_COMPANION_BYTES: u64 = 1024 * 1024;
    let Some(quant_dir) = artifact.parent() else {
        return false;
    };
    let Some(model_dir) = quant_dir.parent().and_then(Path::parent) else {
        return false;
    };
    let repo_meta = crate::core::bounded_file::read_bounded_regular_nofollow(
        &model_dir.join("repo_meta.json"),
        MAX_CACHE_COMPANION_BYTES,
    )
    .ok()
    .flatten()
    .and_then(|bytes| serde_json::from_slice::<ModelEntry>(&bytes).ok());
    let quant_meta = crate::core::bounded_file::read_bounded_regular_nofollow(
        &quant_dir.join("manifest.json"),
        MAX_CACHE_COMPANION_BYTES,
    )
    .ok()
    .flatten()
    .and_then(|bytes| serde_json::from_slice::<QuantEntry>(&bytes).ok());
    repo_meta.is_some_and(|authority| {
        authority.repo_id == model.repo_id
            && authority.revision == model.revision
            && authority.quantizations.get(quant_name) == Some(entry)
    }) && quant_meta.as_ref() == Some(entry)
}

fn insert_artifact(
    artifacts: &mut BTreeMap<String, LocalGgufArtifact>,
    conflicts: &mut BTreeSet<String>,
    artifact: LocalGgufArtifact,
    warnings: &mut Vec<String>,
) {
    let key = if let Some(bundle) = &artifact.split_bundle {
        format!(
            "split\0{}",
            hex::encode(
                split_bundle_inventory_key(bundle)
                    .as_os_str()
                    .as_encoded_bytes()
            )
        )
    } else if let Some(sha256) = artifact.sha256.as_deref() {
        format!("{}\0{}", artifact.repository, sha256)
    } else {
        return;
    };
    if conflicts.contains(&key) {
        return;
    }
    if let Some(existing) = artifacts.get(&key) {
        if existing.split_bundle.is_some() && artifact.split_bundle.is_some() {
            // Retain the first complete snapshot of this logical artifact;
            // an overlapping scan root may observe a newer generation.
            return;
        }
        if existing.bytes != artifact.bytes || existing.quant != artifact.quant {
            artifacts.remove(&key);
            conflicts.insert(key);
            push_warning(warnings, "ignored conflicting local artifact authorities");
            return;
        }
        if existing.provenance.precedence() <= artifact.provenance.precedence() {
            return;
        }
    }
    artifacts.insert(key, artifact);
}

fn validate_public_name(value: &str) -> Result<()> {
    if value.is_empty()
        || value.chars().count() > MAX_PUBLIC_NAME_CHARS
        || value.chars().any(char::is_control)
        || value.contains('/')
        || value.contains('\\')
    {
        bail!("artifact filename is not safe for display");
    }
    Ok(())
}

fn bounded_quant_hint(value: &str) -> Result<String> {
    if value.is_empty()
        || value.len() > 32
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        bail!("receipt quant selector is malformed");
    }
    Ok(value.to_ascii_uppercase())
}

fn bounded_cache_revision(value: &str) -> String {
    if is_hex(value, 40) {
        value.to_ascii_lowercase()
    } else {
        "local".into()
    }
}

fn push_warning(warnings: &mut Vec<String>, warning: &str) {
    if warnings.len() < MAX_WARNINGS {
        warnings.push(warning.to_owned());
    }
}

fn is_hex(value: &str, length: usize) -> bool {
    value.len() == length && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

pub(super) fn quant_from_file_type(file_type: u32) -> Option<QuantType> {
    QuantType::from_gguf_file_type(file_type)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod split_tests;
