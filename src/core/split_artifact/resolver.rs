use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::filesystem::{Directory, OpenedFile};
use super::{
    invalid, is_split_document_path, logical_key, BundleFileRecord, SplitArtifactError,
    SplitBundleManifest, SplitBundlePublication, MANIFEST_KIND, MAX_MANIFEST_BYTES,
    MAX_PUBLICATION_BYTES, PUBLICATION_KIND, SPLIT_CONVERSION_RECEIPT_FILE, SPLIT_GENERATIONS_DIR,
    SPLIT_MANIFEST_FILE,
};

/// One unverified-local snapshot. Handles keep the selected generation alive;
/// readers never re-resolve a mutable descriptor to obtain another member.
pub(crate) struct ResolvedSplitBundle {
    manifest: SplitBundleManifest,
    manifest_path: PathBuf,
    first_shard: PathBuf,
    projector: Option<PathBuf>,
    receipt: Option<PathBuf>,
    generation_dir: PathBuf,
    _directories: Vec<Directory>,
    _files: Vec<OpenedFile>,
}

impl std::fmt::Debug for ResolvedSplitBundle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedSplitBundle")
            .field("authority", &"unverified-local")
            .field("manifest", &self.manifest)
            .field("manifest_path", &self.manifest_path)
            .field("generation_dir", &self.generation_dir)
            .finish_non_exhaustive()
    }
}

impl ResolvedSplitBundle {
    pub(crate) fn manifest(&self) -> &SplitBundleManifest {
        &self.manifest
    }
    pub(crate) fn manifest_path(&self) -> &Path {
        &self.manifest_path
    }
    pub(crate) fn first_shard_path(&self) -> &Path {
        &self.first_shard
    }
    pub(crate) fn projector_path(&self) -> Option<&Path> {
        self.projector.as_deref()
    }
    pub(crate) fn conversion_receipt_path(&self) -> Option<&Path> {
        self.receipt.as_deref()
    }
    pub(crate) fn generation_dir(&self) -> &Path {
        &self.generation_dir
    }

    /// Bind a payload verifier to the same descriptor-relative snapshot as
    /// discovery. Do not resolve a mutable descriptor a second time.
    pub(crate) fn member(&self, name: &str) -> Result<&OpenedFile, SplitArtifactError> {
        let member = self._files.iter()
            .find(|file| file.path.parent() == Some(self.generation_dir.as_path())
                && file.path.file_name().and_then(|s| s.to_str()) == Some(name))
            .ok_or_else(|| invalid(format!("missing retained split member {name}")))?;
        member.validate_at(self._directories.last().expect("generation directory"))?;
        Ok(member)
    }
}

pub(crate) fn resolve_split_bundle(
    path: &Path,
) -> Result<Option<ResolvedSplitBundle>, SplitArtifactError> {
    if !is_split_document_path(path) {
        return Ok(None);
    }
    let parent_path = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent = Directory::open_root(parent_path)?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| invalid("split document leaf must be UTF-8"))?;
    let document = parent.open_snapshot_file(name)?;
    // Inspect only the small discriminator first; the full typed parse below
    // rejects unknown fields and unsupported versions.
    let bytes = document.read_snapshot_bounded(if name == SPLIT_MANIFEST_FILE {
        MAX_MANIFEST_BYTES
    } else {
        MAX_PUBLICATION_BYTES
    })?;
    #[derive(serde::Deserialize)]
    struct DocumentKind<'a> {
        #[serde(borrow)]
        kind: std::borrow::Cow<'a, str>,
    }
    let discriminator: DocumentKind<'_> = serde_json::from_slice(&bytes)?;
    let kind = discriminator.kind.as_ref();
    let mut files = Vec::new();
    let mut directories = vec![parent];
    let (manifest, manifest_record, receipt_record) = match kind {
        PUBLICATION_KIND => {
            if bytes.len() as u64 > MAX_PUBLICATION_BYTES {
                return Err(invalid("public split descriptor exceeds 64 KiB"));
            }
            let publication: SplitBundlePublication = serde_json::from_slice(&bytes)?;
            publication.validate()?;
            let store = directories[0].child(SPLIT_GENERATIONS_DIR)?;
            let logical = store.child(&logical_key(name)?)?;
            let generation = logical.child(&publication.generation)?;
            directories.extend([store, logical, generation]);
            let generation = directories.last().expect("generation directory");
            let manifest_file = generation.open_file(SPLIT_MANIFEST_FILE)?;
            let manifest_bytes =
                manifest_file.read_binding(&publication.manifest, MAX_MANIFEST_BYTES)?;
            let manifest: SplitBundleManifest = serde_json::from_slice(&manifest_bytes)?;
            if manifest.generation != publication.generation {
                return Err(invalid(
                    "descriptor and portable manifest generations disagree",
                ));
            }
            files.push(document);
            files.push(manifest_file);
            (
                manifest,
                publication.manifest,
                publication.conversion_receipt,
            )
        }
        MANIFEST_KIND => {
            if name != SPLIT_MANIFEST_FILE {
                return Err(invalid("portable manifest must use its canonical filename"));
            }
            let manifest: SplitBundleManifest = serde_json::from_slice(&bytes)?;
            let record = BundleFileRecord {
                name: name.to_owned(),
                bytes: bytes.len() as u64,
                sha256: hex::encode(Sha256::digest(&bytes)),
            };
            files.push(document);
            (manifest, record, None)
        }
        _ => return Err(invalid("unknown split document kind")),
    };
    manifest.validate()?;
    let generation = directories.last().expect("at least the manifest parent");
    for record in manifest.files() {
        let extra = manifest.companions.iter().find(|extra| &extra.file == record);
        let drafter = extra.is_some_and(|extra| extra.role == super::SplitCompanionRole::DsparkDrafter)
            && manifest.text.architecture == "deepseek41";
        let member = match generation.open_file(&record.name) {
            // The model runs without it; its loader tells the user.
            Err(SplitArtifactError::Io { source, .. })
                if source.kind() == std::io::ErrorKind::NotFound && extra.is_some() => continue,
            // DeepSeek-V4.1 judges whatever drafter lies here by its tensors.
            Err(_) if drafter => continue,
            member => member?,
        };
        if let Err(error) = member.check_record(record) {
            if drafter {
                continue;
            }
            let advice = if extra.is_some() { "; delete it to start without it" } else { "" };
            return Err(invalid(format!("{} is damaged ({error}){advice}", record.name)));
        }
        files.push(member);
    }
    let receipt = match receipt_record {
        Some(record) => {
            let file = generation.open_file(&record.name)?;
            let bytes = file.read_binding(&record, MAX_MANIFEST_BYTES)?;
            validate_receipt_binding(&bytes, &manifest_record)?;
            let path = file.path.clone();
            files.push(file);
            Some(path)
        }
        None if kind == MANIFEST_KIND => {
            match generation.open_file(SPLIT_CONVERSION_RECEIPT_FILE) {
                Ok(file) => {
                    let bytes = file.read_bounded(MAX_MANIFEST_BYTES)?;
                    validate_receipt_binding(&bytes, &manifest_record)?;
                    let path = file.path.clone();
                    files.push(file);
                    Some(path)
                }
                Err(SplitArtifactError::Io { source, .. })
                    if source.kind() == std::io::ErrorKind::NotFound =>
                {
                    None
                }
                Err(error) => return Err(error),
            }
        }
        None => None,
    };
    // The descriptor may have been atomically superseded: its retained inode
    // is intentionally not checked against the current public name. All
    // immutable generation directories and files must still be the snapshot.
    directories[0].validate_root()?;
    for pair in directories.windows(2) {
        pair[1].validate_child(&pair[0])?;
    }
    for file in &files {
        if file.path.parent() == Some(generation.path.as_path()) {
            file.validate_at(generation)?;
        } else {
            file.validate_snapshot()?;
        }
    }
    let manifest_path = generation.path.join(SPLIT_MANIFEST_FILE);
    let first_shard = generation.path.join(&manifest.text.shards[0].name);
    let projector = manifest
        .companions
        .iter()
        .find(|companion| companion.role == super::SplitCompanionRole::VisionProjector)
        .map(|companion| generation.path.join(&companion.file.name))
        .filter(|path| files.iter().any(|file| &file.path == path));
    let generation_dir = generation.path.clone();
    Ok(Some(ResolvedSplitBundle {
        manifest,
        manifest_path,
        first_shard,
        projector,
        receipt,
        generation_dir,
        _directories: directories,
        _files: files,
    }))
}

fn validate_receipt_binding(
    bytes: &[u8],
    manifest: &BundleFileRecord,
) -> Result<(), SplitArtifactError> {
    // The receipt remains the existing converter schema. Its historical path
    // is deliberately not authority after a portable generation is moved.
    let receipt: serde_json::Value = serde_json::from_slice(bytes)?;
    let output = receipt
        .get("output")
        .ok_or_else(|| invalid("conversion receipt has no output binding"))?;
    if output.get("size").and_then(|v| v.as_u64()) != Some(manifest.bytes)
        || output.get("sha256").and_then(|v| v.as_str()) != Some(manifest.sha256.as_str())
    {
        return Err(invalid(
            "conversion receipt does not bind the portable manifest",
        ));
    }
    Ok(())
}
