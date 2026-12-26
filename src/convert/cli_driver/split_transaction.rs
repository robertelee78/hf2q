//! Immutable generations with one atomic public descriptor commit marker.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::convert::receipt::{
    seal_conversion_output, ConversionReceipt, ReceiptError, SealedConversionOutput,
    CONVERSION_RECEIPT_SCHEMA_VERSION,
};
use crate::core::paired_artifact::{PairArtifactError, PairLock};
use crate::core::split_artifact::filesystem::{Directory, Identity, OpenedFile};
use crate::core::split_artifact::{
    is_split_document_path, logical_key, validate_generation, validate_name,
    BundleFileRecord, SplitArtifactError, SplitBundleManifest, SplitBundlePublication,
    MAX_MANIFEST_BYTES, MAX_PUBLICATION_BYTES, INKLING_TEXT, PUBLICATION_KIND, SPLIT_CONVERSION_RECEIPT_FILE, SPLIT_GENERATIONS_DIR,
    SPLIT_MANIFEST_FILE,
};

/// Private names inside the output's own generation directory.
const STAGE: &str = ".staging-";
const DESCRIPTOR: &str = ".descriptor-";

#[derive(Debug, thiserror::Error)]
pub(crate) enum SplitPublicationError {
    #[error(transparent)]
    Artifact(#[from] SplitArtifactError),
    #[error(transparent)]
    Receipt(#[from] ReceiptError),
    #[error(transparent)]
    Lock(#[from] PairArtifactError),
    #[error("invalid split publication: {0}")]
    Invalid(String),
    #[error("split output already exists: {0}")]
    Conflict(PathBuf),
    #[error(
        "split descriptor committed at {descriptor}, but directory durability is unknown: {source}"
    )]
    CommittedDurabilityUnknown {
        descriptor: PathBuf,
        #[source]
        source: Box<SplitPublicationError>,
    },
}

type Result<T, E = SplitPublicationError> = std::result::Result<T, E>;
fn invalid(message: impl Into<String>) -> SplitPublicationError {
    SplitPublicationError::Invalid(message.into())
}

pub(crate) struct SealedBundleMember {
    transaction_id: String,
    record: BundleFileRecord,
    file: OpenedFile,
    seal: SealedConversionOutput,
}

impl SealedBundleMember {
    pub(crate) fn record(&self) -> &BundleFileRecord {
        &self.record
    }
}

pub(crate) struct PreparedBundleManifest {
    manifest: SplitBundleManifest,
    member: SealedBundleMember,
}

impl PreparedBundleManifest {
    pub(crate) fn record(&self) -> &BundleFileRecord {
        self.member.record()
    }
    pub(crate) fn sealed_output(&self) -> &SealedConversionOutput {
        &self.member.seal
    }
}

pub(crate) struct PublishedSplitBundle {
    descriptor: PathBuf,
    manifest: PathBuf,
    first_shard: PathBuf,
    projector: Option<PathBuf>,
    receipt: Option<PathBuf>,
    generation: PathBuf,
    text_identity: String,
}

impl PublishedSplitBundle {
    pub(crate) fn descriptor_path(&self) -> &Path {
        &self.descriptor
    }
    pub(crate) fn manifest_path(&self) -> &Path {
        &self.manifest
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
        &self.generation
    }
    pub(crate) fn text_set_identity(&self) -> &str {
        &self.text_identity
    }
}

pub(crate) struct GenerationWorkspace {
    transaction_id: String,
    output: PathBuf,
    output_name: String,
    parent: Directory,
    store: Directory,
    logical: Directory,
    stage: Directory,
    final_path: PathBuf,
    /// The output as it was when the conversion started, and its set.
    replaces: Option<(Identity, String)>,
    published: Cell<bool>,
    _lock: PairLock,
}

/// A conversion that stops early leaves nothing behind. A killed one is
/// cleared by the next run for the same output.
impl Drop for GenerationWorkspace {
    fn drop(&mut self) {
        if !self.published.get() {
            // Only the public name is missing if the last step failed.
            if let Err(error) = remove_unfinished(&self.parent, &self.output_name)
                .and_then(|()| self.remove_set(&self.transaction_id))
            {
                eprintln!(
                    "hf2q convert: could not remove the unfinished files in {}: {error}",
                    self.stage.path.display()
                );
            }
        }
    }
}

impl GenerationWorkspace {
    pub(crate) fn create(output: &Path) -> Result<Self> {
        let (parent, output_name, lock) = lock_output(output)?;
        let current = prepare_output(&parent, &output_name)?;
        let replaces = optional(parent.open_file(&output_name))?
            .map(|file| file.identity)
            .zip(current);
        let store = parent.ensure_child(SPLIT_GENERATIONS_DIR)?;
        let logical = store.ensure_child(&logical_key(&output_name)?)?;
        let transaction_id = uuid::Uuid::new_v4().to_string();
        let stage = logical.create_child(&format!("{STAGE}{transaction_id}"))?;
        Ok(Self {
            output: parent.path.join(&output_name),
            final_path: logical.path.join(&transaction_id),
            transaction_id,
            output_name,
            parent,
            store,
            logical,
            stage,
            replaces,
            published: Cell::new(false),
            _lock: lock,
        })
    }

    pub(crate) fn transaction_id(&self) -> &str {
        &self.transaction_id
    }
    pub(crate) fn staged_dir(&self) -> &Path {
        &self.stage.path
    }

    pub(crate) fn staged_path(&self, name: &str) -> Result<PathBuf> {
        validate_name(name)?;
        self.validate_namespace()?;
        Ok(self.stage.path.join(name))
    }

    pub(crate) fn final_path(&self, name: &str) -> Result<PathBuf> {
        validate_name(name)?;
        Ok(self.final_path.join(name))
    }

    fn validate_namespace(&self) -> Result<()> {
        self.parent.validate_root()?;
        self.store.validate_child(&self.parent)?;
        self.logical.validate_child(&self.store)?;
        self.stage.validate_child(&self.logical)?;
        Ok(())
    }

    pub(crate) fn create_stream(&self, name: &str) -> Result<std::fs::File> {
        use rustix::fs::{openat, Mode, OFlags};
        self.validate_namespace()?;
        validate_name(name)?;
        Ok(std::fs::File::from(openat(
            &self.stage.file,
            name,
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::from_raw_mode(0o600),
        ).map_err(|e| crate::core::split_artifact::io(&self.stage.path.join(name), e.into()))?))
    }

    pub(crate) fn seal_member(&self, name: &str) -> Result<SealedBundleMember> {
        self.validate_namespace()?;
        let file = self.stage.open_file(name)?;
        file.file
            .sync_all()
            .map_err(|e| crate::core::split_artifact::io(&file.path, e))?;
        let metadata = file
            .file
            .metadata()
            .map_err(|e| crate::core::split_artifact::io(&file.path, e))?;
        let seal = seal_conversion_output(&file.file, &metadata)?;
        self.retain_seal(name, file, seal)
    }

    pub(crate) fn adopt_sealed_member(
        &self,
        name: &str,
        seal: SealedConversionOutput,
    ) -> Result<SealedBundleMember> {
        self.validate_namespace()?;
        let file = self.stage.open_file(name)?;
        seal.verify_metadata(
            &file
                .file
                .metadata()
                .map_err(|e| crate::core::split_artifact::io(&file.path, e))?,
        )?;
        file.file
            .sync_all()
            .map_err(|e| crate::core::split_artifact::io(&file.path, e))?;
        self.retain_seal(name, file, seal)
    }

    fn retain_seal(
        &self,
        name: &str,
        file: OpenedFile,
        seal: SealedConversionOutput,
    ) -> Result<SealedBundleMember> {
        file.validate_at(&self.stage)?;
        seal.verify_metadata(
            &file
                .file
                .metadata()
                .map_err(|e| crate::core::split_artifact::io(&file.path, e))?,
        )?;
        let record = BundleFileRecord {
            name: name.to_owned(),
            bytes: seal.size(),
            sha256: seal.sha256().to_owned(),
        };
        record.validate()?;
        Ok(SealedBundleMember {
            transaction_id: self.transaction_id.clone(),
            record,
            file,
            seal,
        })
    }

    pub(crate) fn prepare_manifest(
        &self,
        manifest: SplitBundleManifest,
    ) -> Result<PreparedBundleManifest> {
        self.validate_namespace()?;
        manifest.validate()?;
        if manifest.generation != self.transaction_id {
            return Err(invalid("manifest belongs to another generation"));
        }
        let bytes = serde_json::to_vec_pretty(&manifest).map_err(SplitArtifactError::from)?;
        if bytes.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(invalid("portable manifest exceeds 32 MiB"));
        }
        self.stage.create_file(SPLIT_MANIFEST_FILE, &bytes)?;
        let member = self.seal_member(SPLIT_MANIFEST_FILE)?;
        Ok(PreparedBundleManifest { manifest, member })
    }

    pub(crate) fn publish(
        self,
        prepared: PreparedBundleManifest,
        members: Vec<SealedBundleMember>,
        conversion_receipt: Option<SealedBundleMember>,
        no_clobber: bool,
    ) -> Result<PublishedSplitBundle> {
        self.validate_namespace()?;
        prepared.manifest.validate()?;
        self.validate_member(&prepared.member, &self.stage)?;
        let declared: HashMap<_, _> = prepared
            .manifest
            .files()
            .map(|record| (record.name.as_str(), record))
            .collect();
        if declared.len() != members.len() {
            return Err(invalid(
                "sealed member count differs from complete manifest membership",
            ));
        }
        let mut names = HashSet::new();
        for member in &members {
            self.validate_member(member, &self.stage)?;
            if !names.insert(member.record.name.as_str())
                || declared.get(member.record.name.as_str()).copied() != Some(&member.record)
            {
                return Err(invalid(
                    "manifest member does not match its actual opaque seal",
                ));
            }
        }
        names.insert(SPLIT_MANIFEST_FILE);
        if let Some(receipt) = &conversion_receipt {
            self.validate_member(receipt, &self.stage)?;
            if receipt.record.name != SPLIT_CONVERSION_RECEIPT_FILE {
                return Err(invalid("noncanonical conversion receipt member"));
            }
            let bytes = receipt.file.read_bounded(MAX_MANIFEST_BYTES)?;
            let canonical: ConversionReceipt =
                serde_json::from_slice(&bytes).map_err(SplitArtifactError::from)?;
            if canonical.schema_version != CONVERSION_RECEIPT_SCHEMA_VERSION
                || canonical.output.path
                    != self
                        .final_path
                        .join(SPLIT_MANIFEST_FILE)
                        .display()
                        .to_string()
                || canonical.output.size != prepared.record().bytes
                || canonical.output.sha256 != prepared.record().sha256
            {
                return Err(invalid(
                    "canonical conversion receipt must bind the final portable manifest",
                ));
            }
            names.insert(SPLIT_CONVERSION_RECEIPT_FILE);
        }
        let actual = self.stage.names()?;
        // macOS writes a `._NAME` companion beside anything it creates on a
        // disk that cannot store extended attributes; those belong to the
        // filesystem, not to the generation, and may appear at any time.
        let companions = self.stage.apple_double_companions(&actual)?;
        if let Some(missing) = names.iter().find(|name| {
            !actual.iter().any(|present| present == *name)
        }) {
            return Err(invalid(format!(
                "generation is missing the listed file {missing}"
            )));
        }
        let unlisted: Vec<&str> = actual
            .iter()
            .map(String::as_str)
            .filter(|name| !names.contains(name) && !companions.contains(*name))
            .collect();
        if !unlisted.is_empty() {
            let named: Vec<&str> = unlisted.iter().copied().take(5).collect();
            return Err(invalid(format!(
                "generation contains {} file(s) that are not members of it: {}",
                unlisted.len(),
                named.join(", ")
            )));
        }
        self.stage.sync()?;
        let publication = SplitBundlePublication {
            schema_version: 1,
            kind: PUBLICATION_KIND.into(),
            generation: self.transaction_id.clone(),
            manifest: prepared.record().clone(),
            conversion_receipt: conversion_receipt
                .as_ref()
                .map(|receipt| receipt.record.clone()),
        };
        publication.validate()?;
        let bytes = serde_json::to_vec_pretty(&publication).map_err(SplitArtifactError::from)?;
        if bytes.len() as u64 > MAX_PUBLICATION_BYTES {
            return Err(invalid("descriptor exceeds 64 KiB"));
        }
        self.validate_namespace()?;
        self.logical.rename(
            &format!("{STAGE}{}", self.transaction_id),
            &self.logical,
            &self.transaction_id,
            true,
        )?;
        let descriptor = format!("{DESCRIPTOR}{}", self.transaction_id);
        self.logical.create_file(&descriptor, &bytes)?;
        self.logical.sync()?;
        // Replace only the output that was there at the start, never a file
        // that appeared or changed since.
        if let Some((before, _)) = &self.replaces {
            let now = self.parent.open_file(&self.output_name).map(|file| file.identity);
            if !now.is_ok_and(|now| {
                now.same_inode(before)
                    && (now.bytes, now.modified) == (before.bytes, before.modified)
            }) {
                return Err(invalid(format!(
                    "{} changed during the conversion and was not replaced",
                    self.output.display()
                )));
            }
        }
        // The only commit. Until this rename the set is unfinished.
        self.logical
            .rename(
                &descriptor,
                &self.parent,
                &self.output_name,
                no_clobber || self.replaces.is_none(),
            )
            .map_err(|error| match error {
                SplitArtifactError::Io { source, .. }
                    if source.kind() == std::io::ErrorKind::AlreadyExists =>
                {
                    SplitPublicationError::Conflict(self.output.clone())
                }
                error => error.into(),
            })?;
        self.published.set(true);
        self.parent
            .sync()
            .map_err(|error| SplitPublicationError::CommittedDurabilityUnknown {
                descriptor: self.output.clone(),
                source: Box::new(error.into()),
            })?;
        // The set that this output was told to replace.
        if let Some((_, replaced)) = &self.replaces {
            if let Err(error) = self.remove_set(replaced) {
                eprintln!("hf2q convert: could not remove the replaced files: {error}");
            }
        }
        Ok(PublishedSplitBundle {
            descriptor: self.output.clone(),
            manifest: self.final_path.join(SPLIT_MANIFEST_FILE),
            first_shard: self.final_path.join(&prepared.manifest.text.shards[0].name),
            projector: prepared
                .manifest
                .companions
                .iter()
                .find(|c| c.role == crate::core::split_artifact::SplitCompanionRole::VisionProjector)
                .map(|c| self.final_path.join(&c.file.name)),
            receipt: conversion_receipt
                .as_ref()
                .map(|_| self.final_path.join(SPLIT_CONVERSION_RECEIPT_FILE)),
            generation: self.final_path.clone(),
            text_identity: prepared.manifest.text.identity_sha256,
        })
    }

    /// Remove one finished set that this run itself wrote or replaced.
    fn remove_set(&self, generation: &str) -> Result<()> {
        if let Some(set) = optional(self.logical.child(generation))? {
            remove_files(&self.logical, &set)?;
        }
        Ok(())
    }

    fn validate_member(&self, member: &SealedBundleMember, directory: &Directory) -> Result<()> {
        if member.transaction_id != self.transaction_id {
            return Err(invalid("seal belongs to another workspace"));
        }
        member.file.validate_at(directory)?;
        member.seal.verify_metadata(
            &member
                .file
                .file
                .metadata()
                .map_err(|e| crate::core::split_artifact::io(&member.file.path, e))?,
        )?;
        member.file.check_record(&member.record)?;
        member
            .file
            .file
            .sync_all()
            .map_err(|e| crate::core::split_artifact::io(&member.file.path, e))?;
        Ok(())
    }
}

/// The generation the current output points to, if there is an output.
fn current_generation(parent: &Directory, output_name: &str) -> Result<Option<String>> {
    let Some(file) = optional(parent.open_file(output_name))? else {
        return Ok(None);
    };
    let bytes = file.read_bounded(MAX_PUBLICATION_BYTES)?;
    let publication: SplitBundlePublication =
        serde_json::from_slice(&bytes).map_err(SplitArtifactError::from)?;
    publication.validate()?;
    Ok(Some(publication.generation))
}

fn optional<T>(found: Result<T, SplitArtifactError>) -> Result<Option<T>> {
    match found {
        Ok(value) => Ok(Some(value)),
        Err(SplitArtifactError::Io { source, .. })
            if source.kind() == std::io::ErrorKind::NotFound =>
        {
            Ok(None)
        }
        Err(error) => Err(error.into()),
    }
}

/// Only these names are ever removed: shards, companions, and the temporary
/// file (`.tmp` and six letters or digits) a receipt is written through.
fn written_by_hf2q(name: &str) -> bool {
    let shard = name
        .strip_prefix("model-")
        .and_then(|name| name.strip_suffix(".gguf"))
        .and_then(|name| name.split_once("-of-"))
        .and_then(|(n, count)| Some((n.parse::<u32>().ok()?, count.parse::<u32>().ok()?)))
        .is_some_and(|(n, count)| {
            (1..=count).contains(&n) && name == format!("model-{n:05}-of-{count:05}.gguf")
        });
    let temporary = name.strip_prefix(".tmp").is_some_and(|random| {
        random.len() == 6 && random.bytes().all(|byte| byte.is_ascii_alphanumeric())
    });
    shard
        || temporary
        || matches!(
            name,
            super::split_conversion::PROJECTOR
                | super::split_conversion::STORED_EVIDENCE
                | super::dspark::DRAFTER
                | super::dspark::LINEAGE
                | super::dspark::RAW_RECEIPT
                | INKLING_TEXT
                | SPLIT_MANIFEST_FILE
                | SPLIT_CONVERSION_RECEIPT_FILE
        )
}

/// Clear what a killed run left and return the set the output points to. The
/// caller holds the output's lock, so no live process is writing one. A
/// finished set is never removed: without its output, the run stops instead.
fn prepare_output(parent: &Directory, output_name: &str) -> Result<Option<String>> {
    let output = parent.path.join(output_name);
    let current = current_generation(parent, output_name).map_err(|error| {
        invalid(format!(
            "{} exists but is not a readable hf2q output ({error}); nothing was removed or \
             replaced. Move it away or choose another --output",
            output.display()
        ))
    })?;
    let mut finished = Vec::new();
    if let Some(logical) = sets_of(parent, output_name)? {
        for name in logical.names()? {
            if validate_generation(&name).is_err() || current.as_deref() == Some(name.as_str()) {
                continue;
            }
            let Ok(set) = logical.child(&name) else {
                continue;
            };
            let files = set.names()?;
            let companions = set.apple_double_companions(&files)?;
            if files
                .iter()
                .any(|file| file.ends_with(".gguf") && !companions.contains(file))
            {
                finished.push(set.path.display().to_string());
            }
        }
    }
    if !finished.is_empty() {
        let finished = finished.join(", ");
        if current.is_none() {
            return Err(invalid(format!(
                "these finished model files exist: {finished}; delete them or choose another --output"
            )));
        }
        eprintln!("hf2q convert: {} does not use the finished model files in {finished}; they were left alone", output.display());
    }
    remove_unfinished(parent, output_name)?;
    Ok(current)
}

fn sets_of(parent: &Directory, output_name: &str) -> Result<Option<Directory>> {
    let Some(store) = optional(parent.child(SPLIT_GENERATIONS_DIR))? else {
        return Ok(None);
    };
    optional(store.child(&logical_key(output_name)?))
}

/// Remove the staging directories and descriptors of runs that did not finish.
fn remove_unfinished(parent: &Directory, output_name: &str) -> Result<()> {
    let Some(logical) = sets_of(parent, output_name)? else {
        return Ok(());
    };
    for name in logical.names()? {
        if let Some(generation) = name.strip_prefix(DESCRIPTOR) {
            validate_generation(generation)?;
            logical.unlink_file(&logical.open_file(&name)?)?;
        } else if name.strip_prefix(STAGE).is_some_and(|id| validate_generation(id).is_ok()) {
            if let Ok(set) = logical.child(&name) {
                eprintln!("hf2q convert: removing unfinished files of {}", parent.path.join(output_name).display());
                remove_files(&logical, &set)?;
            }
        }
    }
    Ok(logical.sync()?)
}

fn remove_files(logical: &Directory, set: &Directory) -> Result<()> {
    let mut kept = false;
    let names = set.names()?;
    // A `._NAME` companion macOS wrote beside one of our files is never counted
    // as a file of the user's that must be kept. macOS usually removes it with
    // its partner on these disks; where it does not, we remove it ourselves.
    let companions = set.apple_double_companions(&names)?;
    for file in names {
        if companions.contains(&file) {
            continue;
        }
        // Links and directories do not open as a file, so they stay too.
        match set.open_file(&file).ok().filter(|_| written_by_hf2q(&file)) {
            Some(opened) => {
                set.unlink_file(&opened)?;
                set.unlink_apple_double(&file)?;
            }
            None => kept = true,
        }
    }
    if kept {
        eprintln!("hf2q convert: left files hf2q did not write in {}", set.path.display());
    } else {
        logical.remove_child(set)?;
    }
    Ok(logical.sync()?)
}

fn open_output_parent(output: &Path) -> Result<(Directory, String)> {
    if !is_split_document_path(output) {
        return Err(invalid("split output must end in .hf2q.json"));
    }
    let name = output
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| invalid("descriptor leaf must be UTF-8"))?;
    validate_name(name)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    Ok((Directory::open_root(parent)?, name.to_owned()))
}

fn lock_output(output: &Path) -> Result<(Directory, String, PairLock)> {
    let (parent, name) = open_output_parent(output)?;
    let lock = PairLock::try_exclusive(&parent.path.join(&name))?;
    parent.validate_root()?;
    Ok((parent, name, lock))
}

pub(crate) fn recover_pending(output: &Path) -> Result<()> {
    let (parent, name, _lock) = lock_output(output)?;
    prepare_output(&parent, &name).map(drop)
}
