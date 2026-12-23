//! Immutable generations with one atomic public descriptor commit marker.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::convert::receipt::{
    seal_conversion_output, ConversionReceipt, ReceiptError, SealedConversionOutput,
    CONVERSION_RECEIPT_SCHEMA_VERSION,
};
use crate::core::paired_artifact::{PairArtifactError, PairLock};
use crate::core::split_artifact::filesystem::{Directory, OpenedFile};
use crate::core::split_artifact::{
    is_split_document_path, logical_key, resolve_split_bundle, validate_generation, validate_name,
    BundleFileRecord, SplitArtifactError, SplitBundleManifest, SplitBundlePublication,
    MAX_MANIFEST_BYTES, MAX_PUBLICATION_BYTES, PUBLICATION_KIND, SPLIT_CONVERSION_RECEIPT_FILE, SPLIT_GENERATIONS_DIR,
    SPLIT_MANIFEST_FILE,
};

/// Private names inside the output's own generation directory.
const UNFINISHED: &str = ".staging-";
const FINISHED: &str = ".publish-";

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
    /// Every file is written and synced; only the final renames remain.
    complete: Cell<bool>,
    _lock: PairLock,
}

/// A conversion that stops early leaves nothing behind. A killed one is
/// cleared by the next run for the same output.
impl Drop for GenerationWorkspace {
    fn drop(&mut self) {
        if !self.complete.get() {
            let name = format!("{UNFINISHED}{}", self.transaction_id);
            if let Err(error) = remove_unfinished(&self.logical, &name) {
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
        settle_earlier_run(&parent, &output_name)?;
        let store = parent.ensure_child(SPLIT_GENERATIONS_DIR)?;
        let logical = store.ensure_child(&logical_key(&output_name)?)?;
        let transaction_id = uuid::Uuid::new_v4().to_string();
        let stage = logical.create_child(&format!("{UNFINISHED}{transaction_id}"))?;
        Ok(Self {
            output: parent.path.join(&output_name),
            final_path: logical.path.join(&transaction_id),
            transaction_id,
            output_name,
            parent,
            store,
            logical,
            stage,
            complete: Cell::new(false),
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
        if no_clobber && existing_descriptor(&self.parent, &self.output_name)?.is_some() {
            return Err(SplitPublicationError::Conflict(self.output.clone()));
        }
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
        if actual.len() != names.len() || actual.iter().any(|name| !names.contains(name.as_str())) {
            return Err(invalid(
                "generation contains unlisted files (including converter lock leftovers)",
            ));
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
        self.logical
            .create_file(&format!("{FINISHED}{}", self.transaction_id), &bytes)?;
        self.logical.sync()?;
        // From here an interrupted run is completed by the next one.
        self.complete.set(true);
        commit(&self.parent, &self.logical, &self.transaction_id, &self.output_name)?;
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

fn existing_descriptor(parent: &Directory, output_name: &str) -> Result<Option<OpenedFile>> {
    let Some(file) = optional(parent.open_file(output_name))? else {
        return Ok(None);
    };
    let bytes = file.read_bounded(MAX_PUBLICATION_BYTES)?;
    let publication: SplitBundlePublication =
        serde_json::from_slice(&bytes).map_err(SplitArtifactError::from)?;
    publication.validate()?;
    resolve_split_bundle(&parent.path.join(output_name))?
        .ok_or_else(|| invalid("existing output is not a split publication"))?;
    file.validate_at(parent)?;
    Ok(Some(file))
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

/// The two renames that make a complete set public. Either may already be done.
fn commit(
    parent: &Directory,
    logical: &Directory,
    generation: &str,
    output_name: &str,
) -> Result<()> {
    let output = parent.path.join(output_name);
    let staged = format!("{UNFINISHED}{generation}");
    if optional(logical.child(&staged))?.is_some() {
        logical.rename(&staged, logical, generation, true)?;
        logical.sync()?;
    }
    // Only a finished hf2q output is ever replaced, never another file.
    let prior = existing_descriptor(parent, output_name).map_err(|error| {
        invalid(format!(
            "{} is not an hf2q output, so it was left alone ({error}). The finished conversion \
             is kept: move that file away and run the same command again",
            output.display()
        ))
    })?;
    logical.rename(
        &format!("{FINISHED}{generation}"),
        parent,
        output_name,
        prior.is_none(),
    )?;
    parent
        .sync()
        .map_err(|error| SplitPublicationError::CommittedDurabilityUnknown {
            descriptor: output,
            source: Box::new(error.into()),
        })
}

fn remove_unfinished(logical: &Directory, name: &str) -> Result<()> {
    let stage = logical.child(name)?;
    std::fs::remove_dir_all(&stage.path)
        .map_err(|e| crate::core::split_artifact::io(&stage.path, e))?;
    Ok(logical.sync()?)
}

/// The caller holds the output's lock, so whatever is here has no live owner.
fn settle_earlier_run(parent: &Directory, output_name: &str) -> Result<()> {
    let Some(store) = optional(parent.child(SPLIT_GENERATIONS_DIR))? else {
        return Ok(());
    };
    let Some(logical) = optional(store.child(&logical_key(output_name)?))? else {
        return Ok(());
    };
    let output = parent.path.join(output_name);
    for name in logical.names()? {
        let Some(generation) = name.strip_prefix(FINISHED) else {
            continue;
        };
        validate_generation(generation)?;
        let record = logical.open_file(&name)?;
        // A torn record was never synced, so its set is still unfinished.
        let whole = record
            .read_bounded(MAX_PUBLICATION_BYTES)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<SplitBundlePublication>(&bytes).ok())
            .is_some_and(|record| record.generation == generation && record.validate().is_ok());
        if whole {
            commit(parent, &logical, generation, output_name)?;
            eprintln!(
                "hf2q convert: an earlier run finished converting but stopped before publishing; published {}",
                output.display()
            );
        } else {
            logical.unlink_file(&record)?;
        }
    }
    for name in logical.names()? {
        let Some(generation) = name.strip_prefix(UNFINISHED) else {
            continue;
        };
        validate_generation(generation)?;
        eprintln!(
            "hf2q convert: removing the unfinished files of an earlier run for {}",
            output.display()
        );
        remove_unfinished(&logical, &name)?;
    }
    Ok(())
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
    settle_earlier_run(&parent, &name)
}
