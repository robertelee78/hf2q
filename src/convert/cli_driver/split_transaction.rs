//! Immutable generations with one atomic public descriptor commit marker.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::convert::receipt::{
    seal_conversion_output, ConversionReceipt, ReceiptError, SealedConversionOutput,
    CONVERSION_RECEIPT_SCHEMA_VERSION,
};
use crate::core::paired_artifact::{PairArtifactError, PairLock};
use crate::core::split_artifact::filesystem::{Directory, OpenedFile};
use crate::core::split_artifact::{
    is_split_document_path, logical_key, resolve_split_bundle, validate_name, BundleFileRecord,
    SplitArtifactError, SplitBundleManifest, SplitBundlePublication, MAX_MANIFEST_BYTES,
    MAX_PUBLICATION_BYTES, PUBLICATION_KIND, SPLIT_CONVERSION_RECEIPT_FILE, SPLIT_GENERATIONS_DIR,
    SPLIT_MANIFEST_FILE, SPLIT_TRANSACTIONS_DIR,
};

#[cfg(test)]
mod identity_tests;
mod recovery;
#[cfg(test)]
mod tests;
use recovery::{Intent, IntentMember, IntentState};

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
    #[error("split recovery refused: {0}")]
    RecoveryRefused(String),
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
enum Failpoint {
    AfterIntent,
    AfterStage,
    AfterPayloadSync,
    AfterGenerationRename,
    AfterGenerationSync,
    AfterDescriptorSync,
    BeforeDescriptorCommit,
    AfterDescriptorRename,
    AfterParentSync,
    #[cfg(test)]
    InjectConflictBeforeCommit,
}

fn interrupt(at: Option<Failpoint>, boundary: Failpoint) -> Result<()> {
    if at == Some(boundary) {
        return Err(invalid(format!("injected split crash at {boundary:?}")));
    }
    Ok(())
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
    key: String,
    parent: Directory,
    store: Directory,
    logical: Directory,
    transactions: Directory,
    stage: Directory,
    final_path: PathBuf,
    intent: RefCell<IntentState>,
    _lock: PairLock,
}

impl GenerationWorkspace {
    pub(crate) fn create(output: &Path) -> Result<Self> {
        Self::create_inner(output, None)
    }

    fn create_inner(output: &Path, failpoint: Option<Failpoint>) -> Result<Self> {
        let (parent, output_name) = open_output_parent(output)?;
        let output = parent.path.join(&output_name);
        let lock = PairLock::exclusive(&output)?;
        parent.validate_root()?;
        recovery::recover_locked(&parent, &output_name)?;
        let store = parent.ensure_child(SPLIT_GENERATIONS_DIR)?;
        let key = logical_key(&output_name)?;
        let logical = store.ensure_child(&key)?;
        let transactions = parent.ensure_child(SPLIT_TRANSACTIONS_DIR)?;
        let transaction_id = uuid::Uuid::new_v4().to_string();
        let mut intent = IntentState::create(
            &transactions,
            &key,
            Intent::new(
                &output_name,
                &transaction_id,
                &parent,
                &logical,
                &transactions,
            ),
        )?;
        interrupt(failpoint, Failpoint::AfterIntent)?;
        let stage = logical.create_child(&intent.value.stage_name())?;
        stage.sync()?;
        logical.sync()?;
        intent.value.stage_identity = Some(stage.identity.clone());
        intent.save(&transactions, &key)?;
        interrupt(failpoint, Failpoint::AfterStage)?;
        let final_path = logical.path.join(&transaction_id);
        Ok(Self {
            transaction_id,
            output,
            output_name,
            key,
            parent,
            store,
            logical,
            transactions,
            stage,
            final_path,
            intent: RefCell::new(intent),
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
        self.transactions.validate_child(&self.parent)?;
        self.stage.validate_child(&self.logical)?;
        self.intent.borrow().file.validate_at(&self.transactions)?;
        Ok(())
    }

    /// Register the exact private inode before streaming the first byte.
    /// A crash during a multi-GB write can then be recovered on restart;
    /// a substituted pathname or a sealed file edited in place cannot.
    pub(crate) fn create_stream(&self, name: &str, limit: u64) -> Result<std::fs::File> {
        use rustix::fs::{openat, Mode, OFlags};
        self.validate_namespace()?;
        validate_name(name)?;
        let file = std::fs::File::from(openat(
            &self.stage.file,
            name,
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::from_raw_mode(0o600),
        ).map_err(|e| crate::core::split_artifact::io(&self.stage.path.join(name), e.into()))?);
        let metadata = file.metadata()
            .map_err(|e| crate::core::split_artifact::io(&self.stage.path.join(name), e))?;
        let identity = crate::core::split_artifact::filesystem::Identity::of(&metadata);
        let mut intent = self.intent.borrow_mut();
        intent.value.members.push(IntentMember {
            name: name.into(),
            identity,
            writing_limit: Some(limit),
        });
        intent.save(&self.transactions, &self.key)?;
        Ok(file)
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
        let mut intent = self.intent.borrow_mut();
        if let Some(prior) = intent
            .value
            .members
            .iter_mut()
            .find(|member| member.name == name)
        {
            if !prior.matches(&file.identity) {
                return Err(invalid("a sealed staged member was replaced"));
            }
            if prior.writing_limit.take().is_some() {
                prior.identity = file.identity.clone();
                intent.save(&self.transactions, &self.key)?;
            }
        } else {
            intent.value.members.push(IntentMember {
                name: name.into(),
                identity: file.identity.clone(),
                writing_limit: None,
            });
            intent.save(&self.transactions, &self.key)?;
        }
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
        {
            let mut intent = self.intent.borrow_mut();
            intent.value.manifest = Some(member.record.clone());
            intent.save(&self.transactions, &self.key)?;
        }
        Ok(PreparedBundleManifest { manifest, member })
    }

    pub(crate) fn publish(
        self,
        manifest: PreparedBundleManifest,
        members: Vec<SealedBundleMember>,
        conversion_receipt: Option<SealedBundleMember>,
        no_clobber: bool,
    ) -> Result<PublishedSplitBundle> {
        self.publish_inner(manifest, members, conversion_receipt, no_clobber, None)
    }

    fn publish_inner(
        self,
        prepared: PreparedBundleManifest,
        members: Vec<SealedBundleMember>,
        conversion_receipt: Option<SealedBundleMember>,
        no_clobber: bool,
        failpoint: Option<Failpoint>,
    ) -> Result<PublishedSplitBundle> {
        self.validate_namespace()?;
        let prior = self.existing_descriptor()?;
        if no_clobber && prior.is_some() {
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
        interrupt(failpoint, Failpoint::AfterPayloadSync)?;
        self.validate_namespace()?;
        // The generation is complete before its first public-store name exists.
        self.logical.rename(
            &self.intent.borrow().value.stage_name(),
            &self.logical,
            &self.transaction_id,
            true,
        )?;
        interrupt(failpoint, Failpoint::AfterGenerationRename)?;
        self.logical.sync()?;
        self.store.sync()?;
        let installed = self.logical.child(&self.transaction_id)?;
        if !installed.identity.same_inode(&self.stage.identity) {
            return Err(invalid("installed generation identity changed"));
        }
        interrupt(failpoint, Failpoint::AfterGenerationSync)?;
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
        let descriptor_name = self.intent.borrow().value.descriptor_name();
        let descriptor = self.parent.create_file(&descriptor_name, &bytes)?;
        {
            let mut intent = self.intent.borrow_mut();
            intent.value.descriptor_identity = Some(descriptor.identity.clone());
            intent.save(&self.transactions, &self.key)?;
        }
        self.parent.sync()?;
        interrupt(failpoint, Failpoint::AfterDescriptorSync)?;
        // Check every retained seal again immediately before the only public
        // commit. Directory rename did not change any payload inode.
        self.parent.validate_root()?;
        self.store.validate_child(&self.parent)?;
        self.logical.validate_child(&self.store)?;
        installed.validate_child(&self.logical)?;
        self.validate_member(&prepared.member, &installed)?;
        for member in &members {
            self.validate_member(member, &installed)?;
        }
        if let Some(receipt) = &conversion_receipt {
            self.validate_member(receipt, &installed)?;
        }
        descriptor.validate_at(&self.parent)?;
        if let Some(prior) = &prior {
            prior.validate_at(&self.parent)?;
        }
        interrupt(failpoint, Failpoint::BeforeDescriptorCommit)?;
        #[cfg(test)]
        if failpoint == Some(Failpoint::InjectConflictBeforeCommit) {
            self.parent
                .create_file(&self.output_name, b"unrelated-race-winner")?;
        }
        // Absent endpoints always use NOREPLACE, even without --no-clobber:
        // an unrelated arrival is not permission to overwrite it.
        self.parent.rename(
            &descriptor_name,
            &self.parent,
            &self.output_name,
            prior.is_none() || no_clobber,
        )?;
        let committed = || -> Result<()> {
            interrupt(failpoint, Failpoint::AfterDescriptorRename)?;
            self.parent.sync()?;
            self.parent.validate_root()?;
            Ok(())
        };
        if let Err(source) = committed() {
            return Err(SplitPublicationError::CommittedDurabilityUnknown {
                descriptor: self.output.clone(),
                source: Box::new(source),
            });
        }
        interrupt(failpoint, Failpoint::AfterParentSync)?;
        // The installed generation is never removed, including when cleanup
        // fails. The durable intent permits a later owner to clean forward.
        if let Err(error) = self.intent.borrow().remove(&self.transactions) {
            tracing::warn!(%error, output = %self.output.display(), "split committed; intent cleanup remains recoverable");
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

    fn existing_descriptor(&self) -> Result<Option<OpenedFile>> {
        match self.parent.open_file(&self.output_name) {
            Ok(file) => {
                let bytes = file.read_bounded(MAX_PUBLICATION_BYTES)?;
                let publication: SplitBundlePublication =
                    serde_json::from_slice(&bytes).map_err(SplitArtifactError::from)?;
                publication.validate()?;
                resolve_split_bundle(&self.output)?
                    .ok_or_else(|| invalid("existing output is not a split publication"))?;
                file.validate_at(&self.parent)?;
                Ok(Some(file))
            }
            Err(SplitArtifactError::Io { source, .. })
                if source.kind() == std::io::ErrorKind::NotFound =>
            {
                Ok(None)
            }
            Err(error) => Err(error.into()),
        }
    }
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

pub(crate) fn recover_pending(output: &Path) -> Result<()> {
    let (parent, name) = open_output_parent(output)?;
    let _lock = PairLock::exclusive(&parent.path.join(&name))?;
    parent.validate_root()?;
    recovery::recover_locked(&parent, &name)
}
