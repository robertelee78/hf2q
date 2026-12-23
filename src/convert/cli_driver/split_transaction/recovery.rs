use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::{Result, SplitPublicationError};
use crate::core::split_artifact::filesystem::{Directory, Identity, OpenedFile};
use crate::core::split_artifact::{
    logical_key, resolve_split_bundle, validate_generation, validate_name, BundleFileRecord,
    SplitArtifactError, SplitBundlePublication, MAX_MANIFEST_BYTES, MAX_PUBLICATION_BYTES,
    SPLIT_GENERATIONS_DIR, SPLIT_TRANSACTIONS_DIR,
};

fn invalid(reason: impl Into<String>) -> SplitPublicationError {
    SplitPublicationError::RecoveryRefused(reason.into())
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct IntentMember {
    pub name: String,
    pub identity: Identity,
    /// Only the original, still-growing stage inode may be recovered
    /// before sealing. A sealed member always requires exact identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub writing_limit: Option<u64>,
}

impl IntentMember {
    pub(super) fn matches(&self, current: &Identity) -> bool {
        match self.writing_limit {
            Some(limit) => self.identity.bytes == 0 && current.bytes <= limit
                && self.identity.same_inode(current) && current.links == 1,
            None => self.identity == *current,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Intent {
    schema_version: u32,
    output_name: String,
    generation: String,
    parent_identity: Identity,
    logical_identity: Identity,
    transactions_identity: Identity,
    pub stage_identity: Option<Identity>,
    pub members: Vec<IntentMember>,
    pub manifest: Option<BundleFileRecord>,
    pub descriptor_identity: Option<Identity>,
}

impl Intent {
    pub(super) fn new(
        output_name: &str,
        generation: &str,
        parent: &Directory,
        logical: &Directory,
        transactions: &Directory,
    ) -> Self {
        Self {
            schema_version: 1,
            output_name: output_name.into(),
            generation: generation.into(),
            parent_identity: parent.identity.clone(),
            logical_identity: logical.identity.clone(),
            transactions_identity: transactions.identity.clone(),
            stage_identity: None,
            members: Vec::new(),
            manifest: None,
            descriptor_identity: None,
        }
    }

    pub(super) fn stage_name(&self) -> String {
        format!(".staging-{}", self.generation)
    }
    pub(super) fn descriptor_name(&self) -> String {
        format!(".hf2q-split-descriptor-{}", self.generation)
    }

    fn validate(&self, output_name: &str) -> Result<()> {
        if self.schema_version != 1 || self.output_name != output_name {
            return Err(invalid(
                "recovery intent schema/output mismatch; preserve intent for operator resolution",
            ));
        }
        validate_name(&self.output_name)?;
        validate_generation(&self.generation)?;
        if self.members.len() > 65_602 {
            return Err(invalid("recovery inventory exceeds split member bound"));
        }
        let mut names = HashSet::new();
        for member in &self.members {
            validate_name(&member.name)?;
            if !names.insert(&member.name)
                || member.identity.links != 1
                || member.identity.mode & libc::S_IFMT as u32 != libc::S_IFREG as u32
                || member.identity.device != self.parent_identity.device
                || member.identity.owner != self.parent_identity.owner
            {
                return Err(invalid(
                    "recovery intent contains an invalid member identity",
                ));
            }
        }
        if let Some(manifest) = &self.manifest {
            manifest.validate()?;
        }
        Ok(())
    }
}

pub(super) struct IntentState {
    pub value: Intent,
    pub file: OpenedFile,
}

fn intent_name(key: &str) -> String {
    format!("{key}.json")
}

impl IntentState {
    pub(super) fn create(transactions: &Directory, key: &str, value: Intent) -> Result<Self> {
        let bytes = serde_json::to_vec(&value).map_err(SplitArtifactError::from)?;
        let file = transactions.create_file(&intent_name(key), &bytes)?;
        transactions.sync()?;
        Ok(Self { value, file })
    }

    pub(super) fn save(&mut self, transactions: &Directory, key: &str) -> Result<()> {
        self.file.validate_at(transactions)?;
        let bytes = serde_json::to_vec(&self.value).map_err(SplitArtifactError::from)?;
        if bytes.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(invalid("recovery intent exceeds 32 MiB"));
        }
        let temporary = format!(".update-{key}-{}", uuid::Uuid::new_v4());
        transactions.create_file(&temporary, &bytes)?;
        self.file.validate_at(transactions)?;
        transactions.rename(&temporary, transactions, &intent_name(key), false)?;
        transactions.sync()?;
        self.file = transactions.open_file(&intent_name(key))?;
        Ok(())
    }

    pub(super) fn remove(&self, transactions: &Directory) -> Result<()> {
        transactions.unlink_file(&self.file)?;
        transactions.sync()?;
        Ok(())
    }
}

fn optional_directory(parent: &Directory, name: &str) -> Result<Option<Directory>> {
    match parent.child(name) {
        Ok(directory) => Ok(Some(directory)),
        Err(SplitArtifactError::Io { source, .. })
            if source.kind() == std::io::ErrorKind::NotFound =>
        {
            Ok(None)
        }
        Err(error) => Err(error.into()),
    }
}

fn optional_file(parent: &Directory, name: &str) -> Result<Option<OpenedFile>> {
    match parent.open_file(name) {
        Ok(file) => Ok(Some(file)),
        Err(SplitArtifactError::Io { source, .. })
            if source.kind() == std::io::ErrorKind::NotFound =>
        {
            Ok(None)
        }
        Err(error) => Err(error.into()),
    }
}

pub(super) fn recover_locked(parent: &Directory, output_name: &str) -> Result<()> {
    let Some(transactions) = optional_directory(parent, SPLIT_TRANSACTIONS_DIR)? else {
        return Ok(());
    };
    let key = logical_key(output_name)?;
    let Some(file) = optional_file(&transactions, &intent_name(&key))? else {
        return Ok(());
    };
    let bytes = file.read_bounded(MAX_MANIFEST_BYTES)?;
    let value: Intent = serde_json::from_slice(&bytes).map_err(SplitArtifactError::from)?;
    value.validate(output_name)?;
    let state = IntentState { value, file };
    let intent = &state.value;
    if !intent.parent_identity.same_inode(&parent.identity)
        || !intent
            .transactions_identity
            .same_inode(&transactions.identity)
    {
        return Err(invalid(
            "recovery directory identity changed; preserve intent for operator resolution",
        ));
    }
    let store = parent.child(SPLIT_GENERATIONS_DIR)?;
    let logical = store.child(&key)?;
    if !intent.logical_identity.same_inode(&logical.identity) {
        return Err(invalid(
            "recovery logical directory identity changed; preserve intent for operator resolution",
        ));
    }
    let stage = optional_directory(&logical, &intent.stage_name())?;
    let installed = optional_directory(&logical, &intent.generation)?;
    if stage.is_some() && installed.is_some() {
        return Err(invalid(
            "both stage and final generation exist; refusing ambiguous recovery",
        ));
    }
    if let Some(directory) = stage.as_ref().or(installed.as_ref()) {
        if !intent
            .stage_identity
            .as_ref()
            .is_some_and(|id| id.same_inode(&directory.identity))
        {
            return Err(invalid("unknown recovery generation inode; preserve files and intent for operator resolution"));
        }
    }
    let descriptor = optional_file(parent, output_name)?;
    let committed = if let Some(descriptor) = &descriptor {
        let belongs = intent
            .descriptor_identity
            .as_ref()
            .is_some_and(|id| id.same_inode(&descriptor.identity));
        let bytes = if descriptor.identity.bytes > 0
            && descriptor.identity.bytes <= MAX_PUBLICATION_BYTES
        {
            Some(descriptor.read_bounded(MAX_PUBLICATION_BYTES)?)
        } else {
            None
        };
        let parsed = bytes
            .as_deref()
            .and_then(|bytes| serde_json::from_slice::<SplitBundlePublication>(bytes).ok());
        let names_candidate = parsed
            .as_ref()
            .is_some_and(|p| p.generation == intent.generation);
        if belongs || names_candidate {
            let publication = parsed.ok_or_else(|| {
                invalid("candidate descriptor was modified; recovery refuses deletion")
            })?;
            publication.validate()?;
            if !belongs
                || publication.generation != intent.generation
                || Some(&publication.manifest) != intent.manifest.as_ref()
                || installed.is_none()
            {
                return Err(invalid(
                    "candidate descriptor/intent identity mismatch; recovery refuses deletion",
                ));
            }
            resolve_split_bundle(&parent.path.join(output_name))?
                .ok_or_else(|| invalid("candidate descriptor no longer resolves"))?;
            true
        } else {
            false
        }
    } else {
        false
    };
    let temporary_descriptor = optional_file(parent, &intent.descriptor_name())?;
    if let Some(file) = &temporary_descriptor {
        if intent.descriptor_identity.as_ref() != Some(&file.identity) {
            return Err(invalid("unknown temporary descriptor identity; preserve files and intent for operator resolution"));
        }
    }
    if !committed && intent.descriptor_identity.is_some() && temporary_descriptor.is_none() {
        return Err(invalid("descriptor temp disappeared after preparation; generation may have committed, so preserve it and the intent for operator resolution"));
    }
    // Validate the entire removal inventory before unlinking even one file.
    // A crash before sealing may leave unknown private files: refusal is safe,
    // recursive deletion is not. A committed generation is never considered.
    let mut removal = Vec::new();
    if !committed {
        if let Some(directory) = stage.as_ref().or(installed.as_ref()) {
            let names = directory.names()?;
            let inventory: HashMap<_, _> = intent
                .members
                .iter()
                .map(|m| (m.name.as_str(), m))
                .collect();
            if names.len() > intent.members.len() {
                return Err(invalid("unrecorded pre-seal files in recovery stage; preserve files and intent for operator resolution"));
            }
            for name in names {
                let expected = inventory.get(name.as_str())
                    .ok_or_else(|| invalid("unknown recovery member; preserve files and intent for operator resolution"))?;
                let file = directory.open_file(&name)?;
                if !expected.matches(&file.identity) {
                    return Err(invalid("recovery member identity changed; preserve files and intent for operator resolution"));
                }
                removal.push(file);
            }
        }
    }
    parent.validate_root()?;
    store.validate_child(parent)?;
    logical.validate_child(&store)?;
    transactions.validate_child(parent)?;
    state.file.validate_at(&transactions)?;
    if let Some(directory) = stage.as_ref().or(installed.as_ref()) {
        directory.validate_child(&logical)?;
    }
    if !committed {
        if let Some(directory) = stage.as_ref().or(installed.as_ref()) {
            for file in &removal {
                directory.unlink_file(file)?;
            }
            directory.sync()?;
            logical.remove_child(directory)?;
            logical.sync()?;
        }
    }
    if let Some(file) = &temporary_descriptor {
        parent.unlink_file(file)?;
    }
    parent.sync()?;
    state.remove(&transactions)?;
    Ok(())
}
