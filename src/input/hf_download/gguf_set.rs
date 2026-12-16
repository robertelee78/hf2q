//! Canonical complete split sets, with the ADR-066 B2 lock as reference authority.

use super::*;
use crate::core::bounded_file::StableRegularFile;
pub(crate) use crate::core::provenance::artifact_identity::set::{
    hub_set_digest, SetIdentity, SetMember,
};
use crate::model_spec::RepositoryModelSpec;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

pub(super) mod admission;

pub(crate) const B2_REPOSITORY: &str = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF";
pub(crate) const B2_REVISION: &str = "d84dcdef7b153330554f89c54070152486b12b8f";
pub(crate) const B2_LOCK: &str = include_str!("../../../docs/research/adr066-reference-inventory.json");

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct HubGgufSet {
    pub(crate) repository: String,
    pub(crate) revision: String,
    pub(crate) selector: String,
    pub(crate) members: Vec<SetMember>,
    pub(crate) identity_sha256: String,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum SetError {
    #[error("incomplete GGUF set: {0}")]
    Incomplete(String),
    #[error("GGUF set member order/count mismatch: {0}")]
    Order(String),
    #[error("GGUF set differs from the B2 lock: {0}")]
    LockMismatch(String),
    #[error("GGUF set payload mismatch: {0}")]
    Payload(String),
    #[error("ambiguous GGUF set selector: {0}")]
    SelectorCollision(String),
    #[error("whole-set catalog digest mismatch")]
    CatalogDigest,
    #[error("invalid native GGUF set: {0}")]
    Native(String),
}

/// (repository-relative prefix without ordinal, one-based ordinal, count).
pub(crate) fn split_name(filename: &str) -> Option<(&str, usize, usize)> {
    let stem = filename.strip_suffix(".gguf")?;
    let (left, count) = stem.rsplit_once("-of-")?;
    let (prefix, ordinal) = left.rsplit_once('-')?;
    if prefix.is_empty()
        || ordinal.len() != 5
        || count.len() != 5
        || !ordinal
            .bytes()
            .chain(count.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((prefix, ordinal.parse().ok()?, count.parse().ok()?))
}

fn selector_for(prefix: &str) -> String {
    let basename = prefix.rsplit('/').next().unwrap_or(prefix);
    // Publisher profiles contain hyphens; never reduce a UD profile to its
    // dominant general.file_type or its final filename token.
    if let Some(index) = basename.find("-UD-") {
        return basename[index + 1..].to_owned();
    }
    if let Some(quant) = infer_filename_quant(&basename.to_ascii_lowercase()) {
        return quant;
    }
    if let Some((parent, _)) = prefix.rsplit_once('/') {
        let parent = parent.rsplit('/').next().unwrap_or(parent);
        if basename
            .to_ascii_lowercase()
            .ends_with(&format!("-{}", parent.to_ascii_lowercase()))
        {
            return parent.to_owned();
        }
    }
    basename.to_owned()
}

impl HubGgufSet {
    pub(crate) fn validate(&self) -> Result<()> {
        HfModelReference::parse(&self.repository, Some(&self.revision))?.resolve(&self.revision)?;
        crate::model_spec::parse_repository_spec(&format!(
            "{}:{}",
            self.repository, self.selector
        ))?;
        ensure!(
            (2..=65_535).contains(&self.members.len()),
            SetError::Incomplete("member count".into())
        );
        for member in &self.members {
            member.validate()?;
        }
        let (prefix, first, count) = split_name(&self.members[0].filename)
            .context("set entry is not a canonical split filename")?;
        if first != 1 || count != self.members.len() {
            return Err(SetError::Order(self.members[0].filename.clone()).into());
        }
        for (index, member) in self.members.iter().enumerate() {
            if split_name(&member.filename) != Some((prefix, index + 1, count)) {
                return Err(SetError::Order(member.filename.clone()).into());
            }
        }
        ensure!(
            hub_set_digest(&self.members)? == self.identity_sha256,
            SetError::CatalogDigest
        );
        if self.repository == B2_REPOSITORY {
            if self.revision != B2_REVISION {
                return Err(
                    SetError::LockMismatch("reference revision is not pinned".into()).into(),
                );
            }
            ensure!(
                self.selector == selector_for(prefix),
                SetError::LockMismatch(
                    "reference selector is not the locked publisher profile".into()
                )
            );
            let locked = locked_members(prefix)?;
            if self.members != locked {
                return Err(SetError::LockMismatch(prefix.to_owned()).into());
            }
        }
        Ok(())
    }

    pub(crate) fn bytes(&self) -> Result<u64> {
        self.members.iter().try_fold(0_u64, |sum, member| {
            sum.checked_add(member.bytes)
                .context("set byte sum overflow")
        })
    }

    pub(crate) fn matches(&self, spec: &RepositoryModelSpec) -> bool {
        self.repository == spec.repository
            && spec.requested_selector().is_some_and(|selector| {
                selector.eq_ignore_ascii_case(&self.selector)
                    || selector == self.members[0].filename
                    || spec.matches_hosted_filename(&self.members[0].filename)
                    || split_name(&self.members[0].filename).is_some_and(|(prefix, _, _)| {
                        prefix
                            .rsplit('/')
                            .next()
                            .is_some_and(|basename| basename.eq_ignore_ascii_case(selector))
                    })
            })
    }

    pub(crate) fn request_model(&self) -> String {
        let identity = SetIdentity::AuthenticatedHub {
            sha256: self.identity_sha256.clone(),
        };
        identity.request_model(&self.repository, &self.revision, &self.selector)
    }

    /// Authenticate every complete member through the native downloader's retained
    /// exact-byte proof. No first-shard/concatenated digest is accepted here.
    #[cfg(test)]
    pub(crate) fn verify_paths(&self, paths: &[PathBuf]) -> Result<VerifiedHubSet> {
        self.verify_prefetched_paths(paths, &[])
    }

    fn verify_prefetched_paths(
        &self,
        paths: &[PathBuf],
        prefixes: &[admission::Prefix],
    ) -> Result<VerifiedHubSet> {
        self.validate()?;
        ensure!(
            paths.len() == self.members.len(),
            SetError::Incomplete("path count".into())
        );
        let mut retained = Vec::with_capacity(paths.len());
        for (member, path) in self.members.iter().zip(paths) {
            let mut file = StableRegularFile::open_operator_path_exact(path, member.bytes)?
                .ok_or_else(|| SetError::Payload(member.filename.clone()))?;
            if file.sha256()?.as_deref() != Some(member.sha256.as_str()) {
                return Err(SetError::Payload(member.filename.clone()).into());
            }
            retained.push(file);
        }
        for (prefix, file) in prefixes.iter().zip(&retained) {
            prefix.verify(file)?;
        }
        verify_native_members(&self.members, paths, &retained)?;
        Ok(VerifiedHubSet {
            catalog: self.clone(),
            paths: paths.to_vec(),
            retained,
        })
    }
}

pub(crate) fn verify_native_members(
    members: &[SetMember],
    paths: &[PathBuf],
    retained: &[StableRegularFile],
) -> Result<()> {
    let native = crate::inference::gguf_storage::open(&paths[0])
        .map_err(|error| SetError::Native(error.to_string()))?;
    ensure!(
        native.shard_count() == members.len(),
        SetError::Incomplete("native member count".into())
    );
    for (index, file) in retained.iter().enumerate() {
        ensure!(
            file.is_stable()?,
            SetError::Payload(members[index].filename.clone())
        );
        let native_file = StableRegularFile::from_open_file(
            native.try_clone_shard_file(index)?,
            &paths[index],
            members[index].bytes,
        )?
        .ok_or_else(|| SetError::Payload(members[index].filename.clone()))?;
        ensure!(
            file.identity() == native_file.identity(),
            SetError::Payload(members[index].filename.clone())
        );
    }
    Ok(())
}

/// Only construction after actual per-file hashing yields payload authentication.
pub(crate) struct VerifiedHubSet {
    pub(crate) catalog: HubGgufSet,
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) retained: Vec<StableRegularFile>,
}

impl VerifiedHubSet {
    pub(crate) fn identity(&self) -> SetIdentity {
        SetIdentity::AuthenticatedHub {
            sha256: self.catalog.identity_sha256.clone(),
        }
    }
    pub(crate) fn ensure_current(&self) -> Result<()> {
        for (member, file) in self.catalog.members.iter().zip(&self.retained) {
            ensure!(
                file.is_stable()?,
                SetError::Payload(member.filename.clone())
            );
        }
        Ok(())
    }
}

fn locked_files() -> Result<&'static BTreeMap<String, SetMember>> {
    static LOCK: std::sync::LazyLock<std::result::Result<BTreeMap<String, SetMember>, String>> =
        std::sync::LazyLock::new(|| parse().map_err(|error| error.to_string()));
    fn parse() -> Result<BTreeMap<String, SetMember>> {
        #[derive(serde::Deserialize)]
        struct Inventory {
            hub: Hub,
        }
        #[derive(serde::Deserialize)]
        struct Hub {
            unsloth: LockedRepository,
        }
        #[derive(serde::Deserialize)]
        struct LockedRepository {
            repo: String,
            revision: String,
            files: BTreeMap<String, LockedFile>,
        }
        #[derive(serde::Deserialize)]
        struct LockedFile {
            size: u64,
            lfs_sha256: Option<String>,
            lfs_size: Option<u64>,
        }
        let lock: Inventory = serde_json::from_str(B2_LOCK)?;
        ensure!(
            lock.hub.unsloth.repo == B2_REPOSITORY && lock.hub.unsloth.revision == B2_REVISION,
            "invalid B2 reference lock binding"
        );
        lock.hub
            .unsloth
            .files
            .into_iter()
            .filter(|(name, _)| name.ends_with(".gguf"))
            .map(|(filename, file)| {
                ensure!(file.lfs_size == Some(file.size), "B2 LFS size mismatch");
                let member = SetMember {
                    filename: filename.clone(),
                    bytes: file.size,
                    sha256: file.lfs_sha256.context("B2 object lacks LFS SHA-256")?,
                };
                member.validate()?;
                Ok((filename, member))
            })
            .collect()
    }
    LOCK.as_ref()
        .map_err(|error| anyhow::anyhow!(error.clone()))
}

fn locked_members(prefix: &str) -> Result<Vec<SetMember>> {
    let members: Vec<_> = locked_files()?
        .values()
        .filter(|member| {
            split_name(&member.filename).is_some_and(|(candidate, _, _)| candidate == prefix)
        })
        .cloned()
        .collect();
    ensure!(!members.is_empty(), SetError::LockMismatch(prefix.into()));
    Ok(members)
}

/// Filter and bind the locked inventory before any per-file HEAD requests.
/// A pinned commit's unexpected/missing GGUF is a lock mismatch, not a partial set.
pub(super) fn locked_catalog_records(
    repository: &str,
    revision: &str,
    inventory: &BTreeSet<String>,
) -> Result<Option<&'static BTreeMap<String, SetMember>>> {
    if repository != B2_REPOSITORY {
        return Ok(None);
    }
    ensure!(
        revision == B2_REVISION,
        SetError::LockMismatch("revision".into())
    );
    let locked = locked_files()?;
    // Match the resolver's case-insensitive extension filter before any HEAD.
    // Both collections are ordered; repository-relative paths remain exact.
    let actual = inventory.iter().filter(|name| {
        name.as_bytes()
            .last_chunk::<5>()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(b".gguf"))
    });
    ensure!(
        actual.eq(locked.keys()),
        SetError::LockMismatch("repository GGUF inventory".into())
    );
    Ok(Some(locked))
}

/// Incomplete generic groups remain discoverable but never acquire a complete
/// commitment or poison unrelated single-file/complete-set selection.
#[derive(Debug)]
pub(crate) struct HubSetChoice {
    set: HubGgufSet,
    pub(crate) unavailable_reason: Option<String>,
}

impl serde::Serialize for HubSetChoice {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut output = serializer.serialize_struct("HubSetChoice", 6)?;
        output.serialize_field("repository", &self.set.repository)?;
        output.serialize_field("revision", &self.set.revision)?;
        output.serialize_field("selector", &self.set.selector)?;
        output.serialize_field("members", &self.set.members)?;
        output.serialize_field(
            "identity_sha256",
            &self
                .unavailable_reason
                .is_none()
                .then_some(&self.set.identity_sha256),
        )?;
        output.serialize_field("unavailable_reason", &self.unavailable_reason)?;
        output.end()
    }
}

impl HubSetChoice {
    pub(crate) fn set(&self) -> &HubGgufSet {
        &self.set
    }

    fn validate_complete(&self) -> Result<()> {
        let (_, _, count) =
            split_name(&self.set.members[0].filename).expect("discovered split name");
        ensure!(
            self.set.members.len() == count,
            SetError::Incomplete(self.set.members[0].filename.clone())
        );
        self.set.validate()
    }

    fn complete(self) -> Result<HubGgufSet> {
        self.validate_complete()?;
        Ok(self.set)
    }
}

pub(crate) fn catalog_choices(catalog: &HubGgufCatalog) -> Result<Vec<HubSetChoice>> {
    if catalog.repository == B2_REPOSITORY {
        let inventory = catalog
            .artifacts
            .iter()
            .map(|artifact| artifact.filename.clone())
            .collect();
        let locked = locked_catalog_records(&catalog.repository, &catalog.revision, &inventory)?
            .context("missing authoritative B2 catalog")?;
        ensure!(
            catalog.artifacts.len() == locked.len(),
            SetError::LockMismatch("duplicate catalog members".into())
        );
        for artifact in &catalog.artifacts {
            let expected = locked
                .get(&artifact.filename)
                .ok_or_else(|| SetError::LockMismatch(artifact.filename.clone()))?;
            ensure!(
                artifact.repository == catalog.repository
                    && artifact.revision == catalog.revision
                    && artifact.bytes == expected.bytes
                    && artifact.sha256 == expected.sha256
                    && artifact.role == classify_hub_gguf(&artifact.filename).0,
                SetError::LockMismatch(artifact.filename.clone())
            );
        }
    }
    let mut groups: BTreeMap<&str, Vec<&HubGgufArtifact>> = BTreeMap::new();
    for artifact in &catalog.artifacts {
        if artifact.role != "text_model" {
            continue;
        }
        if let Some((prefix, _, _)) = split_name(&artifact.filename) {
            ensure!(
                artifact.repository == catalog.repository && artifact.revision == catalog.revision,
                "set member repository binding mismatch"
            );
            groups.entry(prefix).or_default().push(artifact);
        }
    }
    let mut choices = Vec::with_capacity(groups.len());
    for (prefix, mut artifacts) in groups {
        artifacts.sort_by(|a, b| a.filename.cmp(&b.filename));
        let members: Vec<_> = artifacts
            .into_iter()
            .map(|artifact| SetMember {
                filename: artifact.filename.clone(),
                bytes: artifact.bytes,
                sha256: artifact.sha256.clone(),
            })
            .collect();
        for member in &members {
            member.validate()?;
        }
        let (_, _, count) = split_name(&members[0].filename).expect("discovered split name");
        let identity_sha256 = if members.len() == count && members.len() >= 2 {
            hub_set_digest(&members)?
        } else {
            String::new()
        };
        let mut choice = HubSetChoice {
            set: HubGgufSet {
                repository: catalog.repository.clone(),
                revision: catalog.revision.clone(),
                selector: selector_for(prefix),
                identity_sha256,
                members,
            },
            unavailable_reason: None,
        };
        if let Err(error) = choice.validate_complete() {
            if catalog.repository == B2_REPOSITORY {
                return Err(error);
            }
            if !matches!(
                error.downcast_ref::<SetError>(),
                Some(SetError::Incomplete(_) | SetError::Order(_))
            ) {
                return Err(error);
            }
            choice.unavailable_reason = Some(error.to_string());
        }
        choices.push(choice);
    }
    Ok(choices)
}

pub(crate) fn catalog_sets(catalog: &HubGgufCatalog) -> Result<Vec<HubGgufSet>> {
    catalog_choices(catalog)?
        .into_iter()
        .filter(|choice| choice.unavailable_reason.is_none())
        .map(|choice| choice.complete())
        .collect()
}

pub(crate) fn select_set(
    catalog: &HubGgufCatalog,
    spec: &RepositoryModelSpec,
) -> Result<Option<HubGgufSet>> {
    let mut matches = catalog_choices(catalog)?
        .into_iter()
        .filter(|choice| choice.set.matches(spec));
    let selected = matches.next();
    if matches.next().is_some() {
        return Err(
            SetError::SelectorCollision(spec.requested_selector().unwrap_or("").into()).into(),
        );
    }
    let mut selected = selected.map(|choice| choice.complete()).transpose()?;
    if let (Some(set), Some(selector)) = (selected.as_mut(), spec.requested_selector()) {
        let (prefix, _, _) = split_name(&set.members[0].filename).expect("validated split set");
        let basename = prefix.rsplit('/').next().expect("split basename");
        if set.selector == basename
            && selector.len() < basename.len()
            && basename
                .to_ascii_lowercase()
                .ends_with(&format!("-{}", selector.to_ascii_lowercase()))
        {
            set.selector = basename[basename.len() - selector.len()..].to_owned();
        }
    }
    Ok(selected)
}

pub(crate) fn download_set(
    set: &HubGgufSet,
    progress: &mut dyn FnMut(HubTransferProgress),
) -> Result<VerifiedHubSet> {
    let prefixes = admission::preflight(set)?;
    let cache_dir = resolve_hf_cache_dir();
    let uncached = set.members.iter().try_fold(0_u64, |sum, member| {
        let bytes = if cached_hub_file_path(
            &cache_dir,
            &set.repository,
            &set.revision,
            &member.filename,
            member.bytes,
        )
        .is_some()
        {
            0
        } else {
            member.bytes
        };
        sum.checked_add(bytes)
            .context("uncached set byte sum overflow")
    })?;
    check_artifact_disk_preflight(&set.repository, &cache_dir, uncached)?;
    let mut paths = Vec::with_capacity(set.members.len());
    for member in &set.members {
        let path = match cached_pinned_file(&set.repository, &set.revision, &member.filename) {
            Some(path) => path,
            None => download_pinned_file_with_progress(
                &set.repository,
                &set.revision,
                &member.filename,
                Some(member.bytes),
                progress,
            )?,
        };
        paths.push(path);
    }
    set.verify_prefetched_paths(&paths, &prefixes)
}

#[cfg(test)]
mod tests;
