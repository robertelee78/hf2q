//! Canonical complete split sets, with the ADR-066 B2 lock as reference authority.

use super::*;
use crate::core::bounded_file::StableRegularFile;
pub(crate) use crate::core::provenance::artifact_identity::set::{
    hub_set_digest, SetIdentity, SetMember,
};
use crate::model_spec::{parse_repository_spec, RepositoryModelSpec};
use crate::serve::quant_select::QuantType;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

pub(super) mod admission;

#[cfg(test)]
pub(crate) const B2_REPOSITORY: &str = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF";
#[cfg(test)]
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
        // "-00001-of-00001" is one whole file, not a set.
        || (ordinal == "00001" && count == "00001")
    {
        return None;
    }
    Some((prefix, ordinal.parse().ok()?, count.parse().ok()?))
}

/// `NAME-00001-of-00002.gguf` in a repository that has no `NAME-00002-of-00002.gguf`.
pub(super) fn lacks_second_part(filename: &str, names: &std::collections::BTreeSet<String>) -> bool {
    matches!(split_name(filename), Some((prefix, 1, 2)) if !names.contains(&format!("{prefix}-00002-of-00002.gguf")))
}

fn selector_for(prefix: &str) -> String {
    let basename = prefix.rsplit('/').next().unwrap_or(prefix);
    // Publisher profiles contain hyphens; never reduce a UD profile to its
    // dominant general.file_type or its final filename token.
    if let Some(index) = basename.find("-UD-") {
        return basename[index + 1..].to_owned();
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
    if let Some(quant) = infer_filename_quant(&basename.to_ascii_lowercase()) {
        return quant;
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
                    || split_name(&self.members[0].filename)
                        .and_then(|(prefix, _, _)| infer_filename_quant(&prefix.to_ascii_lowercase()))
                        .is_some_and(|quant| quant.eq_ignore_ascii_case(selector))
                    || spec.matches_hosted_filename(&self.members[0].filename)
                    || split_name(&self.members[0].filename).is_some_and(|(prefix, _, _)| {
                        prefix
                            .rsplit('/')
                            .next()
                            .is_some_and(|basename| basename.eq_ignore_ascii_case(selector))
                    })
            })
    }

    /// The selector is this set's own name or folder, not just the end of its
    /// name: `Q2_K` means the folder `Q2_K` even beside `HC-Q2_K`.
    pub(crate) fn named_exactly(&self, spec: &RepositoryModelSpec) -> bool {
        spec.requested_selector().is_some_and(|selector| {
            selector.eq_ignore_ascii_case(&self.selector)
                || self.members[0].filename.rsplit('/').nth(1)
                    .is_some_and(|folder| folder.eq_ignore_ascii_case(selector))
        })
    }

    /// The set as one hosted choice, to be weighed like a single file. Its
    /// first member stands for all of them.
    pub(crate) fn as_choice(&self) -> Result<HubGgufArtifact> {
        let first = &self.members[0];
        let (prefix, _, _) = split_name(&first.filename).context("not a split filename")?;
        Ok(HubGgufArtifact {
            repository: self.repository.clone(),
            revision: self.revision.clone(),
            filename: first.filename.clone(),
            bytes: self.bytes()?,
            sha256: first.sha256.clone(),
            quant_hint: infer_filename_quant(&prefix.to_ascii_lowercase()),
            role: "text_model".to_owned(),
            selectable: true,
            unavailable_reason: None,
        })
    }

    /// What its headers say, or why this build cannot run the set. Its
    /// projector is looked for when the set is opened.
    pub(crate) fn probe(&self) -> Result<HubGgufHeaderCompatibility, DownloadError> {
        let admission::Admitted { architecture, file_type, resident_bytes, full_precision, .. } = admission::probe(self)?;
        Ok(HubGgufHeaderCompatibility {
            architecture,
            requires_projector: false,
            quant: file_type.and_then(QuantType::from_gguf_file_type).unwrap_or(QuantType::OTHER),
            full_precision,
            resident_bytes,
        })
    }

    /// When the last member arrived, if this machine holds all of them.
    pub(crate) fn cached_since(&self) -> Option<std::time::SystemTime> {
        self.members
            .iter()
            .map(|member| {
                let path = cached_pinned_file(&self.repository, &self.revision, &member.filename)?;
                let file = path.metadata().ok().filter(|file| file.len() == member.bytes)?;
                file.modified().ok()
            })
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .max()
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
            retained.push(
                StableRegularFile::open_operator_path_exact(path, member.bytes)?
                    .ok_or_else(|| SetError::Payload(member.filename.clone()))?,
            );
        }
        // Read members side by side and say so. The digests are remembered,
        // so the model load that follows does not read them again.
        let digests = crate::core::bounded_file::digests::sha256_members(
            &mut retained,
            crate::serve::api::state::default_cache_dir().as_deref(),
            |done, total| {
                crate::serve::startup_progress::load_tensors(
                    crate::serve::startup_progress::LoadStage::ModelVerification,
                    done / 1_000_000,
                    Some((total / 1_000_000).max(1)),
                )
            },
        )?;
        let mut bad = None;
        for ((member, path), digest) in self.members.iter().zip(paths).zip(digests) {
            if digest.as_deref() != Some(member.sha256.as_str()) {
                if digest.is_some_and(|actual| discard_corrupt_blob(path, &actual)) {
                    tracing::warn!(
                        "`{}` was damaged and has been removed; start again to download it",
                        member.filename
                    );
                }
                bad.get_or_insert_with(|| SetError::Payload(member.filename.clone()));
            }
        }
        if let Some(bad) = bad {
            return Err(bad.into());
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
        crate::inference::gguf_storage::published_shards(&native) == members.len(),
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
    let mut groups: BTreeMap<&str, Vec<&HubGgufArtifact>> = BTreeMap::new();
    for artifact in &catalog.artifacts {
        // Members are never selectable one by one; a lone part 1 is a model.
        if artifact.role != "text_model" || artifact.selectable {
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

/// What a user may write after `repository:` for each model on offer, with
/// its size and (first) file, smallest first.
pub(crate) fn labels(catalog: &HubGgufCatalog) -> Result<Vec<(u64, String, String)>> {
    let singles = || catalog.artifacts.iter().filter(|file| file.selectable);
    let finds = |label: &str, filename: &str| {
        let Ok(spec) = parse_repository_spec(&format!("{}:{label}", catalog.repository)) else {
            return false;
        };
        match select_set(catalog, &spec) {
            Ok(Some(set)) => set.members[0].filename == filename,
            Ok(None) => singles()
                .filter(|file| spec.matches_hosted_filename(&file.filename))
                .map(|file| file.filename.as_str())
                .eq([filename]),
            Err(_) => false,
        }
    };
    let mut labels = Vec::new();
    for set in catalog_sets(catalog)? {
        labels.push((set.bytes()?, set.selector, set.members[0].filename.clone()));
    }
    labels.extend(singles().map(|file| {
        let stem = &file.filename[..file.filename.len() - ".gguf".len()];
        (file.bytes, selector_for(stem), file.filename.clone())
    }));
    // A label that does not lead to this one file gives way to its full name.
    for (_, label, filename) in &mut labels {
        if !finds(label, filename) {
            label.clone_from(filename);
        }
    }
    labels.retain(|(_, label, filename)| finds(label, filename));
    labels.sort();
    Ok(labels)
}

pub(crate) fn select_set(
    catalog: &HubGgufCatalog,
    spec: &RepositoryModelSpec,
) -> Result<Option<HubGgufSet>> {
    let mut matches: Vec<_> = catalog_choices(catalog)?
        .into_iter()
        .filter(|choice| choice.set.matches(spec))
        .collect();
    if matches.len() > 1 && matches.iter().any(|choice| choice.set.named_exactly(spec)) {
        matches.retain(|choice| choice.set.named_exactly(spec));
    }
    let selected = matches.pop();
    if !matches.is_empty() {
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
    let admission::Admitted { prefixes, table, .. } = admission::preflight(set)?;
    // A table published on its own is fetched like a member. It stays out of
    // the set's identity, which other quantizations of the repository share.
    let files: Vec<&SetMember> = set.members.iter().chain(&table).collect();
    let cache_dir = resolve_hf_cache_dir();
    let uncached = files.iter().try_fold(0_u64, |sum, member| {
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
    let missing = missing_files(&set.repository, &set.revision, files.iter().map(|member| member.parts()));
    check_artifact_disk_preflight(&set.repository, &cache_dir, missing)?;
    if let Some(table) = &table {
        name_table(&set.repository, &set.revision, table);
    }
    // One model, one bar: count finished members and time the whole transfer.
    let started = std::time::Instant::now();
    let mut estimator = crate::input::transfer_estimate::TransferEstimator::new();
    let mut finished = 0;
    let mut paths = Vec::with_capacity(files.len());
    for member in &files {
        let mut whole = |file: HubTransferProgress| {
            let elapsed = started.elapsed();
            let completed_bytes = finished + file.completed_bytes;
            progress(HubTransferProgress {
                completed_bytes,
                total_bytes: uncached,
                elapsed_ms: elapsed.as_millis() as u64,
                complete: completed_bytes >= uncached,
                estimate: estimator.observe(elapsed, completed_bytes, uncached, None),
            });
        };
        let path = match cached_pinned_file(&set.repository, &set.revision, &member.filename) {
            Some(path) => path,
            None => download_pinned_file_with_progress(
                &set.repository,
                &set.revision,
                &member.filename,
                Some(member.bytes),
                Some(&member.sha256),
                &mut whole,
            )
            .inspect(|_| finished += member.bytes)?,
        };
        paths.push(path);
    }
    if let Some(table) = &table {
        let path = paths.pop().expect("the table is the last file");
        verify_member(table, &path)?;
    }
    set.verify_prefetched_paths(&paths, &prefixes)
}

/// Say before the transfer which table comes with the model.
pub(super) fn name_table(repository: &str, revision: &str, table: &SetMember) {
    if cached_pinned_file(repository, revision, &table.filename).is_none() {
        tracing::info!(
            target: "hf2q::audit",
            "This model needs the n-gram (Engram) table that the repository keeps in a file of its own; downloading {} too ({:.1} GB)",
            table.filename, table.bytes as f64 / 1e9
        );
    }
}

/// Fetch and authenticate a table that one hosted file needs beside it.
pub(super) fn download_table(
    repository: &str,
    revision: &str,
    table: &SetMember,
    progress: &mut dyn FnMut(HubTransferProgress),
) -> Result<()> {
    let path = match cached_pinned_file(repository, revision, &table.filename) {
        Some(path) => path,
        None => download_pinned_file_with_progress(
            repository, revision, &table.filename, Some(table.bytes), Some(&table.sha256), progress,
        )?,
    };
    verify_member(table, &path)
}

/// The digest is remembered, so the load that follows does not read it again.
fn verify_member(member: &SetMember, path: &Path) -> Result<()> {
    let mut file = [StableRegularFile::open_operator_path_exact(path, member.bytes)?
        .ok_or_else(|| SetError::Payload(member.filename.clone()))?];
    let digest = crate::core::bounded_file::digests::sha256_members(
        &mut file,
        crate::serve::api::state::default_cache_dir().as_deref(),
        |_, _| {},
    )?
    .remove(0);
    if digest.as_deref() != Some(member.sha256.as_str()) {
        if digest.is_some_and(|actual| discard_corrupt_blob(path, &actual)) {
            tracing::warn!("`{}` was damaged and has been removed; start again to download it", member.filename);
        }
        return Err(SetError::Payload(member.filename.clone()).into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
