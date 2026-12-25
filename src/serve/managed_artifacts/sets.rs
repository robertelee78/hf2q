//! Complete-set local-first resolution. A regular binding is published with
//! every member in one no-replace directory transaction; payloads stay in the
//! native Hub cache or operator-owned local files.

use super::*;
use crate::core::bounded_file::{read_bounded_regular_nofollow, StableRegularFile};
use crate::core::provenance::artifact_identity::{
    fingerprint,
    set::{SetIdentity, SetMember},
};
use crate::core::split_artifact::filesystem::Directory;
use crate::input::hf_download::gguf_set::{self, HubGgufSet, SetError, VerifiedHubSet};
#[cfg(test)]
use std::os::unix::fs::symlink;
use std::sync::Arc;

mod store;
mod verification;

pub(super) mod catalog;
pub(crate) use catalog::list as list_catalogs;

pub(crate) const STORE: &str = "artifact-sets";
const BINDING: &str = "binding.json";
const MAX_BINDING: u64 = crate::core::split_artifact::MAX_MANIFEST_BYTES;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
enum Source {
    Hub { catalog: HubGgufSet },
    Local { members: Vec<SetMember> },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Binding {
    schema_version: u32,
    repository: String,
    revision: String,
    selector: String,
    identity: SetIdentity,
    source: Source,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    verification: Vec<verification::Observation>,
}

impl Binding {
    fn members(&self) -> &[SetMember] {
        match &self.source {
            Source::Hub { catalog } => &catalog.members,
            Source::Local { members } => members,
        }
    }
    fn same_authority(&self, other: &Self) -> bool {
        self.schema_version == other.schema_version
            && self.repository == other.repository
            && self.revision == other.revision
            && self.selector == other.selector
            && self.identity == other.identity
            && self.source == other.source
    }
    fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.schema_version == 1,
            "unsupported managed-set binding schema"
        );
        parse_identity_spec(&self.repository, &self.selector)?;
        anyhow::ensure!(
            self.identity.digest().len() == 64
                && self
                    .identity
                    .digest()
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "invalid managed set identity"
        );
        let members = self.members();
        anyhow::ensure!(
            (2..=65_535).contains(&members.len()),
            "invalid managed set member count"
        );
        anyhow::ensure!(
            self.verification.len() <= members.len(),
            "invalid verified-file observation count"
        );
        let (prefix, first, count) = gguf_set::split_name(&members[0].filename)
            .context("invalid managed set entry filename")?;
        anyhow::ensure!(
            first == 1 && count == members.len(),
            SetError::Order(members[0].filename.clone())
        );
        for (index, member) in members.iter().enumerate() {
            member.validate()?;
            anyhow::ensure!(
                gguf_set::split_name(&member.filename) == Some((prefix, index + 1, count)),
                SetError::Order(member.filename.clone())
            );
        }
        match (&self.source, &self.identity) {
            (Source::Hub { catalog }, SetIdentity::AuthenticatedHub { sha256 }) => {
                catalog.validate()?;
                anyhow::ensure!(catalog.repository == self.repository && catalog.revision == self.revision && catalog.selector == self.selector && catalog.identity_sha256 == *sha256, "managed Hub set binding mismatch");
            }
            (Source::Local { .. }, SetIdentity::UnverifiedLocal { .. }) => {
                if self.revision != "?" && self.revision != "local" {
                    HfModelReference::parse(&self.repository, Some(&self.revision))?.resolve(&self.revision)?;
                }
            }
            _ => bail!("managed set identity-kind mismatch: local declarations cannot authenticate Hub payloads"),
        }
        Ok(())
    }
}

fn parse_identity_spec(repository: &str, selector: &str) -> Result<RepositoryModelSpec> {
    crate::model_spec::parse_repository_spec(&format!("{repository}:{selector}"))
}

pub(crate) struct ResolvedManagedSet {
    pub(crate) repository: String,
    pub(crate) revision: String,
    pub(crate) selector: String,
    pub(crate) identity: SetIdentity,
    pub(crate) first_shard: PathBuf,
    binding: Binding,
    paths: Vec<PathBuf>,
    retained: Vec<StableRegularFile>,
    root: Arc<Directory>,
}

impl ResolvedManagedSet {
    pub(crate) fn member_count(&self) -> usize {
        self.paths.len()
    }
    pub(crate) fn pool_identity(&self) -> String {
        self.identity
            .request_model(&self.repository, &self.revision, &self.selector)
    }
    #[cfg(test)]
    pub(crate) fn kv_fingerprint(&self) -> crate::serve::kv_persist::format::ModelFingerprint {
        crate::serve::kv_persist::format::compute_model_fingerprint(
            &self.pool_identity(),
            &self.selector,
            "",
            "",
            "",
        )
    }
    fn ensure_current(&self) -> Result<()> {
        for (member, retained) in self.binding.members().iter().zip(&self.retained) {
            anyhow::ensure!(
                retained.is_stable()?,
                SetError::Payload(member.filename.clone())
            );
        }
        Ok(())
    }
}

/// The 0731 adapter receives its exact legacy label for single files.
/// Unqualified V4.1 is never routed into that family adapter.
pub(crate) fn anchor_quant_identity(
    gguf: &mlx_native::gguf::GgufFile,
    path: &Path,
    legacy_quant: Option<&str>,
) -> Result<Option<String>> {
    anyhow::ensure!(
        gguf.metadata_string("general.architecture") != Some("deepseek41"),
        "V4.1 recovery-anchor family admission is not qualified"
    );
    if gguf.shard_count() == 1 {
        return Ok(legacy_quant.map(str::to_owned));
    }
    let parent = path.parent().context("split set has no parent")?;
    if parent.join(BINDING).exists() {
        let set = load(parent, &crate::serve::cache::default_root()?)?;
        anyhow::ensure!(
            set.member_count() == gguf.shard_count(),
            "runtime set binding member count changed"
        );
        for (index, retained) in set.retained.iter().enumerate() {
            let actual = StableRegularFile::from_open_file(
                gguf.try_clone_shard_file(index)?,
                &set.paths[index],
                set.binding.members()[index].bytes,
            )?
            .context("runtime set member changed")?;
            anyhow::ensure!(
                actual.identity() == retained.identity(),
                "runtime set binding does not describe retained payloads"
            );
        }
        return Ok(Some(set.identity.key(&set.selector)));
    }
    let selector = gguf
        .metadata_string("hf2q.quantization.profile")
        .or(legacy_quant)
        .unwrap_or("local-split");
    let identity = SetIdentity::UnverifiedLocal {
        sha256: fingerprint(gguf, path)?,
    };
    Ok(Some(identity.key(selector)))
}

fn leaf(member: &SetMember) -> &str {
    member
        .filename
        .rsplit('/')
        .next()
        .expect("validated member name")
}

fn from_verified(verified: VerifiedHubSet, root: Arc<Directory>) -> Result<ResolvedManagedSet> {
    let identity = verified.identity();
    let observations = verification::from_verified(&verified.catalog.members, &verified.retained)?;
    let binding = Binding {
        schema_version: 1,
        repository: verified.catalog.repository.clone(),
        revision: verified.catalog.revision.clone(),
        selector: verified.catalog.selector.clone(),
        identity,
        source: Source::Hub {
            catalog: verified.catalog,
        },
        verification: observations,
    };
    Ok(resolved_from_binding(
        binding,
        verified.paths,
        verified.retained,
        root,
    ))
}

fn resolved_from_binding(
    binding: Binding,
    paths: Vec<PathBuf>,
    retained: Vec<StableRegularFile>,
    root: Arc<Directory>,
) -> ResolvedManagedSet {
    ResolvedManagedSet {
        repository: binding.repository.clone(),
        revision: binding.revision.clone(),
        selector: binding.selector.clone(),
        identity: binding.identity.clone(),
        first_shard: paths[0].clone(),
        binding,
        paths,
        retained,
        root,
    }
}

pub(crate) fn load(directory: &Path, cache_root: &Path) -> Result<ResolvedManagedSet> {
    let root = Arc::new(Directory::open_root(cache_root)?);
    let entry = store::entry_at(root, directory)?;
    load_entry_with_hash(&entry, StableRegularFile::sha256)
}

fn load_entry_with_hash(
    entry: &store::Entry,
    hash: impl FnMut(&mut StableRegularFile) -> std::io::Result<Option<String>>,
) -> Result<ResolvedManagedSet> {
    entry.validate()?;
    let _lock = verification::lock(&entry.directory)?;
    entry.validate()?;
    let original = entry.directory.open_file(BINDING)?;
    // Checked, not changed: changing it would stale the identity validated
    // above. On a disk that keeps no permissions the reported mode is not
    // hf2q's to set; where ownership is enforced, a binding the other users of
    // this Mac could reach is still refused, as before.
    anyhow::ensure!(
        !crate::core::mode_support::others_can_read(&original.file, original.identity.mode),
        "managed verification binding can be read by the other users of this Mac"
    );
    let mut binding: Binding = serde_json::from_slice(&original.read_bounded(MAX_BINDING)?)?;
    binding.validate()?;
    entry.validate_binding(&binding)?;
    let paths: Vec<_> = binding
        .members()
        .iter()
        .map(|member| entry.directory.path.join(leaf(member)))
        .collect();
    let members = match &binding.source {
        Source::Hub { catalog } => &catalog.members,
        Source::Local { members } => members,
    };
    let (retained, changed) =
        verification::verify(members, &paths, &mut binding.verification, hash)?;
    if matches!(binding.source, Source::Local { .. }) {
        anyhow::ensure!(
            binding.identity.digest()
                == crate::core::provenance::artifact_identity::set::local_set_digest(
                    binding.members()
                )?,
            "unverified-local whole-set content changed"
        );
    }
    entry.validate_binding(&binding)?;
    original.validate_at(&entry.directory)?;
    if changed {
        verification::persist(entry, &original, &binding, &retained)?;
    }
    let resolved =
        resolved_from_binding(binding, paths, retained, Arc::clone(&entry.repository.root));
    resolved.ensure_current()?;
    entry.validate_binding(&resolved.binding)?;
    Ok(resolved)
}

/// An explicit output cannot supply cached observations. Its immutable fields
/// must match the caller's freshly resolved/retained authority, and any reused
/// observations come exclusively from that caller, not the output's JSON.
fn load_output(
    directory: &Directory,
    expected: &Binding,
    root: Arc<Directory>,
) -> Result<ResolvedManagedSet> {
    let original = directory.open_file(BINDING)?;
    let mut binding: Binding = serde_json::from_slice(&original.read_bounded(MAX_BINDING)?)?;
    binding.validate()?;
    anyhow::ensure!(
        binding.same_authority(expected),
        "set destination conflicts with immutable artifact"
    );
    binding.verification = expected.verification.clone();
    let paths: Vec<_> = binding
        .members()
        .iter()
        .map(|member| directory.path.join(leaf(member)))
        .collect();
    let members = match &binding.source {
        Source::Hub { catalog } => &catalog.members,
        Source::Local { members } => members,
    };
    let (retained, _) = verification::verify(
        members,
        &paths,
        &mut binding.verification,
        StableRegularFile::sha256,
    )?;
    original.validate_at(directory)?;
    Ok(resolved_from_binding(binding, paths, retained, root))
}

fn ensure_store_parent(root: Arc<Directory>, repository: &str) -> Result<Arc<store::Repository>> {
    store::Repository::ensure(root, repository)
}

/// The Hub revision that the managed set in this folder came from.
pub(crate) fn bound_revision(folder: &Path) -> Option<String> {
    let bytes = read_bounded_regular_nofollow(&folder.join(BINDING), MAX_BINDING).ok()??;
    let binding: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    if binding["source"]["kind"] != "hub" {
        return None;
    }
    Some(binding["revision"].as_str()?.to_owned())
}

fn storage_key(binding: &Binding) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(
        binding
            .identity
            .request_model(&binding.repository, &binding.revision, &binding.selector)
            .as_bytes(),
    ))
}

fn publish(
    set: ResolvedManagedSet,
    destination: &store::Destination,
) -> Result<ResolvedManagedSet> {
    publish_with_hook(set, destination, || Ok(()))
}

fn publish_with_hook(
    mut set: ResolvedManagedSet,
    destination: &store::Destination,
    after_retention: impl FnOnce() -> Result<()>,
) -> Result<ResolvedManagedSet> {
    set.binding.validate()?;
    set.ensure_current()?;
    destination.validate()?;
    after_retention()?;
    destination.validate()?;
    if let Some(directory) = destination.existing()? {
        let existing = match destination.root() {
            Some(repository) => load_entry_with_hash(
                &repository.entry(&destination.name)?,
                StableRegularFile::sha256,
            )?,
            None => load_output(&directory, &set.binding, Arc::clone(&set.root))?,
        };
        anyhow::ensure!(
            existing.binding.same_authority(&set.binding),
            "set destination conflicts with immutable artifact"
        );
        destination.validate()?;
        directory.validate_child(destination.parent())?;
        return Ok(existing);
    }
    let parent = destination.parent();
    let stage_name = format!(".hf2q-set-{}", uuid::Uuid::new_v4());
    let staged = parent.create_child(&stage_name)?;
    for (member, file) in set.binding.members().iter().zip(&set.retained) {
        let source = file
            .canonical_path_for_identity()?
            .context("set source changed before publication")?;
        rustix::fs::symlinkat(&source, &staged.file, leaf(member))?;
    }
    let binding_bytes = serde_json::to_vec(&set.binding)?;
    anyhow::ensure!(
        binding_bytes.len() as u64 <= MAX_BINDING,
        "verified set binding exceeds its byte bound"
    );
    staged.create_file(BINDING, &binding_bytes)?;
    staged.create_file(verification::LOCK, &[])?;
    staged.sync()?;
    set.ensure_current()?;
    destination.validate()?;
    staged.validate_child(parent)?;
    parent.rename(&stage_name, parent, &destination.name, true)?;
    parent.sync()?;
    let installed = parent.child(&destination.name)?;
    set.paths = set
        .binding
        .members()
        .iter()
        .map(|member| installed.path.join(leaf(member)))
        .collect();
    set.first_shard = set.paths[0].clone();
    gguf_set::verify_native_members(set.binding.members(), &set.paths, &set.retained)?;
    destination.validate()?;
    installed.validate_child(parent)?;
    Ok(set)
}

/// Existing directories are output roots; other explicit set outputs are new
/// directory endpoints. A complete set is never flattened into one GGUF file.
pub(crate) fn relocate(
    set: ResolvedManagedSet,
    explicit_output: Option<&Path>,
) -> Result<ResolvedManagedSet> {
    let Some(output) = explicit_output else {
        return Ok(set);
    };
    let destination = store::Destination::operator(&output_destination(&set.binding, output)?)?;
    publish(set, &destination)
}

fn output_destination(binding: &Binding, output: &Path) -> Result<PathBuf> {
    anyhow::ensure!(!output.to_string_lossy().ends_with(".gguf") && !output.to_string_lossy().ends_with(".hf2q.json"),
        "a complete set output must be a directory, not a single GGUF or local-publication document");
    Ok(if output.is_dir() && !output.join(BINDING).exists() {
        output.join(storage_key(binding))
    } else {
        output.to_path_buf()
    })
}

pub(super) fn materialize_hub(
    set: &HubGgufSet,
    output: Option<&Path>,
    cache_root: &Path,
    progress: &mut StartupProgress<'_>,
) -> Result<ResolvedManagedSet> {
    materialize_hub_with(set, output, cache_root, |set| {
        gguf_set::download_set(set, &mut |transfer| {
            progress(StartupEvent::HostedDownloadProgress {
                filename: set.selector.clone(),
                completed_bytes: transfer.completed_bytes,
                total_bytes: transfer.total_bytes,
                elapsed_ms: transfer.elapsed_ms,
                estimate: transfer.estimate,
            })
        })
    })
}

pub(super) fn materialize_hub_with(
    set: &HubGgufSet,
    output: Option<&Path>,
    cache_root: &Path,
    transfer: impl FnOnce(&HubGgufSet) -> Result<VerifiedHubSet>,
) -> Result<ResolvedManagedSet> {
    set.validate()?;
    let binding = Binding {
        schema_version: 1,
        repository: set.repository.clone(),
        revision: set.revision.clone(),
        selector: set.selector.clone(),
        identity: SetIdentity::AuthenticatedHub {
            sha256: set.identity_sha256.clone(),
        },
        source: Source::Hub {
            catalog: set.clone(),
        },
        verification: Vec::new(),
    };
    fs::create_dir_all(cache_root)?;
    let root = Arc::new(Directory::open_root(cache_root)?);
    let parent = ensure_store_parent(Arc::clone(&root), &binding.repository)?;
    let destination = parent.destination(storage_key(&binding))?;
    let _lock = CacheLock::acquire(
        &cache_root
            .join("locks")
            .join(format!("set-{}.lock", storage_key(&binding))),
    )?;
    if destination.existing()?.is_some() {
        let existing =
            load_entry_with_hash(&parent.entry(&destination.name)?, StableRegularFile::sha256)?;
        anyhow::ensure!(
            existing.binding.same_authority(&binding),
            "managed set conflicts with requested immutable artifact"
        );
        return relocate(existing, output);
    }
    if let Some(output) = output {
        let target = store::Destination::operator(&output_destination(&binding, output)?)?;
        if let Some(directory) = target.existing()? {
            let existing = load_output(&directory, &binding, Arc::clone(&root))?;
            target.validate()?;
            directory.validate_child(target.parent())?;
            return relocate(publish(existing, &destination)?, Some(output));
        }
    }
    let verified = transfer(set)?;
    verified.ensure_current()?;
    anyhow::ensure!(
        &verified.catalog == set,
        "download returned a different complete set"
    );
    relocate(
        publish(from_verified(verified, root)?, &destination)?,
        output,
    )
}

/// The verified set of a repository that was stored last.
pub(super) fn newest(repository: &str, cache_root: &Path) -> Result<Option<ResolvedManagedSet>> {
    list(cache_root, Some(repository))?
        .into_iter()
        .max_by_key(|entry| fs::metadata(&entry.directory).and_then(|found| found.modified()).ok())
        .map(|entry| load_entry_with_hash(&entry.authority, StableRegularFile::sha256))
        .transpose()
}

pub(super) fn find_local(
    spec: &RepositoryModelSpec,
    model_dirs: &[PathBuf],
    cache_root: &Path,
) -> Result<Option<ResolvedManagedSet>> {
    let Some(selector) = spec.requested_selector() else {
        return Ok(None);
    };
    let mut selected = None;
    for entry in list(cache_root, Some(&spec.repository))? {
        if entry.matches_selector(selector) {
            let candidate = load_entry_with_hash(&entry.authority, StableRegularFile::sha256)?;
            if selected.as_ref().is_some_and(|old: &ResolvedManagedSet| {
                old.pool_identity() != candidate.pool_identity()
            }) {
                return Err(SetError::SelectorCollision(selector.into()).into());
            }
            selected = Some(candidate);
        }
    }
    if selected.is_some() {
        return Ok(selected);
    }
    let inventory = LocalArtifactInventory::for_serve(model_dirs)?.discover(None, None);
    for root in model_dirs {
        let document = root.join(crate::core::split_artifact::SPLIT_MANIFEST_FILE);
        if fs::symlink_metadata(&document).is_ok() {
            let bytes =
                read_bounded_regular_nofollow(&document, MAX_BINDING)?.ok_or_else(|| {
                    SetError::Incomplete("local manifest is not a bounded regular file".into())
                })?;
            let declaration: serde_json::Value = serde_json::from_slice(&bytes)?;
            if declaration["profile"]
                .as_str()
                .is_some_and(|profile| profile.eq_ignore_ascii_case(selector))
            {
                crate::core::split_artifact::resolve_split_bundle(&document)
                    .map_err(|error| SetError::Incomplete(error.to_string()))?;
            }
        }
    }
    for artifact in inventory.artifacts {
        let Some(bundle) = artifact.split_bundle else {
            continue;
        };
        if (!bundle.manifest().profile.eq_ignore_ascii_case(selector)
            && bundle.manifest().text.shards[0].name != selector)
            || (artifact.repository != "?" && artifact.repository != spec.repository)
        {
            continue;
        }
        if artifact.repository == "?"
            && !model_dirs
                .iter()
                .any(|root| root.canonicalize().ok().as_deref() == Some(artifact.root.as_path()))
        {
            continue;
        }
        let members: Vec<_> = bundle
            .manifest()
            .text
            .shards
            .iter()
            .map(|member| SetMember {
                filename: member.name.clone(),
                bytes: member.bytes,
                sha256: member.sha256.clone(),
            })
            .collect();
        let paths: Vec<_> = members
            .iter()
            .map(|member| bundle.generation_dir().join(&member.filename))
            .collect();
        let mut observations = Vec::new();
        let (retained, _) = verification::verify(
            &members,
            &paths,
            &mut observations,
            StableRegularFile::sha256,
        )?;
        let identity = SetIdentity::UnverifiedLocal {
            sha256: crate::core::provenance::artifact_identity::set::local_set_digest(&members)?,
        };
        let binding = Binding {
            schema_version: 1,
            repository: spec.repository.clone(),
            revision: artifact.revision,
            selector: bundle.manifest().profile.clone(),
            identity: identity.clone(),
            source: Source::Local { members },
            verification: observations,
        };
        binding.validate()?;
        fs::create_dir_all(cache_root)?;
        let candidate = resolved_from_binding(
            binding,
            paths,
            retained,
            Arc::new(Directory::open_root(cache_root)?),
        );
        if selected.as_ref().is_some_and(|old: &ResolvedManagedSet| {
            old.pool_identity() != candidate.pool_identity()
        }) {
            return Err(SetError::SelectorCollision(selector.into()).into());
        }
        selected = Some(candidate);
    }
    selected
        .map(|set| {
            let parent = ensure_store_parent(Arc::clone(&set.root), &set.binding.repository)?;
            let destination = parent.destination(storage_key(&set.binding))?;
            let _lock = CacheLock::acquire(
                &cache_root
                    .join("locks")
                    .join(format!("set-{}.lock", storage_key(&set.binding))),
            )?;
            publish(set, &destination)
        })
        .transpose()
}

pub(crate) struct SetCacheEntry {
    pub(crate) revision: String,
    pub(crate) repository: String,
    pub(crate) selector: String,
    pub(crate) identity: SetIdentity,
    pub(crate) bytes: u64,
    pub(crate) directory: PathBuf,
    pub(crate) first_filename: String,
    authority: store::Entry,
    binding: Binding,
}

impl SetCacheEntry {
    pub(crate) fn matches_selector(&self, selector: &str) -> bool {
        self.selector.eq_ignore_ascii_case(selector)
            || self.first_filename == selector
            // A declared-local profile is authoritative even when its files
            // retain another profile's basename. Only authenticated Hub sets
            // may derive a publisher selector from their catalog filenames.
            || (matches!(self.binding.source, Source::Hub { .. })
                && parse_identity_spec(&self.repository, selector)
                    .is_ok_and(|spec| spec.matches_hosted_filename(&self.first_filename)))
    }
}

/// Metadata-only cache reporting never hashes or admits model payloads.
pub(crate) fn list(cache_root: &Path, repository: Option<&str>) -> Result<Vec<SetCacheEntry>> {
    let requested_slug = repository
        .map(crate::serve::cache::slug_repo_id)
        .transpose()?;
    match fs::symlink_metadata(cache_root.join(STORE)) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
        Ok(_) => {}
    }
    let root = Arc::new(Directory::open_root(cache_root)?);
    let store = Arc::new(root.child(STORE)?);
    let mut entries = Vec::new();
    let slugs = store.names()?;
    // `._NAME` companions macOS wrote on a disk without extended attributes are
    // not cache entries; everything else unexpected is still an error.
    let slug_companions = store.apple_double_companions(&slugs)?;
    for slug in slugs {
        if slug_companions.contains(&slug)
            || requested_slug
                .as_ref()
                .is_some_and(|requested| requested != &slug)
        {
            continue;
        }
        let repository = store::Repository::in_store(Arc::clone(&root), Arc::clone(&store), &slug)?;
        let names = repository.directory.names()?;
        let companions = repository.directory.apple_double_companions(&names)?;
        for name in names {
            if name.starts_with(".hf2q-set-") || companions.contains(&name) {
                continue;
            }
            let authority = repository.entry(&name)?;
            let file = authority
                .directory
                .open_file(BINDING)
                .context("partial managed set cache entry")?;
            let binding: Binding = serde_json::from_slice(&file.read_bounded(MAX_BINDING)?)?;
            binding.validate()?;
            authority.validate_binding(&binding)?;
            file.validate_at(&authority.directory)?;
            let bytes = binding.members().iter().try_fold(0_u64, |sum, member| {
                sum.checked_add(member.bytes)
                    .context("set byte sum overflow")
            })?;
            entries.push(SetCacheEntry {
                repository: binding.repository.clone(),
                revision: binding.revision.clone(),
                selector: binding.selector.clone(),
                identity: binding.identity.clone(),
                bytes,
                directory: authority.directory.path.clone(),
                first_filename: binding.members()[0].filename.clone(),
                authority,
                binding,
            });
        }
        repository.validate()?;
    }
    store.validate_child(&root)?;
    root.validate_root()?;
    Ok(entries)
}

pub(crate) fn clear(
    cache_root: &Path,
    repository: Option<&str>,
    selector: Option<&str>,
) -> Result<u64> {
    clear_with_hook(cache_root, repository, selector, |_| Ok(()))
}

fn clear_with_hook(
    cache_root: &Path,
    repository: Option<&str>,
    selector: Option<&str>,
    after_enumeration: impl FnOnce(&[SetCacheEntry]) -> Result<()>,
) -> Result<u64> {
    let entries = list(cache_root, repository)?;
    after_enumeration(&entries)?;
    let mut removed = 0_u64;
    for entry in entries {
        if selector.is_some_and(|label| !entry.matches_selector(label)) {
            continue;
        }
        entry.authority.validate()?;
        let _lock = CacheLock::acquire(
            &cache_root
                .join("locks")
                .join(format!("set-{}.lock", storage_key(&entry.binding))),
        )?;
        entry.authority.validate()?;
        let directory = &entry.authority.directory;
        let proof_lock = verification::lock(directory)?;
        entry.authority.validate()?;
        let binding_file = directory.open_file(BINDING)?;
        let binding_bytes = binding_file.read_bounded(MAX_BINDING)?;
        let binding: Binding = serde_json::from_slice(&binding_bytes)?;
        binding.validate()?;
        anyhow::ensure!(
            binding.same_authority(&entry.binding),
            "set identity changed before clear"
        );
        let expected: BTreeSet<_> = binding
            .members()
            .iter()
            .map(|member| leaf(member).to_owned())
            .chain([BINDING.to_owned(), verification::LOCK.to_owned()])
            .collect();
        let present = directory.names()?;
        let companions = directory.apple_double_companions(&present)?;
        anyhow::ensure!(
            present
                .iter()
                .filter(|name| !companions.contains(*name))
                .cloned()
                .collect::<BTreeSet<_>>()
                == expected,
            "refusing to clear set directory containing unrelated files"
        );
        for member in binding.members() {
            let metadata = rustix::fs::statat(
                &directory.file,
                leaf(member),
                rustix::fs::AtFlags::SYMLINK_NOFOLLOW,
            )?;
            anyhow::ensure!(
                (metadata.st_mode as u32) & (libc::S_IFMT as u32) == libc::S_IFLNK as u32,
                "refusing to remove a replaced set member"
            );
        }
        entry.authority.validate()?;
        binding_file.validate_at(directory)?;
        proof_lock.validate_at(directory)?;
        for member in binding.members() {
            rustix::fs::unlinkat(&directory.file, leaf(member), rustix::fs::AtFlags::empty())?;
            directory.unlink_apple_double(leaf(member))?;
        }
        directory.unlink_file(&binding_file)?;
        directory.unlink_apple_double(BINDING)?;
        directory.unlink_file(&proof_lock)?;
        directory.unlink_apple_double(verification::LOCK)?;
        entry
            .authority
            .repository
            .directory
            .remove_child(directory)?;
        entry.authority.repository.directory.sync()?;
        removed = removed
            .checked_add(binding_bytes.len() as u64)
            .context("removed set metadata byte sum overflow")?;
    }
    removed
        .checked_add(catalog::clear(cache_root, repository, selector)?)
        .context("removed set metadata byte sum overflow")
}

#[cfg(test)]
mod tests;
