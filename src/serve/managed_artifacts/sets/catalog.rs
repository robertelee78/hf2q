//! Immutable catalog membership is distinct from completed payload verification.
//! These records expose no GGUF endpoint and cannot be managed activation authority.

use super::*;
use sha2::{Digest, Sha256};

const STORE: &str = "artifact-set-catalogs";
const KIND: &str = "hf2q.hub-gguf-set-catalog";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema_version: u32,
    kind: String,
    catalog: HubGgufSet,
}

fn key(set: &HubGgufSet) -> String {
    hex::encode(Sha256::digest(set.request_model().as_bytes()))
}

fn read(directory: &Directory, name: &str) -> Result<HubGgufSet> {
    let file = directory.open_file(name)?;
    let record: Record = serde_json::from_slice(&file.read_bounded(MAX_BINDING)?)?;
    anyhow::ensure!(
        record.schema_version == 1 && record.kind == KIND,
        "invalid set catalog record kind/schema"
    );
    record.catalog.validate()?;
    anyhow::ensure!(
        name == format!("{}.json", key(&record.catalog)),
        "catalog record path does not bind its immutable identity"
    );
    file.validate_at(directory)?;
    Ok(record.catalog)
}

pub(in crate::serve::managed_artifacts) fn prepare(
    set: &HubGgufSet,
    _output: Option<&Path>,
    cache_root: &Path,
    _progress: &mut StartupProgress<'_>,
) -> Result<ResolvedRepositoryArtifact> {
    set.validate()?;
    fs::create_dir_all(cache_root)?;
    let root = Directory::open_root(cache_root)?;
    let store = root.ensure_child(STORE)?;
    let directory = store.ensure_child(&crate::serve::cache::slug_repo_id(&set.repository)?)?;
    let name = format!("{}.json", key(set));
    let _lock = CacheLock::acquire(
        &cache_root
            .join("locks")
            .join(format!("set-{}.lock", key(set))),
    )?;
    match directory.open_file(&name) {
        Ok(_) => anyhow::ensure!(
            read(&directory, &name)? == *set,
            "catalog publication conflicts with immutable membership"
        ),
        Err(crate::core::split_artifact::SplitArtifactError::Io { source, .. })
            if source.kind() == std::io::ErrorKind::NotFound =>
        {
            let stage_name = format!(".hf2q-catalog-{}.json", uuid::Uuid::new_v4());
            let bytes = serde_json::to_vec(&Record {
                schema_version: 1,
                kind: KIND.into(),
                catalog: set.clone(),
            })?;
            anyhow::ensure!(
                bytes.len() as u64 <= MAX_BINDING,
                "set catalog exceeds bounded record limit"
            );
            let stage = directory.create_file(&stage_name, &bytes)?;
            directory.validate_child(&store)?;
            store.validate_child(&root)?;
            root.validate_root()?;
            if let Err(error) = directory.rename(&stage_name, &directory, &name, true) {
                directory.unlink_file(&stage)?;
                return Err(error.into());
            }
            directory.sync()?;
        }
        Err(error) => return Err(error.into()),
    }
    Ok(ResolvedRepositoryArtifact::CatalogSet(set.clone()))
}

pub(crate) fn list(cache_root: &Path, repository: Option<&str>) -> Result<Vec<HubGgufSet>> {
    match fs::symlink_metadata(cache_root.join(STORE)) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
        Ok(_) => {}
    }
    let root = Directory::open_root(cache_root)?;
    let store = root.child(STORE)?;
    let mut sets = Vec::new();
    let filter_slug = repository
        .map(crate::serve::cache::slug_repo_id)
        .transpose()?;
    let slugs = store.names()?;
    let slug_companions = store.apple_double_companions(&slugs)?;
    for slug in slugs {
        if slug_companions.contains(&slug)
            || filter_slug
                .as_deref()
                .is_some_and(|expected| expected != slug)
        {
            continue;
        }
        let directory = store.child(&slug)?;
        let names = directory.names()?;
        let companions = directory.apple_double_companions(&names)?;
        for name in names {
            if name.starts_with(".hf2q-catalog-") || companions.contains(&name) {
                continue;
            }
            let set = read(&directory, &name)?;
            anyhow::ensure!(
                crate::serve::cache::slug_repo_id(&set.repository)? == slug,
                "catalog record repository path mismatch"
            );
            sets.push(set);
        }
        directory.validate_child(&store)?;
    }
    store.validate_child(&root)?;
    root.validate_root()?;
    Ok(sets)
}

pub(in crate::serve::managed_artifacts) fn find(
    spec: &RepositoryModelSpec,
    cache_root: &Path,
) -> Result<Option<HubGgufSet>> {
    let mut selected = None;
    let mut matches: Vec<_> = list(cache_root, Some(&spec.repository))?
        .into_iter()
        .filter(|set| set.matches(spec))
        .collect();
    if matches.iter().any(|set| set.named_exactly(spec)) {
        matches.retain(|set| set.named_exactly(spec));
    }
    for set in matches {
        if selected
            .as_ref()
            .is_some_and(|old: &HubGgufSet| old != &set)
        {
            return Err(SetError::SelectorCollision(
                spec.requested_selector().unwrap_or("").into(),
            )
            .into());
        }
        selected = Some(set);
    }
    Ok(selected)
}

pub(crate) fn clear(
    cache_root: &Path,
    repository: Option<&str>,
    selector: Option<&str>,
) -> Result<u64> {
    let mut removed = 0_u64;
    for set in list(cache_root, repository)? {
        if let Some(label) = selector {
            if !set.matches(&parse_identity_spec(&set.repository, label)?) {
                continue;
            }
        }
        let _lock = CacheLock::acquire(
            &cache_root
                .join("locks")
                .join(format!("set-{}.lock", key(&set))),
        )?;
        let root = Directory::open_root(cache_root)?;
        let store = root.child(STORE)?;
        let directory = store.child(&crate::serve::cache::slug_repo_id(&set.repository)?)?;
        let name = format!("{}.json", key(&set));
        anyhow::ensure!(
            read(&directory, &name)? == set,
            "catalog record changed before clear"
        );
        let file = directory.open_file(&name)?;
        let bytes = file.identity.bytes;
        directory.unlink_file(&file)?;
        directory.unlink_apple_double(&name)?;
        directory.sync()?;
        removed = removed
            .checked_add(bytes)
            .context("catalog metadata byte sum overflow")?;
    }
    Ok(removed)
}
