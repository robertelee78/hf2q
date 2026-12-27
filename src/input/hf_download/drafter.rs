//! The drafter that lies beside a model's weights in its repository. It is an
//! extra: whatever goes wrong with it is reported and never stops the model.

use super::*;
use crate::core::bounded_file::StableRegularFile;

/// The drafter's files. No index lists them; `weights` are the model's own.
pub(super) fn records(
    api: &HubApi,
    repo: &HubRepo,
    resolved: &ResolvedHfModelReference,
    inventory: &BTreeSet<String>,
    config: &serde_json::Value,
    weights: &[(String, ShardIntegrity, bool)],
    cache_dir: &Path,
) -> Result<Vec<(String, ShardIntegrity, bool)>, DownloadError> {
    if !crate::arch::entries::inkling2_loop::identifies(config) {
        return Ok(Vec::new());
    }
    inventory
        .iter()
        .filter(|name| name.starts_with("mtp") && name.ends_with(".safetensors") && !name.contains('/'))
        .filter(|name| weights.iter().all(|(weight, ..)| weight != *name))
        .map(|name| weight_record(api, repo, resolved, name.clone(), cache_dir))
        .collect()
}

/// Download the drafter's files after the model's, and check them.
pub(crate) fn download_drafter(plan: &NativeSourcePlan) -> Result<(), DownloadError> {
    if plan.drafter_records.is_empty() {
        return Ok(());
    }
    let cache_dir = resolve_hf_cache_dir();
    let api = build_hub_api(&cache_dir, true)?;
    let repo = hub_model_repo(&api, &plan.repository);
    let mut folder = None;
    for record in &plan.drafter_records {
        let (name, sha256) = (record.filename.as_str(), record.sha256.as_deref());
        // The Hub client alone would wait many minutes for a dead connection.
        let _lock = match sha256 {
            None => None,
            Some(sha256) => Some(resume::Partial {
                cache_dir: &cache_dir,
                repository: &plan.repository,
                revision: &plan.revision,
                filename: name,
                bytes: record.bytes,
                sha256,
            }
            .finish(&mut |_| ())?),
        };
        let path = download_file(&repo, &plan.repository, &plan.revision, name, None)?;
        if let Err(error) = verify_shard(&plan.repository, &plan.revision, &path, record) {
            let actual = StableRegularFile::open_operator_path_exact(&path, record.bytes)
                .ok()
                .flatten()
                .and_then(|mut file| file.sha256().ok().flatten());
            // Gone from the cache, or the next try would find it again.
            if actual.is_some_and(|actual| discard_corrupt_blob(&path, &actual)) {
                return Err(DownloadError::DownloadFailed {
                    reason: format!(
                        "`{name}` does not match the Hub's checksum; the damaged copy was removed from the cache"
                    ),
                });
            }
            return Err(error.into());
        }
        bind_snapshot_parent(&mut folder, &path, name, &plan.revision)?;
    }
    let folder = folder.expect("at least one file");
    check_snapshot_links(&folder).map_err(download_failed)
}
