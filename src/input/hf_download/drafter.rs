//! The drafter that lies beside a model's weights in its repository. It is an
//! extra: whatever goes wrong with it is reported and never stops the model.

use super::*;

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
    let names = plan.drafter_records.iter().map(|record| record.filename.clone()).collect::<Vec<_>>();
    let folder = download_selected_snapshot(
        &repo, &plan.repository, &plan.revision, &names, &ProgressReporter::new(),
    )?;
    for record in &plan.drafter_records {
        verify_shard(&plan.repository, &plan.revision, &folder.join(&record.filename), record)?;
    }
    check_snapshot_links(&folder).map_err(download_failed)
}
