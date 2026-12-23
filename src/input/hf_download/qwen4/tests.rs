use super::*;
use crate::input::hf_download::{
    default_revision_for, resolve_native_source_plan_in, resolve_repository_info,
    validate_file_metadata, HfModelReference,
};

const LAST_SHARD: &str = "model-00033-of-00033.safetensors";

#[test]
fn refuses_revision_publisher_and_license_drift() {
    let other = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0";
    for revision in ["main", other] {
        assert!(check_request(REPOSITORY, revision).is_err());
    }
    assert!(check_request("qwen/Qwen4-35B-A3B", REVISION).is_err());
    let card = serde_json::json!({"license": "apache-2.0"});
    assert!(check_publisher(REPOSITORY, "other/model", Some(&card)).is_err());
    assert!(check_publisher("other/model", REPOSITORY, Some(&card)).is_err());
    assert!(check_publisher(REPOSITORY, REPOSITORY, None).is_err());
    let inventory = files().unwrap().keys();
    let reference = HfModelReference::parse(REPOSITORY, None).unwrap();
    assert!(resolve_repository_info(reference, other, other, inventory).is_err());
}

#[test]
fn repository_resolution_requires_the_original_sources_and_complete_shard_set() {
    let files = files().unwrap();
    let reference = HfModelReference::parse(REPOSITORY, None).unwrap();
    let revision = default_revision_for(reference.repo_id());
    for missing in [
        "encoding_qwen4.py",
        "tokenization_qwen4.py",
        "tiktoken.model",
        "processing_qwen4.py",
        "processor_config.json",
        "model.safetensors.index.json",
        LAST_SHARD,
    ] {
        // Compatibility files still exist and cannot replace original inputs.
        let remaining = files.keys().filter(|name| name.as_str() != missing);
        let error =
            resolve_repository_info(reference.clone(), revision, REVISION, remaining).unwrap_err();
        assert!(error.to_string().contains(missing), "{error}");
    }
    let expanded = files
        .keys()
        .map(String::as_str)
        .chain(["model.safetensors"]);
    assert!(resolve_repository_info(reference, revision, REVISION, expanded).is_err());
}

#[test]
fn rejects_index_subsets_and_incomplete_hub_verified_local_sources() {
    let mut shards: Vec<_> = (1..=33)
        .map(|i| format!("model-{i:05}-of-00033.safetensors"))
        .collect();
    check_index(&shards).unwrap();
    assert!(check_index(&shards[..32]).is_err());
    let mut local = shards.clone();
    local.extend(NATIVE_METADATA.iter().map(|name| (*name).to_owned()));
    check_local_selection(&local).unwrap();
    local.retain(|name| name != "tiktoken.model");
    local.push("tokenizer-compat/tokenizer.json".into());
    assert!(check_local_selection(&local).is_err());
    shards[32] = "model.safetensors".into();
    assert!(check_index(&shards).is_err());
}

#[test]
fn rejects_well_formed_but_unlocked_hub_extents_and_digests() {
    for (name, bytes, sha) in [
        (
            "tiktoken.model",
            4_827_458,
            "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
        ),
        (
            LAST_SHARD,
            1_775_812_056,
            "2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e",
        ),
    ] {
        let record = |etag: &str, size| {
            validate_file_metadata(name, REVISION, REVISION, etag, size).unwrap()
        };
        check_record(&record(sha, bytes)).unwrap();
        assert!(check_record(&record(sha, bytes - 1)).is_err());
        assert!(check_record(&record(&"a".repeat(64), bytes)).is_err());
    }
    let wrong_blob = validate_file_metadata(
        "model.safetensors.index.json",
        REVISION,
        REVISION,
        &"b".repeat(40),
        150_088,
    )
    .unwrap();
    assert!(check_record(&wrong_blob).is_err());
}

#[test]
#[ignore = "requires the live Hub; isolated metadata cache, no weight transfer"]
fn qwen4_locked_native_source_plan_live() {
    let cache = tempfile::tempdir().unwrap();
    let reference = HfModelReference::parse(REPOSITORY, None).unwrap();
    let plan = resolve_native_source_plan_in(reference, cache.path()).unwrap();
    assert_eq!(plan.revision, REVISION);
    assert_eq!(plan.total_weight_bytes, WEIGHT_BYTES);
    assert_eq!(plan.uncached_weight_bytes, WEIGHT_BYTES);
    assert!(plan.requires_projector);
    let selected = plan
        .metadata_records
        .iter()
        .chain(&plan.weight_records)
        .map(|record| record.filename.clone())
        .collect::<Vec<_>>();
    check_local_selection(&selected).unwrap();
    eprintln!(
        "{}@{}: verified {} metadata bytes in {} files; {} shard declarations, {} bytes (not downloaded)",
        plan.repository,
        plan.revision,
        plan.total_metadata_bytes,
        plan.metadata_records.len(),
        plan.weight_records.len(),
        plan.total_weight_bytes,
    );
}
