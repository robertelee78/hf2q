use super::*;
use crate::core::provenance::artifact_identity::set::MemberIdentityError;
use std::fs;

#[path = "../../../../tests/common/gguf_split.rs"]
mod fixtures;

fn recorded_catalog() -> HubGgufCatalog {
    let lock: serde_json::Value = serde_json::from_str(B2_LOCK).unwrap();
    let repository = &lock["hub"]["unsloth"];
    let files = repository["files"].as_object().unwrap();
    let reference = HfModelReference::parse(B2_REPOSITORY, None).unwrap();
    let resolved = super::super::resolution::resolve_repository_info(
        reference,
        B2_REVISION,
        repository["revision"].as_str().unwrap(),
        files.keys(),
    )
    .unwrap();
    let (reference, inventory) = resolved.into_download_parts();
    let records = locked_catalog_records(reference.repo_id(), reference.revision(), &inventory)
        .unwrap()
        .unwrap();
    HubGgufCatalog {
        schema_version: "hf2q.hub-gguf-catalog.v2".into(),
        repository: reference.repo_id().into(),
        revision: reference.revision().into(),
        requires_projector: false,
        source_weight_bytes: None,
        source_uncached_weight_bytes: None,
        artifacts: records
            .values()
            .cloned()
            .map(|member| {
                let (role, quant_hint, unavailable_reason) = classify_hub_gguf(&member.filename);
                HubGgufArtifact {
                    repository: B2_REPOSITORY.into(),
                    revision: B2_REVISION.into(),
                    filename: member.filename,
                    bytes: member.bytes,
                    sha256: member.sha256,
                    quant_hint,
                    role: role.into(),
                    selectable: unavailable_reason.is_none() && role == "text_model",
                    unavailable_reason,
                }
            })
            .collect(),
    }
}

#[test]
fn hosted_b2_refuses_relabelled_inventory_before_any_range_request() {
    let catalog = recorded_catalog();
    let spec =
        crate::model_spec::parse_repository_spec(&format!("{B2_REPOSITORY}:UD-Q4_K_XL")).unwrap();
    let mut set = select_set(&catalog, &spec).unwrap().unwrap();
    set.selector = "UD-Q8_K_XL".into();
    assert!(admission::preflight(&set).is_err());
}

fn live_set() -> HubGgufSet {
    let selector = std::env::var("HF2Q_V41_HOSTED_SELECTOR").unwrap_or_else(|_| "UD-Q4_K_XL".into());
    let spec =
        crate::model_spec::parse_repository_spec(&format!("{B2_REPOSITORY}:{selector}")).unwrap();
    select_set(&recorded_catalog(), &spec).unwrap().unwrap()
}

#[test]
#[ignore = "opt-in: B2 header ranges and sufficient Metal capacity; no bulk transfer"]
fn hosted_b2_live_header_admission() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let set = live_set();
    let prefixes = admission::preflight(&set).unwrap();
    assert_eq!(prefixes.len(), set.members.len());
}

#[test]
#[ignore = "opt-in: B2 header ranges on a host too small for the full L4 envelope"]
fn hosted_b2_live_capacity_refusal() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let set = live_set();
    let Err(error) = admission::preflight(&set) else {
        panic!("unexpected full-context admission for {}", set.selector);
    };
    let report = format!("{error:#}");
    eprintln!("{}: {report}", set.selector);
    assert!(report.starts_with("DeepSeek resource admission refused"));
    assert!(report.contains("Insufficient (context=1048576 slots=4"));
    assert!(report.contains("Accounting complete with both actual capacities sampled: true"));
    assert!(report.contains("Refusal: physical memory minus OS reserve is insufficient"));
}

#[test]
fn recorded_hub_response_resolves_exact_b2_nine_member_selector() {
    let catalog = recorded_catalog();
    let spec =
        crate::model_spec::parse_repository_spec(&format!("{B2_REPOSITORY}:UD-Q4_K_XL")).unwrap();
    let set = select_set(&catalog, &spec).unwrap().unwrap();
    assert_eq!(set.members.len(), 9);
    for (index, member) in set.members.iter().enumerate() {
        assert_eq!(
            member.filename,
            format!(
                "UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-{:05}-of-00009.gguf",
                index + 1
            )
        );
    }
    assert_eq!(set.members[0].bytes, 5_780_589);
    assert_eq!(
        set.members[0].sha256,
        "cc15d470afcb030558bbc4d8e2ccd840182e2e95de1a95198138efe63a5fd99f"
    );
    assert_eq!(set.members[7].bytes, 202_758_032_592);
    assert_eq!(
        set.members[8].sha256,
        "c21ad6105a780bc2f44eb7dd41f9b1a1efb4e8ec87618f60b733bc2652bd2ffe"
    );
    assert_eq!(
        set.members
            .iter()
            .map(|member| (member.bytes, member.sha256.as_str()))
            .collect::<Vec<_>>(),
        vec![
            (
                5_780_589,
                "cc15d470afcb030558bbc4d8e2ccd840182e2e95de1a95198138efe63a5fd99f"
            ),
            (
                48_129_640_000,
                "17df217d8fc26a39f21ea40805dc6ab788c7ce8623a59a95c431051df7eafc94"
            ),
            (
                48_129_640_000,
                "0c8065f620a049cb437024c54ff12c314c94603a1cc683f5191be4689d6d6d3b"
            ),
            (
                48_129_640_000,
                "3bd8b2ebf8f51d8708a73ae0895f8d4acc7e4c983ba4e89d038492b203cc89ac"
            ),
            (
                48_129_640_000,
                "929054a6bbf3701765779b58c37988b6c6284a3b8413901858b59c0e95f37cc3"
            ),
            (
                48_129_640_000,
                "49d3de04bd6a09de786c9ef7db900eae02ee9fd391573f91a923013d7d5b24d3"
            ),
            (
                48_129_640_000,
                "f18feae5878dd680f1ea87ecd1d84f4fb098480298b25a3162dcbdab8dc2ca5b"
            ),
            (
                202_758_032_592,
                "12df293355efbd104b088a77e13ee22410fb1ec3f7ab3863947f09896e64bec7"
            ),
            (
                9_165_923_392,
                "c21ad6105a780bc2f44eb7dd41f9b1a1efb4e8ec87618f60b733bc2652bd2ffe"
            ),
        ]
    );
    assert_ne!(set.identity_sha256, set.members[0].sha256);
    let exact = crate::model_spec::parse_repository_spec(&format!(
        "{B2_REPOSITORY}:{}",
        set.members[0].filename
    ))
    .unwrap();
    assert_eq!(select_set(&catalog, &exact).unwrap(), Some(set.clone()));
    let mut changed = set.clone();
    changed.members[8].sha256 = "f".repeat(64);
    changed.identity_sha256 = hub_set_digest(&changed.members).unwrap();
    assert!(matches!(
        changed.validate().unwrap_err().downcast_ref::<SetError>(),
        Some(SetError::LockMismatch(_))
    ));
    let mut reordered = set;
    reordered.members.swap(1, 2);
    assert!(matches!(
        reordered.validate().unwrap_err().downcast_ref::<SetError>(),
        Some(SetError::Order(_))
    ));
}

#[test]
fn locked_inventory_missing_and_extra_entries_never_reach_payload_metadata() {
    let lock: serde_json::Value = serde_json::from_str(B2_LOCK).unwrap();
    let mut inventory: BTreeSet<String> = lock["hub"]["unsloth"]["files"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    let member = "UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00009-of-00009.gguf";
    inventory.remove(member);
    assert!(matches!(
        locked_catalog_records(B2_REPOSITORY, B2_REVISION, &inventory)
            .unwrap_err()
            .downcast_ref::<SetError>(),
        Some(SetError::LockMismatch(_))
    ));
    inventory.insert(member.into());
    inventory.insert("UD-Q4_K_XL/foreign.gguf".into());
    assert!(locked_catalog_records(B2_REPOSITORY, B2_REVISION, &inventory).is_err());
    assert!(locked_catalog_records(B2_REPOSITORY, &"a".repeat(40), &inventory).is_err());
}

#[test]
fn set_membership_failures_are_typed_before_any_transfer() {
    let catalog = recorded_catalog();
    let spec =
        crate::model_spec::parse_repository_spec(&format!("{B2_REPOSITORY}:UD-Q4_K_XL")).unwrap();
    let selected = select_set(&catalog, &spec).unwrap().unwrap();
    let mut partial = selected.clone();
    partial.members.pop();
    assert!(matches!(
        partial.validate().unwrap_err().downcast_ref::<SetError>(),
        Some(SetError::Order(_))
    ));
    let mut traversal = selected.clone();
    traversal.members[1].filename = "../escape.gguf".into();
    assert!(matches!(
        traversal
            .validate()
            .unwrap_err()
            .downcast_ref::<MemberIdentityError>(),
        Some(MemberIdentityError::UnsafeFilename)
    ));
    let mut missing = catalog;
    missing
        .artifacts
        .retain(|artifact| artifact.filename != selected.members[8].filename);
    assert!(matches!(
        select_set(&missing, &spec)
            .unwrap_err()
            .downcast_ref::<SetError>(),
        Some(SetError::LockMismatch(_))
    ));
}

#[test]
fn native_complete_fixture_verifies_every_member_and_rejects_body_changes() {
    let root = tempfile::tempdir().unwrap();
    let paths = fixtures::split_set(root.path(), "fixture-UD-Q4_K_XL");
    let members: Vec<_> = paths
        .iter()
        .map(|path| SetMember {
            filename: path.file_name().unwrap().to_str().unwrap().into(),
            bytes: fs::metadata(path).unwrap().len(),
            sha256: crate::core::sha256::compute_file_sha256(path).unwrap(),
        })
        .collect();
    let set = HubGgufSet {
        repository: "owner/model".into(),
        revision: "a".repeat(40),
        selector: "UD-Q4_K_XL".into(),
        identity_sha256: hub_set_digest(&members).unwrap(),
        members,
    };
    let verified = set.verify_paths(&paths).unwrap();
    assert!(matches!(
        verified.identity(),
        SetIdentity::AuthenticatedHub { .. }
    ));
    let native = crate::inference::gguf_storage::open(&paths[0]).unwrap();
    assert!(native.is_tensor_excluded(crate::inference::gguf_storage::ENGRAM_TENSOR));
    let mut body = fs::read(&paths[1]).unwrap();
    *body.last_mut().unwrap() ^= 1;
    fs::write(&paths[1], body).unwrap();
    assert!(matches!(
        set.verify_paths(&paths)
            .err()
            .unwrap()
            .downcast_ref::<SetError>(),
        Some(SetError::Payload(_))
    ));
    fs::remove_file(&paths[3]).unwrap();
    assert!(set.verify_paths(&paths).is_err());
}

#[test]
fn selector_collision_and_identity_domains_do_not_alias() {
    let mut catalog = recorded_catalog();
    let spec =
        crate::model_spec::parse_repository_spec(&format!("{B2_REPOSITORY}:UD-Q4_K_XL")).unwrap();
    let set = select_set(&catalog, &spec).unwrap().unwrap();
    catalog.repository = "owner/model".into();
    let original: Vec<_> = set
        .members
        .iter()
        .map(|member| HubGgufArtifact {
            repository: catalog.repository.clone(),
            revision: "a".repeat(40),
            filename: member.filename.clone(),
            bytes: member.bytes,
            sha256: member.sha256.clone(),
            quant_hint: None,
            role: "text_model".into(),
            selectable: false,
            unavailable_reason: Some("member".into()),
        })
        .collect();
    catalog.revision = "a".repeat(40);
    catalog.artifacts = original.clone();
    for mut member in original {
        member.filename = format!("other/{}", member.filename);
        catalog.artifacts.push(member);
    }
    let spec = crate::model_spec::parse_repository_spec("owner/model:UD-Q4_K_XL").unwrap();
    assert!(matches!(
        select_set(&catalog, &spec)
            .unwrap_err()
            .downcast_ref::<SetError>(),
        Some(SetError::SelectorCollision(_))
    ));
    let hub = SetIdentity::AuthenticatedHub {
        sha256: set.identity_sha256.clone(),
    };
    let local = SetIdentity::UnverifiedLocal {
        sha256: set.identity_sha256.clone(),
    };
    assert_ne!(hub.key("UD-Q4_K_XL"), hub.key("UD-Q4_K_M"));
    assert_ne!(hub.key("UD-Q4_K_XL"), local.key("UD-Q4_K_XL"));
}

#[test]
fn canonical_and_literal_profile_selectors_resolve_complete_root_and_subdirectory_sets() {
    for (prefix, selector) in [
        ("gguf/model-Q8_0", "Q8_0"),
        (
            "model-hf2q-mxfp4_moe-engram-mxfp8",
            "mxfp4_moe-engram-mxfp8",
        ),
    ] {
        let mut catalog = recorded_catalog();
        let original = select_set(
            &catalog,
            &crate::model_spec::parse_repository_spec(&format!("{B2_REPOSITORY}:UD-Q4_K_XL"))
                .unwrap(),
        )
        .unwrap()
        .unwrap();
        catalog.repository = "fixtures/profiles".into();
        catalog.revision = "a".repeat(40);
        catalog.artifacts = original
            .members
            .iter()
            .enumerate()
            .map(|(index, member)| HubGgufArtifact {
                repository: catalog.repository.clone(),
                revision: catalog.revision.clone(),
                filename: format!("{prefix}-{:05}-of-00009.gguf", index + 1),
                bytes: member.bytes,
                sha256: member.sha256.clone(),
                quant_hint: None,
                role: "text_model".into(),
                selectable: false,
                unavailable_reason: Some("set member".into()),
            })
            .collect();
        let spec =
            crate::model_spec::parse_repository_spec(&format!("fixtures/profiles:{selector}"))
                .unwrap();
        let selected = select_set(&catalog, &spec).unwrap().unwrap();
        assert_eq!(selected.selector, selector);
        assert_eq!(
            selected
                .members
                .iter()
                .map(|member| member.filename.as_str())
                .collect::<Vec<_>>(),
            catalog
                .artifacts
                .iter()
                .map(|member| member.filename.as_str())
                .collect::<Vec<_>>()
        );
        let restored: HubGgufSet =
            serde_json::from_slice(&serde_json::to_vec(&selected).unwrap()).unwrap();
        restored.validate().unwrap();
        assert!(restored.matches(&spec));
    }
}

#[test]
fn generic_partial_group_is_unavailable_without_poisoning_other_catalog_choices() {
    let mut catalog = recorded_catalog();
    catalog.repository = "fixtures/generic".into();
    catalog.revision = "a".repeat(40);
    let template = catalog
        .artifacts
        .iter()
        .find(|artifact| artifact.role == "text_model")
        .unwrap()
        .clone();
    let mut single = template.clone();
    single.repository = catalog.repository.clone();
    single.revision = catalog.revision.clone();
    single.filename = "model-Q8_0.gguf".into();
    single.quant_hint = Some("Q8_0".into());
    single.selectable = true;
    single.unavailable_reason = None;
    let mut partial = single.clone();
    partial.filename = "other-Q4_K_M-00001-of-00002.gguf".into();
    partial.quant_hint = Some("Q4_K_M".into());
    partial.selectable = false;
    partial.unavailable_reason = Some("complete-set member".into());
    catalog.artifacts = vec![single.clone(), partial.clone()];

    assert!(catalog_sets(&catalog).unwrap().is_empty());
    let single_spec = crate::model_spec::parse_repository_spec("fixtures/generic:Q8_0").unwrap();
    assert!(select_set(&catalog, &single_spec).unwrap().is_none());
    let partial_spec = crate::model_spec::parse_repository_spec("fixtures/generic:Q4_K_M").unwrap();
    assert!(matches!(
        select_set(&catalog, &partial_spec)
            .unwrap_err()
            .downcast_ref::<SetError>(),
        Some(SetError::Incomplete(_))
    ));
    let wire = serde_json::to_value(&catalog).unwrap();
    assert_eq!(wire["sets"], serde_json::json!([]));
    assert_eq!(
        wire["unavailable_sets"][0]["members"][0]["filename"],
        partial.filename
    );
    assert!(wire["unavailable_sets"][0]["identity_sha256"].is_null());
    assert!(wire["unavailable_sets"][0]["unavailable_reason"]
        .as_str()
        .unwrap()
        .contains("incomplete"));
    let api = crate::serve::api::artifact_catalog::ArtifactCatalogCoordinator::default()
        .register_hosted(catalog)
        .unwrap();
    let available = api
        .candidates
        .iter()
        .find(|choice| choice.filename == single.filename)
        .unwrap();
    assert!(available.selectable && available.candidate_id.is_some());
    let unavailable = api
        .candidates
        .iter()
        .find(|choice| choice.role == "text_model_set")
        .unwrap();
    assert!(!unavailable.selectable && unavailable.candidate_id.is_none());
    assert_eq!(unavailable.members[0].filename, partial.filename);
    assert!(unavailable.catalog_identity_sha256.is_none());
    assert!(unavailable
        .unavailable_reason
        .as_deref()
        .unwrap()
        .contains("incomplete"));
}

#[test]
fn official_metadata_only_first_member_authenticates_the_entire_native_set() {
    let root = tempfile::tempdir().unwrap();
    let first = fixtures::official_metadata_set(root.path());
    let (_, _, count) = split_name(first.file_name().unwrap().to_str().unwrap()).unwrap();
    let paths: Vec<_> = (1..=count)
        .map(|ordinal| fixtures::member(root.path(), "official-metadata", ordinal, count))
        .collect();
    let members: Vec<_> = paths
        .iter()
        .map(|path| SetMember {
            filename: path.file_name().unwrap().to_str().unwrap().into(),
            bytes: fs::metadata(path).unwrap().len(),
            sha256: crate::core::sha256::compute_file_sha256(path).unwrap(),
        })
        .collect();
    let set = HubGgufSet {
        repository: "fixtures/official-metadata".into(),
        revision: "a".repeat(40),
        selector: "UD-Q4_K_XL".into(),
        identity_sha256: hub_set_digest(&members).unwrap(),
        members,
    };
    let verified = set.verify_paths(&paths).unwrap();
    assert_eq!(verified.retained.len(), count);
    assert_ne!(verified.identity().digest(), set.members[0].sha256);
    let native = crate::inference::gguf_storage::open(&first).unwrap();
    assert_eq!(native.shard_count(), count);
    assert_eq!(
        native.metadata_string("general.architecture"),
        Some("deepseek41")
    );
    assert!(native.is_tensor_excluded(fixtures::ENGRAM));
    let mut last = fs::read(paths.last().unwrap()).unwrap();
    *last.last_mut().unwrap() ^= 1;
    fs::write(paths.last().unwrap(), last).unwrap();
    assert!(matches!(
        set.verify_paths(&paths)
            .err()
            .unwrap()
            .downcast_ref::<SetError>(),
        Some(SetError::Payload(_))
    ));
}

#[test]
fn locked_catalog_selector_cannot_be_relabelled_by_a_transfer_descriptor() {
    let catalog = recorded_catalog();
    let spec =
        crate::model_spec::parse_repository_spec(&format!("{B2_REPOSITORY}:UD-Q4_K_XL")).unwrap();
    let mut set = select_set(&catalog, &spec).unwrap().unwrap();
    set.selector = "UD-Q4_K_M".into();
    assert!(matches!(
        set.validate().unwrap_err().downcast_ref::<SetError>(),
        Some(SetError::LockMismatch(_))
    ));
}
