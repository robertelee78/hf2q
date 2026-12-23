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
        default_revision_for(B2_REPOSITORY),
        repository["revision"].as_str().unwrap(),
        files.keys(),
    )
    .unwrap();
    let (reference, inventory) = resolved.into_download_parts();
    let _ = inventory;
    let records: BTreeMap<String, SetMember> = files
        .iter()
        .filter(|(name, _)| name.ends_with(".gguf"))
        .map(|(name, file)| {
            let member = SetMember {
                filename: name.clone(),
                bytes: file["size"].as_u64().unwrap(),
                sha256: file["lfs_sha256"].as_str().unwrap().into(),
            };
            (name.clone(), member)
        })
        .collect();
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
    assert_eq!(prefixes.prefixes.len(), set.members.len());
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
fn locked_profiles_keep_shared_payloads_distinct_and_exclude_iq1_m_before_transfer() {
    let catalog = recorded_catalog();
    let sets = catalog_sets(&catalog).unwrap();
    let profiles = [
        ("BF16", 9, 698_846_431_494),
        ("Q8_0", 9, 514_520_947_494),
        ("UD-IQ1_M", 5, 250_404_355_421),
        ("UD-IQ1_S", 5, 232_979_612_925),
        ("UD-IQ2_XXS", 6, 300_475_475_709),
        ("UD-IQ3_S", 8, 423_631_035_265),
        ("UD-IQ3_XXS", 7, 394_736_610_849),
        ("UD-Q2_K_XL", 7, 334_793_555_357),
        ("UD-Q3_K_XL", 8, 491_212_838_333),
        ("UD-Q4_K_XL", 9, 506_851_760_870),
        ("UD-Q8_K_XL", 9, 508_376_764_694),
    ];
    assert_eq!(sets.len(), profiles.len());
    for (set, (selector, count, bytes)) in sets.iter().zip(profiles) {
        assert_eq!(set.selector, selector);
        assert_eq!(set.members.len(), count, "{selector}");
        assert_eq!(set.bytes().unwrap(), bytes, "{selector}");
    }
    let select = |label: &str| {
        let spec =
            crate::model_spec::parse_repository_spec(&format!("{B2_REPOSITORY}:{label}")).unwrap();
        select_set(&catalog, &spec).unwrap().unwrap()
    };
    // All but the Engram shard are byte-identical across these three sets.
    let q8 = select("q8_0");
    assert_eq!(q8.selector, "Q8_0");
    for alias in ["bf16", "DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL"] {
        let other = select(alias);
        assert_ne!(other.identity_sha256, q8.identity_sha256);
        for (index, (a, b)) in q8.members.iter().zip(&other.members).enumerate() {
            assert_eq!(a.sha256 == b.sha256, index != 7, "{alias} shard {index}");
        }
    }
    assert_eq!(select("UD-Q4_K_XL").members[7].sha256, q8.members[7].sha256);
    select("ud-iq1_m").validate().unwrap();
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
                "UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-{:05}-of-00009.gguf",
                index + 1
            )
        );
    }
    let expected = [
        (
            5_782_086,
            "e2fde950acb6b31e84794cb4430c167704cd87d0205842b1820b52ac3e6026db",
        ),
        (
            48_129_640_000,
            "f95d71216fe4f7be7cd1136da2ed6b191f630a85c8a304996a57fee0a7798a3b",
        ),
        (
            48_129_640_000,
            "cfde8f1257371746882aa6c5607e7c43fa5533092ea997717c78942c9718c4f4",
        ),
        (
            48_129_640_000,
            "b38e21a8410c3469bd4d6aa3945b053e9ff7b90def7585623974041b20609dfd",
        ),
        (
            48_129_640_000,
            "f11db50070237bd026832b1fd09198599c48db827477623c2ddf7ce8b595eae3",
        ),
        (
            48_129_640_000,
            "4bf43867d04eafd64811334ff93700c14735c817b872211c4e28d9507fb72163",
        ),
        (
            48_129_640_000,
            "7ddf3f304582eded15d3e0a29fca9f0178f9ce05480278defd638c7ac86f2e19",
        ),
        (
            208_902_215_392,
            "0028dae06aef88321440d5177aee668f07075ab3b271984696aada010c3e0f02",
        ),
        (
            9_165_923_392,
            "236422663bfd974e31a8819ff16aa132ab80a94ad3dba19aa9989380501222ce",
        ),
    ];
    for (member, (bytes, digest)) in set.members.iter().zip(expected) {
        assert_eq!(member.bytes, bytes);
        assert_eq!(member.sha256, digest);
    }
    assert_ne!(set.identity_sha256, set.members[0].sha256);
    let exact = crate::model_spec::parse_repository_spec(&format!(
        "{B2_REPOSITORY}:{}",
        set.members[0].filename
    ))
    .unwrap();
    assert_eq!(select_set(&catalog, &exact).unwrap(), Some(set.clone()));
    // A publisher may update a file. New bytes are a new, equally valid set.
    let mut changed = set.clone();
    changed.members[8].sha256 = "f".repeat(64);
    assert!(changed.validate().is_err(), "the commitment covers every member");
    changed.identity_sha256 = hub_set_digest(&changed.members).unwrap();
    changed.validate().unwrap();
    let mut reordered = set;
    reordered.members.swap(1, 2);
    assert!(matches!(
        reordered.validate().unwrap_err().downcast_ref::<SetError>(),
        Some(SetError::Order(_))
    ));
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
    assert!(select_set(&missing, &spec).is_err());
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
fn any_publisher_and_selector_is_accepted() {
    let catalog = recorded_catalog();
    let spec =
        crate::model_spec::parse_repository_spec(&format!("{B2_REPOSITORY}:UD-Q4_K_XL")).unwrap();
    let mut set = select_set(&catalog, &spec).unwrap().unwrap();
    for (repository, selector) in [("someone/else", "UD-Q4_K_XL"), ("a/b", "Q4_K_S")] {
        set.repository = repository.into();
        set.selector = selector.into();
        set.validate().unwrap();
    }
}

/// `HF2Q_PREFLIGHT="owner/repo:selector …"`: what the Hub check says about real
/// repositories, from header ranges alone.
#[test]
#[ignore = "opt-in: reads header ranges of the named Hub repositories; no bulk transfer"]
fn hosted_preflight_of_named_repositories() {
    let names = std::env::var("HF2Q_PREFLIGHT").expect("owner/repo:selector …");
    let mut refused = 0;
    for name in names.split_whitespace() {
        let verdict = (|| -> Result<String> {
            let spec = crate::model_spec::parse_repository_spec(name)?;
            let catalog = resolve_hub_gguf_catalog(HfModelReference::parse(&spec.repository, None)?)?;
            if let Some(set) = select_set(&catalog, &spec)? {
                let admitted = admission::preflight(&set)?;
                return Ok(format!("{} files, table {:?}", set.members.len(),
                    admitted.table.map(|table| table.filename)));
            }
            let artifact = catalog.artifacts.iter()
                .find(|file| spec.matches_hosted_filename(&file.filename))
                .context("no such file")?;
            validate_hub_gguf_header_compatibility(artifact)?;
            Ok("single file".into())
        })();
        refused += usize::from(verdict.is_err());
        println!("{name}: {verdict:#?}");
    }
    assert_eq!(refused, 0);
}
