use super::*;
use crate::core::provenance::artifact_identity::set::{hub_set_digest, local_set_digest};
use crate::serve::managed_artifacts::resolution::{
    resolve_repository_operand_with_catalog, resolve_repository_operand_with_sources,
};
use crate::serve::multi_model::{EngineConfig, HotSwapManager, ModelLoader};
use std::sync::Arc;

#[path = "../../../../tests/common/gguf_split.rs"]
mod fixtures;
#[path = "../../../../tests/common/split_publication.rs"]
mod publication;

fn fixture(root: &Path, selector: &str) -> (HubGgufSet, Vec<PathBuf>) {
    fs::create_dir_all(root).unwrap();
    let paths = fixtures::split_set(root, &format!("native-{selector}"));
    let members: Vec<_> = paths
        .iter()
        .map(|path| SetMember {
            filename: path.file_name().unwrap().to_str().unwrap().into(),
            bytes: fs::metadata(path).unwrap().len(),
            sha256: crate::core::sha256::compute_file_sha256(path).unwrap(),
        })
        .collect();
    (
        HubGgufSet {
            repository: "fixtures/native-set".into(),
            revision: "a".repeat(40),
            selector: selector.into(),
            identity_sha256: hub_set_digest(&members).unwrap(),
            members,
        },
        paths,
    )
}

fn catalog(set: &HubGgufSet) -> HubGgufCatalog {
    HubGgufCatalog {
        schema_version: "hf2q.hub-gguf-catalog.v2".into(),
        repository: set.repository.clone(),
        revision: set.revision.clone(),
        requires_projector: false,
        source_weight_bytes: None,
        source_uncached_weight_bytes: None,
        artifacts: set
            .members
            .iter()
            .map(|member| HubGgufArtifact {
                repository: set.repository.clone(),
                revision: set.revision.clone(),
                filename: member.filename.clone(),
                bytes: member.bytes,
                sha256: member.sha256.clone(),
                quant_hint: None,
                role: "text_model".into(),
                selectable: false,
                unavailable_reason: Some("complete-set member".into()),
            })
            .collect(),
    }
}

fn hardware() -> HardwareProfile {
    HardwareProfile {
        chip_model: "isolated-fixture".into(),
        total_memory_bytes: 16 << 30,
        available_memory_bytes: 14 << 30,
        performance_cores: 4,
        efficiency_cores: 4,
        total_cores: 8,
        memory_bandwidth_gbs: 100.0,
    }
}

#[test]
fn actual_operand_resolver_materializes_restarts_then_refuses_unqualified_runtime() {
    let root = tempfile::tempdir().unwrap();
    let cache_root = root.path().join("cache");
    let (set, paths) = fixture(&root.path().join("source"), "UD-Q4_K_XL");
    let spec = parse_identity_spec(&set.repository, &set.selector).unwrap();
    let mut cache = ModelCache::open_at(&cache_root).unwrap();
    let mut silent = |_| {};
    let resolution = resolve_repository_operand_with_sources(
        &spec,
        None,
        &[],
        &mut cache,
        &hardware(),
        false,
        None,
        &mut silent,
        |_| Ok(catalog(&set)),
        |selected, output, cache_root, _| {
            materialize_hub_with(selected, output, cache_root, |selected| {
                selected.verify_paths(&paths)
            })
            .map(ResolvedRepositoryArtifact::Set)
        },
    )
    .unwrap();
    let ResolvedRepositoryArtifact::Set(resolved) = resolution else {
        panic!("selector was collapsed to a file quant");
    };
    assert_eq!(resolved.member_count(), 4);
    assert_eq!(resolved.pool_identity(), set.request_model());
    assert!(matches!(
        resolved.identity,
        SetIdentity::AuthenticatedHub { .. }
    ));
    let directory = resolved.first_shard.parent().unwrap().to_path_buf();
    let binding: serde_json::Value =
        serde_json::from_slice(&fs::read(directory.join(BINDING)).unwrap()).unwrap();
    assert_eq!(binding["identity"]["kind"], "authenticated-hub");
    assert_eq!(
        binding["source"]["catalog"]["members"][3]["filename"],
        set.members[3].filename
    );
    assert!(fs::symlink_metadata(&resolved.first_shard)
        .unwrap()
        .file_type()
        .is_symlink());
    let identity = resolved.pool_identity();
    drop(resolved);
    drop(cache);
    let mut cache = ModelCache::open_at(&cache_root).unwrap();
    let restarted = resolve_repository_operand_with_catalog(
        &spec,
        None,
        &[],
        &mut cache,
        &hardware(),
        false,
        None,
        &mut silent,
        |_| panic!("a complete managed binding must restart offline"),
    )
    .unwrap();
    let ResolvedRepositoryArtifact::Set(restarted) = restarted else {
        panic!("restart lost whole-set type");
    };
    assert_eq!(restarted.pool_identity(), identity);
    let error = ResolvedRepositoryArtifact::Set(restarted)
        .into_runtime()
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("4 ordered members") && error.contains("not qualified"));
    assert!(
        directory.join(BINDING).is_file(),
        "resolution publishes completely before runtime refusal"
    );
}

#[test]
fn native_pool_and_kv_clear_keep_same_file_type_selectors_disjoint() {
    struct NativeLoader;
    impl ModelLoader<mlx_native::gguf::GgufFile> for NativeLoader {
        fn load(&self, path: &Path, _: &EngineConfig) -> Result<mlx_native::gguf::GgufFile> {
            crate::inference::gguf_storage::open(path)
        }
    }
    let root = tempfile::tempdir().unwrap();
    let cache_root = root.path().join("cache");
    let (a, apaths) = fixture(&root.path().join("a"), "UD-Q4_K_XL");
    let (b, bpaths) = fixture(&root.path().join("b"), "UD-Q4_K_M");
    let a = materialize_hub_with(&a, None, &cache_root, |set| set.verify_paths(&apaths)).unwrap();
    let b = materialize_hub_with(&b, None, &cache_root, |set| set.verify_paths(&bpaths)).unwrap();
    let ag = crate::inference::gguf_storage::open(&a.first_shard).unwrap();
    let bg = crate::inference::gguf_storage::open(&b.first_shard).unwrap();
    assert_eq!(
        ag.metadata_u32("general.file_type"),
        bg.metadata_u32("general.file_type")
    );
    assert_ne!(a.pool_identity(), b.pool_identity());
    let mut pool = HotSwapManager::new(
        LoadedPool::with_capacity_and_budget(4, 1 << 20),
        Arc::new(NativeLoader),
    );
    let owner_a = pool
        .load_or_get(
            &a.pool_identity(),
            QuantType::Q4_K_M,
            &a.first_shard,
            &EngineConfig::default(),
        )
        .unwrap();
    let owner_b = pool
        .load_or_get(
            &b.pool_identity(),
            QuantType::Q4_K_M,
            &b.first_shard,
            &EngineConfig::default(),
        )
        .unwrap();
    assert!(
        !Arc::ptr_eq(&owner_a, &owner_b),
        "same native file type must not return the other artifact's owner"
    );
    assert!(Arc::ptr_eq(
        &owner_a,
        &pool.try_get(&a.pool_identity(), QuantType::Q4_K_M).unwrap()
    ));
    assert!(Arc::ptr_eq(
        &owner_b,
        &pool.try_get(&b.pool_identity(), QuantType::Q4_K_M).unwrap()
    ));
    let kv = root.path().join("kv");
    let afp = a.kv_fingerprint();
    let bfp = b.kv_fingerprint();
    assert_ne!(afp, bfp);
    use crate::serve::kv_persist::format::{
        write_envelope, BlockHash, EnvelopeHeader, ParentBlockHash, CURRENT_FORMAT_VERSION,
    };
    use sha2::{Digest, Sha256};
    let body = b"isolated real KV envelope payload";
    let hash = BlockHash(Sha256::digest(body).into());
    for fp in [&afp, &bfp] {
        let directory = kv.join("models").join(fp.short_hex()).join("kv/00");
        fs::create_dir_all(&directory).unwrap();
        let header = EnvelopeHeader {
            format_version: CURRENT_FORMAT_VERSION.0,
            model_fingerprint: fp.clone(),
            block_hash: hash.clone(),
            parent_block_hash: ParentBlockHash(None),
            payload_kind: "fixture".into(),
            codec_version: 1,
            n_tokens: 1,
        };
        write_envelope(&directory.join("block.safetensors"), &header, body).unwrap();
    }
    let Source::Hub { catalog } = &a.binding.source else {
        panic!("expected verified Hub membership");
    };
    let outcome =
        crate::serve::kv_persist::cache_ops::clear_catalog_namespace(&kv, catalog, true).unwrap();
    assert!(outcome.existed);
    assert!(!kv.join("models").join(afp.short_hex()).exists());
    assert!(kv
        .join("models")
        .join(bfp.short_hex())
        .join("kv/00/block.safetensors")
        .is_file());
    let mut cache = ModelCache::open_at(&cache_root).unwrap();
    crate::serve::cmd_cache_clear(
        &mut cache,
        Some(format!("{}:{}", a.repository, a.selector)),
        None,
        false,
        false,
    )
    .unwrap();
    assert_eq!(list(&cache_root, None).unwrap()[0].identity, b.identity);
    assert!(b.first_shard.exists());
    assert!(
        apaths.iter().all(|path| path.is_file()),
        "cache clear must never delete source payloads"
    );
}

#[test]
fn materialization_failures_cannot_publish_partial_or_clobber_output() {
    let root = tempfile::tempdir().unwrap();
    let cache_root = root.path().join("cache");
    let (set, paths) = fixture(&root.path().join("source"), "UD-Q4_K_XL");
    let output = root.path().join("occupied");
    fs::write(&output, b"unrelated operator data").unwrap();
    assert!(
        materialize_hub_with(&set, Some(&output), &cache_root, |_| panic!(
            "conflict must be detected before transfer"
        ))
        .is_err()
    );
    assert_eq!(fs::read(&output).unwrap(), b"unrelated operator data");
    assert!(list(&cache_root, None).unwrap().is_empty());
    fs::remove_file(&paths[3]).unwrap();
    assert!(materialize_hub_with(&set, None, &cache_root, |set| set.verify_paths(&paths)).is_err());
    assert!(list(&cache_root, None).unwrap().is_empty());
}

#[test]
fn restart_rejects_missing_tampered_and_reordered_members_without_network_fallback() {
    for failure in [
        "missing",
        "tampered",
        "reordered",
        "traversal",
        "partial",
        "kind",
    ] {
        let root = tempfile::tempdir().unwrap();
        let cache_root = root.path().join("cache");
        let (set, paths) = fixture(&root.path().join("source"), "UD-Q4_K_XL");
        let resolved =
            materialize_hub_with(&set, None, &cache_root, |set| set.verify_paths(&paths)).unwrap();
        let directory = resolved.first_shard.parent().unwrap().to_path_buf();
        drop(resolved);
        let mut binding: Binding =
            serde_json::from_slice(&fs::read(directory.join(BINDING)).unwrap()).unwrap();
        match failure {
            "missing" => fs::remove_file(directory.join(leaf(&set.members[3]))).unwrap(),
            "tampered" => {
                let mut bytes = fs::read(&paths[1]).unwrap();
                *bytes.last_mut().unwrap() ^= 1;
                fs::write(&paths[1], bytes).unwrap();
            }
            "reordered" => {
                let Source::Hub { catalog } = &mut binding.source else {
                    unreachable!()
                };
                catalog.members.swap(1, 2);
                fs::write(
                    directory.join(BINDING),
                    serde_json::to_vec(&binding).unwrap(),
                )
                .unwrap();
            }
            "traversal" => {
                let Source::Hub { catalog } = &mut binding.source else {
                    unreachable!()
                };
                catalog.members[2].filename = "../escape.gguf".into();
                fs::write(
                    directory.join(BINDING),
                    serde_json::to_vec(&binding).unwrap(),
                )
                .unwrap();
            }
            "partial" => fs::write(directory.join(BINDING), b"{\"schema_version\":").unwrap(),
            "kind" => {
                binding.identity = SetIdentity::UnverifiedLocal {
                    sha256: set.identity_sha256.clone(),
                };
                fs::write(
                    directory.join(BINDING),
                    serde_json::to_vec(&binding).unwrap(),
                )
                .unwrap();
            }
            _ => unreachable!(),
        }
        let mut cache = ModelCache::open_at(&cache_root).unwrap();
        let spec = parse_identity_spec(&set.repository, &set.selector).unwrap();
        let result = resolve_repository_operand_with_catalog(
            &spec,
            None,
            &[],
            &mut cache,
            &hardware(),
            false,
            None,
            &mut |_| {},
            |_| panic!("invalid complete binding must not silently become a network miss"),
        );
        assert!(result.is_err(), "accepted {failure}");
    }
}

#[test]
fn local_profile_binding_never_upgrades_declared_membership_to_hub_authentication() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("local");
    fs::create_dir_all(&source).unwrap();
    let document = publication::split_document(&source, false, |root| {
        fixtures::split_set(root, "local-profile")
    });
    let cache_root = root.path().join("cache");
    let spec = parse_identity_spec("fixtures/local-profile", "synthetic-consumer").unwrap();
    let resolved = find_local(&spec, &[source], &cache_root).unwrap().unwrap();
    assert!(matches!(
        resolved.identity,
        SetIdentity::UnverifiedLocal { .. }
    ));
    let native = crate::inference::gguf_storage::open(&document).unwrap();
    assert_eq!(
        resolved.identity.digest(),
        fingerprint(&native, &document).unwrap()
    );
    let binding: serde_json::Value = serde_json::from_slice(
        &fs::read(resolved.first_shard.parent().unwrap().join(BINDING)).unwrap(),
    )
    .unwrap();
    assert_eq!(binding["identity"]["kind"], "unverified-local");
    assert_eq!(
        local_set_digest(resolved.binding.members()).unwrap(),
        resolved.identity.digest()
    );
    let reloaded = load(resolved.first_shard.parent().unwrap(), &cache_root).unwrap();
    assert_eq!(reloaded.pool_identity(), resolved.pool_identity());
}

#[test]
fn api_catalog_exposes_complete_members_without_granting_serving_admission() {
    let root = tempfile::tempdir().unwrap();
    let (set, _) = fixture(root.path(), "UD-Q4_K_XL");
    let view = crate::serve::api::artifact_catalog::ArtifactCatalogCoordinator::default()
        .register_hosted(catalog(&set))
        .unwrap();
    let candidate = &view.candidates[0];
    assert_eq!(view.candidates.len(), 1);
    assert_eq!(candidate.members, set.members);
    assert_eq!(candidate.bytes, set.bytes().unwrap());
    assert!(!candidate.selectable && candidate.candidate_id.is_none());
    assert_eq!(candidate.catalog_identity_sha256, Some(set.identity_sha256));
}

#[test]
fn actual_anchor_caller_preserves_0731_labels_and_refuses_v41_adapter() {
    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("0731.gguf");
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&0_u64.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());
    string(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8_u32.to_le_bytes());
    string(&mut bytes, "deepseek4");
    bytes.resize(bytes.len().div_ceil(32) * 32, 0);
    fs::write(&path, bytes).unwrap();
    let gguf = crate::inference::gguf_storage::open(&path).unwrap();
    for legacy in [None, Some("Q4_K_M"), Some("deepseek4-agentic-q2")] {
        let label = anchor_quant_identity(&gguf, &path, legacy).unwrap();
        assert_eq!(
            label.as_deref(),
            legacy,
            "0731 persistor must receive exactly its old quant input"
        );
    }
    let paths = fixtures::split_set(root.path(), "v41");
    let gguf = crate::inference::gguf_storage::open(&paths[0]).unwrap();
    assert!(anchor_quant_identity(&gguf, &paths[0], Some("Q4_K_M"))
        .unwrap_err()
        .to_string()
        .contains("not qualified"));
}

#[test]
fn immutable_commits_with_identical_payloads_keep_distinct_store_and_pool_bindings() {
    let root = tempfile::tempdir().unwrap();
    let cache_root = root.path().join("cache");
    let (set, paths) = fixture(&root.path().join("source"), "UD-Q4_K_XL");
    let first =
        materialize_hub_with(&set, None, &cache_root, |set| set.verify_paths(&paths)).unwrap();
    let mut next = set.clone();
    next.revision = "b".repeat(40);
    let second =
        materialize_hub_with(&next, None, &cache_root, |set| set.verify_paths(&paths)).unwrap();
    assert_eq!(
        first.identity, second.identity,
        "content commitment is independent of commit spelling"
    );
    assert_ne!(first.first_shard, second.first_shard);
    assert_ne!(first.pool_identity(), second.pool_identity());
    assert_ne!(first.kv_fingerprint(), second.kv_fingerprint());
    let spec = parse_identity_spec(&set.repository, &set.selector).unwrap();
    assert!(matches!(
        find_local(&spec, &[], &cache_root)
            .err()
            .unwrap()
            .downcast_ref::<SetError>(),
        Some(SetError::SelectorCollision(_))
    ));
}

#[test]
fn missing_declared_local_profile_fails_actual_operand_resolution_before_hub_io() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    fs::create_dir_all(&source).unwrap();
    let document = publication::split_document(&source, false, |root| {
        fixtures::split_set(root, "local-profile")
    });
    let bundle = crate::core::split_artifact::resolve_split_bundle(&document)
        .unwrap()
        .unwrap();
    fs::remove_file(
        bundle
            .generation_dir()
            .join(&bundle.manifest().text.shards[3].name),
    )
    .unwrap();
    let mut cache = ModelCache::open_at(root.path().join("cache")).unwrap();
    let spec = parse_identity_spec("fixtures/local-profile", "synthetic-consumer").unwrap();
    let result = resolve_repository_operand_with_catalog(
        &spec,
        None,
        &[source],
        &mut cache,
        &hardware(),
        false,
        None,
        &mut |_| {},
        |_| panic!("a missing declared profile member is not a network cache miss"),
    );
    assert!(matches!(
        result.err().unwrap().downcast_ref::<SetError>(),
        Some(SetError::Incomplete(_))
    ));
}

#[test]
fn catalog_child_wire_preserves_ordered_sets_and_single_file_authority() {
    let root = tempfile::tempdir().unwrap();
    let (set, _) = fixture(root.path(), "UD-Q4_K_XL");
    let mut original = catalog(&set);
    let single = HubGgufArtifact {
        repository: set.repository.clone(),
        revision: set.revision.clone(),
        filename: "legacy-Q8_0.gguf".into(),
        bytes: 4096,
        sha256: "c".repeat(64),
        quant_hint: Some("Q8_0".into()),
        role: "text_model".into(),
        selectable: true,
        unavailable_reason: None,
    };
    let legacy_request = single.request_model();
    original.artifacts.push(single);
    let wire = serde_json::to_vec(&original).unwrap();
    let projection: serde_json::Value = serde_json::from_slice(&wire).unwrap();
    assert_eq!(
        projection["sets"][0]["members"][3]["filename"],
        set.members[3].filename
    );
    let restored: HubGgufCatalog = serde_json::from_slice(&wire).unwrap();
    let spec = parse_identity_spec(&set.repository, &set.selector).unwrap();
    assert_eq!(gguf_set::select_set(&restored, &spec).unwrap(), Some(set));
    assert_eq!(
        restored.artifacts.last().unwrap().request_model(),
        legacy_request
    );
    let coordinator = crate::serve::api::artifact_catalog::ArtifactCatalogCoordinator::default();
    let view = coordinator.register_hosted(restored).unwrap();
    let single = view
        .candidates
        .iter()
        .find(|candidate| candidate.filename == "legacy-Q8_0.gguf")
        .unwrap();
    let stored = coordinator
        .resolve(single.candidate_id.as_deref().unwrap())
        .unwrap();
    let crate::serve::api::artifact_catalog::StoredArtifact::Hosted(single) = stored else {
        panic!("single-file authority changed kind");
    };
    assert_eq!(single.request_model(), legacy_request);
}

#[test]
fn actual_b2_operand_persists_catalog_offline_and_refuses_before_bulk_payload_work() {
    let lock: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../docs/research/adr066-reference-inventory.json"
    ))
    .unwrap();
    let repository = gguf_set::B2_REPOSITORY;
    let revision = gguf_set::B2_REVISION;
    let artifacts = lock["hub"]["unsloth"]["files"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(name, _)| name.ends_with(".gguf"))
        .map(|(filename, file)| {
            let (role, quant_hint, unavailable_reason) =
                crate::input::hf_download::classify_hub_gguf(filename);
            HubGgufArtifact {
                repository: repository.into(),
                revision: revision.into(),
                filename: filename.clone(),
                bytes: file["size"].as_u64().unwrap(),
                sha256: file["lfs_sha256"].as_str().unwrap().into(),
                quant_hint,
                selectable: role == "text_model" && unavailable_reason.is_none(),
                role: role.into(),
                unavailable_reason,
            }
        })
        .collect();
    let recorded = HubGgufCatalog {
        schema_version: "hf2q.hub-gguf-catalog.v2".into(),
        repository: repository.into(),
        revision: revision.into(),
        requires_projector: false,
        source_weight_bytes: None,
        source_uncached_weight_bytes: None,
        artifacts,
    };
    let root = tempfile::tempdir().unwrap();
    let mut cache = ModelCache::open_at(root.path()).unwrap();
    let spec = parse_identity_spec(repository, "UD-Q4_K_XL").unwrap();
    let mut recorded = Some(recorded);
    let resolution = resolve_repository_operand_with_catalog(
        &spec,
        None,
        &[],
        &mut cache,
        &hardware(),
        false,
        None,
        &mut |_| {},
        |_| Ok(recorded.take().expect("one metadata lookup")),
    )
    .unwrap();
    let ResolvedRepositoryArtifact::CatalogSet(selected) = resolution else {
        panic!("unqualified runtime must stop at catalog membership");
    };
    assert_eq!(selected.members.len(), 9);
    assert_eq!(
        selected.members[8].filename,
        "UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00009-of-00009.gguf"
    );
    assert_eq!(
        selected.members[8].sha256,
        "c21ad6105a780bc2f44eb7dd41f9b1a1efb4e8ec87618f60b733bc2652bd2ffe"
    );
    assert!(
        list(root.path(), None).unwrap().is_empty(),
        "catalog resolution cannot publish a partially downloaded model"
    );
    assert!(
        !root.path().join(STORE).exists(),
        "known-unqualified serve does not begin payload materialization"
    );
    drop(cache);
    let mut cache = ModelCache::open_at(root.path()).unwrap();
    let restarted = resolve_repository_operand_with_catalog(
        &spec,
        None,
        &[],
        &mut cache,
        &hardware(),
        false,
        None,
        &mut |_| {},
        |_| panic!("pinned catalog membership restarts without metadata or payload I/O"),
    )
    .unwrap();
    let ResolvedRepositoryArtifact::CatalogSet(restarted) = restarted else {
        panic!("catalog record was promoted to payload authority");
    };
    assert_eq!(restarted, selected);
    let error = ResolvedRepositoryArtifact::CatalogSet(restarted)
        .into_runtime()
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("9 ordered members")
            && error.contains("no bulk transfer")
            && error.contains(&selected.members[8].filename)
    );
    crate::serve::cmd_cache_clear(
        &mut cache,
        Some(format!("{repository}:UD-Q4_K_XL")),
        None,
        false,
        false,
    )
    .unwrap();
    assert!(list_catalogs(root.path(), None).unwrap().is_empty());
}

#[test]
fn private_set_store_symlink_cannot_redirect_materialization_or_cache_clear() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("cache");
    let outside = root.path().join("outside");
    fs::create_dir_all(&cache).unwrap();
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("operator-file"), b"preserved").unwrap();
    symlink(&outside, cache.join(STORE)).unwrap();
    let (set, _) = fixture(&root.path().join("source"), "UD-Q4_K_XL");
    assert!(materialize_hub_with(&set, None, &cache, |_| panic!(
        "invalid private-store authority must fail before transfer"
    ))
    .is_err());
    assert!(clear(&cache, None, None).is_err());
    assert_eq!(
        fs::read(outside.join("operator-file")).unwrap(),
        b"preserved"
    );
}

fn retained_entry(set: &ResolvedManagedSet) -> store::Entry {
    store::entry_at(Arc::clone(&set.root), set.first_shard.parent().unwrap()).unwrap()
}

fn reload_hash_count(entry: &store::Entry) -> (ResolvedManagedSet, usize) {
    let mut hashes = 0;
    let set = load_entry_with_hash(entry, |file| {
        hashes += 1;
        file.sha256()
    })
    .unwrap();
    (set, hashes)
}

#[test]
fn verified_hub_and_local_restarts_reuse_only_unchanged_member_observations() {
    for local in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let cache = root.path().join("cache");
        let source = root.path().join("source");
        let set = if local {
            fs::create_dir_all(&source).unwrap();
            publication::split_document(&source, false, |root| {
                fixtures::split_set(root, "local-profile")
            });
            let spec = parse_identity_spec("fixtures/local-profile", "synthetic-consumer").unwrap();
            find_local(&spec, &[source], &cache).unwrap().unwrap()
        } else {
            let (catalog, paths) = fixture(&source, "UD-Q4_K_XL");
            materialize_hub_with(&catalog, None, &cache, |set| set.verify_paths(&paths)).unwrap()
        };
        let entry = retained_entry(&set);
        let (reloaded, hashes) = reload_hash_count(&entry);
        assert_eq!(
            hashes, 0,
            "unchanged complete sets must not rescan payload bytes"
        );
        assert_eq!(reloaded.pool_identity(), set.pool_identity());
        assert_eq!(
            matches!(reloaded.identity, SetIdentity::UnverifiedLocal { .. }),
            local
        );

        // Old bindings are re-proven once, not treated as misses or trusted by
        // their member declarations. The update lives in the same binding.
        let mut old = set.binding.clone();
        old.verification.clear();
        fs::write(
            entry.directory.path.join(BINDING),
            serde_json::to_vec(&old).unwrap(),
        )
        .unwrap();
        let (_, hashes) = reload_hash_count(&entry);
        assert_eq!(hashes, set.member_count());
        assert_eq!(reload_hash_count(&entry).1, 0);

        fs::remove_file(&set.paths[2]).unwrap();
        assert!(load_entry_with_hash(&entry, |_| panic!(
            "missing native member is not a hash miss"
        ))
        .is_err());
    }
}

#[test]
fn replacement_mode_link_and_same_size_writes_rehash_only_changed_members() {
    use std::os::unix::fs::PermissionsExt;
    for change in ["replacement", "mode", "links", "same-bytes", "tampered"] {
        let root = tempfile::tempdir().unwrap();
        let cache = root.path().join("cache");
        let (catalog, paths) = fixture(&root.path().join("source"), "UD-Q4_K_XL");
        let set =
            materialize_hub_with(&catalog, None, &cache, |set| set.verify_paths(&paths)).unwrap();
        let entry = retained_entry(&set);
        let original = fs::metadata(&paths[1]).unwrap();
        let bytes = fs::read(&paths[1]).unwrap();
        match change {
            "replacement" => {
                let replacement = root.path().join("replacement");
                fs::write(&replacement, &bytes).unwrap();
                fs::rename(replacement, &paths[1]).unwrap();
            }
            "mode" => fs::set_permissions(&paths[1], fs::Permissions::from_mode(0o600)).unwrap(),
            "links" => fs::hard_link(&paths[1], root.path().join("another-link")).unwrap(),
            "same-bytes" | "tampered" => {
                let mut changed = bytes;
                if change == "tampered" {
                    *changed.last_mut().unwrap() ^= 1;
                }
                fs::write(&paths[1], changed).unwrap();
                // Restoring mtime must not hide the in-place ctime mutation.
                fs::File::options()
                    .write(true)
                    .open(&paths[1])
                    .unwrap()
                    .set_times(fs::FileTimes::new().set_modified(original.modified().unwrap()))
                    .unwrap();
            }
            _ => unreachable!(),
        }
        let mut hashes = 0;
        let reloaded = load_entry_with_hash(&entry, |file| {
            hashes += 1;
            file.sha256()
        });
        assert_eq!(
            hashes, 1,
            "{change} must invalidate exactly its member's proof"
        );
        if change == "tampered" {
            assert!(matches!(
                reloaded.err().unwrap().downcast_ref::<SetError>(),
                Some(SetError::Payload(_))
            ));
        } else {
            assert_eq!(reloaded.unwrap().pool_identity(), set.pool_identity());
            assert_eq!(
                reload_hash_count(&entry).1,
                0,
                "refreshed observation must survive restart"
            );
        }
    }
}

#[test]
fn operator_output_receipts_cannot_bootstrap_verified_cache_observations() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("cache");
    let output = root.path().join("output");
    let (catalog, paths) = fixture(&root.path().join("source"), "UD-Q4_K_XL");
    let set = materialize_hub_with(&catalog, Some(&output), &cache, |set| {
        set.verify_paths(&paths)
    })
    .unwrap();
    let mut bytes = fs::read(&paths[0]).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&paths[0], bytes).unwrap();
    let mut forged = set.binding.clone();
    let retained: Vec<_> = paths
        .iter()
        .zip(&catalog.members)
        .map(|(path, member)| {
            StableRegularFile::open_operator_path_exact(path, member.bytes)
                .unwrap()
                .unwrap()
        })
        .collect();
    // Simulate an arbitrary operator declaration falsely claiming successful
    // hashing, including current stat snapshots. It is not private provenance.
    forged.verification = verification::from_verified(&catalog.members, &retained).unwrap();
    fs::write(output.join(BINDING), serde_json::to_vec(&forged).unwrap()).unwrap();
    let error = materialize_hub_with(
        &catalog,
        Some(&output),
        &root.path().join("fresh-cache"),
        |_| panic!("an invalid complete output must fail before transfer"),
    )
    .err()
    .unwrap();
    assert!(matches!(
        error.downcast_ref::<SetError>(),
        Some(SetError::Payload(_))
    ));
    assert!(output.join(BINDING).is_file());
}

#[test]
fn cache_proof_requires_private_binding_and_generation_modes() {
    use std::os::unix::fs::PermissionsExt;
    for binding_file in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let cache = root.path().join("cache");
        let (catalog, paths) = fixture(&root.path().join("source"), "UD-Q4_K_XL");
        let set =
            materialize_hub_with(&catalog, None, &cache, |set| set.verify_paths(&paths)).unwrap();
        let entry = retained_entry(&set);
        let path = if binding_file {
            entry.directory.path.join(BINDING)
        } else {
            entry.directory.path.clone()
        };
        fs::set_permissions(
            path,
            fs::Permissions::from_mode(if binding_file { 0o644 } else { 0o755 }),
        )
        .unwrap();
        assert!(load_entry_with_hash(&entry, |_| panic!(
            "untrusted provenance must not consume observations"
        ))
        .is_err());
    }
}

#[test]
fn clear_retains_enumerated_generation_and_repository_authority_across_replacement() {
    for replace_repository in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let cache = root.path().join("cache");
        let output = root.path().join("output");
        let (catalog, paths) = fixture(&root.path().join("source"), "UD-Q4_K_XL");
        let set = materialize_hub_with(&catalog, Some(&output), &cache, |set| {
            set.verify_paths(&paths)
        })
        .unwrap();
        let managed = list(&cache, Some(&catalog.repository)).unwrap();
        let generation = managed[0].directory.clone();
        drop(managed);
        fs::write(root.path().join("operator-file"), b"preserved").unwrap();
        let result = clear_with_hook(&cache, Some(&catalog.repository), None, |entries| {
            let selected = &entries[0];
            if replace_repository {
                let repository = selected.directory.parent().unwrap();
                let outside = root.path().join("outside-repository");
                fs::create_dir(&outside)?;
                symlink(
                    &output,
                    outside.join(selected.directory.file_name().unwrap()),
                )?;
                fs::rename(repository, root.path().join("retained-repository"))?;
                symlink(outside, repository)?;
            } else {
                fs::rename(&selected.directory, root.path().join("retained-generation"))?;
                symlink(&output, &selected.directory)?;
            }
            Ok(())
        });
        assert!(result.is_err(), "a replaced namespace must fail closed");
        assert_eq!(
            fs::read(root.path().join("operator-file")).unwrap(),
            b"preserved"
        );
        assert!(output.join(BINDING).is_file());
        assert!(catalog
            .members
            .iter()
            .all(|member| output.join(leaf(member)).is_file()));
        assert!(paths.iter().all(|path| path.is_file()));
        assert!(fs::symlink_metadata(if replace_repository {
            generation.parent().unwrap()
        } else {
            generation.as_path()
        })
        .unwrap()
        .file_type()
        .is_symlink());
        drop(set);
    }
}

#[test]
fn publish_never_reroots_replaced_private_repository_into_operator_output() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("cache");
    fs::create_dir(&cache).unwrap();
    let output = root.path().join("output");
    fs::create_dir(&output).unwrap();
    fs::write(output.join("operator-file"), b"preserved").unwrap();
    let (catalog, paths) = fixture(&root.path().join("source"), "UD-Q4_K_XL");
    let authority = Arc::new(Directory::open_root(&cache).unwrap());
    let set = from_verified(
        catalog.verify_paths(&paths).unwrap(),
        Arc::clone(&authority),
    )
    .unwrap();
    let repository = ensure_store_parent(authority, &catalog.repository).unwrap();
    let destination = repository.destination(storage_key(&set.binding)).unwrap();
    let result = publish_with_hook(set, &destination, || {
        fs::rename(
            &repository.directory.path,
            root.path().join("retained-repository"),
        )?;
        symlink(&output, &repository.directory.path)?;
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(
        fs::read(output.join("operator-file")).unwrap(),
        b"preserved"
    );
    assert!(!output.join(&destination.name).exists());
    assert_eq!(fs::read_dir(&output).unwrap().count(), 1);
}

#[test]
fn actual_legacy_operand_filters_unrelated_partial_repositories_before_binding_reads() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("models");
    fs::create_dir(&source).unwrap();
    let text = source.join("model-Q4_K_M.gguf");
    crate::input::hf_download::tests::write_complete_qwen_test_gguf(&text);
    // Successful use updates established provenance; it does not invent a
    // repository binding for an arbitrary operator-owned GGUF.
    write_binding(
        &sidecar_path(&text),
        &ManagedBinding {
            schema_version: SCHEMA_VERSION,
            repository: "fixtures/legacy".into(),
            revision: "a".repeat(40),
            quant: "Q4_K_M".into(),
            origin: "manual_adoption".into(),
            materialized_at_secs: 1,
            last_used_at_secs: 0,
            artifact: ArtifactBinding {
                local_filename: "model-Q4_K_M.gguf".into(),
                hub_filename: "gguf/model-Q4_K_M.gguf".into(),
                bytes: fs::metadata(&text).unwrap().len(),
                sha256: crate::core::sha256::compute_file_sha256(&text).unwrap(),
            },
            projector: None,
        },
    )
    .unwrap();
    let cache_root = root.path().join("cache");
    let mut cache = ModelCache::open_at(&cache_root).unwrap();
    let identity =
        StableRegularFile::open_operator_path_exact(&text, fs::metadata(&text).unwrap().len())
            .unwrap()
            .unwrap();
    mark_successful_use(
        "fixtures/legacy",
        &"a".repeat(40),
        QuantType::Q4_K_M,
        &text,
        &identity,
        &mut cache,
    )
    .unwrap();
    let authority = Arc::new(Directory::open_root(&cache_root).unwrap());
    let unrelated = ensure_store_parent(Arc::clone(&authority), "unrelated/partial").unwrap();
    unrelated.directory.create_child(&"b".repeat(64)).unwrap();
    let spec = parse_identity_spec("fixtures/legacy", "Q4_K_M").unwrap();
    let resolved = resolve_repository_operand_with_catalog(
        &spec,
        None,
        &[source.clone()],
        &mut cache,
        &hardware(),
        false,
        None,
        &mut |_| {},
        |_| panic!("used legacy file must restart offline"),
    )
    .unwrap();
    let single = resolved.into_runtime().unwrap();
    assert_eq!(single.gguf_path, text);
    assert!(single.activation_authority.is_some());

    let matching = ensure_store_parent(authority, "fixtures/legacy").unwrap();
    matching.directory.create_child(&"c".repeat(64)).unwrap();
    assert!(resolve_repository_operand_with_catalog(
        &spec,
        None,
        &[source],
        &mut cache,
        &hardware(),
        false,
        None,
        &mut |_| {},
        |_| panic!("matching partial must not become a Hub miss")
    )
    .is_err());
}

#[test]
fn generic_catalog_partial_groups_do_not_poison_actual_single_or_complete_set_operands() {
    let root = tempfile::tempdir().unwrap();
    let (set, _) = fixture(&root.path().join("set"), "UD-Q4_K_XL");
    let source = root.path().join("models");
    fs::create_dir(&source).unwrap();
    let text = source.join("model-Q4_K_M.gguf");
    let bytes = crate::input::hf_download::tests::write_complete_qwen_test_gguf(&text);
    let text_sha256 = crate::core::sha256::compute_file_sha256(&text).unwrap();
    let hub = || {
        let mut hub = catalog(&set);
        hub.artifacts.push(HubGgufArtifact {
            repository: set.repository.clone(),
            revision: set.revision.clone(),
            filename: "other-Q8_0-00001-of-00002.gguf".into(),
            bytes: 256,
            sha256: "b".repeat(64),
            quant_hint: Some("Q8_0".into()),
            role: "text_model".into(),
            selectable: false,
            unavailable_reason: Some("set member".into()),
        });
        hub.artifacts.push(HubGgufArtifact {
            repository: set.repository.clone(),
            revision: set.revision.clone(),
            filename: "model-Q4_K_M.gguf".into(),
            bytes,
            sha256: text_sha256.clone(),
            quant_hint: Some("Q4_K_M".into()),
            role: "text_model".into(),
            selectable: true,
            unavailable_reason: None,
        });
        hub
    };
    let cache_root = root.path().join("cache");
    let mut cache = ModelCache::open_at(&cache_root).unwrap();
    let spec = parse_identity_spec(&set.repository, "Q4_K_M").unwrap();
    let single = resolve_repository_operand_with_catalog(
        &spec,
        None,
        &[source],
        &mut cache,
        &hardware(),
        false,
        None,
        &mut |_| {},
        |_| Ok(hub()),
    )
    .unwrap()
    .into_runtime()
    .unwrap();
    assert_eq!(single.gguf_path, text);
    assert!(single.activation_authority.is_some());
    let complete = parse_identity_spec(&set.repository, &set.selector).unwrap();
    let resolution = resolve_repository_operand_with_catalog(
        &complete,
        None,
        &[],
        &mut cache,
        &hardware(),
        false,
        None,
        &mut |_| {},
        |_| Ok(hub()),
    )
    .unwrap();
    let ResolvedRepositoryArtifact::CatalogSet(selected) = resolution else {
        panic!("lost complete set choice");
    };
    assert_eq!(selected, set);
    let partial = parse_identity_spec(&set.repository, "Q8_0").unwrap();
    let error = resolve_repository_operand_with_catalog(
        &partial,
        None,
        &[],
        &mut cache,
        &hardware(),
        false,
        None,
        &mut |_| {},
        |_| Ok(hub()),
    )
    .err()
    .unwrap();
    assert!(matches!(
        error.downcast_ref::<SetError>(),
        Some(SetError::Incomplete(_))
    ));
}

#[test]
fn official_metadata_first_set_materializes_restarts_and_remains_unqualified() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    fs::create_dir(&source).unwrap();
    let first = fixtures::official_metadata_set(&source);
    let (_, _, count) = gguf_set::split_name(first.file_name().unwrap().to_str().unwrap()).unwrap();
    let paths: Vec<_> = (1..=count)
        .map(|ordinal| fixtures::member(&source, "official-metadata", ordinal, count))
        .collect();
    let members: Vec<_> = paths
        .iter()
        .map(|path| SetMember {
            filename: path.file_name().unwrap().to_str().unwrap().into(),
            bytes: fs::metadata(path).unwrap().len(),
            sha256: crate::core::sha256::compute_file_sha256(path).unwrap(),
        })
        .collect();
    let catalog = HubGgufSet {
        repository: "fixtures/official-metadata".into(),
        revision: "a".repeat(40),
        selector: "UD-Q4_K_XL".into(),
        identity_sha256: hub_set_digest(&members).unwrap(),
        members,
    };
    let cache_root = root.path().join("cache");
    let set = materialize_hub_with(&catalog, None, &cache_root, |catalog| {
        catalog.verify_paths(&paths)
    })
    .unwrap();
    assert_eq!(set.member_count(), count);
    let identity = set.pool_identity();
    let (reloaded, hashes) = reload_hash_count(&retained_entry(&set));
    assert_eq!(hashes, 0);
    assert_eq!(reloaded.pool_identity(), identity);
    let mut cache = ModelCache::open_at(&cache_root).unwrap();
    let spec = parse_identity_spec(&catalog.repository, &catalog.selector).unwrap();
    let resolved = resolve_repository_operand_with_catalog(
        &spec,
        None,
        &[],
        &mut cache,
        &hardware(),
        false,
        None,
        &mut |_| {},
        |_| panic!("complete official-header set restarts offline"),
    )
    .unwrap();
    let ResolvedRepositoryArtifact::Set(resolved) = resolved else {
        panic!("lost complete payload type");
    };
    assert_eq!(resolved.member_count(), count);
    let error = ResolvedRepositoryArtifact::Set(resolved)
        .into_runtime()
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("not qualified") && error.contains(&format!("{count} ordered members")));
}

#[test]
fn hidden_fetch_single_preserves_legacy_path_receipt_and_does_not_consume_stdin() {
    use clap::Parser;
    struct NoInput;
    impl std::io::Read for NoInput {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            panic!("legacy single transfer must not read set stdin")
        }
    }
    let cli = crate::cli::Cli::try_parse_from([
        "hf2q",
        "__fetch-hub-gguf",
        "--repository",
        "fixtures/legacy",
        "--revision",
        &"a".repeat(40),
        "--artifact",
        "nested/model-Q4_K_M.gguf",
        "--bytes",
        "256",
        "--sha256",
        &"b".repeat(64),
        "--quant",
        "Q4_K_M",
    ])
    .unwrap();
    let crate::cli::Command::FetchHubGguf(args) = cli.command else {
        unreachable!()
    };
    let mut output = Vec::new();
    let path = PathBuf::from("/private/isolated cache/model-Q4_K_M.gguf");
    crate::fetch_hub_gguf_with_io(
        args,
        NoInput,
        &mut output,
        |artifact| {
            assert_eq!(artifact.repository, "fixtures/legacy");
            assert_eq!(artifact.revision, "a".repeat(40));
            assert_eq!(artifact.filename, "nested/model-Q4_K_M.gguf");
            assert_eq!(artifact.bytes, 256);
            assert_eq!(artifact.sha256, "b".repeat(64));
            assert_eq!(artifact.quant_hint.as_deref(), Some("Q4_K_M"));
            assert!(artifact.selectable);
            Ok(path.clone())
        },
        |_| panic!("legacy single transfer must not resolve a set catalog"),
    )
    .unwrap();
    assert_eq!(output, format!("{}\n", path.display()).as_bytes());
}

fn hidden_set_fetch_args(cache_root: &Path) -> crate::cli::FetchHubGgufArgs {
    use clap::Parser;
    let cli = crate::cli::Cli::try_parse_from([
        "hf2q",
        "__fetch-hub-gguf",
        "--set-stdin",
        "--cache-root",
        cache_root.to_str().unwrap(),
    ])
    .unwrap();
    let crate::cli::Command::FetchHubGguf(args) = cli.command else {
        unreachable!()
    };
    args
}

#[test]
fn hidden_fetch_simulated_canonical_provider_drives_real_cached_materialization_and_receipt() {
    let root = tempfile::tempdir().unwrap();
    let cache_root = root.path().join("cache");
    let (set, paths) = fixture(&root.path().join("source"), "UD-Q4_K_XL");
    // This seeds a real native-verified private publication. The external
    // canonical provider below is explicitly SIMULATED, not live Hub proof.
    let seeded =
        materialize_hub_with(&set, None, &cache_root, |set| set.verify_paths(&paths)).unwrap();
    let expected_directory = seeded.first_shard.parent().unwrap().to_path_buf();
    let request = serde_json::to_vec(&set).unwrap();
    let mut output = Vec::new();
    crate::fetch_hub_gguf_with_io(
        hidden_set_fetch_args(&cache_root),
        request.as_slice(),
        &mut output,
        |_| panic!("set receiver must not use the single-file branch"),
        |reference| {
            assert_eq!(reference.repo_id(), set.repository);
            assert_eq!(reference.requested_revision(), Some(set.revision.as_str()));
            Ok(catalog(&set))
        },
    )
    .unwrap();
    let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(receipt["schema_version"], "hf2q.hub-gguf-set-transfer.v1");
    assert_eq!(receipt["identity"]["kind"], "authenticated-hub");
    assert_eq!(receipt["identity"]["sha256"], set.identity_sha256);
    assert_eq!(
        Path::new(receipt["directory"].as_str().unwrap()),
        expected_directory.as_path()
    );
    let members = receipt["members"].as_array().unwrap();
    assert_eq!(members.len(), set.members.len());
    for (member, expected) in members.iter().zip(&set.members) {
        assert_eq!(member["filename"], expected.filename);
        assert_eq!(member["sha256"], expected.sha256);
        assert_eq!(
            crate::core::sha256::compute_file_sha256(Path::new(member["path"].as_str().unwrap()))
                .unwrap(),
            expected.sha256
        );
    }
    fs::write(expected_directory.join(BINDING), b"{\"schema_version\":").unwrap();
    output.clear();
    assert!(crate::fetch_hub_gguf_with_io(
        hidden_set_fetch_args(&cache_root),
        request.as_slice(),
        &mut output,
        |_| panic!("set receiver must not use the single-file branch"),
        |_| Ok(catalog(&set))
    )
    .is_err());
    assert!(output.is_empty());
    assert_eq!(
        fs::read(expected_directory.join(BINDING)).unwrap(),
        b"{\"schema_version\":"
    );
}

#[test]
fn hidden_fetch_simulated_canonical_provider_rejects_cached_descriptor_substitution() {
    for mismatch in ["revision", "selector", "members", "provider-failure"] {
        let root = tempfile::tempdir().unwrap();
        let cache_root = root.path().join("cache");
        let (canonical, original_paths) = fixture(&root.path().join("canonical"), "UD-Q4_K_XL");
        let (mut requested, paths) = if mismatch == "members" {
            let (mut other, paths) = fixture(&root.path().join("substituted"), "UD-Q5_K_M");
            other.selector = canonical.selector.clone();
            (other, paths)
        } else {
            (canonical.clone(), original_paths)
        };
        if mismatch == "revision" {
            requested.revision = "b".repeat(40);
        }
        if mismatch == "selector" {
            requested.selector = "UD-Q4_K_M".into();
        }
        // Even a matching, complete private cache entry is not canonical
        // metadata authority at this boundary. Seed it so a regression cannot
        // accidentally make these permanent tests attempt network transport.
        materialize_hub_with(&requested, None, &cache_root, |set| {
            set.verify_paths(&paths)
        })
        .unwrap();
        let request = serde_json::to_vec(&requested).unwrap();
        let mut output = Vec::new();
        let rejected = crate::fetch_hub_gguf_with_io(
            hidden_set_fetch_args(&cache_root),
            request.as_slice(),
            &mut output,
            |_| panic!("not a single transfer"),
            |_| {
                if mismatch == "provider-failure" {
                    Err(crate::input::hf_download::DownloadError::DownloadFailed {
                        reason: "simulated canonical metadata provider failure".into(),
                    })
                } else {
                    Ok(catalog(&canonical))
                }
            },
        );
        assert!(
            rejected.is_err(),
            "accepted {mismatch} from caller/cache instead of canonical metadata"
        );
        assert!(output.is_empty());
    }
}
