use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;

use super::*;

fn record(name: String, bytes: &[u8]) -> BundleFileRecord {
    BundleFileRecord {
        name,
        bytes: bytes.len() as u64,
        sha256: hex::encode(Sha256::digest(bytes)),
    }
}

fn fixture(directory: &Path, generation: &str, count: usize) -> SplitBundleManifest {
    fs::create_dir_all(directory).unwrap();
    let shards: Vec<_> = (1..=count)
        .map(|ordinal| {
            let name = format!("model-{ordinal:05}-of-{count:05}.gguf");
            let bytes = format!("tiny member {ordinal}");
            fs::write(directory.join(&name), bytes.as_bytes()).unwrap();
            record(name, bytes.as_bytes())
        })
        .collect();
    let manifest = SplitBundleManifest {
        schema_version: 1,
        kind: MANIFEST_KIND.into(),
        generation: generation.into(),
        profile: "q4_k_m".into(),
        text: SplitTextSetRecord {
            architecture: "deepseek4".into(),
            embedding_length: 5120,
            identity_sha256: text_set_identity(&shards).unwrap(),
            shards,
        },
        companions: Vec::new(),
        evidence: Vec::new(),
    };
    fs::write(
        directory.join(SPLIT_MANIFEST_FILE),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    manifest
}

fn publish_fixture(
    parent: &Path,
    leaf: &str,
    count: usize,
) -> (SplitBundleManifest, std::path::PathBuf) {
    let parent = parent.canonicalize().unwrap();
    let generation = uuid::Uuid::new_v4().to_string();
    let directory = parent
        .join(SPLIT_GENERATIONS_DIR)
        .join(logical_key(leaf).unwrap())
        .join(&generation);
    let manifest = fixture(&directory, &generation, count);
    let bytes = fs::read(directory.join(SPLIT_MANIFEST_FILE)).unwrap();
    let publication = SplitBundlePublication {
        schema_version: 1,
        kind: PUBLICATION_KIND.into(),
        generation,
        manifest: record(SPLIT_MANIFEST_FILE.into(), &bytes),
        conversion_receipt: None,
    };
    fs::write(parent.join(leaf), serde_json::to_vec(&publication).unwrap()).unwrap();
    (manifest, directory)
}

#[test]
fn portable_identity_binds_all_ordinals_sizes_and_hashes_not_prefixes() {
    let temp = tempfile::tempdir().unwrap();
    let original = fixture(temp.path(), &uuid::Uuid::new_v4().to_string(), 3);
    let identity = original.text.identity_sha256;
    let mut shards = original.text.shards;
    for shard in &mut shards {
        shard.name = shard.name.replacen("model-", "renamed-", 1);
    }
    assert_eq!(text_set_identity(&shards).unwrap(), identity);
    shards.swap(1, 2);
    assert_ne!(text_set_identity(&shards).unwrap(), identity);
    shards.swap(1, 2);
    shards[2].bytes += 1;
    assert_ne!(text_set_identity(&shards).unwrap(), identity);
    assert_ne!(text_set_identity(&shards[..2]).unwrap(), identity);
}
#[test]
fn unsplit_inkling_requires_both_native_companions_and_receipt() {
    let temp = tempfile::tempdir().unwrap();
    let mut manifest = fixture(temp.path(), &uuid::Uuid::new_v4().to_string(), 1);
    assert!(manifest.validate().is_err());
    manifest.text.architecture = "inkling2_loop".into();
    manifest.text.embedding_length = 2304;
    manifest.text.shards[0].name = INKLING_TEXT.into();
    manifest.profile = INKLING_PROFILE.into();
    for (role, name, arch) in [
        (SplitCompanionRole::VisionProjector, "mmproj.gguf", "inkling2_vision"),
        (SplitCompanionRole::DsparkDrafter, "dspark.gguf", "inkling2_mtp"),
    ] {
        assert!(manifest.validate().is_err());
        manifest.companions.push(SplitCompanionRecord {
            role,
            architecture: arch.into(),
            embedding_length: 2304,
            file: record(name.into(), name.as_bytes()),
            target_identity_sha256: manifest.text.identity_sha256.clone(),
        });
    }
    assert!(manifest.validate().is_err());
    manifest.evidence.push(record(INKLING_RECEIPT.into(), b"receipt"));
    manifest.validate().unwrap();
    for i in 0..2 {
        let mut wrong = manifest.clone();
        wrong.companions[i].architecture = ["clip", "dflash"][i].into();
        assert!(wrong.validate().is_err());
        let mut missing = manifest.clone();
        missing.companions.remove(i);
        assert!(missing.validate().is_err());
    }
    manifest.profile = "bf16".into();
    assert!(manifest.validate().is_err());
}


#[test]
fn canonical_names_roles_geometry_and_set_target_are_closed() {
    let temp = tempfile::tempdir().unwrap();
    let original = fixture(temp.path(), &uuid::Uuid::new_v4().to_string(), 2);
    let mut manifest = original.clone();
    manifest.text.shards[1].name = "../escape.gguf".into();
    assert!(manifest.validate().is_err());
    let mut manifest = original.clone();
    manifest.text.shards.swap(0, 1);
    manifest.text.identity_sha256 = text_set_identity(&manifest.text.shards).unwrap();
    assert!(manifest.validate().is_err());
    let mut manifest = original.clone();
    manifest.companions.push(SplitCompanionRecord {
        role: SplitCompanionRole::VisionProjector,
        architecture: "clip".into(),
        embedding_length: 5120,
        file: record("mmproj.gguf".into(), b"projector"),
        target_identity_sha256: manifest.text.identity_sha256.clone(),
    });
    assert!(manifest.validate().is_ok());
    manifest.companions[0].target_identity_sha256 = "0".repeat(64);
    assert!(manifest.validate().is_err());
    manifest.companions[0].target_identity_sha256 = manifest.text.identity_sha256.clone();
    manifest.companions[0].embedding_length = 4096;
    assert!(manifest.validate().is_err());
    let mut value = serde_json::to_value(&original).unwrap();
    value["unknown"] = serde_json::json!(true);
    assert!(serde_json::from_value::<SplitBundleManifest>(value).is_err());
    assert!(serde_json::from_str::<SplitCompanionRole>("\"drafter\"").is_err());
}

#[test]
fn metadata_bounds_and_reserved_names_fail_before_resolution() {
    let temp = tempfile::tempdir().unwrap();
    let original = fixture(temp.path(), &uuid::Uuid::new_v4().to_string(), 2);
    let mut manifest = original.clone();
    manifest
        .evidence
        .push(record(SPLIT_MANIFEST_FILE.into(), b"duplicate"));
    assert!(manifest.validate().is_err());
    let mut manifest = original.clone();
    manifest.text.embedding_length = u32::MAX as u64 + 1;
    assert!(manifest.validate().is_err());
    let mut manifest = original;
    // Use a UUID containing letters, independent of randomness.
    manifest.generation = "A0000000-0000-4000-8000-000000000001".into();
    assert!(manifest.validate().is_err());
    assert!(text_set_identity(&[]).is_err());
    assert!(record("a".into(), b"x").validate().is_ok());
    let mut bad = record("a".into(), b"x");
    bad.sha256 = "A".repeat(64);
    assert!(bad.validate().is_err());
    bad.sha256 = "0".repeat(64);
    bad.bytes = u64::MAX;
    assert!(bad.validate().is_err());
}

#[test]
fn portable_manifest_is_movable_and_does_not_rehash_payload_claims() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("before");
    let manifest = fixture(&source, &uuid::Uuid::new_v4().to_string(), 2);
    let target = temp.path().join("after");
    fs::rename(&source, &target).unwrap();
    let target = target.canonicalize().unwrap();
    let path = target.join(SPLIT_MANIFEST_FILE);
    let resolved = resolve_split_bundle(&path).unwrap().unwrap();
    assert_eq!(resolved.manifest(), &manifest);
    assert_eq!(
        resolved.first_shard_path(),
        target.join(&manifest.text.shards[0].name)
    );
    // Same-size corruption remains explicitly unverified-local, not an
    // authenticated cache identity. Discovery must not scan payload bytes.
    let first = target.join(&manifest.text.shards[0].name);
    fs::write(&first, vec![b'x'; manifest.text.shards[0].bytes as usize]).unwrap();
    assert!(resolve_split_bundle(&path).unwrap().is_some());
    fs::write(&first, b"different size").unwrap();
    assert!(resolve_split_bundle(&path).is_err());
}

#[test]
fn member_symlinks_hardlinks_and_directory_substitutions_fail_closed() {
    for hard_link in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let manifest = fixture(temp.path(), &uuid::Uuid::new_v4().to_string(), 2);
        let path = temp.path().join(&manifest.text.shards[1].name);
        let outside = temp.path().join("outside");
        fs::rename(&path, &outside).unwrap();
        if hard_link {
            fs::hard_link(&outside, &path).unwrap();
        } else {
            symlink(&outside, &path).unwrap();
        }
        assert!(resolve_split_bundle(&temp.path().join(SPLIT_MANIFEST_FILE)).is_err());
    }
    let temp = tempfile::tempdir().unwrap();
    let (_, generation) = publish_fixture(temp.path(), "model.hf2q.json", 2);
    let moved = generation.with_extension("moved");
    fs::rename(&generation, &moved).unwrap();
    symlink(&moved, &generation).unwrap();
    assert!(resolve_split_bundle(&temp.path().join("model.hf2q.json")).is_err());
}

#[test]
fn publication_binding_corruption_and_claimed_document_errors_are_not_none() {
    let temp = tempfile::tempdir().unwrap();
    let (_, generation) = publish_fixture(temp.path(), "model.hf2q.json", 2);
    fs::write(generation.join(SPLIT_MANIFEST_FILE), b"{}").unwrap();
    assert!(resolve_split_bundle(&temp.path().join("model.hf2q.json")).is_err());
    fs::write(temp.path().join("bad.hf2q.json"), b"{}").unwrap();
    assert!(resolve_split_bundle(&temp.path().join("bad.hf2q.json")).is_err());
    assert!(resolve_split_bundle(&temp.path().join("missing.hf2q.json")).is_err());
    assert!(resolve_split_bundle(&temp.path().join("missing.gguf"))
        .unwrap()
        .is_none());
}

#[test]
fn descriptor_replacement_retains_one_old_complete_generation_snapshot() {
    let temp = tempfile::tempdir().unwrap();
    let (old_manifest, old_directory) = publish_fixture(temp.path(), "model.hf2q.json", 3);
    let snapshot = resolve_split_bundle(&temp.path().join("model.hf2q.json"))
        .unwrap()
        .unwrap();
    let (new_manifest, new_directory) = publish_fixture(temp.path(), "next.hf2q.json", 2);
    // Move a newly serialized descriptor to the original logical key's store.
    let store = old_directory.parent().unwrap();
    let installed = store.join(&new_manifest.generation);
    fs::rename(&new_directory, &installed).unwrap();
    fs::rename(
        temp.path().join("next.hf2q.json"),
        temp.path().join("model.hf2q.json"),
    )
    .unwrap();
    let current = resolve_split_bundle(&temp.path().join("model.hf2q.json"))
        .unwrap()
        .unwrap();
    assert_eq!(snapshot.manifest(), &old_manifest);
    assert_eq!(current.manifest(), &new_manifest);
    assert_eq!(snapshot.generation_dir(), old_directory);
    assert!(snapshot.first_shard_path().is_file());
    assert!(current.first_shard_path().starts_with(installed));
}

#[test]
fn receipt_accessor_requires_the_manifest_binding_and_private_pruning_is_exact() {
    let temp = tempfile::tempdir().unwrap();
    fixture(temp.path(), &uuid::Uuid::new_v4().to_string(), 2);
    let manifest_path = temp.path().join(SPLIT_MANIFEST_FILE);
    let manifest_bytes = fs::read(&manifest_path).unwrap();
    let receipt_path = temp.path().join(SPLIT_CONVERSION_RECEIPT_FILE);
    fs::write(
        &receipt_path,
        serde_json::to_vec(&serde_json::json!({ "output": {
            "path": "/original/location/manifest.hf2q.json", "size": manifest_bytes.len(),
            "sha256": hex::encode(Sha256::digest(&manifest_bytes))
        }}))
        .unwrap(),
    )
    .unwrap();
    let receipt_path = receipt_path.canonicalize().unwrap();
    assert_eq!(
        resolve_split_bundle(&manifest_path)
            .unwrap()
            .unwrap()
            .conversion_receipt_path(),
        Some(receipt_path.as_path())
    );
    fs::write(
        &receipt_path,
        b"{\"output\":{\"size\":1,\"sha256\":\"wrong\"}}",
    )
    .unwrap();
    assert!(resolve_split_bundle(&manifest_path).is_err());
    assert!(is_private_split_directory(OsStr::new(
        SPLIT_GENERATIONS_DIR
    )));
    assert!(is_private_split_directory(OsStr::new(
        SPLIT_TRANSACTIONS_DIR
    )));
    assert!(!is_private_split_directory(OsStr::new(
        ".hf2q-split-generations-extra"
    )));
    assert!(!is_split_document_path(Path::new(
        "model.hf2q.json.receipt.json"
    )));
}
