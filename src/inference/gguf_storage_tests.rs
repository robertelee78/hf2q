use super::*;

#[path = "../../tests/common/gguf_split.rs"]
mod fixtures;

#[path = "../../tests/common/split_publication.rs"]
mod split_publication;
#[test]
fn split_body_plan_excludes_only_exact_engram_and_accounts_every_body_shard() {
    let directory = tempfile::tempdir().unwrap();
    let paths = fixtures::split_set(directory.path(), "model");
    let gguf = open(&paths[0]).unwrap();
    assert_eq!(gguf.shard_count(), 4);
    assert_eq!(gguf.tensor_count(), 4);
    assert!(gguf.is_tensor_excluded(ENGRAM_TENSOR));
    assert!(!gguf.is_tensor_excluded("per_layer_token_embd.weight.extra"));
    // Native exclusion is sticky; every CPU-only plan has no Engram view.
    let plan = gguf
        .mapped_tensor_storage_plan_with_limits(4096, usize::MAX)
        .unwrap();
    assert_eq!(plan.storage_plan().physical_byte_len(), 8192);
    assert_eq!(plan.storage_plan().excluded_byte_len(), 65_536);
    assert_eq!(plan.excluded_tensors()[0].shard_index(), 1);
    assert_eq!(
        plan.tensor_views()
            .iter()
            .map(|view| view.name())
            .collect::<Vec<_>>(),
        [
            "body.weight",
            "output.weight",
            "per_layer_token_embd.weight.extra"
        ]
    );
    assert_eq!(
        plan.segments()
            .iter()
            .map(|segment| segment.shard_index())
            .collect::<Vec<_>>(),
        [2, 3]
    );
    assert_eq!(
        file_bytes(&gguf).unwrap(),
        paths
            .iter()
            .map(|path| std::fs::metadata(path).unwrap().len())
            .sum::<u64>()
    );
    assert_eq!(
        resident_bytes(&paths[0]).unwrap(),
        body_bytes(&gguf).unwrap()
    );
    assert!(resident_bytes(&paths[0]).unwrap() < 65_536);
}

#[test]
fn single_file_keeps_legacy_names_and_charges_shared_page_prefixes() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("legacy.gguf");
    fixtures::write_file(&path, None, &[("body.weight", 64)]);
    let gguf = open(&path).unwrap();
    let plan = gguf
        .mapped_tensor_storage_plan_with_limits(4096, usize::MAX)
        .unwrap();
    assert_eq!(plan.storage_plan().physical_byte_len(), 4096);
    assert_eq!(plan.storage_plan().excluded_byte_len(), 0);
    assert_eq!(path_model_id(&path).as_deref(), Some("legacy"));
    assert_eq!(model_name("ordinary-00001-of-00004"), "ordinary");
    assert_eq!(model_name("ordinary-1-of-4"), "ordinary-1-of-4");

    let mixed = directory.path().join("mixed.gguf");
    fixtures::write_file(
        &mixed,
        None,
        &[("before", 64), (ENGRAM_TENSOR, 65_536), ("after", 64)],
    );
    let gguf = open(&mixed).unwrap();
    let plan = gguf
        .mapped_tensor_storage_plan_with_limits(4096, usize::MAX)
        .unwrap();
    assert_eq!(
        plan.storage_plan().physical_byte_len(),
        8192,
        "body buffers on either side retain their own shared-page prefixes/tails"
    );
    assert_eq!(plan.storage_plan().excluded_byte_len(), 65_536);
    assert_eq!(plan.tensor_views().len(), 2);
}

#[test]
fn local_split_sets_fail_closed_for_each_malformed_member_contract() {
    for malformed in [
        "non-first",
        "missing",
        "extra",
        "wrong-no",
        "wrong-count",
        "wrong-total",
        "duplicate",
        "total",
        "truncated",
    ] {
        let directory = tempfile::tempdir().unwrap();
        let paths = fixtures::split_set(directory.path(), "model");
        let mut entry = paths[0].clone();
        match malformed {
            "non-first" => entry = paths[1].clone(),
            "missing" => std::fs::remove_file(&paths[2]).unwrap(),
            "extra" => fixtures::write_file(
                &fixtures::member(directory.path(), "model", 5, 4),
                Some((4, 4, 4)),
                &[],
            ),
            "wrong-no" => fixtures::write_file(&paths[2], Some((1, 4, 4)), &[("body.weight", 64)]),
            "wrong-count" => {
                fixtures::write_file(&paths[2], Some((2, 3, 4)), &[("body.weight", 64)])
            }
            "wrong-total" => {
                fixtures::write_file(&paths[2], Some((2, 4, 5)), &[("body.weight", 64)])
            }
            "duplicate" => fixtures::write_file(
                &paths[3],
                Some((3, 4, 4)),
                &[("body.weight", 64), ("other", 32)],
            ),
            "total" => fixtures::write_file(&paths[3], Some((3, 4, 4)), &[("output.weight", 68)]),
            "truncated" => std::fs::OpenOptions::new()
                .write(true)
                .open(&paths[2])
                .unwrap()
                .set_len(16)
                .unwrap(),
            _ => unreachable!(),
        }
        assert!(open(&entry).is_err(), "accepted {malformed}");
        assert!(resident_bytes(&entry).is_err(), "admitted {malformed}");
    }
}

#[test]
fn pinned_unsloth_shard1_metadata_opens_with_synthetic_body_members() {
    let directory = tempfile::tempdir().unwrap();
    let path = fixtures::official_metadata_set(directory.path());
    let gguf = open(&path).unwrap();
    assert_eq!(
        gguf.metadata_string("general.architecture"),
        Some("deepseek41")
    );
    assert_eq!(
        gguf.metadata_u32("deepseek41.context_length"),
        Some(1_048_576)
    );
    assert_eq!(gguf.tensor_info(ENGRAM_TENSOR).unwrap().shard_index, 1);
    assert_eq!(
        plan(&gguf).unwrap().storage_plan().excluded_byte_len(),
        65_536
    );
    assert!(body_bytes(&gguf).unwrap() > 0);
}

#[test]
fn pool_admission_and_retained_ownership_floor_use_body_not_any_file_size() {
    use crate::serve::multi_model::{EngineConfig, HotSwapManager, LoadedPool, ModelLoader};
    use crate::serve::quant_select::QuantType;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    struct Loader(AtomicUsize);
    impl ModelLoader<()> for Loader {
        fn load(&self, _: &Path, _: &EngineConfig) -> Result<()> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn admission_bytes(&self, _: &Path, _: Option<&EngineConfig>) -> Option<u64> {
            Some(1)
        }
        fn retained_bytes(&self, _: &()) -> Option<u64> {
            Some(1)
        }
    }
    let directory = tempfile::tempdir().unwrap();
    let paths = fixtures::split_set(directory.path(), "pooled");
    let body = resident_bytes(&paths[0]).unwrap();
    assert!(std::fs::metadata(&paths[0]).unwrap().len() < body);
    assert!(body < std::fs::metadata(&paths[1]).unwrap().len());
    let loader = Arc::new(Loader(AtomicUsize::new(0)));
    let mut manager = HotSwapManager::new(
        LoadedPool::with_capacity_and_budget(2, body),
        loader.clone(),
    );
    let loaded = manager
        .load_or_get(
            "local",
            QuantType::Q4_K_M,
            &paths[0],
            &EngineConfig::default(),
        )
        .unwrap();
    assert_eq!(
        loaded.bytes_resident, body,
        "retained ownership cannot lower the native body floor"
    );
    assert_eq!(manager.pool_stats().total_resident_bytes, body);
    assert_eq!(loader.0.load(Ordering::SeqCst), 1);

    std::fs::remove_file(&paths[2]).unwrap();
    assert!(manager
        .load_or_get(
            "other",
            QuantType::Q4_K_M,
            &paths[0],
            &EngineConfig::default(),
        )
        .is_err());
    assert_eq!(
        manager.pool_stats().total_resident_bytes,
        body,
        "invalid set cannot evict or publish an owner"
    );
    assert_eq!(
        loader.0.load(Ordering::SeqCst),
        1,
        "invalid set never reaches the loader"
    );
}

#[test]
fn runtime_fingerprints_follow_retained_metadata_and_body_not_replaced_paths() {
    use crate::core::provenance::artifact_identity::fingerprint;
    let directory = tempfile::tempdir().unwrap();
    let paths = fixtures::split_set(directory.path(), "retained");
    let parsed = open(&paths[0]).unwrap();
    let original = fingerprint(&parsed, &paths[0]).unwrap();

    let body_backup = directory.path().join("original-body");
    std::fs::rename(&paths[2], &body_backup).unwrap();
    let mut replacement = std::fs::read(&body_backup).unwrap();
    *replacement.last_mut().unwrap() ^= 1;
    std::fs::write(&paths[2], replacement).unwrap();
    let changed = open(&paths[0]).unwrap();
    assert_ne!(fingerprint(&changed, &paths[0]).unwrap(), original);
    assert_eq!(fingerprint(&parsed, &paths[0]).unwrap(), original);

    let header_backup = directory.path().join("original-metadata");
    std::fs::rename(&paths[0], &header_backup).unwrap();
    let header_len = std::fs::metadata(&header_backup).unwrap().len();
    std::fs::write(&paths[0], vec![0xa5; header_len as usize]).unwrap();
    std::fs::remove_file(body_backup).unwrap();
    std::fs::remove_file(header_backup).unwrap();
    assert_eq!(fingerprint(&parsed, &paths[0]).unwrap(), original);
}

#[test]
fn single_file_runtime_fingerprint_preserves_sha_bytes_without_reopening_its_path() {
    use crate::core::provenance::artifact_identity::fingerprint;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("single.gguf");
    fixtures::write_file(&path, None, &[("body.weight", 64)]);
    let expected = crate::core::sha256::compute_file_sha256(&path).unwrap();
    let parsed =
        mlx_native::gguf::GgufFile::from_file(std::fs::File::open(&path).unwrap()).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(fingerprint(&parsed, &path).unwrap(), expected);
}

#[test]
fn descriptor_and_portable_paths_open_the_actual_complete_excluded_set() {
    for publication in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let document = split_publication::split_document(root.path(), publication,
            |directory| fixtures::split_set(directory, "local-lossless"));
        let native = open(&document).unwrap();
        assert_eq!(native.shard_count(), 4);
        assert!(native.is_tensor_excluded(ENGRAM_TENSOR));
        assert_eq!(plan(&native).unwrap().storage_plan().excluded_byte_len(), 65_536);
        if publication {
            assert_eq!(path_model_id(&document).as_deref(), Some("local-lossless"));
        }
    }
}

/// A GGUF holding only the table, without metadata, as `with_detached_tensor`
/// reads it. The sparse payload's size is what tells two tables apart.
fn table_file(path: &Path, rows: u64) {
    let name = ENGRAM_TENSOR.as_bytes();
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend((name.len() as u64).to_le_bytes());
    bytes.extend(name);
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(256u64.to_le_bytes());
    bytes.extend(rows.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    assert_eq!(
        crate::input::hf_download::gguf_header_len(&bytes).unwrap(),
        bytes.len(),
        "the hosted parser reads a table without metadata"
    );
    bytes.resize(bytes.len().next_multiple_of(32) + rows as usize * 256 * 4, 0);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn detached_table_follows_the_download_order_and_the_selected_revision() {
    let directory = tempfile::tempdir().unwrap();
    let base = directory.path().canonicalize().unwrap();
    let repository = base.join("models--a--b");
    let blob = repository.join("blobs/digest");
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(&blob, b"model").unwrap();
    let revision = |name: &str| repository.join("snapshots").join(name);
    for name in ["aaa", "bbb"] {
        std::fs::create_dir_all(revision(name).join("Q4")).unwrap();
        std::os::unix::fs::symlink(&blob, revision(name).join("Q4/model.gguf")).unwrap();
    }
    let (first, second) = (revision("aaa").join("Q4/model.gguf"), revision("bbb").join("Q4/model.gguf"));

    // Elsewhere, then above, then beside, whatever the sizes.
    for (place, rows) in [("tables/shared-00008-of-00009.gguf", 9), ("table.gguf", 5), ("Q4/table.gguf", 2)] {
        table_file(&revision("aaa").join(place), rows);
        assert_eq!(detached_engram(&first).unwrap(), Some(revision("aaa").join(place)));
    }
    let mut hosted = [("table.gguf", 5), ("tables/shared.gguf", 9), ("Q4/table.gguf", 2), ("Q4/large.gguf", 3)];
    hosted.sort_by_cached_key(|(name, bytes)| table_order("Q4/model.gguf", name, *bytes));
    assert_eq!(
        hosted.map(|(name, _)| name),
        ["Q4/large.gguf", "Q4/table.gguf", "table.gguf", "tables/shared.gguf"]
    );

    // A revision never borrows the table of another one.
    assert_eq!(detached_engram(&second).unwrap(), None);

    // A link from outside names no revision, so two different tables refuse.
    table_file(&revision("bbb").join("table.gguf"), 4);
    let outside = base.join("set/model.gguf");
    std::fs::create_dir_all(outside.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&blob, &outside).unwrap();
    let error = detached_engram(&outside).unwrap_err().to_string();
    assert!(error.contains("different revisions"), "{error}");
    assert_eq!(detached_engram(&second).unwrap(), Some(revision("bbb").join("table.gguf")));

    // A managed set records its revision.
    std::fs::write(outside.with_file_name("binding.json"), br#"{"revision":"bbb","source":{"kind":"hub"}}"#).unwrap();
    assert_eq!(detached_engram(&outside).unwrap(), Some(revision("bbb").join("table.gguf")));
}
