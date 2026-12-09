use super::*;
use crate::core::split_artifact::{
    logical_key, text_set_identity, BundleFileRecord, SplitBundleManifest, SplitBundlePublication,
    SplitCompanionRecord, SplitCompanionRole, SplitTextSetRecord, SPLIT_GENERATIONS_DIR,
    SPLIT_TRANSACTIONS_DIR,
};

pub(crate) const GENERATION_A: &str = "10000000-0000-4000-8000-000000000001";
pub(crate) const GENERATION_B: &str = "10000000-0000-4000-8000-000000000002";

pub(crate) fn write_tiny_gguf(path: &Path) {
    let mut bytes = Vec::from(&b"GGUF"[..]);
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&0_u64.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());
    bytes.extend_from_slice(&17_u64.to_le_bytes());
    bytes.extend_from_slice(b"general.file_type");
    bytes.extend_from_slice(&4_u32.to_le_bytes());
    bytes.extend_from_slice(&15_u32.to_le_bytes());
    bytes.resize(256, 0);
    fs::write(path, bytes).unwrap();
}

pub(crate) fn write_test_receipt(path: &Path, repository: &str) {
    super::tests::write_receipt(path, &super::tests::receipt_for(path, repository));
}

fn file_record(path: &Path) -> BundleFileRecord {
    BundleFileRecord {
        name: path.file_name().unwrap().to_str().unwrap().into(),
        bytes: fs::metadata(path).unwrap().len(),
        sha256: crate::core::sha256::compute_file_sha256(path).unwrap(),
    }
}

pub(crate) fn write_portable_set(
    directory: &Path,
    count: usize,
    paired: bool,
    generation: &str,
) -> PathBuf {
    fs::create_dir_all(directory).unwrap();
    let shards = (1..=count)
        .map(|ordinal| {
            let path = directory.join(format!("model-{ordinal:05}-of-{count:05}.gguf"));
            use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
            let mut writer = GgufWriter::new(std::io::Cursor::new(Vec::new()));
            writer.write_header(0, 4).unwrap();
            for (key, value) in [
                ("general.file_type", MetaValue::U32(15)),
                ("split.no", MetaValue::U16(u16::try_from(ordinal - 1).unwrap())),
                ("split.count", MetaValue::U16(u16::try_from(count).unwrap())),
                ("split.tensors.count", MetaValue::U64(0)),
            ] {
                writer.write_metadata_kv(key, &value).unwrap();
            }
            writer.finalize().unwrap();
            let mut bytes = writer.into_inner().into_inner();
            bytes.resize(256, 0);
            fs::write(&path, bytes).unwrap();
            file_record(&path)
        })
        .collect::<Vec<_>>();
    let identity = text_set_identity(&shards).unwrap();
    let companions = if paired {
        let path = directory.join("mmproj.gguf");
        write_tiny_gguf(&path);
        vec![SplitCompanionRecord {
            role: SplitCompanionRole::VisionProjector,
            architecture: "deepseek41v".into(),
            embedding_length: 5120,
            file: file_record(&path),
            target_identity_sha256: identity.clone(),
        }]
    } else {
        Vec::new()
    };
    let manifest = SplitBundleManifest {
        schema_version: 1,
        kind: "hf2q.split-gguf.manifest".into(),
        generation: generation.into(),
        profile: "raw-mxfp4".into(),
        text: SplitTextSetRecord {
            architecture: "deepseek41".into(),
            embedding_length: 5120,
            identity_sha256: identity,
            shards,
        },
        companions,
        evidence: Vec::new(),
    };
    let path = directory.join(SPLIT_MANIFEST_FILE);
    fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    path
}

pub(crate) fn write_publication(
    root: &Path,
    leaf: &str,
    count: usize,
    paired: bool,
    generation: &str,
) -> PathBuf {
    let directory = root
        .join(SPLIT_GENERATIONS_DIR)
        .join(logical_key(leaf).unwrap())
        .join(generation);
    let manifest = write_portable_set(&directory, count, paired, generation);
    let publication = SplitBundlePublication {
        schema_version: 1,
        kind: "hf2q.split-gguf.publication".into(),
        generation: generation.into(),
        manifest: file_record(&manifest),
        conversion_receipt: None,
    };
    let path = root.join(leaf);
    fs::write(&path, serde_json::to_vec(&publication).unwrap()).unwrap();
    path
}

#[test]
fn publication_discovery_keeps_one_immutable_generation_without_file_authority() {
    let root = tempfile::tempdir().unwrap();
    write_publication(root.path(), "model.hf2q.json", 2, true, GENERATION_A);
    let inventory = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()]);
    let first = inventory.discover(None, None);
    assert_eq!(first.artifacts.len(), 1);
    let old = &first.artifacts[0];
    assert_eq!(old.provenance.as_str(), "unverified-local");
    assert!(!old.selectable);
    assert!(old.quant.is_none());
    assert!(old.sha256.is_none());
    assert_eq!(old.bytes, 512);
    let old_bundle = old.split_bundle.as_ref().unwrap();
    assert_eq!(old_bundle.first_shard_path(), old.path);
    assert_eq!(
        old_bundle.projector_path(),
        Some(old.path.parent().unwrap().join("mmproj.gguf").as_path())
    );

    write_publication(root.path(), "model.hf2q.json", 3, false, GENERATION_B);
    let changed = inventory.discover(None, None);
    assert_eq!(changed.artifacts.len(), 1);
    let new = &changed.artifacts[0];
    assert_ne!(new.path, old.path);
    assert_eq!(new.bytes, 768);
    assert!(new
        .split_bundle
        .as_ref()
        .unwrap()
        .projector_path()
        .is_none());
    assert_eq!(old_bundle.manifest().generation, GENERATION_A);
    assert!(old.path.is_file());
    assert!(inventory
        .discover(Some("owner/model"), None)
        .artifacts
        .is_empty());
}

#[test]
fn portable_discovery_ignores_stale_members_and_does_not_hash_weights() {
    let root = tempfile::tempdir().unwrap();
    let manifest_path = write_portable_set(root.path(), 2, true, GENERATION_A);
    let inventory = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()]);
    let initial = inventory.discover(None, None);
    assert_eq!(initial.artifacts.len(), 1);
    let first = initial.artifacts[0].path.clone();
    let mut bytes = fs::read(&first).unwrap();
    bytes[255] ^= 1;
    fs::write(&first, bytes).unwrap();
    let changed = inventory.discover(None, None);
    assert_eq!(changed.artifacts.len(), 1);
    assert!(changed.artifacts[0].sha256.is_none());
    assert!(!changed.artifacts[0].selectable);

    write_portable_set(root.path(), 3, false, GENERATION_B);
    let next = inventory.discover(None, None);
    assert_eq!(next.artifacts.len(), 1);
    assert_eq!(
        next.artifacts[0]
            .split_bundle
            .as_ref()
            .unwrap()
            .manifest_path(),
        manifest_path.canonicalize().unwrap()
    );
    assert!(next.artifacts[0]
        .path
        .ends_with("model-00001-of-00003.gguf"));
    assert!(next.artifacts[0]
        .split_bundle
        .as_ref()
        .unwrap()
        .projector_path()
        .is_none());
}

#[test]
fn raw_cache_scanner_prunes_private_sets_and_lists_one_public_or_portable_set() {
    let root = tempfile::tempdir().unwrap();
    for reserved in [SPLIT_GENERATIONS_DIR, SPLIT_TRANSACTIONS_DIR] {
        write_portable_set(
            &root.path().join(reserved).join("staged"),
            2,
            true,
            GENERATION_A,
        );
    }
    assert!(
        crate::serve::api::handlers::scan_cache_dir(Some(root.path()))
            .unwrap()
            .is_empty()
    );
    write_publication(root.path(), "published.hf2q.json", 2, true, GENERATION_A);
    let public = crate::serve::api::handlers::scan_cache_dir(Some(root.path())).unwrap();
    assert_eq!(public.len(), 1);
    assert_eq!(public[0].id, "published");
    assert_eq!(public[0].provenance, Some("unverified-local"));
    write_publication(root.path(), "published.hf2q.json", 3, false, GENERATION_B);
    assert_eq!(
        crate::serve::api::handlers::scan_cache_dir(Some(root.path()))
            .unwrap()
            .len(),
        1
    );

    let portable = tempfile::tempdir().unwrap();
    write_portable_set(portable.path(), 2, true, GENERATION_A);
    assert_eq!(
        crate::serve::api::handlers::scan_cache_dir(Some(portable.path()))
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn raw_cache_rejects_partial_portable_sets_without_hiding_unrelated_models() {
    let root = tempfile::tempdir().unwrap();
    let manifest = write_portable_set(root.path(), 2, true, GENERATION_A);
    let unrelated = root.path().join("legacy.gguf");
    write_tiny_gguf(&unrelated);
    let original = fs::read(&manifest).unwrap();
    let mut document: serde_json::Value = serde_json::from_slice(&original).unwrap();
    document["text"]["shards"][0]["name"] = "../legacy.gguf".into();
    fs::write(&manifest, serde_json::to_vec(&document).unwrap()).unwrap();
    let only_legacy = || {
        let listed = crate::serve::api::handlers::scan_cache_dir(Some(root.path())).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "legacy");
    };
    only_legacy();
    fs::write(&manifest, b"{").unwrap();
    only_legacy();
    fs::remove_file(&manifest).unwrap();
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join(SPLIT_MANIFEST_FILE);
    fs::write(&target, &original).unwrap();
    std::os::unix::fs::symlink(&target, &manifest).unwrap();
    only_legacy();
    fs::remove_file(&manifest).unwrap();
    fs::write(&manifest, &original).unwrap();
    let second = root.path().join("model-00002-of-00002.gguf");
    fs::remove_file(&second).unwrap();
    std::os::unix::fs::symlink(&unrelated, &second).unwrap();
    only_legacy();
}

#[test]
fn unverified_split_catalog_never_issues_a_file_activation_token() {
    let root = tempfile::tempdir().unwrap();
    write_portable_set(root.path(), 2, true, GENERATION_A);
    let inventory = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()]);
    let view = crate::serve::api::artifact_catalog::ArtifactCatalogCoordinator::default()
        .register_local(inventory.discover(None, None))
        .unwrap();
    assert_eq!(view.candidates.len(), 1);
    assert_eq!(view.candidates[0].origin, "unverified-local");
    assert!(!view.candidates[0].selectable);
    assert!(view.candidates[0].candidate_id.is_none());
}

#[test]
fn portable_manifest_governs_members_beyond_directory_enumeration_limits() {
    let root = tempfile::tempdir().unwrap();
    for ordinal in 0..MAX_DIRECTORY_ENTRIES {
        fs::write(root.path().join(format!("noise-{ordinal:05}")), []).unwrap();
    }
    write_portable_set(root.path(), 2, true, GENERATION_A);
    let catalog =
        LocalArtifactInventory::for_test(vec![root.path().to_path_buf()]).discover(None, None);
    assert_eq!(catalog.artifacts.len(), 1);
    assert_eq!(catalog.artifacts[0].filename, SPLIT_MANIFEST_FILE);
    assert!(catalog.artifacts[0].sha256.is_none());
}

#[test]
fn overlapping_roots_keep_one_split_artifact_after_shard_count_changes() {
    let root = tempfile::tempdir().unwrap();
    let nested = root.path().join("nested");
    fs::create_dir(&nested).unwrap();
    let inventory = LocalArtifactInventory::for_test(vec![
        root.path().to_path_buf(),
        nested.clone(),
        root.path().to_path_buf(),
    ]);
    write_publication(&nested, "model.hf2q.json", 2, true, GENERATION_A);
    assert_eq!(inventory.discover(None, None).artifacts.len(), 1);
    write_publication(&nested, "model.hf2q.json", 3, false, GENERATION_B);
    let catalog = inventory.discover(None, None);
    assert_eq!(catalog.artifacts.len(), 1);
    assert!(catalog.artifacts[0]
        .path
        .ends_with("model-00001-of-00003.gguf"));
    assert!(catalog.artifacts[0]
        .split_bundle
        .as_ref()
        .unwrap()
        .projector_path()
        .is_none());
}

#[test]
fn local_catalog_governs_dspark_without_misclassifying_it_as_a_projector() {
    for paired in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().canonicalize().unwrap();
        let document = write_portable_set(&directory, 2, paired, GENERATION_A);
        let mut manifest: SplitBundleManifest =
            serde_json::from_slice(&fs::read(&document).unwrap()).unwrap();
        let drafter = directory.join("dspark.gguf");
        use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
        let mut writer = GgufWriter::new(std::io::Cursor::new(Vec::new()));
        writer.write_header(0, 2).unwrap();
        writer
            .write_metadata_kv("general.architecture", &MetaValue::String("dflash".into()))
            .unwrap();
        writer
            .write_metadata_kv("dflash.embedding_length", &MetaValue::U32(5120))
            .unwrap();
        writer.finalize().unwrap();
        let mut bytes = writer.into_inner().into_inner();
        bytes.resize(256, 0);
        fs::write(&drafter, bytes).unwrap();
        manifest.companions.insert(
            0,
            SplitCompanionRecord {
                role: SplitCompanionRole::DsparkDrafter,
                architecture: "dflash".into(),
                embedding_length: 5120,
                file: file_record(&drafter),
                target_identity_sha256: manifest.text.identity_sha256.clone(),
            },
        );
        fs::write(&document, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let governed = split_directory_artifacts(&directory);
        assert!(governed.governs(&drafter));
        let catalog = LocalArtifactInventory::for_test(vec![directory.clone()]).discover(None, None);
        let [artifact] = catalog.artifacts.as_slice() else {
            panic!("companions must not become standalone model choices");
        };
        let bundle = artifact.split_bundle.as_ref().unwrap();
        assert_eq!(
            bundle.projector_path(),
            paired.then(|| directory.join("mmproj.gguf")).as_deref()
        );
        assert!(!artifact.selectable);
        assert!(artifact.sha256.is_none());
    }
}
