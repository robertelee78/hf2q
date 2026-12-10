use super::*;

use crate::convert::receipt::{
    ConversionReceipt, ConverterReceipt, ExcludedDsparkReceipt, OutputReceipt,
    PeakChunkBoundReceipt, RemoteSourceReceipt, SourceReceipt, CONVERSION_RECEIPT_SCHEMA_VERSION,
};
use crate::core::sha256::compute_file_sha256;
use crate::serve::cache::{CacheManifest, ModelEntry, QuantEntry};
use std::collections::BTreeMap;
use std::io::Write;

fn write_quant_gguf(path: &Path, file_type: u32) {
    let key = b"general.file_type";
    let mut gguf = Vec::new();
    gguf.extend_from_slice(b"GGUF");
    gguf.extend_from_slice(&3_u32.to_le_bytes());
    gguf.extend_from_slice(&0_u64.to_le_bytes());
    gguf.extend_from_slice(&1_u64.to_le_bytes());
    gguf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    gguf.extend_from_slice(key);
    gguf.extend_from_slice(&4_u32.to_le_bytes());
    gguf.extend_from_slice(&file_type.to_le_bytes());
    gguf.resize(256, 0);
    fs::write(path, gguf).unwrap();
}

fn write_q4_k_m_gguf(path: &Path) {
    write_quant_gguf(path, 15);
}

pub(super) fn receipt_for(artifact: &Path, repository: &str) -> ConversionReceipt {
    ConversionReceipt {
        schema_version: CONVERSION_RECEIPT_SCHEMA_VERSION,
        source: SourceReceipt::Remote(RemoteSourceReceipt {
            original_reference: repository.into(),
            repository_id: repository.into(),
            repository_type: "model".into(),
            canonical_url: format!("https://huggingface.co/{repository}"),
            revision: "a".repeat(40),
            filename: None,
            bundle_sha256: "b".repeat(64),
            files: Vec::new(),
        }),
        converter: ConverterReceipt {
            package: "hf2q".into(),
            version: "0.1.7".into(),
            git_commit: "c".repeat(40),
        },
        quant_selector: "q4_k_m".into(),
        output: OutputReceipt {
            path: artifact.display().to_string(),
            size: fs::metadata(artifact).unwrap().len(),
            sha256: compute_file_sha256(artifact).unwrap(),
        },
        excluded_dspark: ExcludedDsparkReceipt {
            tensor_count: 0,
            status: "none_detected".into(),
        },
        excluded_vision: ExcludedDsparkReceipt { tensor_count: 0, status: "none_detected".into() },
        peak_chunk_bound: PeakChunkBoundReceipt::default(),
        imatrix: None,
    }
}

pub(super) fn write_receipt(artifact: &Path, receipt: &ConversionReceipt) {
    fs::write(
        crate::convert::receipt::receipt_path(artifact),
        serde_json::to_vec(receipt).unwrap(),
    )
    .unwrap();
}

#[test]
fn schema_v3_receipt_discovers_nested_local_gguf_for_exact_repository() {
    let root = tempfile::tempdir().unwrap();
    let nested = root.path().join("qwen3.8");
    fs::create_dir(&nested).unwrap();
    let artifact = nested.join("model-q4_k_m.gguf");
    write_q4_k_m_gguf(&artifact);
    write_receipt(&artifact, &receipt_for(&artifact, "owner/model"));

    let catalog = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()])
        .discover(Some("owner/model"), None);

    assert_eq!(catalog.artifacts.len(), 1);
    let found = &catalog.artifacts[0];
    assert_eq!(found.repository, "owner/model");
    assert_eq!(found.path, artifact.canonicalize().unwrap());
    assert_eq!(found.filename, "model-q4_k_m.gguf");
    assert_eq!(found.quant, Some(QuantType::Q4_K_M));
    assert!(found.selectable);
    assert_eq!(found.provenance, LocalArtifactProvenance::ConversionReceipt);
}

#[test]
fn qwen38_q5_k_m_receipt_is_selectable_with_exact_header_identity() {
    let root = tempfile::tempdir().unwrap();
    let artifact = root.path().join("model-q5_k_m.gguf");
    write_quant_gguf(&artifact, 17);
    let mut receipt = receipt_for(&artifact, "owner/model");
    receipt.quant_selector = "q5_k_m".into();
    write_receipt(&artifact, &receipt);

    let catalog = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()])
        .discover(Some("owner/model"), None);
    assert_eq!(catalog.artifacts.len(), 1);
    assert_eq!(catalog.artifacts[0].quant, Some(QuantType::Q5_K_M));
    assert!(catalog.artifacts[0].selectable);
}

#[test]
fn stale_size_wrong_repo_and_symlinks_never_become_candidates() {
    let root = tempfile::tempdir().unwrap();
    let wrong_repo = root.path().join("wrong.gguf");
    write_q4_k_m_gguf(&wrong_repo);
    write_receipt(&wrong_repo, &receipt_for(&wrong_repo, "other/model"));
    let stale = root.path().join("stale.gguf");
    write_q4_k_m_gguf(&stale);
    write_receipt(&stale, &receipt_for(&stale, "owner/model"));
    fs::OpenOptions::new()
        .append(true)
        .open(&stale)
        .unwrap()
        .write_all(b"changed")
        .unwrap();
    #[cfg(unix)]
    {
        let linked = root.path().join("linked.gguf");
        std::os::unix::fs::symlink(&stale, &linked).unwrap();
        write_receipt(&linked, &receipt_for(&stale, "owner/model"));
    }

    let catalog = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()])
        .discover(Some("owner/model"), None);

    assert!(catalog.artifacts.is_empty());
}

#[test]
fn recorded_output_path_is_never_dereferenced() {
    let root = tempfile::tempdir().unwrap();
    let artifact = root.path().join("model.gguf");
    write_q4_k_m_gguf(&artifact);
    let mut receipt = receipt_for(&artifact, "owner/model");
    receipt.output.path = "/private/old/location/../../secret.gguf".into();
    write_receipt(&artifact, &receipt);

    let catalog = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()])
        .discover(Some("owner/model"), None);
    assert_eq!(catalog.artifacts.len(), 1);
    assert_eq!(catalog.artifacts[0].path, artifact.canonicalize().unwrap());
}

#[test]
fn unsupported_receipt_quant_is_visible_but_not_selectable() {
    let root = tempfile::tempdir().unwrap();
    let artifact = root.path().join("model-bf16.gguf");
    write_q4_k_m_gguf(&artifact);
    let mut receipt = receipt_for(&artifact, "owner/model");
    receipt.quant_selector = "bf16".into();
    write_receipt(&artifact, &receipt);

    let catalog = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()])
        .discover(Some("owner/model"), None);
    assert_eq!(catalog.artifacts.len(), 1);
    assert!(!catalog.artifacts[0].selectable);
    assert_eq!(catalog.artifacts[0].quant_hint, "BF16");
    assert!(catalog.artifacts[0]
        .unavailable_reason
        .as_deref()
        .unwrap()
        .contains("mlx-native"));
}

#[test]
fn managed_cache_path_must_equal_canonical_layout() {
    let root = tempfile::tempdir().unwrap();
    let outside = tempfile::NamedTempFile::new().unwrap();
    write_q4_k_m_gguf(outside.path());
    let entry = ModelEntry {
        repo_id: "owner/model".into(),
        revision: "a".repeat(40),
        source: None,
        quantizations: BTreeMap::from([(
            "Q4_K_M".into(),
            QuantEntry {
                quant_type: "Q4_K_M".into(),
                gguf_path: outside.path().to_path_buf(),
                mmproj_path: None,
                bytes: fs::metadata(outside.path()).unwrap().len(),
                sha256: compute_file_sha256(outside.path()).unwrap(),
                quantized_at_secs: 1,
                last_used_at_secs: 0,
                quantized_by_version: "0.1.7".into(),
            },
        )]),
        last_accessed_secs: 1,
        source_shards: Vec::new(),
    };
    let manifest = CacheManifest {
        schema_version: crate::serve::cache::MANIFEST_SCHEMA_VERSION,
        models: BTreeMap::from([("owner/model".into(), entry)]),
    };

    let catalog = LocalArtifactInventory::default()
        .discover(Some("owner/model"), Some((root.path(), &manifest)));
    assert!(catalog.artifacts.is_empty());
    assert!(catalog
        .warnings
        .iter()
        .any(|warning| warning.contains("canonical layout")));
}

#[test]
fn verifier_rejects_post_catalog_digest_and_quant_changes() {
    let root = tempfile::tempdir().unwrap();
    let artifact = root.path().join("model.gguf");
    write_q4_k_m_gguf(&artifact);
    let sha = compute_file_sha256(&artifact).unwrap();
    let bytes = fs::metadata(&artifact).unwrap().len();
    verify_local_artifact(LocalVerificationRequest {
        root: root.path(),
        artifact: &artifact,
        bytes,
        sha256: &sha,
        quant: QuantType::Q4_K_M,
    })
    .unwrap();

    fs::OpenOptions::new()
        .write(true)
        .open(&artifact)
        .unwrap()
        .write_all(b"NOPE")
        .unwrap();
    let error = verify_local_artifact(LocalVerificationRequest {
        root: root.path(),
        artifact: &artifact,
        bytes,
        sha256: &sha,
        quant: QuantType::Q4_K_M,
    })
    .unwrap_err();
    assert!(error.to_string().contains("SHA-256"));
}

#[test]
fn inventory_observes_a_conventional_root_created_after_server_start() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("models");
    let inventory = LocalArtifactInventory::for_test(vec![root.clone()]);
    fs::create_dir(&root).unwrap();
    let artifact = root.join("late.gguf");
    write_q4_k_m_gguf(&artifact);
    write_receipt(&artifact, &receipt_for(&artifact, "owner/model"));

    assert_eq!(
        inventory
            .discover(Some("owner/model"), None)
            .artifacts
            .len(),
        1
    );
}

#[test]
fn inventory_bounds_reject_oversized_receipts_deep_paths_and_excess_roots() {
    let root = tempfile::tempdir().unwrap();

    let oversized = root.path().join("oversized.gguf");
    write_q4_k_m_gguf(&oversized);
    fs::OpenOptions::new()
        .create(true)
        .write(true)
        .open(crate::convert::receipt::receipt_path(&oversized))
        .unwrap()
        .set_len(MAX_RECEIPT_BYTES + 1)
        .unwrap();

    let mut too_deep = root.path().to_path_buf();
    for depth in 0..=MAX_SCAN_DEPTH {
        too_deep.push(format!("depth-{depth}"));
        fs::create_dir(&too_deep).unwrap();
    }
    let deep_artifact = too_deep.join("deep.gguf");
    write_q4_k_m_gguf(&deep_artifact);
    write_receipt(&deep_artifact, &receipt_for(&deep_artifact, "owner/model"));

    let catalog = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()])
        .discover(Some("owner/model"), None);
    assert!(catalog.artifacts.is_empty());
    assert!(catalog
        .warnings
        .iter()
        .any(|warning| warning.contains("oversized")));

    let excess = vec![PathBuf::from("unused"); MAX_ROOTS];
    assert!(LocalArtifactInventory::for_serve(&excess).is_err());
}

#[test]
fn malformed_receipt_authorities_fail_closed() {
    let root = tempfile::tempdir().unwrap();
    let cases = ["schema", "converter", "revision", "digest", "quant"];
    for case in cases {
        let artifact = root.path().join(format!("{case}.gguf"));
        write_q4_k_m_gguf(&artifact);
        let mut receipt = receipt_for(&artifact, "owner/model");
        match case {
            "schema" => receipt.schema_version += 1,
            "converter" => receipt.converter.package = "not-hf2q".into(),
            "revision" => {
                let SourceReceipt::Remote(source) = &mut receipt.source else { unreachable!() };
                source.revision = "mutable-main".into();
            }
            "digest" => receipt.output.sha256 = "not-a-digest".into(),
            "quant" => receipt.quant_selector = "../../Q4_K_M\u{1b}".into(),
            _ => unreachable!(),
        }
        write_receipt(&artifact, &receipt);
    }

    let catalog = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()])
        .discover(Some("owner/model"), None);
    assert!(catalog.artifacts.is_empty());
}

#[test]
fn canonical_managed_cache_artifact_is_selectable() {
    let root = tempfile::tempdir().unwrap();
    let artifact = cache_model_path(root.path(), "owner/model", QuantType::Q4_K_M).unwrap();
    fs::create_dir_all(artifact.parent().unwrap()).unwrap();
    write_q4_k_m_gguf(&artifact);
    let entry = ModelEntry {
        repo_id: "owner/model".into(),
        revision: "a".repeat(40),
        source: None,
        quantizations: BTreeMap::from([(
            "Q4_K_M".into(),
            QuantEntry {
                quant_type: "Q4_K_M".into(),
                gguf_path: artifact.clone(),
                mmproj_path: None,
                bytes: fs::metadata(&artifact).unwrap().len(),
                sha256: compute_file_sha256(&artifact).unwrap(),
                quantized_at_secs: 1,
                last_used_at_secs: 0,
                quantized_by_version: "0.1.7".into(),
            },
        )]),
        last_accessed_secs: 1,
        source_shards: Vec::new(),
    };
    let manifest = CacheManifest {
        schema_version: crate::serve::cache::MANIFEST_SCHEMA_VERSION,
        models: BTreeMap::from([("owner/model".into(), entry)]),
    };

    let catalog = LocalArtifactInventory::default()
        .discover(Some("owner/model"), Some((root.path(), &manifest)));
    assert_eq!(catalog.artifacts.len(), 1);
    assert_eq!(
        catalog.artifacts[0].provenance,
        LocalArtifactProvenance::ManagedCache
    );
    assert!(catalog.artifacts[0].selectable);

    let legacy_root = tempfile::tempdir().unwrap();
    let legacy = crate::serve::cache::legacy_cache_model_path(
        legacy_root.path(),
        "owner/model",
        QuantType::Q4_K_M,
    );
    fs::create_dir_all(legacy.parent().unwrap()).unwrap();
    write_q4_k_m_gguf(&legacy);
    let mut legacy_manifest = manifest.clone();
    let legacy_entry = legacy_manifest
        .models
        .get_mut("owner/model")
        .unwrap()
        .quantizations
        .get_mut("Q4_K_M")
        .unwrap();
    legacy_entry.gguf_path = legacy.clone();
    legacy_entry.bytes = fs::metadata(&legacy).unwrap().len();
    legacy_entry.sha256 = compute_file_sha256(&legacy).unwrap();
    fs::write(
        legacy.parent().unwrap().join("manifest.json"),
        serde_json::to_vec_pretty(legacy_entry).unwrap(),
    )
    .unwrap();
    let legacy_model = legacy_manifest.models.get("owner/model").unwrap();
    fs::write(
        legacy
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("repo_meta.json"),
        serde_json::to_vec_pretty(legacy_model).unwrap(),
    )
    .unwrap();
    let catalog = LocalArtifactInventory::default().discover(
        Some("owner/model"),
        Some((legacy_root.path(), &legacy_manifest)),
    );
    assert_eq!(
        catalog.artifacts.len(),
        1,
        "manifest-bound legacy cache bytes remain discoverable"
    );
}

#[test]
fn private_split_subtrees_do_not_leak_receipts_or_hide_nested_legacy_artifacts() {
    use crate::core::split_artifact::{SPLIT_GENERATIONS_DIR, SPLIT_TRANSACTIONS_DIR};
    let root = tempfile::tempdir().unwrap();
    for directory in [SPLIT_GENERATIONS_DIR, SPLIT_TRANSACTIONS_DIR, ".hf2q-split-generations-legacy"] {
        let stage = root.path().join(directory).join("nested");
        fs::create_dir_all(&stage).unwrap();
        let artifact = stage.join("valid.gguf");
        write_q4_k_m_gguf(&artifact);
        write_receipt(&artifact, &receipt_for(&artifact, "owner/model"));
    }
    let catalog = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()])
        .discover(Some("owner/model"), None);
    assert_eq!(catalog.artifacts.len(), 1);
    assert!(catalog.artifacts[0].path.starts_with(root.path().join(".hf2q-split-generations-legacy").canonicalize().unwrap()));
}

#[test]
fn portable_manifest_governs_member_receipts_and_uses_only_its_bound_source_metadata() {
    use super::split_tests::{write_portable_set, GENERATION_A};
    let root = tempfile::tempdir().unwrap();
    let manifest = write_portable_set(root.path(), 2, true, GENERATION_A);
    for name in ["model-00001-of-00002.gguf", "model-00002-of-00002.gguf", "mmproj.gguf"] {
        let path = root.path().join(name);
        write_receipt(&path, &receipt_for(&path, "other/model"));
    }
    let mut receipt = receipt_for(&manifest, "owner/model");
    receipt.output.path = "/not/a/source/of/authority".into();
    write_receipt(&manifest, &receipt);
    let inventory = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()]);
    let catalog = inventory.discover(Some("owner/model"), None);
    assert_eq!(catalog.artifacts.len(), 1);
    assert_eq!(catalog.artifacts[0].repository, "owner/model");
    assert_eq!(catalog.artifacts[0].revision, receipt.source.as_remote().unwrap().revision);
    assert!(catalog.artifacts[0].sha256.is_none());
    assert!(!catalog.artifacts[0].selectable);
    assert!(inventory.discover(Some("other/model"), None).artifacts.is_empty());
    assert_eq!(inventory.discover(None, None).artifacts.len(), 1);

    receipt.output.sha256 = "f".repeat(64);
    write_receipt(&manifest, &receipt);
    assert!(inventory.discover(None, None).artifacts.is_empty());
    let legacy = root.path().join("legacy.gguf");
    write_q4_k_m_gguf(&legacy);
    write_receipt(&legacy, &receipt_for(&legacy, "owner/model"));
    let only_legacy = inventory.discover(None, None);
    assert_eq!(only_legacy.artifacts.len(), 1);
    assert_eq!(only_legacy.artifacts[0].path, legacy.canonicalize().unwrap());
}

#[test]
fn malformed_portable_documents_never_reclassify_partials_as_receipt_candidates() {
    use super::split_tests::{write_portable_set, GENERATION_A};
    let root = tempfile::tempdir().unwrap();
    let manifest = write_portable_set(root.path(), 2, true, GENERATION_A);
    for name in ["model-00001-of-00002.gguf", "model-00002-of-00002.gguf", "mmproj.gguf", "legacy.gguf"] {
        let path = root.path().join(name);
        write_q4_k_m_gguf(&path);
        write_receipt(&path, &receipt_for(&path, "owner/model"));
    }
    let original = fs::read(&manifest).unwrap();
    let mut traversal: serde_json::Value = serde_json::from_slice(&original).unwrap();
    traversal["text"]["shards"][0]["name"] = "../legacy.gguf".into();
    let inventory = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()]);
    for bytes in [b"{".to_vec(), serde_json::to_vec(&traversal).unwrap()] {
        fs::write(&manifest, bytes).unwrap();
        let catalog = inventory.discover(None, None);
        assert_eq!(catalog.artifacts.len(), 1);
        assert_eq!(catalog.artifacts[0].filename, "legacy.gguf");
    }
    fs::remove_file(&manifest).unwrap();
    let outside = tempfile::NamedTempFile::new().unwrap();
    fs::write(outside.path(), original).unwrap();
    std::os::unix::fs::symlink(outside.path(), &manifest).unwrap();
    let catalog = inventory.discover(None, None);
    assert_eq!(catalog.artifacts.len(), 1);
    assert_eq!(catalog.artifacts[0].filename, "legacy.gguf");
}

#[test]
fn local_snapshot_receipts_do_not_authorize_hub_artifact_selection() {
    let source = tempfile::tempdir().unwrap();
    fs::write(source.path().join("config.json"), b"{}").unwrap();
    fs::write(source.path().join("model.safetensors"), b"weights").unwrap();
    let root = tempfile::tempdir().unwrap();
    let artifact = root.path().join("model-q4_k_m.gguf");
    write_q4_k_m_gguf(&artifact);
    let mut receipt = receipt_for(&artifact, "owner/model");
    receipt.source = SourceReceipt::from_local_directory(source.path()).unwrap();
    assert!(validate_receipt_identity(&receipt).is_err());
    write_receipt(&artifact, &receipt);
    let sidecar = crate::convert::receipt::receipt_path(&artifact);
    assert!(inspect_receipt(root.path(), &sidecar, None).unwrap().is_none());
    assert!(inspect_receipt(root.path(), &sidecar, Some("owner/model")).unwrap().is_none());

    let mut mixed = serde_json::to_value(receipt).unwrap();
    mixed["source"]["repository_id"] = serde_json::json!("owner/model");
    fs::write(&sidecar, serde_json::to_vec(&mixed).unwrap()).unwrap();
    assert!(inspect_receipt(root.path(), &sidecar, Some("owner/model")).is_err());
}

#[test]
fn calibrated_local_split_receipts_remain_visible_without_hub_or_selection_authority() {
    use super::split_tests::{write_portable_set, write_publication, GENERATION_A};
    use crate::core::split_artifact::{BundleFileRecord, SplitBundlePublication};

    let source = tempfile::tempdir().unwrap();
    fs::write(source.path().join("config.json"), b"{}").unwrap();
    fs::write(source.path().join("model.safetensors"), b"weights").unwrap();
    let local_source = SourceReceipt::from_local_directory(source.path()).unwrap();
    for published in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let document = if published {
            write_publication(root.path(), "local.hf2q.json", 2, true, GENERATION_A)
        } else {
            write_portable_set(root.path(), 2, true, GENERATION_A)
        };
        let bundle = resolve_split_bundle(&document).unwrap().unwrap();
        let manifest = bundle.manifest_path();
        let mut receipt = receipt_for(manifest, "owner/model");
        receipt.source = local_source.clone();
        receipt.imatrix = Some(serde_json::from_value(serde_json::json!({
            "sha256": "e".repeat(64), "bytes": 123,
            "origin_url": "fixture://local-calibration", "datasets": ["fixture"],
            "reference_lock_sha256": "f".repeat(64)
        })).unwrap());
        write_receipt(manifest, &receipt);
        if published {
            let receipt_path = crate::convert::receipt::receipt_path(manifest);
            let mut publication: SplitBundlePublication =
                serde_json::from_slice(&fs::read(&document).unwrap()).unwrap();
            publication.conversion_receipt = Some(BundleFileRecord {
                name: receipt_path.file_name().unwrap().to_str().unwrap().into(),
                bytes: fs::metadata(&receipt_path).unwrap().len(),
                sha256: compute_file_sha256(&receipt_path).unwrap(),
            });
            fs::write(&document, serde_json::to_vec(&publication).unwrap()).unwrap();
        }

        let inventory = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()]);
        let catalog = inventory.discover(None, None);
        assert_eq!(catalog.artifacts.len(), 1, "published={published}");
        let artifact = &catalog.artifacts[0];
        assert_eq!(artifact.path, bundle.first_shard_path());
        assert_eq!(artifact.repository, "?");
        assert_eq!(artifact.revision, "?");
        assert_eq!(artifact.provenance, LocalArtifactProvenance::UnverifiedSplit);
        assert!(!artifact.selectable);
        assert!(artifact.quant.is_none());
        assert!(artifact.sha256.is_none());
        assert!(artifact.unavailable_reason.as_deref().unwrap().contains("Unverified"));
        assert!(inventory.discover(Some("owner/model"), None).artifacts.is_empty());
        assert!(inventory.discover(Some("?"), None).artifacts.is_empty());
        assert!(validate_receipt_identity(&receipt).is_err());
    }
}

#[test]
fn local_and_remote_split_receipts_keep_converter_and_manifest_binding_checks() {
    use super::split_tests::{write_portable_set, GENERATION_A};

    let source = tempfile::tempdir().unwrap();
    fs::write(source.path().join("config.json"), b"{}").unwrap();
    fs::write(source.path().join("model.safetensors"), b"weights").unwrap();
    let local_source = SourceReceipt::from_local_directory(source.path()).unwrap();
    for local in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let manifest = write_portable_set(root.path(), 2, true, GENERATION_A);
        let inventory = LocalArtifactInventory::for_test(vec![root.path().to_path_buf()]);
        for case in ["schema", "converter", "commit", "digest", "size", "manifest"] {
            let mut receipt = receipt_for(&manifest, "owner/model");
            if local {
                receipt.source = local_source.clone();
            }
            match case {
                "schema" => receipt.schema_version += 1,
                "converter" => receipt.converter.package = "not-hf2q".into(),
                "commit" => receipt.converter.git_commit = "unknown".into(),
                "digest" => receipt.output.sha256 = "not-a-digest".into(),
                "size" => receipt.output.size += 1,
                "manifest" => receipt.output.sha256 = "f".repeat(64),
                _ => unreachable!(),
            }
            write_receipt(&manifest, &receipt);
            assert!(inventory.discover(None, None).artifacts.is_empty(), "local={local}, {case}");
        }
    }
}
