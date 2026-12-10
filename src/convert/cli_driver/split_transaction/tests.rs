use std::fs;
use std::os::unix::fs::symlink;
use std::sync::{Arc, Barrier};

use super::*;
use crate::convert::receipt::{
    ConverterReceipt, ExcludedDsparkReceipt, OutputReceipt, PeakChunkBoundReceipt, RemoteSourceReceipt, SourceReceipt,
};
use crate::core::split_artifact::{text_set_identity, SplitTextSetRecord, MANIFEST_KIND};

fn prepare(
    workspace: &GenerationWorkspace,
    count: usize,
) -> (PreparedBundleManifest, Vec<SealedBundleMember>) {
    let mut members = Vec::new();
    for ordinal in 1..=count {
        let name = format!("model-{ordinal:05}-of-{count:05}.gguf");
        fs::write(
            workspace.staged_path(&name).unwrap(),
            format!("tiny sealed member {ordinal}"),
        )
        .unwrap();
        members.push(workspace.seal_member(&name).unwrap());
    }
    let shards: Vec<_> = members
        .iter()
        .map(|member| member.record().clone())
        .collect();
    let manifest = SplitBundleManifest {
        schema_version: 1,
        kind: MANIFEST_KIND.into(),
        generation: workspace.transaction_id().into(),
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
    (workspace.prepare_manifest(manifest).unwrap(), members)
}

fn publish(output: &Path, count: usize) -> PublishedSplitBundle {
    let workspace = GenerationWorkspace::create(output).unwrap();
    let (manifest, members) = prepare(&workspace, count);
    workspace.publish(manifest, members, None, false).unwrap()
}

#[test]
fn every_durable_boundary_recovers_old_or_new_complete_set_and_keeps_old_generations() {
    for failpoint in [
        Failpoint::AfterPayloadSync,
        Failpoint::AfterGenerationRename,
        Failpoint::AfterGenerationSync,
        Failpoint::AfterDescriptorSync,
        Failpoint::BeforeDescriptorCommit,
        Failpoint::AfterDescriptorRename,
        Failpoint::AfterParentSync,
    ] {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("model.hf2q.json");
        let previous = publish(&output, 3);
        let workspace = GenerationWorkspace::create(&output).unwrap();
        let candidate = workspace.final_path.clone();
        let (manifest, members) = prepare(&workspace, 2);
        let result = workspace.publish_inner(manifest, members, None, false, Some(failpoint));
        if failpoint == Failpoint::AfterDescriptorRename {
            assert!(matches!(
                result,
                Err(SplitPublicationError::CommittedDurabilityUnknown { .. })
            ));
        } else {
            assert!(result.is_err());
        }
        recover_pending(&output).unwrap();
        // Recovery itself is idempotent; no old generation is garbage-collected.
        recover_pending(&output).unwrap();
        let current = resolve_split_bundle(&output).unwrap().unwrap();
        let committed = matches!(
            failpoint,
            Failpoint::AfterDescriptorRename | Failpoint::AfterParentSync
        );
        assert_eq!(
            current.manifest().text.shards.len(),
            if committed { 2 } else { 3 }
        );
        assert_eq!(candidate.exists(), committed);
        assert!(previous.first_shard_path().is_file());
        assert!(previous.manifest_path().is_file());
    }
}

#[test]
fn intent_and_empty_stage_crashes_reclaim_only_bound_private_state() {
    for boundary in [Failpoint::AfterIntent, Failpoint::AfterStage] {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("model.hf2q.json");
        assert!(GenerationWorkspace::create_inner(&output, Some(boundary)).is_err());
        recover_pending(&output).unwrap();
        let workspace = GenerationWorkspace::create(&output).unwrap();
        let root = workspace.staged_dir().to_path_buf();
        drop(workspace);
        recover_pending(&output).unwrap();
        assert!(!root.exists());
        assert!(!output.exists());
    }
}

#[test]
fn no_clobber_preserves_existing_complete_set_and_unrelated_race_winners() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("model.hf2q.json");
    let original = publish(&output, 3);
    let workspace = GenerationWorkspace::create(&output).unwrap();
    let (manifest, members) = prepare(&workspace, 2);
    assert!(matches!(
        workspace.publish(manifest, members, None, true),
        Err(SplitPublicationError::Conflict(_))
    ));
    recover_pending(&output).unwrap();
    assert_eq!(
        resolve_split_bundle(&output)
            .unwrap()
            .unwrap()
            .generation_dir(),
        original.generation_dir()
    );

    for no_clobber in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("race.hf2q.json");
        let workspace = GenerationWorkspace::create(&output).unwrap();
        let candidate = workspace.final_path.clone();
        let (manifest, members) = prepare(&workspace, 2);
        assert!(workspace
            .publish_inner(
                manifest,
                members,
                None,
                no_clobber,
                Some(Failpoint::InjectConflictBeforeCommit)
            )
            .is_err());
        assert_eq!(fs::read(&output).unwrap(), b"unrelated-race-winner");
        recover_pending(&output).unwrap();
        assert_eq!(fs::read(&output).unwrap(), b"unrelated-race-winner");
        assert!(!candidate.exists());
    }
}

#[test]
fn unrelated_existing_endpoint_is_never_replaced() {
    for link in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("model.hf2q.json");
        let winner = temp.path().join("operator-file");
        fs::write(&winner, b"operator bytes").unwrap();
        if link {
            symlink(&winner, &output).unwrap();
        } else {
            fs::write(&output, b"operator bytes").unwrap();
        }
        let workspace = GenerationWorkspace::create(&output).unwrap();
        let (manifest, members) = prepare(&workspace, 2);
        assert!(workspace.publish(manifest, members, None, false).is_err());
        assert_eq!(fs::read(&output).unwrap(), b"operator bytes");
        assert_eq!(fs::read(&winner).unwrap(), b"operator bytes");
    }
}

#[test]
fn installed_generation_rename_is_no_replace() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("model.hf2q.json");
    let workspace = GenerationWorkspace::create(&output).unwrap();
    let final_path = workspace.final_path.clone();
    fs::create_dir(&final_path).unwrap();
    fs::write(final_path.join("unrelated"), b"winner").unwrap();
    let (manifest, members) = prepare(&workspace, 2);
    assert!(workspace.publish(manifest, members, None, false).is_err());
    assert_eq!(fs::read(final_path.join("unrelated")).unwrap(), b"winner");
    assert!(!output.exists());
    assert!(recover_pending(&output).is_err());
    assert_eq!(fs::read(final_path.join("unrelated")).unwrap(), b"winner");
}

#[test]
fn opaque_seals_reject_late_mutation_replacement_and_cross_workspace_adoption() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("model.hf2q.json");
    let workspace = GenerationWorkspace::create(&output).unwrap();
    let (manifest, members) = prepare(&workspace, 2);
    fs::write(
        workspace.staged_path(&members[1].record().name).unwrap(),
        b"mutated same inode",
    )
    .unwrap();
    assert!(workspace.publish(manifest, members, None, false).is_err());
    assert!(!output.exists());
    assert!(recover_pending(&output).is_err());

    let temp = tempfile::tempdir().unwrap();
    let workspace = GenerationWorkspace::create(&temp.path().join("model.hf2q.json")).unwrap();
    let staged = workspace.staged_path("adopt.gguf").unwrap();
    fs::write(&staged, b"actual conversion output").unwrap();
    let file = fs::File::open(&staged).unwrap();
    let seal = seal_conversion_output(&file, &file.metadata().unwrap()).unwrap();
    let adopted = workspace.adopt_sealed_member("adopt.gguf", seal).unwrap();
    assert_eq!(
        adopted.record().bytes,
        b"actual conversion output".len() as u64
    );
    let other = workspace.staged_path("other.gguf").unwrap();
    fs::write(&other, b"other conversion inode").unwrap();
    let file = fs::File::open(&other).unwrap();
    let foreign_seal = seal_conversion_output(&file, &file.metadata().unwrap()).unwrap();
    assert!(workspace
        .adopt_sealed_member("adopt.gguf", foreign_seal)
        .is_err());
}

#[test]
fn identical_bytes_from_another_workspace_do_not_transfer_publication_authority() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("first.hf2q.json");
    let first = GenerationWorkspace::create(&output).unwrap();
    let (manifest, mut members) = prepare(&first, 2);
    let second = GenerationWorkspace::create(&temp.path().join("second.hf2q.json")).unwrap();
    let (_, mut foreign) = prepare(&second, 2);
    members[0] = foreign.remove(0);
    assert!(first.publish(manifest, members, None, false).is_err());
    assert!(!output.exists());
}

#[test]
fn manifest_omissions_and_unlisted_private_leftovers_block_commit() {
    for leftovers in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("model.hf2q.json");
        let workspace = GenerationWorkspace::create(&output).unwrap();
        let (manifest, mut members) = prepare(&workspace, 2);
        if leftovers {
            fs::write(workspace.staged_path("converter.lock").unwrap(), b"private").unwrap();
        } else {
            members.pop();
        }
        assert!(workspace.publish(manifest, members, None, false).is_err());
        assert!(!output.exists());
    }
}

#[test]
fn recovery_refuses_unrecorded_files_and_substituted_directory_or_member_identities() {
    for substitute in [0, 1, 2] {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("model.hf2q.json");
        let workspace = GenerationWorkspace::create(&output).unwrap();
        let root = workspace.staged_dir().to_path_buf();
        let (manifest, members) = prepare(&workspace, 2);
        let name = members[0].record().name.clone();
        drop((manifest, members));
        match substitute {
            0 => fs::write(root.join("unrecorded"), b"do not delete").unwrap(),
            1 => {
                let held = root.with_extension("held");
                fs::rename(&root, &held).unwrap();
                fs::create_dir(&root).unwrap();
                fs::write(root.join("operator"), b"do not delete").unwrap();
                assert!(workspace.staged_path("next").is_err());
            }
            _ => {
                let member = root.join(&name);
                fs::rename(&member, root.join("retained-original")).unwrap();
                fs::write(&member, b"do not delete").unwrap();
            }
        }
        drop(workspace);
        assert!(recover_pending(&output).is_err());
        assert!(root.exists());
        assert!(!output.exists());
    }
}

#[test]
fn recovery_resumes_after_a_recorded_file_has_already_been_removed() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("model.hf2q.json");
    let workspace = GenerationWorkspace::create(&output).unwrap();
    let root = workspace.staged_dir().to_path_buf();
    let (manifest, members) = prepare(&workspace, 2);
    fs::remove_file(root.join(&members[0].record().name)).unwrap();
    drop((manifest, members, workspace));
    recover_pending(&output).unwrap();
    assert!(!root.exists());
}

fn assert_canonical_receipt_publication(source: SourceReceipt) {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("model.hf2q.json");
    let workspace = GenerationWorkspace::create(&output).unwrap();
    let (manifest, members) = prepare(&workspace, 2);
    let receipt = ConversionReceipt {
        schema_version: CONVERSION_RECEIPT_SCHEMA_VERSION,
        source: source.clone(),
        converter: ConverterReceipt {
            package: "hf2q".into(),
            version: "test".into(),
            git_commit: "2".repeat(40),
        },
        quant_selector: "q4_k_m".into(),
        output: OutputReceipt {
            path: workspace
                .final_path(SPLIT_MANIFEST_FILE)
                .unwrap()
                .display()
                .to_string(),
            size: manifest.record().bytes,
            sha256: manifest.sealed_output().sha256().into(),
        },
        excluded_dspark: ExcludedDsparkReceipt::default(),
        excluded_vision: ExcludedDsparkReceipt::default(),
        peak_chunk_bound: PeakChunkBoundReceipt::default(),
        imatrix: None,
    };
    fs::write(
        workspace
            .staged_path(SPLIT_CONVERSION_RECEIPT_FILE)
            .unwrap(),
        serde_json::to_vec(&receipt).unwrap(),
    )
    .unwrap();
    let sealed = workspace
        .seal_member(SPLIT_CONVERSION_RECEIPT_FILE)
        .unwrap();
    let published = workspace
        .publish(manifest, members, Some(sealed), false)
        .unwrap();
    let resolved = resolve_split_bundle(&output).unwrap().unwrap();
    assert_eq!(
        resolved.conversion_receipt_path(),
        published.conversion_receipt_path()
    );
    let persisted: ConversionReceipt = serde_json::from_slice(
        &fs::read(resolved.conversion_receipt_path().unwrap()).unwrap(),
    ).unwrap();
    assert_eq!(persisted.source, source);
    let publication: SplitBundlePublication =
        serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert!(publication.conversion_receipt.is_some());
    assert!(!resolved
        .manifest()
        .files()
        .any(|file| file.name == SPLIT_CONVERSION_RECEIPT_FILE));
}

#[test]
fn canonical_conversion_receipt_binds_manifest_without_hash_cycle() {
    assert_canonical_receipt_publication(SourceReceipt::Remote(RemoteSourceReceipt {
        original_reference: "test/source".into(),
        repository_id: "test/source".into(),
        repository_type: "model".into(),
        canonical_url: "https://huggingface.co/test/source".into(),
        revision: "test".into(),
        filename: None,
        bundle_sha256: "1".repeat(64),
        files: Vec::new(),
    }));
    let source = tempfile::tempdir().unwrap();
    fs::write(source.path().join("config.json"), b"{}").unwrap();
    fs::write(source.path().join("model.safetensors"), b"weights").unwrap();
    assert_canonical_receipt_publication(
        SourceReceipt::from_local_directory(source.path()).unwrap(),
    );
}

#[test]
fn snapshot_readers_and_concurrent_discovery_never_mix_changed_shard_counts() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("model.hf2q.json");
    let old = publish(&output, 3);
    let snapshot = resolve_split_bundle(&output).unwrap().unwrap();
    let workspace = GenerationWorkspace::create(&output).unwrap();
    let (manifest, members) = prepare(&workspace, 2);
    let barrier = Arc::new(Barrier::new(2));
    let reader_barrier = Arc::clone(&barrier);
    let reader_output = output.clone();
    let reader = std::thread::spawn(move || {
        reader_barrier.wait();
        for _ in 0..32 {
            let resolved = resolve_split_bundle(&reader_output).unwrap().unwrap();
            let count = resolved.manifest().text.shards.len();
            assert!(count == 2 || count == 3);
            for shard in &resolved.manifest().text.shards {
                assert_eq!(
                    fs::metadata(resolved.generation_dir().join(&shard.name))
                        .unwrap()
                        .len(),
                    shard.bytes
                );
            }
        }
    });
    barrier.wait();
    let new = workspace.publish(manifest, members, None, false).unwrap();
    reader.join().unwrap();
    assert_eq!(snapshot.manifest().text.shards.len(), 3);
    assert_eq!(snapshot.first_shard_path(), old.first_shard_path());
    assert!(snapshot.first_shard_path().is_file());
    assert_ne!(new.generation_dir(), old.generation_dir());
    assert_eq!(
        resolve_split_bundle(&output)
            .unwrap()
            .unwrap()
            .manifest()
            .text
            .shards
            .len(),
        2
    );
}

#[test]
fn superseded_descriptor_with_pending_intent_cannot_trigger_old_generation_gc() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("model.hf2q.json");
    let workspace = GenerationWorkspace::create(&output).unwrap();
    let generation = workspace.final_path.clone();
    let (manifest, members) = prepare(&workspace, 2);
    assert!(workspace
        .publish_inner(
            manifest,
            members,
            None,
            false,
            Some(Failpoint::AfterDescriptorRename)
        )
        .is_err());
    let snapshot = resolve_split_bundle(&output).unwrap().unwrap();
    let unrelated = temp.path().join("operator-replacement");
    fs::write(&unrelated, b"operator winner").unwrap();
    fs::rename(&unrelated, &output).unwrap();
    assert!(matches!(
        recover_pending(&output),
        Err(SplitPublicationError::RecoveryRefused(_))
    ));
    assert_eq!(fs::read(&output).unwrap(), b"operator winner");
    assert!(generation.is_dir());
    assert!(snapshot.first_shard_path().is_file());
}
