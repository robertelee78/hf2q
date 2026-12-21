use super::*;
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::core::paired_artifact::{PairArtifactError, PairReadGuard};
use crate::core::provenance::artifact_identity::{self, IdentityKind, IdentityKindMismatch};
use crate::quantize::ggml_quants::GgmlType;
use std::io::{Seek, SeekFrom, Write};

fn write(path: &Path, metadata: &[(String, MetaValue)], names: &[&str]) {
    let mut writer = GgufWriter::new(std::fs::File::create(path).unwrap());
    writer.write_header(names.len() as u64, metadata.len() as u64).unwrap();
    for (key, value) in metadata { writer.write_metadata_kv(key, value).unwrap(); }
    for name in names { writer.reserve_tensor_info(name, &[4, 4], GgmlType::F32).unwrap(); }
    writer.pad_to_alignment().unwrap();
    for index in 0..names.len() { writer.stream_tensor_payload(index, &[0; 64]).unwrap(); }
    writer.finalize().unwrap();
}

#[test]
fn deepseek41_lossless_profile_does_not_bypass_family_preflight() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    write(&path, &[
        ("general.architecture".into(), MetaValue::String("deepseek41".into())),
        ("hf2q.quantization.profile".into(),
            MetaValue::String(crate::convert::quant_selector::Deepseek41Profile::Lossless.name().into())),
    ], &["token_embd.weight"]);
    let gguf = crate::inference::gguf_storage::open(&path).unwrap();
    let error = match super::super::api::engine_deepseek41::preflight(&gguf, &path, 8192, None) {
        Ok(_) => panic!("a profile label must not admit an invalid verifier"),
        Err(error) => error,
    };
    assert!(!error.is::<crate::serve::deepseek_encoding::V41AcknowledgementRequired>());
    assert!(format!("{error:#}").contains("DeepSeek-V4.1 metadata"), "{error:#}");
}

#[test]
fn deepseek_info_uses_only_the_selected_architectures_window() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    for arch in ["deepseek4", "deepseek41"] {
        write(&path, &[
            ("general.architecture".into(), MetaValue::String(arch.into())),
            (format!("{arch}.context_length"), MetaValue::U32(1024)),
            ("deepseek4.attention.sliding_window".into(), MetaValue::U32(32)),
            ("deepseek41.attention.sliding_window".into(), MetaValue::U32(128)),
        ], &["token_embd.weight"]);
        let gguf = crate::inference::gguf_storage::open(&path).unwrap();
        let requested = operator_settings::requested_context(Some(64), None).unwrap();
        let context = operator_settings::resolve_context_for_gguf(&gguf, requested).unwrap();
        let error = validate_family_context_floor(&gguf, context).unwrap_err();
        if arch == "deepseek41" {
            assert!(error.contains("DeepSeek-V4.1") && error.contains("128-token"), "{error}");
        } else {
            assert!(error.contains("DeepSeek-V4 metadata/config validation failed"), "{error}");
        }
    }
}

fn projector_set(root: &Path) -> Vec<PathBuf> {
    let names = ["v.patch_embd.weight", "v.position_embd.weight", "mm.0.weight",
        "v.blk.0.attn_q.weight", "v.blk.0.attn_k.weight", "v.blk.0.attn_v.weight",
        "v.blk.0.attn_out.weight", "v.blk.0.attn_norm.weight"];
    let paths: Vec<_> = (1..=3).map(|i| root.join(format!("mmproj-{i:05}-of-00003.gguf"))).collect();
    for (index, path) in paths.iter().enumerate() {
        let mut metadata = vec![
            ("general.architecture".into(), MetaValue::String("clip".into())),
            ("clip.projector_type".into(), MetaValue::String("mlp".into())),
            ("split.no".into(), MetaValue::U16(index as u16)),
            ("split.count".into(), MetaValue::U16(3)),
            ("split.tensors.count".into(), MetaValue::I32(names.len() as i32)),
        ];
        for (key, value) in [("clip.vision.image_size", 4), ("clip.vision.patch_size", 2),
            ("clip.vision.embedding_length", 4), ("clip.vision.feed_forward_length", 8),
            ("clip.vision.attention.head_count", 2), ("clip.vision.block_count", 1),
            ("clip.vision.projection_dim", 4)] {
            metadata.push((key.into(), MetaValue::U32(value)));
        }
        let tensors = match index { 0 => &names[..0], 1 => &names[..4], _ => &names[4..] };
        write(path, &metadata, tensors);
    }
    paths
}

fn text(path: &Path, bound: Option<&str>) -> GgufFile {
    let mut metadata = vec![("general.architecture".into(), MetaValue::String("gemma4".into()))];
    if let Some(digest) = bound {
        metadata.push(("hf2q.mmproj_sha256".into(), MetaValue::String(digest.into())));
    }
    write(path, &metadata, &["token_embd.weight"]);
    crate::inference::gguf_storage::open(path).unwrap()
}

fn contract(bound: Option<&str>) -> VisionConsumerContract {
    VisionConsumerContract {
        profile: ArchProfile::ClipClassic, output_width: 4,
        deepstack_output_count: Some(0), source_sha256: None,
        expected_projector_sha256: bound.map(str::to_owned),
    }
}

#[test]
fn unbound_local_split_projector_consumer_preserves_pair_checks_and_fingerprints_every_member() {
    let directory = tempfile::tempdir().unwrap();
    let paths = projector_set(directory.path());
    let text_path = directory.path().join("text.gguf");
    let text = text(&text_path, None);
    let guard = PairReadGuard::acquire_read_only(&text_path, &paths[0]).unwrap();
    validate_projector(&text, &paths[0], Some(contract(None)), &guard).unwrap();
    let projector = crate::inference::gguf_storage::open(&paths[0]).unwrap();
    let first_digest = crate::core::sha256::compute_file_sha256(&paths[0]).unwrap();
    let before = artifact_identity::fingerprint(&projector, &paths[0]).unwrap();
    assert_ne!(before, first_digest, "set identity must not be shard-1 SHA-256");
    assert_eq!(artifact_identity::kind(&projector), IdentityKind::UnverifiedLocalSplitV1);
    // A same-length body mutation must invalidate vision/cache identity even
    // though shard 1, its digest and the total on-disk byte count are unchanged.
    let tensor = projector.tensor_info("v.blk.0.attn_k.weight").unwrap();
    let offset = projector.shard_info(tensor.shard_index).unwrap().tensor_data_offset + tensor.offset;
    let mut member = std::fs::OpenOptions::new().write(true).open(&paths[tensor.shard_index]).unwrap();
    member.seek(SeekFrom::Start(offset)).unwrap();
    member.write_all(&1_f32.to_le_bytes()).unwrap();
    drop(member);
    let changed = crate::inference::gguf_storage::open(&paths[0]).unwrap();
    assert_ne!(artifact_identity::fingerprint(&changed, &paths[0]).unwrap(), before);
    assert_eq!(crate::core::sha256::compute_file_sha256(&paths[0]).unwrap(), first_digest);
    validate_projector(&text, &paths[0], Some(contract(None)), &guard).unwrap();
    let mut wrong = contract(None);
    wrong.output_width = 8;
    assert!(validate_projector(&text, &paths[0], Some(wrong), &guard).unwrap_err().to_string().contains("output width"));

    let single = directory.path().join("legacy-projector.gguf");
    write(&single, &[("general.architecture".into(), MetaValue::String("clip".into()))], &["weight"]);
    let single_header = crate::inference::gguf_storage::open(&single).unwrap();
    assert_eq!(artifact_identity::fingerprint(&single_header, &single).unwrap(),
        crate::core::sha256::compute_file_sha256(&single).unwrap());
}

#[test]
fn bound_file_digest_and_managed_receipt_never_authenticate_a_split_projector() {
    let directory = tempfile::tempdir().unwrap();
    let paths = projector_set(directory.path());
    let first_digest = crate::core::sha256::compute_file_sha256(&paths[0]).unwrap();
    let text_path = directory.path().join("text.gguf");
    let text = text(&text_path, Some(&first_digest));
    let guard = PairReadGuard::acquire_read_only(&text_path, &paths[0]).unwrap();
    let error = validate_projector(&text, &paths[0], Some(contract(Some(&first_digest))), &guard).unwrap_err();
    let mismatch = error.downcast_ref::<IdentityKindMismatch>().expect("typed identity-kind mismatch");
    assert_eq!(mismatch.expected, IdentityKind::FileSha256);
    assert_eq!(mismatch.actual, IdentityKind::UnverifiedLocalSplitV1);
    let projector = crate::inference::gguf_storage::open(&paths[0]).unwrap();
    assert!(matches!(guard.validate_static(&text, &projector, Some(&first_digest)),
        Err(PairArtifactError::IdentityKindMismatch(_))));

    // Exercise the actual receipt verifier after authenticating the exact
    // first-file bytes. The metadata still cannot grant set-wide authority.
    let error = crate::serve::api::local_artifacts::verify_local_artifact(
        crate::serve::api::local_artifacts::LocalVerificationRequest {
            root: directory.path(), artifact: &paths[0],
            bytes: std::fs::metadata(&paths[0]).unwrap().len(), sha256: &first_digest,
            quant: crate::serve::quant_select::QuantType::Q4_K_M,
        },
    ).unwrap_err();
    assert!(error.downcast_ref::<IdentityKindMismatch>().is_some(), "{error:#}");
}

#[test]
fn local_projector_discovery_treats_valid_split_members_as_one_unverified_candidate() {
    for bound in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        let paths = projector_set(directory.path());
        let first_digest = crate::core::sha256::compute_file_sha256(&paths[0]).unwrap();
        let text_path = directory.path().join("text.gguf");
        let _text = text(&text_path, bound.then_some(first_digest.as_str()));
        let selection = crate::serve::managed_artifacts::resolve_local_path_projector_required(&text_path);
        if bound {
            assert!(selection.unwrap_err().downcast_ref::<IdentityKindMismatch>().is_some());
        } else {
            assert_eq!(selection.unwrap(), Some(paths[0].clone()));
        }
    }
}
