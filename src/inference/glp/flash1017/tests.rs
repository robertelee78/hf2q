use std::io::{Cursor, Write};

use sha2::{Digest, Sha256};

use super::*;
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::inference::glp::{standard::Stream, GlpHookPoint};
use crate::quantize::ggml_quants::GgmlType;

type Metadata = Vec<(&'static str, MetaValue)>;

fn target() -> VerifiedTarget {
    // These consumer tests isolate policy admission. Production callers can
    // only obtain this state through the retained receipt/source checks.
    VerifiedTarget {
        checkpoint: flash1017_checkpoint(),
        hidden: 5120,
    }
}

fn metadata(version: u32) -> Metadata {
    vec![
        ("glp.spec_version", MetaValue::U32(version)),
        ("glp.mode", MetaValue::String("project".into())),
        (
            "glp.hook_point",
            MetaValue::String("hc_fold_pre_engram".into()),
        ),
        ("glp.alpha_default", MetaValue::F32(1.0)),
        ("general.base_model.count", MetaValue::U32(1)),
        (
            "general.base_model.0.repo_url",
            MetaValue::String("https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214".into()),
        ),
        (
            "general.base_model.0.version",
            MetaValue::String("1589ebaad349c28fa53ee02584ff0b48c1728522".into()),
        ),
    ]
}

fn set(meta: &mut Metadata, key: &'static str, value: MetaValue) {
    if let Some(entry) = meta.iter_mut().find(|entry| entry.0 == key) {
        entry.1 = value;
    } else {
        meta.push((key, value));
    }
}

fn direction(axis: usize) -> Vec<f32> {
    let mut values = vec![0.0; 5120];
    values[axis] = 1.0;
    values
}

fn encode(meta: &Metadata, tensors: &[(&str, Vec<f32>)]) -> Vec<u8> {
    let mut output = Cursor::new(Vec::new());
    let mut writer = GgufWriter::new(&mut output);
    writer
        .write_header(tensors.len() as u64, meta.len() as u64)
        .unwrap();
    for (key, value) in meta {
        writer.write_metadata_kv(key, value).unwrap();
    }
    for (name, values) in tensors {
        writer
            .reserve_tensor_info(name, &[values.len() as u64], GgmlType::F32)
            .unwrap();
    }
    writer.pad_to_alignment().unwrap();
    for (index, (_, values)) in tensors.iter().enumerate() {
        writer
            .stream_tensor_payload(index, bytemuck::cast_slice(values))
            .unwrap();
    }
    writer.finalize().unwrap();
    output.into_inner()
}

fn read(bytes: &[u8], alpha: Option<f32>) -> Result<Policy> {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(bytes).unwrap();
    target().read_policy(file.path(), alpha)
}

#[test]
fn runtime_reader_admits_v3_fold_without_normalizing_or_native_conversion() {
    let mut raw = direction(0);
    raw[0] = 1.0001; // Legal norm tolerance does not grant normalization.
    raw[1] = -0.0;
    let bytes = encode(&metadata(3), &[("direction.1", raw.clone())]);
    let policy = read(&bytes, None).unwrap();
    let Policy::Standard(admitted) = &policy else {
        panic!("standard became native");
    };
    assert_eq!(
        admitted.standard.directions[0]
            .values
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        raw.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let report = policy.report();
    assert_eq!(report["resolved_stream_convention"], "mean");
    assert_eq!(report["paired_attention_writer"], true);
    assert_eq!(report["coverage"], serde_json::json!([1]));
    assert_eq!(report["file_sha256"], hex::encode(Sha256::digest(&bytes)));
    assert_eq!(policy.alpha(), 1.0);
    // Sparse coverage does not charge a fictitious 40-layer bank, and an
    // absent probe bank is aliased rather than separately resident.
    assert_eq!(admitted.resident_bytes().unwrap(), (5120 + 2) * 8);
    assert_eq!(admitted.coefficient_bytes(8192, 4).unwrap(), 8192 * 4 * 4);
    assert!(admitted.coefficient_bytes(u64::MAX, 4).is_err());
}

#[test]
fn runtime_reader_retains_rank_scales_asymmetric_probes_biases_and_relu() {
    let mut meta = metadata(4);
    meta.extend([
        ("glp.rank", MetaValue::U32(2)),
        ("glp.orthonormal", MetaValue::Bool(true)),
        ("glp.dir_scales", MetaValue::String("0.25,2".into())),
        ("glp.layer_scales", MetaValue::String("1:3".into())),
        (
            "glp.layer_biases",
            MetaValue::String("1.0:0.5,1.1:-1".into()),
        ),
        ("glp.clamp", MetaValue::String("relu".into())),
        ("glp.stream_convention", MetaValue::String("mean".into())),
    ]);
    let mut probe0 = direction(0);
    probe0[2] = 2.0;
    let mut probe1 = direction(1);
    probe1[3] = -3.0;
    let bytes = encode(
        &meta,
        &[
            ("direction.1.1", direction(1)),
            ("probe.1.1", probe1.clone()),
            ("direction.1", direction(0)),
            ("probe.1", probe0.clone()),
        ],
    );
    let policy = read(&bytes, Some(2.0)).unwrap();
    let Policy::Standard(admitted) = policy else {
        panic!("standard became native");
    };
    assert_eq!(admitted.strengths[&1], [1.5, 12.0]);
    assert_eq!(admitted.standard.probes[0].values, probe0);
    assert_eq!(admitted.standard.probes[1].values, probe1);
    assert_eq!(
        admitted
            .standard
            .layer_biases
            .values()
            .copied()
            .collect::<Vec<_>>(),
        [0.5, -1.0]
    );
    assert_eq!(admitted.standard.stream_convention, Some(Stream::Mean));
    assert_eq!(admitted.report()["clamp"], "relu");
}

#[test]
fn zero_dose_never_bypasses_tuple_checkpoint_geometry_or_dose_admission() {
    let base = metadata(4);
    for (key, value) in [
        ("glp.mode", MetaValue::String("add".into())),
        (
            "glp.hook_point",
            MetaValue::String("ffn_out_pre_residual".into()),
        ),
        ("glp.stream_convention", MetaValue::String("single".into())),
        (
            "glp.stream_convention",
            MetaValue::String("per_stream".into()),
        ),
        ("glp.stream_convention", MetaValue::String("concat".into())),
        (
            "general.base_model.0.repo_url",
            MetaValue::String("deepseek-ai/DeepSeek-V4-Flash-1017".into()),
        ),
        (
            "general.base_model.0.version",
            MetaValue::String("0".repeat(40)),
        ),
        (
            "glp.base_model",
            MetaValue::String("deepseek-ai/DeepSeek-V4-Flash-1017".into()),
        ),
        ("glp.base_revision", MetaValue::String("0".repeat(40))),
    ] {
        let mut meta = base.clone();
        set(&mut meta, key, value);
        assert!(
            read(&encode(&meta, &[("direction.1", direction(0))]), Some(0.0)).is_err(),
            "{key}"
        );
    }
    for layer in ["direction.0", "direction.40"] {
        assert!(read(&encode(&base, &[(layer, direction(0))]), Some(0.0)).is_err());
    }
    assert!(read(
        &encode(&base, &[("direction.1", vec![1.0; 1024])]),
        Some(0.0)
    )
    .is_err());
    let mut no_dose = base.clone();
    no_dose.retain(|entry| entry.0 != "glp.alpha_default");
    let bytes = encode(&no_dose, &[("direction.1", direction(0))]);
    assert!(read(&bytes, None).is_err());
    assert_eq!(read(&bytes, Some(0.0)).unwrap().alpha(), 0.0);
    for dose in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(read(&bytes, Some(dose)).is_err());
    }
}

#[test]
fn signed_standard_dose_preserves_strength_and_changes_effective_identity() {
    let bytes = encode(&metadata(3), &[("direction.1", direction(0))]);
    let positive = read(&bytes, Some(0.5)).unwrap();
    let negative = read(&bytes, Some(-0.5)).unwrap();
    let Policy::Standard(admitted) = &negative else {
        panic!("standard became native");
    };
    assert_eq!(admitted.strengths[&1], [-0.5]);
    assert_eq!(negative.alpha(), -0.5);
    assert_eq!(negative.report()["dose_domain"], "finite_signed");
    assert_ne!(positive.cache_identity(), negative.cache_identity());
    let mut declared = metadata(3);
    set(&mut declared, "glp.alpha_default", MetaValue::F32(-0.5));
    assert_eq!(
        read(&encode(&declared, &[("direction.1", direction(0))]), None)
            .unwrap()
            .alpha(),
        -0.5
    );
}

#[test]
fn cache_identity_binds_raw_packaging_and_effective_policy_not_file_path() {
    let meta = metadata(3);
    let bytes = encode(&meta, &[("direction.1", direction(0))]);
    let first = read(&bytes, None).unwrap();
    assert_eq!(
        first.cache_identity(),
        read(&bytes, Some(1.0)).unwrap().cache_identity()
    );
    assert_eq!(
        first.cache_identity(),
        read(&bytes, None).unwrap().cache_identity()
    );
    assert_ne!(
        first.cache_identity(),
        read(&bytes, Some(0.0)).unwrap().cache_identity()
    );
    let mut repacked = meta;
    repacked.push((
        "general.description",
        MetaValue::String("different physical artifact".into()),
    ));
    assert_ne!(
        first.cache_identity(),
        read(&encode(&repacked, &[("direction.1", direction(0))]), None)
            .unwrap()
            .cache_identity()
    );
    let other_layer = encode(&metadata(3), &[("direction.39", direction(0))]);
    assert_ne!(
        first.cache_identity(),
        read(&other_layer, None).unwrap().cache_identity()
    );
}

#[test]
fn native_envelope_keeps_calibration_reader_and_cache_identity_verbatim() {
    let mut meta = metadata(1);
    set(
        &mut meta,
        "glp.hook_point",
        MetaValue::String("ffn_out_pre_residual".into()),
    );
    let coordinates =
        super::super::envelope::flash1214_coordinates(GlpHookPoint::FfnOutPreResidual).unwrap();
    meta.push((
        "hf2q.glp.envelope",
        MetaValue::String(serde_json::to_string(&coordinates).unwrap()),
    ));
    let mut raw = direction(0);
    raw[0] = 2.0; // Native reader/binder semantics remain unchanged.
    meta.extend([
        (
            "glp.derived_at",
            MetaValue::String("ffn_out_pre_residual".into()),
        ),
        (
            "glp.content_sha256",
            MetaValue::String(hex::encode(Sha256::digest(bytemuck::cast_slice(&raw)))),
        ),
    ]);
    let bytes = encode(&meta, &[("direction.layer.1", raw)]);
    let expected = Envelope::read(&bytes, &target().target(), Some(0.5)).unwrap();
    let policy = read(&bytes, Some(0.5)).unwrap();
    assert!(matches!(policy, Policy::Native(_)));
    assert_eq!(policy.cache_identity(), expected.cache_identity());
    assert_eq!(policy.alpha(), expected.alpha());
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&bytes).unwrap();
    assert_eq!(
        target()
            .read(file.path(), Some(0.5))
            .unwrap()
            .cache_identity(),
        expected.cache_identity()
    );
    // A native namespace key cannot downgrade to otherwise valid standard.
    let mut standard = metadata(3);
    standard.push(("hf2q.glp.unknown", MetaValue::String("unsupported".into())));
    let error = read(&encode(&standard, &[("direction.1", direction(0))]), None).unwrap_err();
    assert!(format!("{error:#}").contains("supported GLP site envelope"));
}

#[test]
fn same_byte_binding_does_not_consult_an_artifact_path_or_model_weights() {
    let bytes = encode(&metadata(3), &[("direction.39", direction(0))]);
    let policy = target().bind_policy_bytes(&bytes, Some(0.25)).unwrap();
    assert_eq!(policy.report()["coverage"], serde_json::json!([39]));
    assert_eq!(policy.alpha(), 0.25);
    assert!(target()
        .bind_policy_bytes(&bytes[..bytes.len() - 1], None)
        .is_err());
    assert!(
        VerifiedTarget::for_model_path(Path::new("/nonexistent/Flash-1214.hf2q.json")).is_err()
    );
}
