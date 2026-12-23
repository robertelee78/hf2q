//! Exercise GGUF bytes from the converter's writer, not a serialization of
//! the consumer's Coordinates or permission table.

use std::io::Cursor;

use serde_json::{json, Value};

use super::*;
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::quantize::ggml_quants::GgmlType;

#[path = "envelope_inkling_tests.rs"]
mod inkling_tests;

const RESIDUAL: &str = "residual_stream_post_layer";
const WRITER: &str = "ffn_out_pre_residual";

fn gguf(meta: &[(&str, MetaValue)], tensor: &str, values: &[f32]) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let mut writer = GgufWriter::new(&mut buf);
    writer.write_header(1, meta.len() as u64).unwrap();
    for (key, value) in meta {
        writer.write_metadata_kv(key, value).unwrap();
    }
    writer.reserve_tensor_info(tensor, &[values.len() as u64], GgmlType::F32).unwrap();
    writer.pad_to_alignment().unwrap();
    writer.stream_tensor_payload(0, bytemuck::cast_slice(values)).unwrap();
    writer.finalize().unwrap();
    buf.into_inner()
}

fn header(hook: &str, mode: &str) -> Vec<(&'static str, MetaValue)> {
    vec![
        ("glp.mode", MetaValue::String(mode.into())),
        ("glp.spec_version", MetaValue::U32(1)),
        ("glp.hook_point", MetaValue::String(hook.into())),
        ("glp.alpha_default", MetaValue::F32(2.0)),
    ]
}

pub(super) fn legacy_vector(hook: &str, mode: &str, width: usize) -> Vec<u8> {
    gguf(&header(hook, mode), "direction.3", &vec![1.0; width])
}

fn extended(
    coords: &Value,
    model: &CheckpointIdentity,
    hook: &str,
    mode: &str,
    values: &[f32],
) -> Vec<(&'static str, MetaValue)> {
    let mut meta = header(hook, mode);
    let raw: &[u8] = bytemuck::cast_slice(values);
    meta.extend([
        ("hf2q.glp.envelope", MetaValue::String(coords.to_string())),
        ("glp.derived_at", MetaValue::String(hook.into())),
        ("glp.content_sha256", MetaValue::String(hex::encode(Sha256::digest(raw)))),
        ("general.base_model.count", MetaValue::U32(1)),
        ("general.base_model.0.repo_url", MetaValue::String(model.repository.clone().unwrap())),
        ("general.base_model.0.version", MetaValue::String(model.revision.clone().unwrap())),
    ]);
    meta
}

fn v41_model() -> CheckpointIdentity {
    CheckpointIdentity {
        repository: Some("deepseek-ai/DeepSeek-V4.1-Flash-1214".into()),
        revision: Some("1589ebaad349c28fa53ee02584ff0b48c1728522".into()),
        ..Default::default()
    }
}

fn v41_coordinates() -> Value {
    json!({
        "version": 1,
        "architecture": "deepseek41",
        "source_sha256": "cf498f31165f7207033c7ce03f8d7da3f95bf2223b0a4eabc8431c755ae8f09b",
        "oracle_sha256": "7ffa0f34973584b2a0de3a359b6189b754aab6c8dfb3b7a261ba05cedfad8c87",
        "streams": 4, "layout": "per_stream", "index": "layer", "visits": []
    })
}

#[test]
fn locked_four_stream_and_writer_shapes_are_distinct_from_0731_and_the_b3_fixture() {
    let checkpoint = v41_model();
    let mut target = Target {
        architecture: "deepseek41", checkpoint: &checkpoint, layers: 40, hidden: 5120, residual_streams: 4,
    };
    let mut coords = v41_coordinates();
    let mut values = vec![0.0; 4 * 5120];
    for stream in 0..4 {
        values[stream * 5120] = stream as f32 + 1.0;
    }
    let meta = extended(&coords, &checkpoint, RESIDUAL, "project", &values);
    let bytes = gguf(&meta, "direction.layer.39", &values);
    let env = Envelope::read(&bytes, &target, None).unwrap();
    assert_eq!(env.direction(39, 3).unwrap(), &values[3 * 5120..]);
    assert_eq!(env.direction(38, 0), None);
    assert_eq!(env.compatibility(), Compatibility::Checkpoint);
    assert_eq!(env.checkpoint(), &checkpoint);
    assert!(GlpVector::from_bytes(&bytes).is_err());
    for bad in ["direction.39", "direction.layer.0", "direction.layer.40", "direction.visit.39"] {
        assert!(Envelope::read(&gguf(&meta, bad, &values), &target, None).is_err(), "{bad}");
    }
    for (site, mode, width) in [
        (RESIDUAL, "add", 20480),
        (RESIDUAL, "project", 5120),
        (WRITER, "project", 20480),
        ("attn_out_pre_residual", "project", 20480),
    ] {
        let slice = &values[..width];
        let meta = extended(&coords, &checkpoint, site, mode, slice);
        let bytes = gguf(&meta, "direction.layer.1", slice);
        assert!(Envelope::read(&bytes, &target, None).is_err(), "{site} {mode} {width}");
    }
    coords["streams"] = json!(1);
    coords["layout"] = json!("dense");
    let writer = &values[..5120];
    let meta = extended(&coords, &checkpoint, WRITER, "project", writer);
    let bytes = gguf(&meta, "direction.layer.1", writer);
    let env = Envelope::read(&bytes, &target, None).unwrap();
    assert_eq!(env.direction(1, 0), Some(writer));
    assert_eq!(env.direction(1, 1), None);
    target.hidden = 1024;
    target.layers = 8;
    assert!(Envelope::read(&bytes, &target, None).is_err());
    target.architecture = "deepseek4";
    target.layers = 43;
    target.hidden = 4096;
    assert!(Envelope::read(&bytes, &target, None).is_err());
}

#[test]
fn flash1017_rejects_bad_streams_and_writer_mode_even_at_zero_dose() {
    let checkpoint = v41_model();
    let target = Target {
        architecture: "deepseek41", checkpoint: &checkpoint, layers: 40, hidden: 5120, residual_streams: 4,
    };
    let mut coords = v41_coordinates();
    let mut values = vec![1.0; 4 * 5120];
    for invalid in [0.0, f32::NAN, f32::INFINITY] {
        values[2 * 5120..3 * 5120].fill(invalid);
        let meta = extended(&coords, &checkpoint, RESIDUAL, "project", &values);
        let bytes = gguf(&meta, "direction.layer.14", &values);
        assert!(Envelope::read(&bytes, &target, Some(0.0)).is_err());
    }
    coords["streams"] = json!(1);
    coords["layout"] = json!("dense");
    let writer = &values[..5120];
    let meta = extended(&coords, &checkpoint, WRITER, "add", writer);
    let bytes = gguf(&meta, "direction.layer.14", writer);
    assert!(Envelope::read(&bytes, &target, Some(0.0)).is_err());
}

#[test]
fn flash1017_binds_sparse_sites_and_projects_only_the_active_tail() -> Result<()> {
    use crate::inference::glp::{apply_layer_gpu_in_session, apply_layer_gpu_mhc_in_session};
    use mlx_native::{graph::GraphExecutor, DType, KernelRegistry, MlxDevice};

    const H: usize = 5120;
    let device = MlxDevice::new()?;
    let executor = GraphExecutor::new(device.clone());
    let mut registry = KernelRegistry::new();
    let checkpoint = flash1017_checkpoint();
    let target = Target {
        architecture: "deepseek41", checkpoint: &checkpoint, layers: 40, hidden: H as u32, residual_streams: 4,
    };
    for (site, hook, streams) in [(WRITER, Writer, 1usize), (RESIDUAL, Residual, 4)] {
        let mut coords = v41_coordinates();
        if hook == Writer {
            coords["streams"] = json!(1);
            coords["layout"] = json!("dense");
        }
        let width = streams * H;
        let mut raw = vec![0.0; width];
        // Disjoint columns distinguish streams, with norms whose squares
        // would underflow or overflow f32. Include the last strided column.
        for (s, d) in raw.chunks_exact_mut(H).enumerate() {
            let scale = [1e-30f32, 2.0, 1e20, 1e36][s];
            d[s] = 3.0 * scale;
            d[H - 1 - s] = -4.0 * scale;
        }
        let meta = extended(&coords, &v41_model(), site, "project", &raw);
        let bytes = gguf(&meta, "direction.layer.39", &raw);
        let bound = Envelope::read(&bytes, &target, Some(0.5))?.bind_flash1017(&device)?;
        assert_eq!(bound.alpha, 0.5);
        assert_eq!(bound.vector.hook_point, hook);
        assert_eq!(bound.vector.layers[&39], raw);
        assert!(bound.direction_for(38).is_none());
        let direction = bound.direction_for(39).unwrap();
        assert_eq!(direction.shape(), [width]);
        let unit = direction.as_logical_slice::<f32>()?;
        for (s, d) in unit.chunks_exact(H).enumerate() {
            assert!((d[s] - 0.6).abs() < 1e-6 && (d[H - 1 - s] + 0.8).abs() < 1e-6);
        }

        // Nonzero offsets on both bindings. Leave a row on either side of
        // the active pair, so a lost offset or a stray group is observable.
        let mut padded = device.alloc_buffer(4 * (width + 8), DType::F32, vec![width + 8])?;
        padded.as_logical_mut_slice::<f32>()?[4..4 + width].copy_from_slice(unit);
        let d = padded.slice_view(16, width);
        let mut root = device.alloc_buffer(4 * 4 * width, DType::F32, vec![4, width])?;
        let mut expected = vec![17.0; 4 * width];
        for (i, row) in expected[width..3 * width].chunks_exact_mut(H).enumerate() {
            row.fill(i as f32 + 1.0);
        }
        root.as_logical_mut_slice::<f32>()?.copy_from_slice(&expected);
        let tail = root.slice_view((4 * width) as u64, 2 * width);
        let mut session = executor.begin()?;
        if hook == Writer {
            apply_layer_gpu_in_session(
                &mut session, &mut registry, &tail, &d, bound.mode(), bound.alpha, 2, H as u32,
            )?;
        } else {
            apply_layer_gpu_mhc_in_session(
                &mut session, &mut registry, &tail, &d, bound.alpha, 2, 4, H as u32,
            )?;
        }
        session.finish()?;
        // For a constant slice x, dot(x,d̂) = -x/5, so at dose 1/2
        // only the two selected columns move, by +6% and -8%.
        for (i, row) in expected[width..3 * width].chunks_exact_mut(H).enumerate() {
            let s = i % streams;
            row[s] *= 1.06;
            row[H - 1 - s] *= 0.92;
        }
        for (i, (&got, want)) in root.as_logical_slice::<f32>()?.iter().zip(expected).enumerate() {
            assert!((got - want).abs() < 2e-6, "{site} index {i}: {got} != {want}");
        }
    }

    // A shape-compatible legacy writer lacks the 1214 lock.
    let legacy = Target { architecture: "qwen35", residual_streams: 1, ..target };
    let env = Envelope::read(&legacy_vector(WRITER, "project", H), &legacy, None)?;
    assert!(env.bind_flash1017(&device).is_err());
    Ok(())
}

// A test-only family, deliberately unlike any shipped or planned model. Its
// additive stream permission never registers a runtime family or a global mode.
const LOOP: Family = Family {
    architecture: "fixture-loop",
    repository: "fixture/Loop",
    revision: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    source_sha256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    oracle_sha256: "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
    layers: 2,
    hidden: 2,
    residual_streams: 2,
    visits: &[
        Visit { physical: 0, pass: 0 },
        Visit { physical: 1, pass: 0 },
        Visit { physical: 0, pass: 1 },
    ],
    permissions: &[
        (Residual, Add, Layout::PerStream, Index::Visit),
        (Residual, Project, Layout::PerStream, Index::Visit),
        (Residual, Project, Layout::Shared, Index::Physical),
    ],
};

fn loop_model() -> CheckpointIdentity {
    CheckpointIdentity {
        repository: Some("fixture/Loop".into()),
        revision: Some("a".repeat(40)),
        ..Default::default()
    }
}

fn loop_target(checkpoint: &CheckpointIdentity) -> Target<'_> {
    Target { architecture: "fixture-loop", checkpoint, layers: 2, hidden: 2, residual_streams: 2 }
}

fn loop_coordinates() -> Value {
    json!({
        "version": 1, "architecture": "fixture-loop", "streams": 2,
        "source_sha256": "b".repeat(64), "oracle_sha256": "c".repeat(64),
        "layout": "per_stream", "index": "visit",
        "visits": [{"physical":0,"pass":0}, {"physical":1,"pass":0}, {"physical":0,"pass":1}]
    })
}

fn visit_bytes(coords: &Value, tensor: &str, mode: &str, values: &[f32]) -> Vec<u8> {
    let meta = extended(coords, &loop_model(), RESIDUAL, mode, values);
    gguf(&meta, tensor, values)
}

fn read_loop(bytes: &[u8], dose: Option<f32>) -> Result<Envelope> {
    Envelope::read_for(bytes, &loop_target(&loop_model()), dose, Some(&LOOP), None)
}

#[test]
fn logical_visits_do_not_broadcast_and_only_declared_physical_sharing_does() {
    let mut coords = loop_coordinates();
    let bytes = visit_bytes(&coords, "direction.visit.2", "add", &[1., 2., 3., 4.]);
    let env = read_loop(&bytes, None).unwrap();
    assert_eq!(env.direction(2, 1), Some(&[3., 4.][..]));
    assert_eq!(env.direction(2, 0), Some(&[1., 2.][..]));
    assert_eq!(env.direction(2, 2), None);
    assert_eq!(env.direction(0, 0), None);
    assert_eq!(env.coordinates().unwrap().visits[2].pass, 1);
    assert!(Envelope::read(&bytes, &loop_target(&loop_model()), None).is_err());
    assert!(GlpVector::from_bytes(&bytes).is_err());

    coords["layout"] = json!("shared");
    coords["index"] = json!("physical");
    let shared = visit_bytes(&coords, "direction.physical.0", "project", &[3., 4.]);
    let env = read_loop(&shared, None).unwrap();
    assert_eq!(env.direction(0, 0), Some(&[3., 4.][..]));
    assert_eq!(env.direction(1, 0), None);
    assert_eq!(env.direction(2, 1), Some(&[3., 4.][..]));
    assert_eq!(env.direction(3, 1), None);
    for (tensor, mode) in [("direction.physical.2", "project"), ("direction.physical.0", "add")] {
        assert!(read_loop(&visit_bytes(&coords, tensor, mode, &[3., 4.]), None).is_err());
    }
}

#[test]
fn undeclared_coordinates_locks_and_aliases_fail_closed() {
    let values = [1., 2., 3., 4.];
    let coords = loop_coordinates();
    for (key, value) in [
        ("version", json!(2)),
        ("architecture", json!("qwen4")),
        ("architecture", json!("inkling")),
        ("streams", json!(4)),
        ("layout", json!("shared")),
        ("source_sha256", json!("d".repeat(64))),
        ("oracle_sha256", json!("b".repeat(64))),
        ("visits", json!([])),
        ("extra_mapping", json!(true)),
    ] {
        let mut bad = coords.clone();
        bad[key] = value;
        let bytes = visit_bytes(&bad, "direction.visit.2", "project", &values);
        assert!(read_loop(&bytes, None).is_err(), "{key}");
    }
    let mut wrong_pass = coords.clone();
    wrong_pass["visits"][2]["pass"] = json!(0);
    let bad = visit_bytes(&wrong_pass, "direction.visit.2", "project", &values);
    assert!(read_loop(&bad, None).unwrap_err().to_string().contains("visit/pass"));
    for key in ["direction.2", "direction.visit.3", "direction.visit.+1", "direction.visit.02", "direction.physical.0"] {
        let bytes = visit_bytes(&coords, key, "project", &values);
        assert!(read_loop(&bytes, None).is_err(), "{key}");
    }
    for values in [&[1., 2., 0., 0.][..], &[1., 2.], &[0., f32::NAN, 3., 4.]] {
        let bad = visit_bytes(&coords, "direction.visit.0", "project", values);
        assert!(read_loop(&bad, Some(0.0)).is_err());
    }
}

#[test]
fn extension_cannot_downgrade_or_skip_an_identity_check() {
    let values = [1., 2., 3., 4.];
    let meta = extended(&loop_coordinates(), &loop_model(), RESIDUAL, "project", &values);
    let check = |fields: &[(&str, MetaValue)]| {
        let bytes = gguf(fields, "direction.visit.2", &values);
        assert!(read_loop(&bytes, None).is_err());
    };
    for key in ["hf2q.glp.envelope", "glp.mode", "glp.derived_at", "glp.content_sha256", "glp.alpha_default",
        "general.base_model.0.repo_url", "general.base_model.0.version"] {
        let mut missing = meta.clone();
        missing.retain(|&(k, _)| k != key);
        check(&missing);
    }
    for (key, value) in [
        ("glp.spec_version", MetaValue::U64((1 << 32) + 1)),
        ("glp.mode", MetaValue::ArrayString(vec!["add".into()])),
        ("glp.derived_at", MetaValue::String(WRITER.into())),
        ("glp.alpha_default", MetaValue::F32(f32::INFINITY)),
        ("glp.content_sha256", MetaValue::String("d".repeat(64))),
        ("general.base_model.0.version", MetaValue::String("d".repeat(40))),
        ("general.base_model.0.repo_url", MetaValue::String("other/Loop".into())),
    ] {
        let mut bad = meta.clone();
        bad.iter_mut().find(|(k, _)| *k == key).unwrap().1 = value;
        check(&bad);
    }
    let mut duplicate = meta.clone();
    duplicate.push(("glp.mode", MetaValue::String("add".into())));
    check(&duplicate);
    let mut downgraded = meta;
    downgraded.retain(|&(k, _)| k != "hf2q.glp.envelope");
    let bytes = gguf(&downgraded, "direction.visit.2", &values);
    assert!(GlpVector::from_bytes(&bytes).is_err());
}

#[test]
fn cache_key_partitions_effective_dose_raw_values_mode_and_visit() {
    let coords = loop_coordinates();
    let values = [1., 2., 3., 4.];
    let baseline = visit_bytes(&coords, "direction.visit.2", "project", &values);
    let env = read_loop(&baseline, None).unwrap();
    let key = env.cache_identity();
    assert_eq!(key, read_loop(&baseline, Some(2.0)).unwrap().cache_identity());
    assert_ne!(key, read_loop(&baseline, Some(0.0)).unwrap().cache_identity());
    assert!(read_loop(&baseline, Some(f32::NAN)).is_err());
    for bytes in [
        visit_bytes(&coords, "direction.visit.0", "project", &values),
        visit_bytes(&coords, "direction.visit.2", "add", &values),
        visit_bytes(&coords, "direction.visit.2", "project", &[2., 4., 6., 8.]),
    ] {
        assert_ne!(key, read_loop(&bytes, None).unwrap().cache_identity());
    }
}
