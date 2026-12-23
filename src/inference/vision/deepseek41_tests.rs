use super::super::mmproj::{detect_arch_profile_with_projector, validate_tensor_set, ArchProfile};
use super::super::mmproj_weights::LoadedMmprojWeights;
use super::*;
use serde_json::{json, Value};
use std::io::Write;

fn fixture(dtype: &str) -> Value {
    let root: Value =
        serde_json::from_str(include_str!("fixtures/deepseek41v_headers.json")).unwrap();
    root["artifacts"][dtype].clone()
}

fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

fn value(bytes: &mut Vec<u8>, ty: u64, v: &Value) {
    match ty {
        4 => bytes.extend_from_slice(&(v.as_u64().unwrap() as u32).to_le_bytes()),
        6 => {
            let f = if v == "NaN" {
                f32::NAN
            } else {
                v.as_f64().unwrap() as f32
            };
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        7 => bytes.push(u8::from(v.as_bool().unwrap())),
        8 => string(bytes, v.as_str().unwrap()),
        9 => {
            let et = v["element_type"].as_u64().unwrap();
            let values = v["values"].as_array().unwrap();
            bytes.extend_from_slice(&(et as u32).to_le_bytes());
            bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for v in values {
                value(bytes, et, v);
            }
        }
        _ => panic!("fixture metadata type {ty}"),
    }
}

/// Synthetic sparse file: real metadata/catalog, NO real weight bytes. The
/// sparse length only satisfies the native parser's payload-extent checks.
fn open(fixture: &Value) -> (tempfile::NamedTempFile, GgufFile) {
    let metadata = fixture["metadata"].as_array().unwrap();
    let tensors = fixture["tensors"].as_array().unwrap();
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for entry in metadata {
        string(&mut bytes, entry["key"].as_str().unwrap());
        let ty = entry["type"].as_u64().unwrap();
        bytes.extend_from_slice(&(ty as u32).to_le_bytes());
        value(&mut bytes, ty, &entry["value"]);
    }
    let mut payload_end = 0u64;
    for tensor in tensors {
        string(&mut bytes, tensor["name"].as_str().unwrap());
        let dims = tensor["dimensions"].as_array().unwrap();
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        let mut elements = 1u64;
        for dim in dims {
            let dim = dim.as_u64().unwrap();
            bytes.extend_from_slice(&dim.to_le_bytes());
            elements *= dim;
        }
        let ty = tensor["type"].as_u64().unwrap();
        // Reserialize a valid synthetic payload layout even when a consumer
        // edge mutates shape/type. Original offsets remain frozen in JSON.
        let offset = (payload_end + 31) / 32 * 32;
        bytes.extend_from_slice(&(ty as u32).to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
        let byte_len = elements * if ty == 0 { 4 } else { 2 };
        payload_end = payload_end.max(offset + byte_len);
    }
    let aligned = (bytes.len() as u64 + 31) / 32 * 32;
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&bytes).unwrap();
    file.as_file().set_len(aligned + payload_end).unwrap();
    let gguf = GgufFile::open(file.path()).unwrap();
    (file, gguf)
}

fn metadata_mut<'a>(f: &'a mut Value, key: &str) -> &'a mut Value {
    f["metadata"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|m| m["key"] == key)
        .unwrap()
}

fn text(arch: &str, hidden: u32) -> Value {
    json!({"metadata": [
        {"key":"general.architecture", "type":8, "value":arch},
        {"key":"deepseek41.embedding_length", "type":4, "value":hidden}
    ], "tensors": []})
}

#[test]
fn deepseek41_real_header_catalogs_loadable_but_generic_dispatch_stays_closed() {
    for (dtype, expected) in [("BF16", GgmlType::BF16), ("F16", GgmlType::F16)] {
        let f = fixture(dtype);
        let (_file, gguf) = open(&f);
        let cfg = MmprojConfig::from_gguf(&gguf).unwrap();
        let catalog = ValidatedProjector::new(&gguf).unwrap();
        assert_eq!(catalog.dense_type(), expected);
        assert_eq!(catalog.config(), &cfg);
        // Validates every real header shape/type across all 32 blocks,
        // including last-block gate/up, all biases and all three sentinels.
        assert_eq!(gguf.tensor_count(), TENSOR_COUNT);
        assert!(!cfg.projector.is_supported());
        assert_eq!(
            detect_arch_profile_with_projector(&cfg.projector, &gguf.tensor_names()),
            ArchProfile::Unknown
        );
        assert!(validate_tensor_set(&cfg, &gguf.tensor_names())
            .unwrap_err()
            .to_string()
            .contains("forward pass"));
        let (_text_file, text) = open(&text("deepseek41", 5120));
        validate_text_pair(&text, &gguf).unwrap();
    }
}

#[test]
fn deepseek41_catalog_rejects_missing_wrong_and_extra_family_tensors() {
    for name in [
        "v.blk.31.ffn_gate.weight",
        "v.blk.0.attn_qkv.bias",
        "mm.1.bias",
        "v.token_embd.img_end",
        "v.image_newline",
    ] {
        let mut f = fixture("BF16");
        f["tensors"]
            .as_array_mut()
            .unwrap()
            .retain(|t| t["name"] != name);
        let (_file, gguf) = open(&f);
        assert!(ValidatedProjector::new(&gguf).is_err(), "missing {name}");
    }
    for name in [
        "v.patch_embd.weight",
        "v.blk.31.ffn_down.weight",
        "mm.1.weight",
        "v.token_embd.img_start",
    ] {
        let mut f = fixture("F16");
        let t = f["tensors"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|t| t["name"] == name)
            .unwrap();
        t["dimensions"][0] = json!(1);
        let (_file, gguf) = open(&f);
        assert!(ValidatedProjector::new(&gguf).is_err(), "shape {name}");
    }
    for name in [
        "v.position_embd.weight",
        "v.token_embd.img_pad",
        "v.deepstack.0.fc1.weight",
    ] {
        let mut f = fixture("BF16");
        f["tensors"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":name,"dimensions":[1],"type":0,"offset":972189696u64}));
        let (_file, gguf) = open(&f);
        assert!(ValidatedProjector::new(&gguf).is_err(), "extra {name}");
    }
    for (name, ty, runs) in [
        ("v.blk.31.ln2.weight", 8, false),
        ("mm.1.weight", 2, false),
        ("v.blk.31.ln2.weight", 30, true),
        ("v.blk.0.attn_qkv.weight", 8, true),
        ("mm.1.weight", 0, true),
        ("v.patch_embd.weight", 30, true),
    ] {
        let mut f = fixture("BF16");
        let t = f["tensors"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|t| t["name"] == name)
            .unwrap();
        t["type"] = json!(ty);
        let (_file, gguf) = open(&f);
        assert_eq!(ValidatedProjector::new(&gguf).is_ok(), runs, "{name} as type {ty}");
    }
}

#[test]
fn deepseek41_metadata_refuses_malformed_types_lengths_nonfinite_and_cross_family() {
    let mutations = [
        ("general.architecture", 8, json!("deepseek41")),
        ("clip.projector_type", 8, json!("qwen3vl_merger")),
        ("clip.projector_type", 8, json!("deepseek4v")),
        ("general.type", 8, json!("model")),
        ("clip.has_vision_encoder", 7, json!(false)),
        ("clip.use_silu", 7, json!(false)),
        ("clip.vision.patch_size", 4, json!(0)),
        ("clip.vision.block_count", 4, json!(31)),
        ("clip.vision.embedding_length", 4, json!(2048)),
        ("clip.vision.feed_forward_length", 4, json!(2817)),
        ("clip.vision.attention.head_count", 4, json!(0)),
        ("clip.vision.projection_dim", 4, json!(4096)),
        ("clip.vision.projector.scale_factor", 4, json!(2)),
        ("clip.vision.image_min_pixels", 4, json!(0)),
        ("clip.vision.attention.layer_norm_epsilon", 6, json!("NaN")),
        (
            "clip.vision.image_mean",
            9,
            json!({"element_type":6,"values":[0.5,0.5]}),
        ),
        (
            "clip.vision.image_mean",
            9,
            json!({"element_type":8,"values":["0.5","0.5","0.5"]}),
        ),
        (
            "clip.vision.image_std",
            9,
            json!({"element_type":6,"values":[0.5,"NaN",0.5]}),
        ),
        (
            "clip.vision.image_std",
            9,
            json!({"element_type":6,"values":[0.5,0.0,0.5]}),
        ),
    ];
    for (key, ty, value) in mutations {
        let mut f = fixture("BF16");
        let entry = metadata_mut(&mut f, key);
        entry["type"] = json!(ty);
        entry["value"] = value;
        let (_file, gguf) = open(&f);
        assert!(MmprojConfig::from_gguf(&gguf).is_err(), "accepted {key}");
    }
    for key in [
        "general.architecture",
        "general.type",
        "clip.projector_type",
        "clip.has_vision_encoder",
        "clip.use_silu",
        "clip.vision.patch_size",
        "clip.vision.embedding_length",
        "clip.vision.feed_forward_length",
        "clip.vision.block_count",
        "clip.vision.attention.head_count",
        "clip.vision.projection_dim",
        "clip.vision.projector.scale_factor",
        "clip.vision.image_min_pixels",
        "clip.vision.attention.layer_norm_epsilon",
        "clip.vision.image_mean",
        "clip.vision.image_std",
    ] {
        let mut f = fixture("BF16");
        f["metadata"]
            .as_array_mut()
            .unwrap()
            .retain(|m| m["key"] != key);
        let (_file, gguf) = open(&f);
        assert!(
            MmprojConfig::from_gguf(&gguf).is_err(),
            "defaulted missing {key}"
        );
    }
}

#[test]
fn deepseek41_pair_consumer_refuses_equal_dim_wrong_family_and_config_mismatch_before_device() {
    let (file, gguf) = open(&fixture("BF16"));
    for (arch, hidden) in [
        ("deepseek4", 5120),
        ("qwen35", 5120),
        ("deepseek41", 4096),
        ("unknown", 5120),
    ] {
        let (_text_file, text) = open(&text(arch, hidden));
        assert!(validate_text_pair(&text, &gguf).is_err());
        // This public loader must refuse BEFORE MlxDevice::new, so the test
        // is CPU-only even on a host with no Metal device.
        assert!(LoadedMmprojWeights::load_from_path_for_text(file.path(), &text).is_err());
    }
    let mut cfg = MmprojConfig::from_gguf(&gguf).unwrap();
    cfg.projection_dim = Some(4096);
    assert!(LoadedMmprojWeights::load_from_path(file.path(), &cfg).is_err());
    cfg = MmprojConfig::from_gguf(&gguf).unwrap();
    cfg.projector = ProjectorType::Mlp;
    assert!(LoadedMmprojWeights::load_from_path(file.path(), &cfg).is_err());
}

#[test]
fn deepseek41_managed_pair_consumer_validates_catalog_and_exact_text_family() {
    use crate::core::paired_artifact::{PairArtifactError, PairReadGuard};
    let (projector_file, projector) = open(&fixture("F16"));
    for (arch, hidden, accepted) in [
        ("deepseek41", 5120, true),
        ("deepseek4", 5120, false),
        ("gemma4", 5120, false),
        ("deepseek41", 4096, false),
    ] {
        let (text_file, text) = open(&text(arch, hidden));
        let guard =
            PairReadGuard::acquire_read_only(text_file.path(), projector_file.path()).unwrap();
        let result = guard.validate_static(&text, &projector, None);
        if accepted {
            result.unwrap();
        } else {
            assert!(matches!(result, Err(PairArtifactError::Invalid(_))));
        }
    }
    let mut broken = fixture("F16");
    broken["tensors"]
        .as_array_mut()
        .unwrap()
        .retain(|t| t["name"] != "v.image_newline");
    let (broken_file, broken) = open(&broken);
    let (text_file, text) = open(&text("deepseek41", 5120));
    let guard = PairReadGuard::acquire_read_only(text_file.path(), broken_file.path()).unwrap();
    assert!(matches!(
        guard.validate_static(&text, &broken, None),
        Err(PairArtifactError::Invalid(_))
    ));
}

#[test]
#[ignore = "parent-reserved Metal window; eight-byte synthetic payloads only"]
fn deepseek41_native_dtype_upload_preserves_bits_and_legacy_bf16_policy() {
    use mlx_native::{DType, MlxDevice};
    use std::os::unix::fs::FileExt;
    let device = MlxDevice::new().unwrap();
    for (ty, expected, bits) in [
        (30, DType::BF16, [0x8000u16, 0x0001, 0x3f81, 0xbf7f]),
        (1, DType::F16, [0x8000u16, 0x0001, 0x3c01, 0xbbff]),
    ] {
        let f = json!({"metadata": [], "tensors": [
            {"name":"mm.1.weight","dimensions":[4],"type":ty,"offset":0}
        ]});
        let (file, parsed) = open(&f);
        drop(parsed);
        let offset = file.as_file().metadata().unwrap().len() - 8;
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        file.as_file().write_all_at(&bytes, offset).unwrap();
        let gguf = GgufFile::open(file.path()).unwrap();
        let loaded = LoadedMmprojWeights::load_weight(
            &gguf,
            "mm.1.weight",
            &ProjectorType::Deepseek41v,
            &device,
        )
        .unwrap();
        assert_eq!(loaded.dtype(), expected);
        assert_eq!(loaded.as_slice::<u16>().unwrap(), &bits);
        let view = LoadedMmprojWeights::empty(device.clone());
        let widened = view.tensor_as_f32_owned(&loaded).unwrap();
        for (actual, raw) in widened.iter().zip(bits) {
            let expected = if ty == 30 {
                half::bf16::from_bits(raw).to_f32()
            } else {
                half::f16::from_bits(raw).to_f32()
            };
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        let legacy =
            LoadedMmprojWeights::load_weight(&gguf, "mm.1.weight", &ProjectorType::Mlp, &device)
                .unwrap();
        assert_eq!(
            legacy.dtype(),
            if ty == 30 { DType::F32 } else { DType::F16 }
        );
    }
}

#[test]
#[ignore = "parent-reserved Metal window and complete verified real projector artifacts"]
fn deepseek41_real_artifact_native_load() {
    use mlx_native::{DType, MlxDevice};
    for (var, expected) in [
        ("HF2Q_DEEPSEEK41_MMPROJ_BF16", DType::BF16),
        ("HF2Q_DEEPSEEK41_MMPROJ_F16", DType::F16),
    ] {
        let path = std::env::var(var).expect("set both verified artifact paths");
        let gguf = GgufFile::open(std::path::Path::new(&path)).unwrap();
        let cfg = MmprojConfig::from_gguf(&gguf).unwrap();
        let device = MlxDevice::new().unwrap();
        let weights = LoadedMmprojWeights::load(&gguf, &cfg, device.clone()).unwrap();
        assert_eq!(weights.len(), TENSOR_COUNT);
        for spec in tensor_catalog(if expected == DType::BF16 {
            GgmlType::BF16
        } else {
            GgmlType::F16
        })
        .unwrap()
        {
            let loaded = weights.get(&spec.name).unwrap();
            let dtype = match spec.dtype {
                GgmlType::BF16 => DType::BF16,
                GgmlType::F16 => DType::F16,
                _ => DType::F32,
            };
            assert_eq!(loaded.dtype(), dtype, "{}", spec.name);
            // Independently widen the original bytes via native's CPU decoder;
            // compare actual values, not merely the requested upload dtype.
            let original = gguf.load_tensor_f32(&spec.name, &device).unwrap();
            assert_eq!(
                weights.tensor_as_f32_owned(loaded).unwrap(),
                original.as_slice::<f32>().unwrap(),
                "{}",
                spec.name
            );
        }
    }
}

#[test]
fn deepseek41_pair_refuses_typed_or_tensor_geometry_disagreement() {
    let (_projector_file, projector) = open(&fixture("BF16"));
    let mut bad_type = text("deepseek41", 5120);
    let entry = metadata_mut(&mut bad_type, "deepseek41.embedding_length");
    entry["type"] = json!(8);
    entry["value"] = json!("5120");
    let (_file, text_gguf) = open(&bad_type);
    assert!(validate_text_pair(&text_gguf, &projector).is_err());
    let mut wrong_embedding = text("deepseek41", 5120);
    wrong_embedding["tensors"] = json!([
        {"name":"token_embd.weight","dimensions":[4096,2],"type":0,"offset":0}
    ]);
    let (_file, text_gguf) = open(&wrong_embedding);
    assert!(validate_text_pair(&text_gguf, &projector).is_err());
}
