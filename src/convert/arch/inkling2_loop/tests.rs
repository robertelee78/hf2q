use super::*;
use crate::arch::ArchRegistry;
use crate::convert::HfModelSource;
use std::collections::HashSet;
use std::fs;

#[test]
fn metadata_only_roundtrip_preserves_physical_sharing_and_distinct_drafts() {
    let plan = VisitPlan::reference();
    let tensors = crate::convert::source_reader::inkling2_loop::tests::synthetic_catalog();
    let kv = metadata(&tensors, &plan).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("Qwen3.5-Q4_K_M.gguf");
    fs::write(&path, emit(&kv).unwrap()).unwrap();
    let entry = ArchRegistry::global().catalog("inkling2_loop").unwrap();
    let report = (entry.inspect)(&path, None).unwrap();
    assert!(report.contains("1244 (822 text, 422 vision); separate MTP: 54 BF16"));
    assert!(report.contains("DFlash2 candidate not admitted"));
    let gguf = GgufFile::open(&path).unwrap();
    assert_eq!(gguf.tensor_count(), 0);
    let array = |key| {
        let Some(MetadataValue::Array(v)) = gguf.metadata(key) else {
            panic!("missing {key}")
        };
        v.iter().map(|v| v.as_u32().unwrap()).collect::<Vec<_>>()
    };
    let slots = array("inkling2_loop.visit.cache_slot");
    assert_eq!(
        slots,
        (0..18).chain(24..48).chain(18..24).collect::<Vec<_>>()
    );
    assert_eq!(
        array("inkling2_loop.visit.physical"),
        (0..18).chain(6..18).chain(6..24).collect::<Vec<_>>()
    );
    assert_eq!(
        array("inkling2_loop.visit.pass"),
        [
            vec![0; 6],
            vec![1; 12],
            vec![2; 12],
            vec![3; 12],
            vec![0; 6]
        ]
        .concat()
    );
    let globals = array("inkling2_loop.visit.global");
    assert_eq!(
        globals,
        (1..=48).map(|i| u32::from(i % 6 == 0)).collect::<Vec<_>>()
    );
    assert_eq!(array("inkling2_loop.mtp.local_layers"), [0, 2]);
    assert_eq!(array("inkling2_loop.mtp.global_layers"), [1]);
    assert_eq!(array("inkling2_loop.mtp.target_taps"), [5, 23, 41, 48]);
    assert_eq!([slots[5], slots[23], slots[41]], [5, 29, 47]);
    assert_eq!(array("inkling2_loop.mxfp8.stored_block_shape"), [1, 32]);
    assert_eq!(array("inkling2_loop.mxfp8.declared_block_shape"), [32, 32]);
    let Some(MetadataValue::Array(ratios)) = gguf.metadata("inkling2_loop.nvfp4.derived_scales")
    else {
        panic!()
    };
    let ratios: HashSet<_> = ratios
        .iter()
        .map(|v| match v {
            MetadataValue::String(s) => s.as_str(),
            _ => panic!(),
        })
        .collect();
    assert_eq!(ratios.len(), 40);
    assert!(ratios.contains("blk.19.ffn_gate_up_exps.scale"));
    assert!(!ratios.contains("blk.20.ffn_gate_up_exps.scale"));
    let Some(MetadataValue::Array(records)) = gguf.metadata("hf2q.catalog.source_tensors") else {
        panic!()
    };
    let record = |name: &str| {
        let index = tensors.keys().position(|k| k == name).unwrap();
        let MetadataValue::String(raw) = &records[index] else {
            panic!()
        };
        let (source, spec): (String, serde_json::Value) = serde_json::from_str(raw).unwrap();
        assert_eq!(source, name);
        spec
    };
    let gate_up = record("model.llm.layers.19.mlp.experts.w13_weight");
    assert_eq!(gate_up["destination"], "blk.19.ffn_gate_up_exps.weight");
    assert_eq!(
        gate_up["storage"]["Expert"],
        json!({
            "wire":40, "gguf_shape":[2304,2304,128], "split_gate_up":true
        })
    );
    let scale = record("model.llm.layers.19.mlp.experts.w13_weight_scale");
    assert_eq!(scale["destination"], gate_up["destination"]);
    assert_eq!(scale["storage"]["EmbeddedScale"]["split_gate_up"], true);
    let down = record("model.llm.layers.20.mlp.experts.w2_weight");
    assert_eq!(down["destination"], "blk.20.ffn_down_exps.weight");
    assert_eq!(
        down["storage"]["Expert"],
        json!({
            "wire":43, "gguf_shape":[1152,2304,128], "split_gate_up":false
        })
    );
    assert!(crate::inference::gguf_contract::validate_hosted(&gguf)
        .unwrap_err()
        .to_string()
        .contains("hosted serving"));
    assert!(crate::serve::quant_select::quant_type_from_gguf_path(&path)
        .unwrap_err()
        .to_string()
        .contains("serving"));
    assert!((entry.inspect)(&path, Some(&path))
        .unwrap_err()
        .to_string()
        .contains("--mmproj"));
}

#[test]
fn catalog_gguf_rejects_variant_and_stale_companion_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inkling2_loop.gguf");
    let mut kv = metadata(&catalog(), &VisitPlan::reference()).unwrap();
    for (key, wrong) in [
        (
            "general.architecture",
            MetaValue::String("inkling2_loop_copy".into()),
        ),
        (
            "inkling2_loop.expert_encoding",
            MetaValue::String("mxfp4".into()),
        ),
        (
            "inkling2_loop.visit.cache_slot",
            MetaValue::ArrayU32((0..48).collect()),
        ),
        (
            "inkling2_loop.mtp.global_layers",
            MetaValue::ArrayU32(vec![2]),
        ),
        (
            "inkling2_loop.mtp.target_taps",
            MetaValue::ArrayU32(vec![5, 23, 41, 47]),
        ),
        (
            "hf2q.catalog.mtp.header_sha256",
            MetaValue::String(MAIN.header_sha.into()),
        ),
        (
            "hf2q.catalog.source_tensors",
            MetaValue::ArrayString(vec!["bogus".into()]),
        ),
        (
            "inkling2_loop.vision.projector_output",
            MetaValue::U32(1024),
        ),
    ] {
        let i = kv.iter().position(|(k, _)| *k == key).unwrap();
        let old = std::mem::replace(&mut kv[i].1, wrong);
        fs::write(&path, emit(&kv).unwrap()).unwrap();
        let err = inspect(&path, None).unwrap_err();
        // The native directory reader checks the wire marker and architecture
        // together before the catalog can diagnose individual metadata keys.
        if matches!(key, "general.architecture" | mlx_native::gguf::inkling::ENCODING_KEY) {
            assert!(
                err.root_cause().to_string().contains("Inkling expert: conflicting encoding"),
                "{key}: {err:#}"
            );
        } else {
            assert!(err.to_string().contains(key), "{key}: {err:#}");
        }
        kv[i].1 = old;
    }
    kv.push((
        "general.architecture",
        MetaValue::String("inkling2_loop".into()),
    ));
    fs::write(&path, emit(&kv).unwrap()).unwrap();
    assert!(format!("{:#}", inspect(&path, None).unwrap_err())
        .contains("bounded header catalog counts"));
}

#[test]
fn catalog_dispatch_cannot_authorize_weight_or_runtime_fallbacks() {
    let reg = ArchRegistry::global();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("Inkling-2-Mini");
    fs::create_dir(&path).unwrap();
    for (model_type, architecture) in [
        ("qwen3_5", ENTRY.hf_architecture),
        (ENTRY.model_type, "Qwen3_5ForCausalLM"),
        ("inkling2_loop_text", ENTRY.hf_architecture),
    ] {
        let config = json!({"model_type":model_type,"architectures":[architecture]});
        fs::write(path.join("config.json"), config.to_string()).unwrap();
        assert!(reg.catalog_by_hf(architecture, model_type).is_none());
        assert!(crate::core::model_arch::detect_model_arch(&config)
            .unwrap_err()
            .observed
            .contains("inkling2_loop"));
        assert!(HfModelSource::open_with_experiments(&path, true)
            .unwrap_err()
            .to_string()
            .contains("weight conversion"));
        assert!(inspect(&path, None)
            .unwrap_err()
            .to_string()
            .contains("architecture/model_type conflict"));
    }
    let gguf_path = dir.path().join("catalog.gguf");
    let kv = metadata(&catalog(), &VisitPlan::reference()).unwrap();
    fs::write(&gguf_path, emit(&kv).unwrap()).unwrap();
    let gguf = GgufFile::open(&gguf_path).unwrap();
    assert!(
        crate::serve::api::engine::LoadedModel::validate_architecture_for_load(&gguf, &gguf_path)
            .unwrap_err()
            .to_string()
            .contains("serving is not admitted")
    );
}
