use super::*;
use schema::{GEMMA4_31B_DFLASH2, GEMMA4_E2B_DFLASH2, QWEN36_DFLASH2, QWEN38_DFLASH2};
use serde_json::{json, Value};
use std::fs;

fn readback(descriptor: &DescriptorV1) -> VerifiedPlan {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("handoff.json");
    fs::write(&path, serde_json::to_vec_pretty(descriptor).unwrap()).unwrap();
    descriptor.readback(&path).unwrap()
}

#[test]
fn existing_allocation_and_metadata_consumers_agree() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("draft.json");
    for pin in [QWEN36_DFLASH2, QWEN38_DFLASH2] {
        fs::write(&path, pin.allocation_config_bytes().unwrap()).unwrap();
        let inspected = inspect(
            pin.repository,
            pin.revision,
            pin.target_architecture,
            pin.target_model,
            &path,
        )
        .unwrap();
        let checked = readback(&inspected);
        let plan = checked.plan();
        let cfg = pin.allocation_config().unwrap();
        assert!(!plan.is_causal);
        assert_eq!(plan.num_target_layers, Export::Value(cfg.num_target_layers));
        assert_eq!(plan.dflash_config.target_layer_ids, cfg.target_layer_ids);
        assert_eq!(plan.dflash_config.mask_token_id, cfg.mask_token_id);
        assert_eq!(plan.dflash_config.final_logit_softcapping, Export::Absent);
        assert_eq!(plan.layers.len(), cfg.num_hidden_layers);
        assert!(plan.layers.iter().all(|l| *l == Layer::Sliding(2048)));
        let shapes = checked.requirements();
        assert_eq!(shapes.proposal_rows, cfg.proposal_tokens());
        assert_eq!(shapes.fc, [cfg.hidden_size, cfg.fc_input_dim()]);
        assert_eq!(
            shapes.dynamic_kernel_projection,
            [cfg.dynamic_projection_width(), cfg.hidden_size]
        );
    }
}

#[test]
fn metadata_candidates_never_enter_runtime_resolution_or_borrow_target_families() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.json");
    fs::write(&path, QWEN36_DFLASH2.allocation_config_bytes().unwrap()).unwrap();
    for source in [RADIX, INCO, INKLING] {
        assert!(matches!(
            schema::descriptor(source.repository, source.revision),
            Err(DFlash2SchemaError::Unknown { .. })
        ));
        for (arch, model, expected) in [
            ("qwen35moe", source.target_model, "target architecture"),
            (
                source.target_architecture,
                "Qwen/Qwen3.6-35B-A3B",
                "target source model",
            ),
            (
                source.target_architecture,
                source.target_model,
                "config.json SHA256",
            ),
        ] {
            let result = inspect(source.repository, source.revision, arch, model, &path);
            assert!(
                matches!(result, Err(DFlash2SchemaError::Identity { artifact, .. }) if artifact == expected)
            );
        }
    }
    assert!(matches!(
        inspect(
            RADIX.repository,
            INCO.revision,
            RADIX.target_architecture,
            RADIX.target_model,
            &path,
        ),
        Err(DFlash2SchemaError::Unknown { .. })
    ));
}

#[test]
fn fresh_inspection_rejects_changed_or_ambiguous_handoffs() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.json");
    let pin = QWEN38_DFLASH2;
    fs::write(&path, pin.allocation_config_bytes().unwrap()).unwrap();
    let inspected = inspect(
        pin.repository,
        pin.revision,
        pin.target_architecture,
        pin.target_model,
        &path,
    )
    .unwrap();
    let handoff = dir.path().join("handoff.json");
    let mut wire = serde_json::to_value(&inspected).unwrap();
    for (field, changed) in [
        ("/schema_version", json!("hf2q.dflash2-descriptor.v2")),
        ("/source/target_architecture", json!("gemma4")),
        (
            "/source/expected_weights_sha256",
            json!(INCO.expected_weights_sha256),
        ),
        ("/source/revision", json!("main")),
        ("/plan/is_causal", json!(true)),
        ("/plan/num_target_layers", Value::Null),
        ("/plan/layers/0", json!("full")),
        ("/plan/dflash_config/target_layer_ids/1", json!(20)),
        ("/plan/dflash_config/conv_group_size", json!(0)),
        ("/plan/dflash_config/selector_rank", json!(128)),
    ] {
        let original = wire.pointer_mut(field).unwrap().take();
        *wire.pointer_mut(field).unwrap() = changed;
        fs::write(&handoff, serde_json::to_vec(&wire).unwrap()).unwrap();
        assert!(inspected.readback(&handoff).is_err(), "accepted {field}");
        *wire.pointer_mut(field).unwrap() = original;
    }
    let positional = [&wire["schema_version"], &wire["source"], &wire["plan"]];
    fs::write(&handoff, serde_json::to_vec(&positional).unwrap()).unwrap();
    assert!(inspected.readback(&handoff).is_err());
    wire["source"]["evidence"]["runtime_admitted"] = json!(true);
    fs::write(&handoff, serde_json::to_vec(&wire).unwrap()).unwrap();
    assert!(inspected.readback(&handoff).is_err());
    wire["source"]["evidence"]
        .as_object_mut()
        .unwrap()
        .remove("runtime_admitted");
    let valid = wire.to_string();
    for extra in [
        r#""is_causal":true,"#,
        r#""sliding_window_non_causal":true,"#,
        r#""runtime_admitted":true,"#,
    ] {
        let ambiguous =
            valid.replace(r#""is_causal":false"#, &format!(r#"{extra}"is_causal":false"#));
        fs::write(&handoff, ambiguous).unwrap();
        assert!(inspected.readback(&handoff).is_err(), "accepted {extra}");
    }
}

// Synthetic projections exercise semantic validation separately from the
// exact-byte check. No synthetic input is accepted by the public inspector.
fn synthetic(inkling: bool) -> Value {
    let mut source = json!({
        "is_causal": !inkling,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "sliding_attention"],
        "sliding_window": 2048, "use_sliding_window": true, "max_window_layers": 5,
        "num_hidden_layers": 5, "head_dim": 128, "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-6,
        "dflash_config": {"block_size": 8, "conv_kernel_size": 2, "conv_group_size": 16,
                          "selector_rank": 256, "selector_top_k": 16}
    });
    let (geometry, selector) = if inkling {
        (
            json!({"hidden_size":2304,"intermediate_size":6912,"vocab_size":201024,
                   "num_attention_heads":32,"num_key_value_heads":8,"num_target_layers":48,
                   "rope_parameters":{"rope_theta":10000.0}}),
            json!({"target_layer_ids":[5,23,41,48],"mask_token_id":200056,
                   "final_logit_softcapping":30.0,"selector_softcap_mode":"after_correction"}),
        )
    } else {
        (
            json!({"hidden_size":2048,"intermediate_size":6144,"vocab_size":248320,
                   "num_attention_heads":16,"num_key_value_heads":2,"num_target_layers":null,
                   "block_size":8,"rope_parameters":{"rope_theta":10000000}}),
            json!({"target_layer_ids":[19,23,27,31,35],"mask_token_id":248077,
                   "mask_token":"<|MASK|>","num_target_layers":null,"output_multiplier":1.0,
                   "final_logit_softcapping":null,"attention_value_scale":null,"projector_type":null,
                   "attention_mode":"gqa","attention_sink_bias":false}),
        )
    };
    for (dst, fields) in [("", geometry), ("/dflash_config", selector)] {
        let Value::Object(fields) = fields else {
            unreachable!()
        };
        source
            .pointer_mut(dst)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .extend(fields);
    }
    source
}

fn project(value: &Value, pin: Source<'_>) -> Result<DraftPlan, DFlash2SchemaError> {
    DraftPlan::candidate(&serde_json::to_vec(value).unwrap(), pin)
}

#[test]
fn causal_and_terminal_exports_refuse_ambiguous_semantics() {
    for (pin, source, cases) in [
        (
            RADIX,
            synthetic(false),
            [
                ("/is_causal", json!(false)),
                ("/num_target_layers", json!(40)),
                ("/dflash_config/num_target_layers", json!(40)),
                ("/dflash_config/final_logit_softcapping", json!(30)),
                ("/block_size", json!(7)),
                ("/dflash_config/target_layer_ids/0", json!(20)),
            ],
        ),
        (
            INKLING,
            synthetic(true),
            [
                ("/is_causal", json!(true)),
                ("/num_target_layers", json!(49)),
                (
                    "/dflash_config/selector_softcap_mode",
                    json!("before_correction"),
                ),
                ("/dflash_config/final_logit_softcapping", Value::Null),
                ("/layer_types/1", json!("full_attention")),
                ("/dflash_config/target_layer_ids/3", json!(47)),
            ],
        ),
    ] {
        let projected = project(&source, pin).unwrap();
        let wire = serde_json::to_value(&projected).unwrap();
        assert_eq!(wire["dflash_config"], source["dflash_config"]);
        assert_eq!(wire.get("num_target_layers"), source.get("num_target_layers"));
        for (path, value) in cases {
            let mut bad = source.clone();
            *bad.pointer_mut(path).unwrap() = value;
            assert!(project(&bad, pin).is_err(), "accepted altered {path}");
            if let Some((parent, key)) = path.rsplit_once('/') {
                if let Some(obj) = bad.pointer_mut(parent).unwrap().as_object_mut() {
                    obj.remove(key);
                    assert!(project(&bad, pin).is_err(), "accepted missing {path}");
                }
            }
        }
    }
}

/// Independently downloaded config.json files only. No model store or device.
#[test]
#[ignore = "set HF2Q_DFLASH2_CONFIG_DIR to the directory of pinned metadata files"]
fn exact_source_descriptors_and_cross_export_readback() {
    let root = std::path::PathBuf::from(std::env::var_os("HF2Q_DFLASH2_CONFIG_DIR").unwrap());
    for (name, pin, width, last) in [
        ("e2b.json", GEMMA4_E2B_DFLASH2, 6144, Layer::Full),
        ("31b.json", GEMMA4_31B_DFLASH2, 26880, Layer::Sliding(2048)),
    ] {
        let inspected = inspect(
            pin.repository,
            pin.revision,
            pin.target_architecture,
            pin.target_model,
            &root.join(name),
        )
        .unwrap();
        let checked = readback(&inspected);
        assert_eq!(checked.plan().layers.last(), Some(&last));
        assert_eq!(checked.plan().target_hidden_size, Export::Null);
        assert_eq!(checked.plan().num_target_layers, Export::Absent);
        assert_eq!(checked.requirements().fc, [pin.target_hidden_size, width]);
    }
    let load = |pin: Source<'_>, name: &str| {
        inspect(
            pin.repository,
            pin.revision,
            pin.target_architecture,
            pin.target_model,
            &root.join(name),
        )
        .unwrap()
    };
    let radix = load(RADIX, "radix.json");
    let inco = load(INCO, "inco.json");
    for inspected in [&radix, &inco] {
        let checked = readback(inspected);
        assert!(checked.plan().is_causal);
        assert_eq!(checked.plan().num_target_layers, Export::Null);
        assert_eq!(checked.plan().dflash_config.num_target_layers, Export::Null);
        assert_eq!(checked.requirements().fc, [2048, 10240]);
        assert_eq!(checked.requirements().dynamic_kernel_projection, [512, 2048]);
    }
    let dir = tempfile::tempdir().unwrap();
    let handoff = dir.path().join("radix.json");
    fs::write(&handoff, serde_json::to_vec(&radix).unwrap()).unwrap();
    assert!(inco.readback(&handoff).is_err());
    let inkling = load(INKLING, "inkling.json");
    let checked = readback(&inkling);
    assert!(!checked.plan().is_causal);
    assert_eq!(checked.requirements().fc, [2304, 9216]);
    assert_eq!(checked.plan().dflash_config.target_layer_ids, [5, 23, 41, 48]);
    assert_eq!(
        checked.plan().dflash_config.selector_softcap_mode,
        Export::Value(SoftcapOrder::AfterCorrection)
    );
}
