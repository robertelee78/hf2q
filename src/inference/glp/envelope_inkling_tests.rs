//! Derive the wire declaration from the frozen oracle, not the graph's
//! VisitPlan or the family under test. B2 names core cycles 1, 2 and 3.
use super::*;

fn fixture() -> (CheckpointIdentity, Value) {
    let source = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/docs/research/adr070-hub-lock.json"
    ));
    let oracle = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/scripts/fixtures/adr070-oracle.json"
    ));
    let lock: Value = serde_json::from_slice(source).unwrap();
    let plan: Value = serde_json::from_slice(oracle).unwrap();
    let visits: Vec<_> = plan["visits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| {
            let pass = match v[1].as_u64().unwrap() {
                0 | 1 => 0,
                2 => 1,
                3 => 2,
                _ => panic!("unknown B2 cycle"),
            };
            json!({"physical":v[0], "pass":pass})
        })
        .collect();
    let checkpoint = CheckpointIdentity {
        repository: Some(lock["target"]["repo"].as_str().unwrap().into()),
        revision: Some(lock["target"]["revision"].as_str().unwrap().into()),
        ..Default::default()
    };
    let coords = json!({
        "version":1, "architecture":"inkling2_loop", "streams":1,
        "source_sha256":hex::encode(Sha256::digest(source)),
        "oracle_sha256":hex::encode(Sha256::digest(oracle)),
        "layout":"dense", "index":"visit", "visits":visits
    });
    (checkpoint, coords)
}

fn target(checkpoint: &CheckpointIdentity) -> Target<'_> {
    Target {
        architecture: "inkling2_loop",
        checkpoint,
        layers: 24,
        hidden: 2304,
        residual_streams: 1,
    }
}

#[test]
fn sparse_sites_address_visits_not_slots_and_only_share_explicitly() {
    let (checkpoint, mut coords) = fixture();
    let target = target(&checkpoint);
    let mut values = vec![0.; 2304];
    values[2303] = -0.75;
    let mut identities = std::collections::HashSet::new();
    for (index, key, visits) in [
        ("visit", 0, &[0][..]),
        ("visit", 18, &[18]),
        ("visit", 47, &[47]),
        ("physical", 6, &[6, 18, 30]),
        ("physical", 18, &[42]),
        ("physical", 23, &[47]),
    ] {
        coords["index"] = json!(index);
        for hook in [WRITER, RESIDUAL] {
            for mode in ["project", "add"] {
                let meta = extended(&coords, &checkpoint, hook, mode, &values);
                let bytes = gguf(&meta, &format!("direction.{index}.{key}"), &values);
                let env = Envelope::read(&bytes, &target, None).unwrap();
                assert_eq!(env.compatibility(), Compatibility::Checkpoint);
                for logical in 0..=48 {
                    let expected = visits.contains(&logical).then_some(values.as_slice());
                    assert_eq!(
                        env.direction(logical, 0),
                        expected,
                        "{index}.{key} at {logical}"
                    );
                    assert!(env.direction(logical, 1).is_none());
                }
                assert!(identities.insert(*env.cache_identity()));
                let zero = Envelope::read(&bytes, &target, Some(0.)).unwrap();
                assert!(identities.insert(*zero.cache_identity()));
                assert!(GlpVector::from_bytes(&bytes).is_err());
            }
        }
    }
}

#[test]
fn refuses_wrong_pass_sharing_site_width_and_checkpoint_even_at_zero_dose() {
    let (checkpoint, coords) = fixture();
    let values = vec![1.; 2304];
    let refuse =
        |c: &Value, key: &str, hook: &str, mode: &str, v: &[f32], model: &CheckpointIdentity| {
            let meta = extended(c, model, hook, mode, v);
            let bytes = gguf(&meta, key, v);
            assert!(
                Envelope::read(&bytes, &target(model), Some(0.)).is_err(),
                "{key} {hook} {mode}"
            );
        };
    let key = "direction.visit.18";
    for name in [
        "direction.18",
        "direction.layer.18",
        "direction.physical.6",
        "direction.visit.48",
        "direction.visit.018",
    ] {
        refuse(&coords, name, WRITER, "add", &values, &checkpoint);
    }
    let mut bad = coords.clone();
    bad["visits"][18]["pass"] = json!(2);
    refuse(&bad, key, WRITER, "project", &values, &checkpoint);
    bad = coords.clone();
    bad["visits"].as_array_mut().unwrap().swap(18, 24);
    refuse(&bad, key, WRITER, "project", &values, &checkpoint);
    bad = coords.clone();
    bad["index"] = json!("physical");
    refuse(
        &bad,
        "direction.physical.24",
        RESIDUAL,
        "add",
        &values,
        &checkpoint,
    );
    bad["index"] = json!("layer");
    bad["visits"] = json!([]);
    refuse(
        &bad,
        "direction.layer.1",
        RESIDUAL,
        "add",
        &values,
        &checkpoint,
    );
    for (field, value) in [
        ("streams", json!(2)),
        ("layout", json!("shared")),
    ] {
        let mut wrong = coords.clone();
        wrong[field] = value;
        refuse(&wrong, key, WRITER, "project", &values, &checkpoint);
    }
    refuse(
        &coords,
        key,
        "attn_out_pre_residual",
        "add",
        &values,
        &checkpoint,
    );
    refuse(&coords, key, RESIDUAL, "multiply", &values, &checkpoint);
    refuse(
        &coords,
        key,
        RESIDUAL,
        "project",
        &values[..2303],
        &checkpoint,
    );
    assert!(Envelope::read(
        &legacy_vector(WRITER, "add", 2304),
        &target(&checkpoint),
        None
    )
    .is_err());
}

/// What a publisher ships: standard keys only, one unit direction per name.
/// Component N of `direction.N` is one, so a direction shows its own name.
fn standard(names: &[&str], meta: &[(&str, MetaValue)]) -> Vec<u8> {
    let rows: Vec<Vec<f32>> = names
        .iter()
        .map(|name| {
            let one: usize = name.parse().unwrap();
            (0..2304).map(|i| f32::from(i == one)).collect()
        })
        .collect();
    let mut buf = Cursor::new(Vec::new());
    let mut writer = GgufWriter::new(&mut buf);
    writer
        .write_header(names.len() as u64, meta.len() as u64)
        .unwrap();
    for (key, value) in meta {
        writer.write_metadata_kv(key, value).unwrap();
    }
    for name in names {
        writer
            .reserve_tensor_info(&format!("direction.{name}"), &[2304], GgmlType::F32)
            .unwrap();
    }
    writer.pad_to_alignment().unwrap();
    for (at, row) in rows.iter().enumerate() {
        writer
            .stream_tensor_payload(at, bytemuck::cast_slice(row))
            .unwrap();
    }
    writer.finalize().unwrap();
    buf.into_inner()
}

#[test]
fn a_standard_file_up_to_48_steers_pass_n_minus_1_and_others_are_refused() {
    let (checkpoint, _) = fixture();
    let count = |from: u32, to: u32| (from..=to).map(|n| n.to_string()).collect::<Vec<_>>();
    let file = |names: &[String], meta: &[(&str, MetaValue)]| {
        standard(&names.iter().map(String::as_str).collect::<Vec<_>>(), meta)
    };
    let read = |bytes: &[u8], dose| Envelope::read(bytes, &target(&checkpoint), dose);
    let mut good = header(RESIDUAL, "project");
    good.push(("general.base_model.0.name", MetaValue::String("Inkling 2 Mini Base Upload".into())));
    good.push((
        "glp.base_model",
        MetaValue::String("thinkingmachines/Inkling-2-Mini".into()),
    ));
    for names in [count(1, 48), ["7", "25", "48"].map(String::from).to_vec()] {
        let envelope = read(&file(&names, &good), None).unwrap();
        assert_eq!(envelope.alpha(), 2.0);
        assert_eq!(envelope.vector().mode, Project);
        assert_eq!(envelope.vector().hook_point, Residual);
        assert_eq!(envelope.checkpoint().slug(), Some("Inkling-2-Mini"));
        for pass in 0..48 {
            let own = envelope
                .direction(pass, 0)
                .map(|values| values.iter().position(|&x| x == 1.).unwrap().to_string());
            let name = (pass + 1).to_string();
            assert_eq!(own, names.contains(&name).then_some(name));
        }
    }
    let without = |key: &str| {
        let mut meta = good.clone();
        meta.retain(|(own, _)| *own != key);
        meta
    };
    let with = |key: &'static str, value| {
        let mut meta = without(key);
        meta.push((key, value));
        meta
    };
    let no_dose = without("glp.alpha_default");
    assert_eq!(read(&file(&count(1, 48), &no_dose), Some(0.5)).unwrap().alpha(), 0.5);
    let negative = with("glp.alpha_default", MetaValue::F32(-0.25));
    assert_eq!(read(&file(&count(1, 48), &negative), Some(0.5)).unwrap().alpha(), 0.5);
    for (names, meta, reason) in [
        (count(1, 24), &good, "no direction.48"),
        (count(1, 47), &good, "no direction.48"),
        (count(0, 47), &good, "layer 0"),
        (count(0, 48), &good, "layer 0"),
        (count(1, 49), &good, "layer 49"),
        (count(1, 48), &no_dose, "--glp-alpha"),
        (count(1, 48), &negative, "negative dose (-0.25)"),
        (count(1, 48), &with("glp.hook_point", MetaValue::String("attn_out_pre_residual".into())), "glp.hook_point"),
    ] {
        let error = read(&file(&names, meta), None).unwrap_err();
        assert!(error.downcast_ref::<Unfit>().is_some(), "{error}");
        assert!(error.to_string().contains(reason), "{error}");
    }
    // Another model is the first reason, before what does not fit because of it.
    let mut other = header("attn_res_mlp_input", "project");
    other.push(("glp.base_model", MetaValue::String("thinkingmachines/Inkling-2-Small".into())));
    let error = read(&file(&count(1, 47), &other), None).unwrap_err().to_string();
    assert!(error.starts_with("the file was made for thinkingmachines/Inkling-2-Small, but the model is"), "{error}");
    assert!(error.contains("glp.hook_point=attn_res_mlp_input"), "{error}");
    // Not the format: nothing is read as absent or as a default.
    for (names, meta) in [
        (["7", "048"].map(String::from).to_vec(), &good),
        (count(1, 48), &with("glp.alpha_default", MetaValue::String("0.5".into()))),
        (count(1, 48), &with("glp.mode", MetaValue::U32(1))),
        (count(1, 48), &with("glp.content_sha256", MetaValue::String("0".repeat(64)))),
        (count(1, 48), &with("glp.rank", MetaValue::String("2".into()))),
        (count(1, 48), &with("glp.spec_version", MetaValue::U32(0))),
    ] {
        assert!(read(&file(&names, meta), None).is_err());
    }
}
