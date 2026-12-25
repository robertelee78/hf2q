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
fn standard(names: impl IntoIterator<Item = u32>, hook: &str) -> Vec<u8> {
    let names: Vec<u32> = names.into_iter().collect();
    let rows: Vec<Vec<f32>> = names
        .iter()
        .map(|&name| (0..2304).map(|i| f32::from(i == name)).collect())
        .collect();
    let mut meta = header(hook, "project");
    meta.push((
        "glp.base_model",
        MetaValue::String("thinkingmachines/Inkling-2-Mini".into()),
    ));
    let mut buf = Cursor::new(Vec::new());
    let mut writer = GgufWriter::new(&mut buf);
    writer
        .write_header(names.len() as u64, meta.len() as u64)
        .unwrap();
    for (key, value) in &meta {
        writer.write_metadata_kv(key, value).unwrap();
    }
    for name in &names {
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
    let read = |bytes: &[u8]| Envelope::read(bytes, &target(&checkpoint), None);
    for names in [(1..=48).collect::<Vec<u32>>(), vec![7, 25, 48]] {
        let envelope = read(&standard(names.clone(), RESIDUAL)).unwrap();
        assert_eq!(envelope.alpha(), 2.0);
        assert_eq!(envelope.checkpoint().slug(), Some("Inkling-2-Mini"));
        for pass in 0..48 {
            let one = envelope
                .direction(pass, 0)
                .map(|values| values.iter().position(|&x| x == 1.).unwrap() as u32);
            assert_eq!(one, names.contains(&(pass + 1)).then_some(pass + 1));
        }
    }
    for (names, hook, reason) in [
        ((1..=24).collect::<Vec<u32>>(), RESIDUAL, "no direction.48"),
        ((1..=47).collect(), RESIDUAL, "no direction.48"),
        ((0..=47).collect(), RESIDUAL, "layer 0"),
        ((1..=49).collect(), RESIDUAL, "layer 49"),
        ((1..=48).collect(), "attn_out_pre_residual", "glp.hook_point"),
    ] {
        let error = read(&standard(names, hook)).unwrap_err();
        assert!(error.downcast_ref::<Unfit>().is_some());
        assert!(error.to_string().contains(reason), "{error}");
    }
}
