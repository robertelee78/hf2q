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
        ("source_sha256", json!("0".repeat(64))),
        ("oracle_sha256", json!("0".repeat(64))),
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
    let mut other = checkpoint.clone();
    other.revision = Some("d".repeat(40));
    // Even if the model and vector agree with each other, H must agree too.
    refuse(&coords, key, WRITER, "add", &values, &other);
    let meta = extended(&coords, &checkpoint, WRITER, "project", &values);
    assert!(Envelope::read(&gguf(&meta, key, &values), &target(&other), None).is_err());
    assert!(Envelope::read(
        &legacy_vector(WRITER, "add", 2304),
        &target(&checkpoint),
        None
    )
    .is_err());
}
