use super::*;
use crate::inference::glp::{envelope::Target, CheckpointIdentity, GlpVector};

fn corpus() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/glp-standard/corpus.json"
    ))
    .unwrap()
}

#[test]
fn independent_standard_corpus_decodes_metadata_payload_identities_and_refusals() {
    let corpus = corpus();
    for case in corpus["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let bytes = hex::decode(case["wire_hex"].as_str().unwrap()).unwrap();
        let result = StandardGlp::from_bytes(&bytes);
        if let Some(expected_error) = case["error"].as_str() {
            let error = result.expect_err(name).to_string();
            assert!(
                error.contains(expected_error),
                "{name}: {error:?} must explain {expected_error:?}"
            );
        } else {
            let vector = result.expect(name);
            let report = vector.report();
            for (key, value) in case["expected"].as_object().unwrap() {
                assert_eq!(&report[key], value, "{name}: {key}");
            }
            assert_eq!(report["binding"]["execution_admitted"], false, "{name}");
            assert_eq!(report["binding"]["verdict"], "not_evaluated", "{name}");
        }
    }
}

#[test]
fn recognized_standard_formats_do_not_widen_existing_runtime_or_family_admission() {
    let corpus = corpus();
    let targets = corpus["binding_targets"]
        .as_object()
        .expect("independently pinned binding targets");
    for case in corpus["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["error"].is_null())
    {
        let name = case["name"].as_str().unwrap();
        let bytes = hex::decode(case["wire_hex"].as_str().unwrap()).unwrap();
        if let Some(expected) = case["native_load"].as_bool() {
            assert_eq!(
                GlpVector::from_bytes(&bytes).is_ok(),
                expected,
                "{name}: legacy runtime reader verdict changed"
            );
        }
        let bindings = case["binding_verdicts"]
            .as_object()
            .expect("every positive has pinned family verdicts");
        for (architecture, target) in targets {
            let checkpoint = CheckpointIdentity::default();
            let report = BindingReport::evaluate(
                &bytes,
                &Target {
                    architecture,
                    checkpoint: &checkpoint,
                    layers: u32::try_from(target["layers"].as_u64().unwrap()).unwrap(),
                    hidden: u32::try_from(target["hidden"].as_u64().unwrap()).unwrap(),
                    residual_streams: u32::try_from(target["residual_streams"].as_u64().unwrap())
                        .unwrap(),
                },
            );
            let expected = bindings
                .get(architecture)
                .expect("pinned verdict for every target");
            assert_eq!(
                report.verdict.as_str(),
                expected.as_str().unwrap(),
                "{name}: {architecture} binding: {}",
                report.reason
            );
            assert!(!report.execution_admitted, "{name}: {architecture}");
        }
    }
}

#[test]
fn asymmetric_oblique_rows_are_not_normalized_or_reinterpreted() {
    let corpus = corpus();
    let case = corpus["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "v4-oblique-grouped-digest")
        .unwrap();
    let bytes = hex::decode(case["wire_hex"].as_str().unwrap()).unwrap();
    let vector = StandardGlp::from_bytes(&bytes).unwrap();
    assert_eq!(vector.probes[0].values, [1.0, 0.0, 2.0, 0.0]);
    assert_eq!(vector.probes[1].values, [0.0, 1.0, 0.0, -3.0]);
    assert_eq!(
        vector.layer_biases[&Coordinate {
            layer: 2,
            direction: 0
        }],
        0.25
    );
    assert_eq!(
        vector.layer_biases[&Coordinate {
            layer: 2,
            direction: 1
        }],
        -0.5
    );
    assert_eq!(vector.stream_convention, Some(Stream::Concat));
    assert_eq!(vector.clamp, Clamp::Relu);
    assert_eq!(
        vector
            .directions
            .iter()
            .map(|row| row.coordinate.layer)
            .collect::<Vec<_>>(),
        [2, 2, 10, 10]
    );
}

#[test]
fn policy_identity_covers_semantics_not_only_tensor_bytes() {
    let corpus = corpus();
    let cases = corpus["cases"].as_array().unwrap();
    let read = |name| {
        let case = cases.iter().find(|case| case["name"] == name).unwrap();
        StandardGlp::from_bytes(&hex::decode(case["wire_hex"].as_str().unwrap()).unwrap()).unwrap()
    };
    let single = read("v4-stream-single");
    let mean = read("v4-stream-mean");
    let per_stream = read("v4-stream-per_stream");
    let affine = read("v4-affine-without-probes");
    assert_eq!(single.content_sha256, mean.content_sha256);
    assert_ne!(single.policy_sha256, mean.policy_sha256);
    assert_ne!(mean.policy_sha256, per_stream.policy_sha256);
    assert_ne!(mean.policy_sha256, affine.policy_sha256);
}
