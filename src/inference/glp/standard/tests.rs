use super::*;
use crate::inference::glp::{
    envelope::{Envelope, Target},
    CheckpointIdentity, GlpMode, GlpVector,
};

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
        let standard = StandardGlp::from_bytes(&bytes).unwrap();
        let bindings = case["binding_verdicts"]
            .as_object()
            .expect("every positive has pinned family verdicts");
        for (architecture, target) in targets {
            let checkpoint = CheckpointIdentity::default();
            let target = Target {
                architecture,
                checkpoint: &checkpoint,
                layers: u32::try_from(target["layers"].as_u64().unwrap()).unwrap(),
                hidden: u32::try_from(target["hidden"].as_u64().unwrap()).unwrap(),
                residual_streams: u32::try_from(target["residual_streams"].as_u64().unwrap())
                    .unwrap(),
            };
            let native = Envelope::read(&bytes, &target, None);
            assert_eq!(
                native.is_ok(),
                case["native_binding_verdicts"][architecture] == "supported",
                "{name}: {architecture}: actual native binder"
            );
            if let Ok(envelope) = native {
                let bound = envelope.vector();
                assert_eq!(
                    bound.mode == GlpMode::Project,
                    standard.mode == Mode::Project
                );
                assert_eq!(bound.hook_point.as_str(), standard.hook.as_str());
                assert_eq!(bound.derived_at, standard.derived_at);
                assert_eq!(bound.rank, standard.rank);
                assert_eq!(bound.width, standard.width);
                assert_eq!(bound.layers.len(), standard.directions.len());
                for ((&layer, values), row) in bound.layers.iter().zip(&standard.directions) {
                    assert_eq!(
                        row.coordinate,
                        Coordinate {
                            layer,
                            direction: 0
                        }
                    );
                    assert_eq!(
                        values
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        row.values
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        "{name}: {architecture}: actual bound raw F32 bytes"
                    );
                    let streams = if standard.hook == Hook::ResidualStreamPostLayer {
                        target.residual_streams
                    } else {
                        1
                    };
                    for stream in 0..streams {
                        assert_eq!(
                            envelope
                                .direction(layer, stream)
                                .unwrap()
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>(),
                            row.values
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>(),
                            "{name}: {architecture}: actual bound layer/stream coordinates"
                        );
                    }
                }
                if let Some(alpha) = standard.alpha_default {
                    assert_eq!(bound.alpha_default.to_bits(), alpha.to_bits());
                    assert_eq!(envelope.alpha().to_bits(), alpha.to_bits());
                }
            }
            let report = BindingReport::evaluate(&bytes, &target, &standard);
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
            assert_eq!(
                report.native_verdict.as_str(),
                case["native_binding_verdicts"][architecture]
                    .as_str()
                    .unwrap(),
                "{name}: {architecture}: unchanged native binding"
            );
            if architecture == "deepseek4"
                && standard.hook == Hook::ResidualStreamPostLayer
                && standard.alpha_default.is_some()
                && report.native_verdict == BindingVerdict::Supported
            {
                assert_eq!(report.verdict, BindingVerdict::Refused);
                assert!(report.reason.contains("mean") && report.reason.contains("per_stream"));
                assert!(report.resolved_stream_convention.is_none());
            }
            assert_eq!(
                serde_json::to_value(&report.identity).unwrap(),
                case["binding_identities"][architecture],
                "{name}: {architecture}: bound identity"
            );
            assert_eq!(
                serde_json::to_value(report.resolved_stream_convention).unwrap(),
                case["binding_identities"][architecture]["stream_convention"],
                "{name}: {architecture}: stream resolution"
            );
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
fn semantic_crosscheck_refuses_disagreement_after_native_success() {
    let corpus = corpus();
    let case = corpus["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "v1-project-explicit-dose")
        .unwrap();
    let bytes = hex::decode(case["wire_hex"].as_str().unwrap()).unwrap();
    let checkpoint = CheckpointIdentity::default();
    let target = Target {
        architecture: "qwen35",
        checkpoint: &checkpoint,
        layers: 16,
        hidden: 4,
        residual_streams: 1,
    };
    let mutations: &[fn(&mut StandardGlp)] = &[
        |v| v.mode = Mode::Add,
        |v| v.hook = Hook::FfnOutPreResidual,
        |v| v.derived_at = Some("different".into()),
        |v| v.alpha_default = None,
        |v| v.alpha_default = Some(0.0),
        |v| v.rank = 2,
        |v| v.width = 8,
        |v| v.clamp = Clamp::Relu,
        |v| v.stream_convention = Some(Stream::PerStream),
        |v| v.dir_scales[0] = 2.0,
        |v| {
            v.layer_scales.insert(2, 2.0);
        },
        |v| v.directions[0].coordinate.layer = 3,
        |v| v.directions[0].coordinate.direction = 1,
        |v| v.directions[0].values[1] = -0.0,
        |v| v.directions[0].sha256 = "0".repeat(64),
        |v| v.directions.clear(),
    ];
    for mutate in mutations {
        let mut vector = StandardGlp::from_bytes(&bytes).unwrap();
        mutate(&mut vector);
        let report = BindingReport::evaluate(&bytes, &target, &vector);
        assert_eq!(report.native_verdict, BindingVerdict::Supported);
        assert_eq!(report.verdict, BindingVerdict::Refused, "{}", report.reason);
        assert!(report.identity.is_none());
    }
}

#[test]
fn policy_identity_ignores_diagnostic_norms_but_preserves_exact_f32_bits() {
    let corpus = corpus();
    let read = |name| {
        let case = corpus["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == name)
            .unwrap();
        StandardGlp::from_bytes(&hex::decode(case["wire_hex"].as_str().unwrap()).unwrap()).unwrap()
    };
    let mut absent = read("v1-project");
    let declared = read("v1-project-explicit-dose");
    let zero = read("v1-project-zero-dose");
    let negative_zero = read("v1-project-negative-zero-dose");
    assert_eq!(absent.alpha_default, None);
    assert_eq!(declared.alpha_default, Some(1.0));
    assert_eq!(zero.alpha_default.unwrap().to_bits(), 0.0f32.to_bits());
    assert_eq!(
        negative_zero.alpha_default.unwrap().to_bits(),
        (-0.0f32).to_bits()
    );
    assert_eq!(absent.content_sha256, declared.content_sha256);
    assert_ne!(absent.policy_sha256, declared.policy_sha256);
    assert_ne!(zero.policy_sha256, negative_zero.policy_sha256);
    let original = absent.policy_sha256.clone();
    absent.directions[0].norm = 12345.0;
    absent.seal_policy();
    assert_eq!(absent.policy_sha256, original);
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
