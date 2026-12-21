use assert_cmd::Command;
use predicates::prelude::*;

fn cases() -> serde_json::Value {
    serde_json::from_str(include_str!("fixtures/glp-standard/corpus.json")).unwrap()
}

#[test]
fn inspect_reports_independent_standard_metadata_without_a_model() {
    let cases = cases();
    let root = tempfile::tempdir().unwrap();
    for case in cases["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["error"].is_null())
    {
        let name = case["name"].as_str().unwrap();
        let path = root.path().join(format!("{name}.gguf"));
        std::fs::write(
            &path,
            hex::decode(case["wire_hex"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        let output = Command::cargo_bin("hf2q")
            .unwrap()
            .args(["glp-inspect", "--json"])
            .arg(&path)
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
        for (key, value) in case["expected"].as_object().unwrap() {
            assert_eq!(&report[key], value, "{name}: {key}");
        }
        assert_eq!(report["binding"]["execution_admitted"], false);
        assert_eq!(report["binding"]["verdict"], "not_evaluated");
    }
}

#[test]
fn inspect_rejects_wrong_semantics_and_native_envelopes_as_input_errors() {
    let cases = cases();
    let root = tempfile::tempdir().unwrap();
    for case in cases["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| !case["error"].is_null())
    {
        let name = case["name"].as_str().unwrap();
        let path = root.path().join(format!("{name}.gguf"));
        std::fs::write(
            &path,
            hex::decode(case["wire_hex"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        Command::cargo_bin("hf2q")
            .unwrap()
            .args(["glp-inspect", "--json"])
            .arg(&path)
            .assert()
            .code(3)
            .stderr(
                predicate::str::contains("GLP inspection failed")
                    .and(predicate::str::contains(case["error"].as_str().unwrap())),
            );
    }
}

#[test]
fn human_inspection_distinguishes_format_from_runtime_permission() {
    let cases = cases();
    let case = cases["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "v3-fold")
        .unwrap();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("fold.gguf");
    std::fs::write(
        &path,
        hex::decode(case["wire_hex"].as_str().unwrap()).unwrap(),
    )
    .unwrap();
    Command::cargo_bin("hf2q")
        .unwrap()
        .arg("glp-inspect")
        .arg(path)
        .assert()
        .success()
        .stdout(
            predicate::str::contains("upstream GLP v3")
                .and(predicate::str::contains("hc_fold_pre_engram"))
                .and(predicate::str::contains("Content SHA-256:"))
                .and(predicate::str::contains("Binding: not evaluated")),
        );
}

#[test]
fn inspect_model_io_errors_are_command_errors_but_unknown_families_are_reports() {
    let cases = cases();
    let root = tempfile::tempdir().unwrap();
    let case = cases["cases"].as_array().unwrap().iter()
        .find(|case| case["name"] == "v1-project-explicit-dose").unwrap();
    let vector = root.path().join("vector.gguf");
    std::fs::write(&vector, hex::decode(case["wire_hex"].as_str().unwrap()).unwrap()).unwrap();
    let invalid = root.path().join("invalid.gguf");
    std::fs::write(&invalid, b"not GGUF").unwrap();
    let missing = root.path().join("missing.gguf");
    for model in [&missing, &invalid] {
        Command::cargo_bin("hf2q").unwrap()
            .args(["glp-inspect", "--json", "--model"]).arg(model).arg(&vector)
            .assert().code(3)
            .stdout(predicate::str::is_empty())
            .stderr(predicate::str::contains("target model inspection failed"));
    }
    let incomplete = root.path().join("incomplete.gguf");
    // Valid GGUF container without required model configuration.
    std::fs::write(&incomplete, hex::decode(case["wire_hex"].as_str().unwrap()).unwrap()).unwrap();
    Command::cargo_bin("hf2q").unwrap()
        .args(["glp-inspect", "--json", "--model"]).arg(&incomplete).arg(&vector)
        .assert().code(3).stderr(predicate::str::contains("general.architecture"));
    let model = root.path().join("unknown-family.gguf");
    let mut bytes = hex::decode(cases["binding_targets"]["gemma4"]["model_wire_hex"].as_str().unwrap()).unwrap();
    let offset = bytes.windows(6).position(|window| window == b"gemma4").unwrap();
    bytes[offset..offset + 6].copy_from_slice(b"other4");
    std::fs::write(&model, bytes).unwrap();
    Command::cargo_bin("hf2q").unwrap()
        .args(["glp-inspect", "--json", "--model"]).arg(&model).arg(&vector)
        .assert().success()
        .stdout(predicate::str::contains(r#""verdict": "refused""#)
            .and(predicate::str::contains("no existing GLP family contract")));
}

#[test]
fn inspect_diagnostics_escape_tensor_names_and_distinguish_unknown_dose() {
    let cases = cases();
    let root = tempfile::tempdir().unwrap();
    let case = |name| cases["cases"].as_array().unwrap().iter()
        .find(|case| case["name"] == name).unwrap();
    let escaped = root.path().join("escaped.gguf");
    std::fs::write(&escaped, hex::decode(case("escaped-tensor-coordinate")["wire_hex"].as_str().unwrap()).unwrap()).unwrap();
    Command::cargo_bin("hf2q").unwrap().arg("glp-inspect").arg(escaped)
        .assert().code(3)
        .stderr(predicate::str::contains(r"direction.2\nINJECTED")
            .and(predicate::str::contains(format!("{}INJECTED", char::from(10))).not()));
    let vector = root.path().join("unspecified.gguf");
    std::fs::write(&vector, hex::decode(case("v1-project")["wire_hex"].as_str().unwrap()).unwrap()).unwrap();
    Command::cargo_bin("hf2q").unwrap().arg("glp-inspect").arg(vector)
        .assert().success().stdout(predicate::str::contains("alpha: not declared"));
}

#[test]
fn inspect_evaluates_every_positive_against_each_pinned_model_without_enabling_execution() {
    let cases = cases();
    let root = tempfile::tempdir().unwrap();
    let targets = cases["binding_targets"]
        .as_object()
        .expect("independent target metadata fixtures");
    for (architecture, target) in targets {
        let model = root.path().join(format!("{architecture}.gguf"));
        std::fs::write(
            &model,
            hex::decode(target["model_wire_hex"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        for case in cases["cases"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|case| case["error"].is_null())
        {
            let name = case["name"].as_str().unwrap();
            let vector = root.path().join(format!("{name}.gguf"));
            std::fs::write(
                &vector,
                hex::decode(case["wire_hex"].as_str().unwrap()).unwrap(),
            )
            .unwrap();
            let output = Command::cargo_bin("hf2q")
                .unwrap()
                .args(["glp-inspect", "--json", "--model"])
                .arg(&model)
                .arg(&vector)
                .assert()
                .success()
                .get_output()
                .stdout
                .clone();
            let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
            for (key, value) in case["expected"].as_object().unwrap() {
                assert_eq!(&report[key], value, "{name}: {architecture}: {key}");
            }
            let expected = case["binding_verdicts"]
                .as_object()
                .unwrap()
                .get(architecture)
                .expect("independent verdict for every model");
            assert_eq!(
                &report["binding"]["verdict"], expected,
                "{name}: {architecture}: {}",
                report["binding"]["reason"]
            );
            assert_eq!(
                report["binding"]["execution_admitted"], false,
                "{name}: {architecture}"
            );
            assert_eq!(report["binding"]["native_verdict"],
                case["native_binding_verdicts"][architecture],
                "{name}: {architecture}: native verdict");
            assert_eq!(report["binding"]["identity"], case["binding_identities"][architecture],
                "{name}: {architecture}: bound metadata and raw tensor identity");
            assert_eq!(report["binding"]["resolved_stream_convention"],
                case["binding_identities"][architecture]["stream_convention"],
                "{name}: {architecture}: resolved stream");
        }
    }
}
