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
        }
    }
}
