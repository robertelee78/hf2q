use assert_cmd::Command;
use predicates::prelude::*;

fn cases() -> serde_json::Value {
    serde_json::from_str(include_str!("fixtures/glp-standard/corpus.json")).unwrap()
}

#[test]
fn inspect_reports_independent_standard_metadata_without_a_model() {
    let cases = cases();
    let root = tempfile::tempdir().unwrap();
    for name in [
        "legacy-additive-defaults",
        "v3-fold",
        "v4-oblique-grouped-digest",
    ] {
        let case = cases["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == name)
            .unwrap();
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
    for name in [
        "unknown-mode",
        "incomplete-probes",
        "native-envelope-distinct",
        "truncated-payload",
    ] {
        let case = cases["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == name)
            .unwrap();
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
            .stderr(predicate::str::contains("GLP inspection failed"));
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
