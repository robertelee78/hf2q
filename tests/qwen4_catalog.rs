//! Process-level ADR-069 C1 refusals. Full sparse catalogs and B1 digest
//! checks live alongside the inspector in convert::arch::qwen4exp::tests.

use assert_cmd::Command;
use predicates::str::contains;

#[test]
fn catalog_requires_acknowledgement_and_never_uses_legacy_resolution() {
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("config.json");
    let output = root.path().join("must-not-exist.gguf");
    std::fs::write(
        &config,
        br#"{"model_type":"qwen3_5_moe","architectures":["Qwen4MoeForConditionalGeneration"]}"#,
    )
    .unwrap();
    for operation in ["convert", "info"] {
        let command = || {
            let mut cmd = Command::cargo_bin("hf2q").unwrap();
            cmd.arg(operation);
            if operation == "info" {
                cmd.arg("--model");
            }
            cmd.arg(root.path())
                .args(["--experimental-catalog", "qwen4exp"]);
            cmd
        };
        command()
            .env_remove("HF2Q_UNSAFE_EXPERIMENTS")
            .assert()
            .code(3)
            .stderr(contains("requires HF2Q_UNSAFE_EXPERIMENTS=1"));
        command()
            .env("HF2Q_UNSAFE_EXPERIMENTS", "1")
            .assert()
            .code(3)
            .stderr(contains(
                "expected Qwen4MoeForConditionalGeneration / qwen4_moe",
            ));
    }
    // No flag, even with acknowledgement: never enter Qwen35 conversion.
    Command::cargo_bin("hf2q")
        .unwrap()
        .env("HF2Q_UNSAFE_EXPERIMENTS", "1")
        .arg("convert")
        .arg(root.path())
        .args(["--quant", "bf16", "-o"])
        .arg(&output)
        .assert()
        .code(3)
        .stderr(contains("qwen4_moe is catalog-only"));
    assert!(!output.exists());
}

#[test]
fn qwen4_conversion_requires_explicit_local_source_precision_and_acknowledgement() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("result.hf2q.json");
    let command = || {
        let mut cmd = Command::cargo_bin("hf2q").unwrap();
        cmd.arg("convert")
            .arg(dir.path())
            .args(["--experimental-family", "qwen4exp", "-o"])
            .arg(&output);
        cmd
    };
    command()
        .env_remove("HF2Q_UNSAFE_EXPERIMENTS")
        .args(["--quant", "bf16"])
        .assert()
        .code(3)
        .stderr(contains("requires HF2Q_UNSAFE_EXPERIMENTS=1"));
    command()
        .env("HF2Q_UNSAFE_EXPERIMENTS", "1")
        .args(["--quant", "f16"])
        .assert()
        .code(3)
        .stderr(contains("requires --quant bf16"));
    for args in [
        vec![],
        vec!["--quant", "bf16", "--mmproj"],
        vec!["--quant", "bf16", "--imatrix", "x"],
        vec!["--quant", "q8_0", "--imatrix", "x"],
        vec!["--quant", "q4_k_m", "--imatrix-corpus", "x"],
        vec!["--quant", "bf16", "--experimental-catalog", "qwen4exp"],
    ] {
        command()
            .env("HF2Q_UNSAFE_EXPERIMENTS", "1")
            .args(args)
            .assert()
            .code(2);
    }
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}
