//! Process-boundary contract for the static GGUF serving preflight.

use assert_cmd::Command;
use predicates::prelude::*;

#[path = "common/gguf_split.rs"]
mod gguf_split;
#[path = "common/split_publication.rs"]
mod split_publication;

#[test]
fn info_requires_an_explicit_local_model() {
    Command::cargo_bin("hf2q")
        .unwrap()
        .arg("info")
        .assert()
        .failure()
        .stderr(predicate::str::contains("--model"));
}

#[test]
fn info_rejects_removed_hugging_face_input_surfaces() {
    for arguments in [
        ["info", "--input", "/tmp/model"],
        ["info", "--repo", "org/model"],
    ] {
        Command::cargo_bin("hf2q")
            .unwrap()
            .args(arguments)
            .assert()
            .failure();
    }
}

#[test]
fn info_missing_model_is_a_static_preflight_rejection() {
    let state = tempfile::tempdir().unwrap();
    let root = state.path().canonicalize().unwrap();
    let assertion = Command::cargo_bin("hf2q")
        .unwrap()
        .args([
            "--state-root",
            root.to_str().unwrap(),
            "info",
            "--model",
            "/definitely/not/a/model.gguf",
        ])
        .assert()
        .failure()
        .stdout(predicate::str::contains(
            "Validation: static preflight (tensor payloads not decoded or uploaded; Metal not initialized)",
        ))
        .stdout(predicate::str::contains("Serve support: rejected"))
        .stderr(predicate::str::is_empty());
    let stdout = String::from_utf8(assertion.get_output().stdout.clone()).unwrap();
    assert!(
        stdout
            .trim_end()
            .lines()
            .last()
            .is_some_and(|line| line.starts_with("Serve support: rejected — ")),
        "rejected static preflight must end with its serve-support verdict: {stdout}"
    );
}

#[test]
fn invalid_selected_config_still_ends_with_the_info_verdict() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap().join("state");
    std::fs::create_dir(&root).unwrap();
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    let config = root.join("config.toml");
    std::fs::write(&config, b"not valid toml = [").unwrap();
    std::fs::set_permissions(&config, std::fs::Permissions::from_mode(0o600)).unwrap();
    let assertion = Command::cargo_bin("hf2q")
        .unwrap()
        .args([
            "--state-root",
            root.to_str().unwrap(),
            "info",
            "--model",
            "/definitely/not/a/model.gguf",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::is_empty());
    let stdout = String::from_utf8(assertion.get_output().stdout.clone()).unwrap();
    assert!(stdout.contains("invalid TOML"), "{stdout}");
    assert!(
        stdout
            .trim_end()
            .lines()
            .last()
            .is_some_and(|line| line.starts_with("Serve support: rejected — ")),
        "config rejection must end with the serve-support verdict: {stdout}"
    );
}

#[test]
fn info_help_matches_the_serve_planning_surface() {
    Command::cargo_bin("hf2q")
        .unwrap()
        .args(["info", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("--model"))
        .stdout(predicate::str::contains("--mmproj"))
        .stdout(predicate::str::contains("--dspark"))
        .stdout(predicate::str::contains("--glp-alpha"))
        .stdout(predicate::str::contains("--ctx"))
        .stdout(predicate::str::contains("--scheduler"))
        .stdout(predicate::str::contains("--max-slots"))
        .stdout(predicate::str::contains("--kv-cache-budget"))
        .stdout(predicate::str::contains("--kv-persist"))
        .stdout(predicate::str::contains("--kv-persist-budget"))
        .stdout(predicate::str::contains("--input").not())
        .stdout(predicate::str::contains("--repo").not());
}

#[test]
fn chat_refuses_to_send_a_local_steering_policy_to_an_external_endpoint() {
    Command::cargo_bin("hf2q")
        .unwrap()
        .args(["chat", "--url", "http://127.0.0.1:1", "--glp", "directions.gguf"])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("--glp").and(predicate::str::contains("--url")));
}

#[test]
fn info_modifiers_require_an_explicit_file_and_a_deepseek41_target() {
    let state = tempfile::tempdir().unwrap();
    let model = state.path().join("model.gguf");
    gguf_split::write_file(&model, None, &[("token_embd.weight", 32)]);
    let inspect = || {
        let mut cmd = Command::cargo_bin("hf2q").unwrap();
        cmd.arg("--state-root").arg(state.path()).args(["info", "--model"]).arg(&model);
        cmd
    };
    inspect().args(["--glp-alpha", "0"]).assert()
        .code(2).stderr(predicate::str::contains("--glp"));
    inspect()
        .args(["--kv-graft", "auto"])
        .assert()
        .failure()
        .stdout(predicate::str::contains("requires an explicit local GGUF file"));

    // Keep the header offsets intact while changing only the architecture.
    let mut bytes = std::fs::read(&model).unwrap();
    let start = bytes.windows(10).position(|s| s == b"deepseek41").unwrap();
    bytes[start..start + 10].copy_from_slice(b"qwen3vlmoe");
    std::fs::write(&model, bytes).unwrap();
    inspect()
        .arg("--kv-graft")
        .arg(&model)
        .assert()
        .failure()
        .stdout(predicate::str::contains("--kv-graft inspection requires a deepseek41 target"));
    inspect()
        .arg("--glp")
        .arg(&model)
        .args(["--glp-alpha", "0"])
        .assert()
        .failure()
        .stdout(predicate::str::contains("--glp inspection requires a deepseek41 target"));
}

#[test]
fn experimental_info_rejects_each_explicit_modifier_before_artifact_access() {
    for route in [
        ["--experimental-qwen4-ple", "cpu"],
        ["--experimental-catalog", "qwen4exp"],
        ["--experimental-catalog", "inkling2_loop"],
    ] {
        for (flag, modifiers) in [
            ("--glp", vec!["--glp", "/missing/modifier.gguf"]),
            ("--glp-alpha", vec!["--glp", "/missing/modifier.gguf", "--glp-alpha", "0"]),
            ("--kv-graft", vec!["--kv-graft", "/missing/graft.gguf"]),
            ("--dspark", vec!["--dspark", "/missing/drafter.gguf"]),
        ] {
            let state = tempfile::tempdir().unwrap();
            Command::cargo_bin("hf2q").unwrap()
                .env("HF2Q_UNSAFE_EXPERIMENTS", "1")
                .arg("--state-root").arg(state.path())
                .args(["info", "--model", "/missing/model.hf2q.json"])
                .args(route)
                .args(modifiers)
                .assert()
                .failure()
                .stderr(predicate::str::contains(format!(
                    "experimental inspection does not support {flag}"
                )));
        }
    }
}

#[test]
fn generate_kv_bits_is_a_typed_setting_not_an_environment_warning() {
    Command::cargo_bin("hf2q")
        .unwrap()
        .env_remove("HF2Q_TQ_CODEBOOK_BITS")
        .args([
            "generate",
            "--model",
            "/definitely/not/a/model.gguf",
            "--prompt",
            "test",
            "--kv-bits",
            "5",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Model not found"))
        .stderr(predicate::str::contains("investigation-only environment variables").not())
        .stderr(predicate::str::contains("HF2Q_TQ_CODEBOOK_BITS").not());
}

fn split_info(model: &std::path::Path) -> std::process::Output {
    let state = tempfile::tempdir().unwrap();
    Command::cargo_bin("hf2q").unwrap()
        .env_remove("HF2Q_UNSAFE_EXPERIMENTS")
        .args(["--state-root", state.path().to_str().unwrap(), "info", "--model"])
        .arg(model)
        .output().unwrap()
}

#[test]
fn info_reports_all_local_shards_without_activating_experimental_serving() {
    let directory = tempfile::tempdir().unwrap();
    let paths = gguf_split::split_set(directory.path(), "local-lossless");
    let output = split_info(&paths[0]);
    assert!(!output.status.success(), "metadata inspection is not serving qualification");
    assert!(output.stderr.is_empty());
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.contains("Model ID: local-lossless\n"), "{report}");
    assert!(
        report.contains("Scheduler: inflight-batched (built-in); max concurrent slots: 4 (built-in)"),
        "{report}"
    );
    assert!(report.contains("Default tool-thinking token budget: 512"), "{report}");
    let total: u64 = paths.iter().map(|path| std::fs::metadata(path).unwrap().len()).sum();
    assert!(report.contains(&format!("Model storage bytes: {total}\n")), "{report}");
    // Host-page rounding belongs to body mappings, not to excluded Engram or
    // the metadata-only first shard. There are two populated body shards.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
    assert!(report.contains(&format!("Resident body bytes: {}\n", 2 * page)), "{report}");
    assert!(report.contains("Engram storage bytes: 65536 (excluded from Metal residency)"), "{report}");
    for shard in 1..=4 {
        assert!(report.contains(&format!("Shard {shard}:")), "{report}");
    }
    assert!(report.contains("Engram range [") && report.contains("Body range ["), "{report}");
    assert!(report.contains("local identity unverified-local"), "{report}");
    assert!(report.contains("Metal not initialized"), "{report}");
    assert_missing_ack(&report);
}

fn assert_missing_ack(report: &str) {
    assert_eq!(
        report.trim_end().lines().last(),
        Some("Serve support: rejected — unqualified deepseek41 serving requires HF2Q_UNSAFE_EXPERIMENTS=1"),
        "{report}"
    );
}

#[test]
fn acknowledged_info_does_not_admit_storage_only_or_invalid_companions() {
    let directory = tempfile::tempdir().unwrap();
    let paths = gguf_split::split_set(directory.path(), "storage-only");
    let wrong = directory.path().join("wrong.gguf");
    gguf_split::write_file(&wrong, None, &[("not.a.companion", 64)]);
    for (option, reason) in [
        (None, "Resource admission: unavailable"),
        (Some("--dspark"), "DSpark"),
        (Some("--mmproj"), "deepseek41v mmproj"),
    ] {
        let mut command = Command::cargo_bin("hf2q").unwrap();
        command
            .env("HF2Q_UNSAFE_EXPERIMENTS", "1")
            .env_remove("HF2Q_DEEPSEEK41_VISION")
            .arg("--state-root")
            .arg(directory.path())
            .args(["info", "--model"])
            .arg(&paths[0])
            .args(["--ctx", "128"]);
        if let Some(option) = option {
            command.arg(option).arg(&wrong);
        }
        let output = command.output().unwrap();
        assert!(!output.status.success(), "{option:?}");
        assert!(output.stderr.is_empty(), "{option:?}");
        let report = String::from_utf8(output.stdout).unwrap();
        assert!(report.contains(reason), "{report}");
        assert!(report.contains("Metal not initialized"), "{report}");
        let verdict = report.trim_end().lines().last().unwrap();
        assert!(verdict.starts_with("Serve support: rejected — "), "{report}");
        assert!(!verdict.contains("requires HF2Q_UNSAFE_EXPERIMENTS"), "{report}");
    }
}

#[test]
fn deepseek41_rejects_loose_projector_and_invalid_modes_before_activation() {
    let directory = tempfile::tempdir().unwrap();
    let paths = gguf_split::split_set(directory.path(), "storage-only");
    let wrong = directory.path().join("loose.gguf");
    std::fs::write(&wrong, b"not a projector").unwrap();
    std::fs::copy(&wrong, directory.path().join("mmproj.gguf")).unwrap();
    for command in ["info", "serve"] {
        for (mode, reason) in [
            ("off", "requires HF2Q_DEEPSEEK41_VISION=on"),
            ("on", "explicit projector differs from the selected immutable split generation"),
            ("", "HF2Q_DEEPSEEK41_VISION must be on or off"),
            ("true", "HF2Q_DEEPSEEK41_VISION must be on or off"),
        ] {
            let output = Command::cargo_bin("hf2q").unwrap()
                .env("HF2Q_UNSAFE_EXPERIMENTS", "1")
                .env("HF2Q_DEEPSEEK41_VISION", mode)
                .arg("--state-root").arg(directory.path())
                .args([command, "--model"]).arg(&paths[0])
                .arg("--mmproj").arg(&wrong)
                .output().unwrap();
            assert!(!output.status.success(), "{command} {mode:?}");
            let report = String::from_utf8_lossy(if command == "info" {
                &output.stdout
            } else {
                &output.stderr
            });
            assert!(report.contains(reason), "{command} {mode:?}: {report}");
        }
    }
}

#[test]
fn launcher_rejects_unsafe_or_unavailable_options_before_model_inspection() {
    let directory = tempfile::tempdir().unwrap();
    let paths = gguf_split::split_set(directory.path(), "storage-only");
    let launcher = || {
        let mut cmd = Command::new("bash");
        cmd.env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap())
            .env("HF2Q_BIN", env!("CARGO_BIN_EXE_hf2q"))
            .env("MODEL", &paths[0])
            .env("CHECK_ONLY", "1")
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/scripts/serve_deepseek41_opencode.sh"
            ));
        cmd
    };
    for (setting, value, reason) in [
        ("PORT", "65536", "PORT must be"),
        ("MAX_SLOTS", "0", "--max-slots 1 through 4"),
        ("MAX_SLOTS", "5", "--max-slots 1 through 4"),
        ("SCHEDULER", "auto", "--scheduler must be"),
        ("GLP", "", "GLP requires auto or a local path"),
        ("GLP", "/definitely/missing", "GLP GGUF not readable"),
        ("GLP_ALPHA", "0", "GLP_ALPHA requires GLP"),
        ("KV_GRAFT", "auto", "KV_GRAFT requires an explicit local path"),
        ("KV_GRAFT", "/definitely/missing", "KV graft GGUF not readable"),
        ("KV_PERSIST", "", "KV_PERSIST requires an explicit directory"),
        ("KV_PERSIST", "auto", "KV_PERSIST requires an explicit directory"),
        ("KV_PERSIST_BUDGET", "2GiB", "KV_PERSIST_BUDGET requires KV_PERSIST"),
        ("VISION_MODE", "auto", "VISION_MODE must be on or off"),
        ("VISION_MODE", "", "VISION_MODE must be on or off"),
        ("HF2Q_DEEPSEEK41_VISION", "1", "must be on or off"),
        ("MMPROJ", "/definitely/missing", "mmproj GGUF not readable"),
        ("DSPARK", "/definitely/missing", "DSpark GGUF not readable"),
    ] {
        launcher()
            .env(setting, value)
            .assert()
            .code(3)
            .stdout(predicate::str::is_empty())
            .stderr(predicate::str::contains(reason));
    }
    launcher()
        .env("VISION_MODE", "off")
        .env("HF2Q_DEEPSEEK41_VISION", "on")
        .assert()
        .code(3)
        .stderr(predicate::str::contains("disagree"));
    launcher()
        .arg("--mmproj")
        .arg(&paths[1])
        .assert()
        .code(3)
        .stderr(predicate::str::contains("MMPROJ requires VISION_MODE=on"));
    launcher()
        .args(["--scheduler", "fifo-serial", "--max-slots=2"])
        .assert()
        .code(3)
        .stderr(predicate::str::contains("fifo-serial requires --max-slots 1"));
    launcher()
        .env("GLP", "auto")
        .arg("--glp")
        .arg(&paths[1])
        .arg("--glp-alpha=")
        .assert()
        .code(3)
        .stderr(predicate::str::contains("--glp-alpha requires a dose"));
    launcher()
        .arg("--kv-graft")
        .assert()
        .code(3)
        .stderr(predicate::str::contains("--kv-graft requires a path"));
    launcher()
        .arg("--kv-graft=")
        .assert()
        .code(3)
        .stderr(predicate::str::contains("KV_GRAFT requires an explicit local path"));
    launcher()
        .arg("--kv-persist")
        .assert()
        .code(3)
        .stderr(predicate::str::contains("--kv-persist requires a directory"));
    launcher()
        .arg("--kv-persist-budget")
        .assert()
        .code(3)
        .stderr(predicate::str::contains("--kv-persist-budget requires a size"));
    launcher()
        .arg("--kv-persist")
        .arg(&paths[0])
        .assert()
        .code(3)
        .stderr(predicate::str::contains("KV_PERSIST is not a directory"));
    #[cfg(target_os = "macos")]
    {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        launcher()
            .env("PORT", listener.local_addr().unwrap().port().to_string())
            .env("VISION_MODE", "on")
            .env("MMPROJ", &paths[1])
            .assert()
            .code(2)
            .stderr(predicate::str::contains("already in use"));
        for args in [
            &[][..],
            &["--max-slots", "1"],
            &["--max-slots=2"],
            &["--max-slots", "3"],
            &["--scheduler=inflight-batched", "--max-slots", "4"],
            &["--scheduler", "fifo-serial"],
        ] {
            launcher()
                .env("PORT", listener.local_addr().unwrap().port().to_string())
                .args(args)
                .assert()
                .code(2)
                .stdout(predicate::str::is_empty())
                .stderr(predicate::str::contains("already in use"));
        }
    }
}

#[test]
fn serve_refuses_unqualified_deepseek41_width_before_model_load() {
    let directory = tempfile::tempdir().unwrap();
    let paths = gguf_split::split_set(directory.path(), "storage-only");
    Command::cargo_bin("hf2q")
        .unwrap()
        .env("HF2Q_UNSAFE_EXPERIMENTS", "1")
        .arg("--state-root")
        .arg(directory.path())
        .args(["serve", "--model"])
        .arg(&paths[0])
        .args(["--max-slots", "5"])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "deepseek41 --scheduler inflight-batched requires --max-slots 1 through 4",
        ));
}

#[test]
#[ignore = "requires MODEL and a matching local 1017 GLP vector in GLP"]
fn info_glp_binds_dose_and_identity_without_metal() {
    let state = tempfile::tempdir().unwrap();
    let model = std::env::var_os("MODEL").unwrap();
    let glp = std::env::var_os("GLP").unwrap();
    let inspect = |alpha: &str| {
        let mut cmd = Command::cargo_bin("hf2q").unwrap();
        cmd.env("HF2Q_UNSAFE_EXPERIMENTS", "1")
            .env_remove("HF2Q_DEEPSEEK41_VISION")
            .env_remove("HF2Q_DEEPSEEK41_SPECULATION")
            .arg("--state-root")
            .arg(state.path())
            .args(["info", "--model"])
            .arg(&model)
            .args(["--ctx", "128", "--scheduler", "fifo-serial", "--glp"])
            .arg(&glp)
            .args(["--glp-alpha", alpha]);
        cmd
    };
    let identity = |alpha: &str| {
        let result = inspect(alpha).assert().success();
        let report = std::str::from_utf8(&result.get_output().stdout).unwrap();
        assert!(report.contains("Metal not initialized"), "{report}");
        let line = report.lines().find(|s| s.starts_with("GLP: hook=")).unwrap();
        assert!(line.contains(&format!(" alpha={alpha} layers=[")), "{line}");
        let digest = line.split_once("cache_identity=").unwrap().1.split_whitespace().next().unwrap();
        hex::decode(digest).unwrap()
    };
    assert_ne!(identity("0"), identity("1"));
    inspect("NaN")
        .assert()
        .failure()
        .stdout(
            predicate::str::contains("Serve support: rejected — GLP inspection failed:")
                .and(predicate::str::contains("finite non-negative")),
        );
}

#[test]
#[ignore = "requires MODEL (audited C9a Flash-1214) and 512 GiB M5 Ultra"]
fn g6_four_slots_charge_measured_policy_without_loosening_other_routes() {
    let state = tempfile::tempdir().unwrap();
    let model = std::env::var_os("MODEL").unwrap();
    let inspect = |context: &str, mode: &str| {
        let mut cmd = Command::cargo_bin("hf2q").unwrap();
        cmd.env("HF2Q_UNSAFE_EXPERIMENTS", "1")
            .env("HF2Q_DEEPSEEK41_EXECUTION", "served")
            .env("HF2Q_DEEPSEEK41_VISION", "on")
            .env("HF2Q_DEEPSEEK41_SPECULATION", mode)
            .env_remove("MLX_UNRETAINED_REFS")
            .env_remove("MLX_NO_RESIDENCY_SET")
            .env("HF2Q_DEEPSEEK_PREFILL_WINDOWS", "16")
            .arg("--state-root")
            .arg(state.path())
            .args(["info", "--model"])
            .arg(&model)
            .args(["--ctx", context, "--scheduler", "inflight-batched", "--max-slots", "4"]);
        cmd
    };
    for (context, mode, kv, scratch, total) in [
        ("524288", "off", 6_731_956_224u64, 85_005_287_424u64, 414_805_030_405u64),
        ("1048576", "off", 13_442_842_624, 91_716_173_824, 428_226_803_205),
        ("524288", "dspark", 6_733_529_088, 86_222_389_248, 425_415_605_637),
        ("1048576", "dspark", 13_444_415_488, 92_933_275_648, 438_837_378_437),
    ] {
        let policy = if mode == "dspark" { "four-slot DSpark policy" } else { "four-slot policy" };
        inspect(context, mode)
            .assert()
            .success()
            .stdout(predicate::str::contains("Metal not initialized"))
            .stdout(predicate::str::contains(if mode == "dspark" {
                "8192 solo text Encode or terminal Replay / 2048 joint"
            } else {
                "max aggregate prefill rows=2048"
            }))
            .stdout(predicate::str::contains(format!(
                "Planned KV for configured context and slots bytes: {kv}\n"
            )))
            .stdout(predicate::str::contains(format!(
                "Prefill scratch retained-history bound bytes: {scratch} (G6 Flash-1214 M5 Ultra {policy}"
            )))
            .stdout(predicate::str::contains(format!("Total required load bytes: {total}\n")));
        inspect(context, mode)
            .arg("--kv-cache-budget")
            .arg((kv - 1).to_string())
            .assert()
            .failure()
            .stdout(predicate::str::contains("resource_admission_failed: --kv-cache-budget"));
    }
    for (mode, key, value) in [
        ("off", "HF2Q_DEEPSEEK41_EXECUTION", "diagnostic"),
        ("off", "HF2Q_DEEPSEEK_PREFILL_WINDOWS", "32"),
        ("dspark", "HF2Q_DEEPSEEK_PREFILL_WINDOWS", "32"),
        ("dspark", "MLX_UNRETAINED_REFS", "1"),
        ("dspark", "MLX_NO_RESIDENCY_SET", "1"),
    ] {
        inspect("1048576", mode)
            .env(key, value)
            .assert()
            .failure()
            .stdout(predicate::str::contains("PROVISIONAL V4.1"))
            .stdout(predicate::str::contains("G6 Flash-1214").not());
    }
}

#[test]
#[ignore = "requires MODEL (audited C9a Flash-1214) and 512 GiB M5 Ultra"]
fn flash1214_text_defaults_preserve_plain_capacity_and_explicit_overrides() {
    let state = tempfile::tempdir().unwrap();
    let model = std::env::var_os("MODEL").unwrap();
    let inspect = || {
        let mut cmd = Command::cargo_bin("hf2q").unwrap();
        cmd.env("HF2Q_UNSAFE_EXPERIMENTS", "1")
            .env_remove("HF2Q_DEEPSEEK41_EXECUTION")
            .env_remove("HF2Q_DEEPSEEK41_SPECULATION")
            .env_remove("HF2Q_DEEPSEEK41_VISION")
            .env_remove("HF2Q_DEEPSEEK_PREFILL_WINDOWS")
            .env_remove("MLX_UNRETAINED_REFS")
            .env_remove("MLX_NO_RESIDENCY_SET")
            .arg("--state-root")
            .arg(state.path())
            .args(["info", "--model"])
            .arg(&model);
        cmd
    };
    let spec = "HF2Q_DEEPSEEK41_SPECULATION";
    let enabled = "deepseek41_execution=served (default) deepseek41_speculation=dspark (default)";
    inspect().assert().success().stdout(predicate::str::contains(enabled));
    for (context, kv, plain) in [
        ("524288", 6_733_529_088u64, 6_731_956_224u64),
        ("1048576", 13_444_415_488, 13_442_842_624),
    ] {
        let bounded = |budget: u64| {
            let mut cmd = inspect();
            cmd.args(["--ctx", context, "--kv-cache-budget", &budget.to_string()]);
            cmd
        };
        bounded(kv).assert().success()
            .stdout(predicate::str::contains(enabled))
            .stdout(predicate::str::contains("Metal not initialized"))
            .stdout(predicate::str::contains("four-slot DSpark policy"))
            .stdout(predicate::str::contains("max aggregate prefill rows=8192"))
            .stdout(predicate::str::contains(format!("Planned KV for configured context and slots bytes: {kv}\n")));
        bounded(kv - 1).env(spec, "dspark").assert().failure()
            .stdout(predicate::str::contains("resource_admission_failed: --kv-cache-budget"));
        for bytes in [kv - 1, plain] {
            bounded(bytes).assert().success()
                .stdout(predicate::str::contains("deepseek41_speculation_reason=kv-budget (fallback)"))
                .stdout(predicate::str::contains("max aggregate prefill rows=2048"))
                .stdout(predicate::str::contains(format!("Planned KV for configured context and slots bytes: {plain}\n")));
        }
        bounded(plain - 1).assert().failure()
            .stdout(predicate::str::contains("resource_admission_failed: --kv-cache-budget"));
        bounded(kv).env(spec, "off").assert().success()
            .stdout(predicate::str::contains("deepseek41_execution=served (default) deepseek41_speculation=off (env)"))
            .stdout(predicate::str::contains(format!("Planned KV for configured context and slots bytes: {plain}\n")));
    }
    inspect().args(["--ctx", "524289"]).assert().success()
        .stdout(predicate::str::contains("slots-or-context-not-qualified"))
        .stdout(predicate::str::contains("four-slot policy"));
    for slots in ["1", "2", "3", "4"] {
        let route = if matches!(slots, "1" | "4") { enabled } else { "slots-or-context-not-qualified" };
        inspect().args(["--ctx", "8192", "--max-slots", slots]).assert().success()
            .stdout(predicate::str::contains(route));
    }
    inspect().args(["--ctx", "262144"]).env("HF2Q_DEEPSEEK41_VISION", "on")
        .assert().success().stdout(predicate::str::contains("vision-not-qualified"));
    inspect().args(["--ctx", "8192"]).env("HF2Q_DEEPSEEK41_EXECUTION", "diagnostic")
        .assert().success().stdout(predicate::str::contains("diagnostic-target"));
    for key in ["MLX_UNRETAINED_REFS", "MLX_NO_RESIDENCY_SET"] {
        inspect().env(key, "1").assert().success()
            .stdout(predicate::str::contains("requires-2048-rows-and-retained-references"))
            .stdout(predicate::str::contains("four-slot policy"));
    }
}

#[test]
#[ignore = "requires MODEL (C9a Flash-1214) and KV_GRAFT (F3 Atlas D=6 C=4096)"]
fn info_charges_verified_donor_once_and_preserves_real_kv() {
    let state = tempfile::tempdir().unwrap();
    let model = std::env::var_os("MODEL").unwrap();
    let bank = std::env::var_os("KV_GRAFT").unwrap();
    let inspect = |slots: &str, context: &str, execution: &str| {
        let mut cmd = Command::cargo_bin("hf2q").unwrap();
        cmd.env("HF2Q_UNSAFE_EXPERIMENTS", "1")
            .env("HF2Q_DEEPSEEK41_EXECUTION", execution)
            .env("HF2Q_DEEPSEEK41_VISION", "off")
            .env("HF2Q_DEEPSEEK41_SPECULATION", "off")
            .arg("--state-root")
            .arg(state.path())
            .args(["info", "--model"])
            .arg(&model)
            .args(["--ctx", context, "--scheduler", "inflight-batched", "--max-slots", slots]);
        cmd
    };
    for slots in ["1", "4"] {
        let baseline = inspect(slots, "4096", "served").assert().success();
        let trained = inspect(slots, "4096", "served")
            .arg("--kv-graft")
            .arg(&bank)
            .assert()
            .success();
        let before = std::str::from_utf8(&baseline.get_output().stdout).unwrap();
        let after = std::str::from_utf8(&trained.get_output().stdout).unwrap();
        assert!(after.contains("Metal not initialized"));
        assert!(!before.contains("KV graft:"));
        assert!(after.contains(concat!(
            "KV graft: owners=4 rows=15 context=4096 shared_bytes=15360 sha256=",
            "ca4c93e9d502017b5b86abe5f7081229d99537afbe86bda2f145a7da95a62b5f"
        )));
        let amount = |text: &str, key: &str| -> u64 {
            text.lines().find_map(|s| s.strip_prefix(key)).unwrap().parse().unwrap()
        };
        for (key, added) in [
            ("Planned KV for configured context and slots bytes: ", 0),
            // The model's mapped file ranges stay fixed. The materialized
            // bank is a shared runtime allocation, not another GGUF shard.
            ("Resident body bytes: ", 0),
            ("Resource resident body bytes: ", 15360),
            ("Total required load bytes: ", 15360),
        ] {
            assert_eq!(amount(after, key), amount(before, key) + added, "{slots}: {key}");
        }
    }
    for (context, mode, reason) in [
        ("4095", "served", "incompatible graft.region."),
        ("4096", "diagnostic", "requires HF2Q_DEEPSEEK41_EXECUTION=served"),
    ] {
        inspect("1", context, mode)
            .arg("--kv-graft")
            .arg(&bank)
            .assert()
            .failure()
            .stdout(predicate::str::contains(reason));
    }
}

#[test]
#[ignore = "requires MODEL pointing to a serving-compatible lossless GGUF or split document"]
fn qualified_info_checks_exact_slot_budgets_without_metal() {
    let state = tempfile::tempdir().unwrap();
    let model = std::env::var_os("MODEL").expect("set MODEL to the local qualified lossless artifact");
    let inspect = |options: &[&str]| {
        let mut cmd = Command::cargo_bin("hf2q").unwrap();
        cmd.env_remove("HF2Q_UNSAFE_EXPERIMENTS")
            .env_remove("HF2Q_DEEPSEEK41_VISION")
            .arg("--state-root")
            .arg(state.path())
            .args(["info", "--model"])
            .arg(&model)
            .args(["--ctx", "128"])
            .args(options);
        cmd
    };
    let serial = ["--scheduler", "fifo-serial", "--max-slots", "1"];
    let accepted = inspect(&serial).assert().success();
    let report = std::str::from_utf8(&accepted.get_output().stdout).unwrap();
    assert!(report.contains("Metal not initialized"), "{report}");
    assert!(
        report.contains("Scheduler: fifo-serial (CLI); max concurrent slots: 1;"),
        "{report}"
    );
    assert!(report.contains("V4.1 shared-source KV bytes per slot:"), "{report}");
    assert_eq!(
        report.trim_end().lines().last(),
        Some("Serve support: ready (text-only; Metal admission pending)")
    );
    let per_slot: u64 = report
        .lines()
        .find_map(|line| line.strip_prefix("Planned KV for configured context and slots bytes: "))
        .unwrap()
        .parse()
        .unwrap();
    let cases: [(&[&str], u64); 5] = [
        (&serial, 1),
        (&["--max-slots", "1"], 1),
        (&["--scheduler", "inflight-batched", "--max-slots", "2"], 2),
        (&["--max-slots", "3"], 3),
        (&[], 4),
    ];
    for (options, slots) in cases {
        let bytes = per_slot * slots;
        let accepted = inspect(options)
            .arg("--kv-cache-budget")
            .arg(bytes.to_string())
            .assert()
            .success()
            .stdout(predicate::str::contains(format!(
                "Planned KV for configured context and slots bytes: {bytes}\n"
            )));
        if options != serial.as_slice() {
            accepted.stdout(predicate::str::contains("Scheduler: inflight-batched"));
        }
        inspect(options)
            .arg("--kv-cache-budget")
            .arg((bytes - 1).to_string())
            .assert()
            .failure()
            .stdout(predicate::str::contains(
                "Serve support: rejected — resource_admission_failed: --kv-cache-budget",
            ))
            .stdout(predicate::str::contains("admission remains demand-based").not());
    }
    inspect(&["--max-slots", "5"])
        .assert()
        .failure()
        .stdout(predicate::str::contains("requires --max-slots 1 through 4"));
    let disk = state.path().join("kv");
    for options in [serial.as_slice(), &["--max-slots", "4"]] {
        inspect(options)
            .arg("--kv-persist")
            .arg(&disk)
            .args(["--kv-persist-budget", "2GiB"])
            .assert()
            .success()
            .stdout(predicate::str::contains(format!("Persistent KV store: {}", disk.display())))
            .stdout(predicate::str::contains("Metal not initialized"));
    }
    assert!(!disk.exists());
}

#[test]
fn info_rejects_malformed_local_split_sets_before_storage_admission() {
    for malformed in ["missing", "non-first", "duplicate", "mismatched"] {
        let directory = tempfile::tempdir().unwrap();
        let paths = gguf_split::split_set(directory.path(), "invalid");
        let mut entry = paths[0].clone();
        match malformed {
            "missing" => std::fs::remove_file(&paths[2]).unwrap(),
            "non-first" => entry = paths[1].clone(),
            "duplicate" => gguf_split::write_file(&paths[3], Some((3, 4, 4)), &[("body.weight", 64), ("other", 32)]),
            "mismatched" => gguf_split::write_file(&paths[2], Some((2, 5, 4)), &[("body.weight", 64)]),
            _ => unreachable!(),
        }
        let output = split_info(&entry);
        assert!(!output.status.success(), "accepted {malformed}");
        assert!(output.stderr.is_empty());
        let report = String::from_utf8(output.stdout).unwrap();
        assert!(!report.contains("Resident body bytes:"), "{malformed}: {report}");
        assert!(report.trim_end().lines().last().unwrap().starts_with(
            "Serve support: rejected — GGUF header parse failed:"
        ), "{malformed}: {report}");
    }
}

#[test]
fn info_reports_pinned_unsloth_shard1_metadata_with_synthetic_body() {
    let directory = tempfile::tempdir().unwrap();
    let entry = gguf_split::official_metadata_set(directory.path());
    let output = split_info(&entry);
    assert!(!output.status.success());
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.contains("Architecture: deepseek41 (DeepSeek V4.1 Flash)"), "{report}");
    assert!(report.contains("Engram storage bytes: 65536 (excluded from Metal residency)"), "{report}");
    assert!(report.contains("Shard 1:") && report.contains("Body range ["), "{report}");
    assert_missing_ack(&report);
}

/// Parent stages only the pinned 5.8 MB metadata-only first member. All body
/// members here are synthetic: this is full-header evidence, not weight proof.
#[test]
#[ignore = "requires parent-staged HF2Q_L2_UNSLOTH_SHARD1 metadata-only member"]
fn info_inspects_complete_pinned_unsloth_shard1_metadata() {
    use sha2::{Digest, Sha256};
    let source = std::path::PathBuf::from(std::env::var_os("HF2Q_L2_UNSLOTH_SHARD1")
        .expect("stage the pinned metadata-only Unsloth first member"));
    assert_eq!(std::fs::metadata(&source).unwrap().len(), 5_780_589);
    let bytes = std::fs::read(&source).unwrap();
    assert_eq!(hex::encode(Sha256::digest(&bytes)),
        "cc15d470afcb030558bbc4d8e2ccd840182e2e95de1a95198138efe63a5fd99f");
    let header = mlx_native::gguf::GgufFile::from_file(std::fs::File::open(&source).unwrap()).unwrap();
    assert_eq!(header.tensor_count(), 0);
    assert_eq!(header.metadata_count(), 92);
    assert_eq!(header.metadata_string("general.architecture"), Some("deepseek41"));
    let count = header.metadata_u32("split.count").unwrap() as usize;
    let total = header.metadata_u32("split.tensors.count").unwrap() as usize;
    assert_eq!((count, total), (9, 1043));
    let directory = tempfile::tempdir().unwrap();
    let entry = gguf_split::member(directory.path(), "pinned", 1, count);
    std::fs::write(&entry, &bytes).unwrap();
    let names: Vec<_> = (0..total - 1).map(|i| format!("body.{i}.weight")).collect();
    let body: Vec<_> = names.iter().map(|name| (name.as_str(), 64)).collect();
    let engram = [(gguf_split::ENGRAM, 65_536)];
    for index in 1..count {
        let path = gguf_split::member(directory.path(), "pinned", index + 1, count);
        let tensors = if index == 1 { engram.as_slice() }
            else if index == count - 1 { body.as_slice() } else { &[] };
        gguf_split::write_file(&path, Some((index, count, total)), tensors);
    }
    let output = split_info(&entry);
    assert!(!output.status.success(), "full metadata remains no graph qualification");
    assert!(output.stderr.is_empty());
    let report = String::from_utf8(output.stdout).unwrap();
    println!("{report}");
    assert!(report.contains("1043 tensors"), "{report}");
    assert!(report.contains("Shard 9:") && report.contains("tensor data empty"), "{report}");
    assert!(report.contains("Engram storage bytes: 65536 (excluded from Metal residency)"), "{report}");
    let resident: u64 = report.lines().find_map(|line| line.strip_prefix("Resident body bytes: "))
        .unwrap().parse().unwrap();
    assert!(resident > 0 && resident < bytes.len() as u64, "metadata shard is not a resident floor");
    assert_missing_ack(&report);
}

#[test]
fn info_resolves_public_and_portable_split_documents_without_serving_authority() {
    for publication in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        let document = split_publication::split_document(directory.path(), publication,
            |root| gguf_split::split_set(root, "local-lossless"));
        let output = split_info(&document);
        assert!(!output.status.success(), "split membership must not admit the V4.1 graph");
        assert!(output.stderr.is_empty());
        let report = String::from_utf8(output.stdout).unwrap();
        assert!(report.contains(&format!("Split document: {}", document.display())), "{report}");
        assert!(report.contains("Split authority: unverified-local membership; payloads not authenticated"), "{report}");
        assert!(report.contains("Engram storage bytes: 65536 (excluded from Metal residency)"), "{report}");
        assert!(report.contains("Shard 4:") && report.contains("Metal not initialized"), "{report}");
        assert_missing_ack(&report);
    }
}

#[test]
fn info_split_documents_refuse_traversal_and_changed_member_size_before_admission() {
    for malformed in ["traversal", "changed-size"] {
        let directory = tempfile::tempdir().unwrap();
        let document = split_publication::split_document(directory.path(), false,
            |root| gguf_split::split_set(root, "local-lossless"));
        let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&document).unwrap()).unwrap();
        if malformed == "traversal" {
            manifest["text"]["shards"][1]["name"] = "../outside.gguf".into();
            std::fs::write(&document, serde_json::to_vec(&manifest).unwrap()).unwrap();
        } else {
            let member = directory.path().join(manifest["text"]["shards"][1]["name"].as_str().unwrap());
            std::fs::OpenOptions::new().write(true).open(member).unwrap().set_len(1).unwrap();
        }
        let output = split_info(&document);
        assert!(!output.status.success());
        let report = String::from_utf8(output.stdout).unwrap();
        assert!(!report.contains("Resident body bytes:"), "{malformed}: {report}");
        assert!(report.trim_end().lines().last().unwrap().starts_with("Serve support: rejected —"), "{malformed}: {report}");
    }
}

#[test]
fn inkling_catalog_needs_both_opt_ins_and_never_admits_a_graph() {
    let state = tempfile::tempdir().unwrap();
    let root = state.path().canonicalize().unwrap();
    let path = root.join("gemma4-Q4_K_M.gguf");
    let family = "inkling2_loop";
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend(0_u64.to_le_bytes());
    header.extend(1_u64.to_le_bytes());
    for value in ["general.architecture", family] {
        if value == family {
            header.extend(8_u32.to_le_bytes());
        }
        header.extend((value.len() as u64).to_le_bytes());
        header.extend(value.as_bytes());
    }
    header.resize(header.len().next_multiple_of(32), 0);
    std::fs::write(&path, header).unwrap();
    let cli = |command: &str| {
        let mut cmd = Command::cargo_bin("hf2q").unwrap();
        cmd.arg("--state-root").arg(&root).arg(command)
            .env_remove("HF2Q_UNSAFE_EXPERIMENTS");
        cmd
    };
    for ack in ["0", "true", "01"] {
        cli("info")
            .env("HF2Q_UNSAFE_EXPERIMENTS", ack)
            .arg("--model").arg(&path)
            .args(["--experimental-catalog", family])
            .assert().failure()
            .stderr(predicate::str::contains("requires HF2Q_UNSAFE_EXPERIMENTS=1"));
    }
    cli("info").env("HF2Q_UNSAFE_EXPERIMENTS", "1")
        .arg("--model").arg(&path).args(["--experimental-catalog", family])
        .assert().failure().stderr(predicate::str::contains("missing GGUF key hf2q.catalog.schema"));
    cli("info").env("HF2Q_UNSAFE_EXPERIMENTS", "1")
        .arg("--model").arg(&path)
        .assert().failure().stdout(predicate::str::contains("inkling2_loop): serving is not admitted"));
    cli("generate").env("HF2Q_UNSAFE_EXPERIMENTS", "1")
        .arg("--model").arg(&path).args(["--prompt", "test"])
        .assert().failure().stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("inkling2_loop): generation is not admitted"));

    let source = root.join("Inkling-2-Mini");
    std::fs::create_dir(&source).unwrap();
    std::fs::write(source.join("config.json"),
        br#"{"model_type":"inkling2_loop","architectures":["Qwen3_5ForCausalLM"]}"#).unwrap();
    cli("convert").arg(&source).args(["--experimental-catalog", family])
        .assert().failure().stderr(predicate::str::contains("requires HF2Q_UNSAFE_EXPERIMENTS=1"));
    cli("convert").env("HF2Q_UNSAFE_EXPERIMENTS", "1")
        .arg(&source).args(["--experimental-catalog", family])
        .assert().failure().stderr(predicate::str::contains("architecture/model_type conflict"));
    let output = root.join("out.gguf");
    cli("convert").env("HF2Q_UNSAFE_EXPERIMENTS", "1")
        .arg(&source).args(["--quant", "q8_0", "--output"]).arg(&output)
        .assert().failure().stderr(predicate::str::contains("inkling2_loop): weight conversion"));
    assert!(!output.exists());
}

#[test]
fn inkling_bundle_rejects_ambiguous_or_incomplete_conversion_before_publication() {
    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("model.hf2q.json");
    let convert = |profile: &str| {
        let mut cmd = Command::cargo_bin("hf2q").unwrap();
        cmd.env_remove("HF2Q_UNSAFE_EXPERIMENTS")
            .arg("convert").arg(root.path())
            .args(["--experimental-family", "inkling2_loop", "--quant", profile, "--output"])
            .arg(&output);
        cmd
    };
    let profile = "inkling2-source-preserved";
    convert(profile).assert().failure().stderr(predicate::str::contains("requires HF2Q_UNSAFE_EXPERIMENTS=1"));
    for wrong in ["bf16", "q8_0", "nvfp4"] {
        convert(wrong).env("HF2Q_UNSAFE_EXPERIMENTS", "1")
            .assert().failure().stderr(predicate::str::contains("requires --quant inkling2-source-preserved"));
    }
    convert(profile).env("HF2Q_UNSAFE_EXPERIMENTS", "1").arg("--text-only")
        .assert().failure().stderr(predicate::str::contains("requires both vision and MTP"));
    convert(profile).env("HF2Q_UNSAFE_EXPERIMENTS", "1").arg("--mmproj")
        .assert().failure().stderr(predicate::str::contains("cannot be used with"));
    assert!(!output.exists());
    assert!(!root.path().join(".hf2q-split-generations").exists());
}

#[test]
fn inkling_overlay_refuses_implicit_calibration_or_destination_substitution() {
    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("candidate.c3.gguf");
    let convert = |quant: &str, dest: &std::path::Path| {
        let mut cmd = Command::cargo_bin("hf2q").unwrap();
        cmd.env("HF2Q_UNSAFE_EXPERIMENTS", "1")
            .env_remove("HF2Q_INKLING_IMATRIX")
            .env_remove("HF2Q_INKLING_IMATRIX_SHA256")
            .arg("convert")
            .arg(root.path().join("control.hf2q.json"))
            .args(["--experimental-family", "inkling2_loop", "--quant", quant, "-o"])
            .arg(dest);
        cmd
    };
    for quant in ["Q8_0", "q6_k", "q5_k_m", "q4_k_m"] {
        convert(quant, &output).assert().code(3).stderr(predicate::str::contains("missing Inkling imatrix"));
        convert(quant, &output).env("HF2Q_INKLING_IMATRIX", root.path().join("foreign.json"))
            .assert().code(3).stderr(predicate::str::contains("missing preselection freeze"));
    }
    convert("q4_k_s", &output).assert().code(3).stderr(predicate::str::contains("unknown Inkling C3 profile"));
    convert("q8_0", &output).env_remove("HF2Q_UNSAFE_EXPERIMENTS")
        .assert().code(3).stderr(predicate::str::contains("requires HF2Q_UNSAFE_EXPERIMENTS=1"));
    for suffix in ["invalid.gguf", "source.hf2q.json"] {
        convert("q6_k", &root.path().join(suffix))
            .env("HF2Q_INKLING_IMATRIX", root.path().join("imatrix.json"))
            .env("HF2Q_INKLING_IMATRIX_SHA256", "0".repeat(64))
            .assert().code(3).stderr(predicate::str::contains("dependent .c3.gguf"));
        assert!(!root.path().join(suffix).exists());
    }
    assert!(!output.exists());
}
