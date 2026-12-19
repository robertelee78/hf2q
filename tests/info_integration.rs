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
        .args(["--state-root", state.path().to_str().unwrap(), "info", "--model"])
        .arg(model)
        .output().unwrap()
}

#[test]
fn info_reports_all_local_shards_but_never_admits_the_v41_graph() {
    let directory = tempfile::tempdir().unwrap();
    let paths = gguf_split::split_set(directory.path(), "local-lossless");
    let output = split_info(&paths[0]);
    assert!(!output.status.success(), "metadata inspection is not serving qualification");
    assert!(output.stderr.is_empty());
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.contains("Model ID: local-lossless\n"), "{report}");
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
    assert!(report.trim_end().lines().last().unwrap().starts_with(
        "Serve support: rejected — DeepSeek V4.1 metadata/storage inspection only"
    ), "{report}");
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
    assert!(report.contains("Architecture: deepseek41 (DeepSeek V4.1 Flash (metadata only))"), "{report}");
    assert!(report.contains("Engram storage bytes: 65536 (excluded from Metal residency)"), "{report}");
    assert!(report.contains("Shard 1:") && report.contains("Body range ["), "{report}");
    assert!(report.contains("inference graph is not qualified or admitted"), "{report}");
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
    assert!(report.contains("inference graph is not qualified or admitted"), "{report}");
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
        assert!(report.trim_end().lines().last().unwrap().starts_with(
            "Serve support: rejected — DeepSeek V4.1 metadata/storage inspection only"), "{report}");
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
