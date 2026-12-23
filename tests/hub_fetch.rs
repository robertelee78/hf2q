use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};
use std::time::Duration;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

#[path = "common/gguf_split.rs"]
mod fixtures;
#[path = "common/split_publication.rs"]
mod publication;

const REPOSITORY: &str = "fixtures/native-set";
const REVISION: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn command(root: &Path) -> assert_cmd::Command {
    let mut command = assert_cmd::Command::cargo_bin("hf2q").unwrap();
    command
        .env("HOME", root.join("home"))
        .env("XDG_DATA_HOME", root.join("data"))
        .env("XDG_CACHE_HOME", root.join("cache"))
        .env("HF_HUB_CACHE", root.join("hub"))
        .env("HF2Q_CACHE_DIR", root.join("managed"))
        .env("HF_HUB_OFFLINE", "1")
        .timeout(Duration::from_secs(10));
    command
}

fn digest(path: &Path) -> String {
    hex::encode(Sha256::digest(fs::read(path).unwrap()))
}

fn descriptor(root: &Path, official: bool) -> Value {
    let source = root.join("source");
    fs::create_dir_all(&source).unwrap();
    let paths = if official {
        let first = fixtures::official_metadata_set(&source);
        let count: usize = first
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
            .rsplit_once("-of-")
            .unwrap()
            .1
            .parse()
            .unwrap();
        (1..=count)
            .map(|ordinal| fixtures::member(&source, "official-metadata", ordinal, count))
            .collect()
    } else {
        fixtures::split_set(&source, "native-UD-Q4_K_XL")
    };
    let snapshot = root
        .join("hub/models--fixtures--native-set/snapshots")
        .join(REVISION);
    fs::create_dir_all(&snapshot).unwrap();
    let members: Vec<_> = paths.iter().map(|path| {
        let filename = path.file_name().unwrap().to_str().unwrap();
        fs::copy(path, snapshot.join(filename)).unwrap();
        json!({"filename": filename, "bytes": fs::metadata(path).unwrap().len(), "sha256": digest(path)})
    }).collect();
    // Untrusted caller-computable framing is NOT canonical Hub authentication.
    let mut commitment = Sha256::new();
    commitment.update(b"hf2q\0authenticated-hub\0gguf-set\0v1\0");
    commitment.update((members.len() as u64).to_le_bytes());
    for member in &members {
        let filename = member["filename"].as_str().unwrap();
        commitment.update((filename.len() as u64).to_le_bytes());
        commitment.update(filename.as_bytes());
        commitment.update(member["bytes"].as_u64().unwrap().to_le_bytes());
        commitment.update(hex::decode(member["sha256"].as_str().unwrap()).unwrap());
    }
    json!({
        "repository": REPOSITORY, "revision": REVISION, "selector": "UD-Q4_K_XL",
        "members": members, "identity_sha256": hex::encode(commitment.finalize()),
    })
}

fn fetch(root: &Path, descriptor: &Value) -> Output {
    command(root)
        .args(["__fetch-hub-gguf", "--set-stdin", "--cache-root"])
        .arg(root.join("managed"))
        .write_stdin(serde_json::to_vec(descriptor).unwrap())
        .output()
        .unwrap()
}

fn local_document(root: &Path, catalog: &Value, profile: &str) {
    let source = root.join("source");
    let paths: Vec<_> = catalog["members"]
        .as_array()
        .unwrap()
        .iter()
        .map(|member| source.join(member["filename"].as_str().unwrap()))
        .collect();
    let document = publication::split_document(&source, false, |_| paths);
    let mut manifest: Value = serde_json::from_slice(&fs::read(&document).unwrap()).unwrap();
    manifest["profile"] = json!(profile);
    fs::write(document, serde_json::to_vec(&manifest).unwrap()).unwrap();
}

fn resolve_local(root: &Path, profile: &str) -> Output {
    command(root)
        .args(["serve", &format!("{REPOSITORY}:{profile}"), "--model-dir"])
        .arg(root.join("source"))
        .arg("--cache-dir")
        .arg(root.join("managed"))
        .output()
        .unwrap()
}

fn local_binding(root: &Path, profile: &str) -> (PathBuf, Value) {
    let repository = root
        .join("managed/artifact-sets")
        .join(format!("v2-{}", hex::encode(REPOSITORY.as_bytes())));
    for entry in fs::read_dir(repository).unwrap() {
        let directory = entry.unwrap().path();
        if directory
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with(".hf2q-set-")
        {
            continue;
        }
        let binding: Value =
            serde_json::from_slice(&fs::read(directory.join("binding.json")).unwrap()).unwrap();
        if binding["selector"] == profile {
            assert_eq!(binding["identity"]["kind"], "unverified-local");
            assert_eq!(binding["source"]["kind"], "local");
            return (directory, binding);
        }
    }
    panic!("missing declared-local profile binding");
}

/// The synthetic sets are complete but hold no model, which only the load finds.
const RUNTIME_REFUSAL: &str = "DeepSeek-V4.1 metadata: ";

#[test]
fn hidden_fetch_refuses_self_declared_hub_identity_despite_matching_cached_payloads_offline() {
    let root = tempfile::tempdir().unwrap();
    let catalog = descriptor(root.path(), false);
    let rejected = fetch(root.path(), &catalog);
    assert!(!rejected.status.success());
    assert!(rejected.stdout.is_empty());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("cannot authenticate"));
    assert!(!root.path().join("managed/artifact-sets").exists());
}

#[test]
fn local_operand_prepares_complete_unverified_profiles_then_refuses_runtime_and_restarts() {
    let root = tempfile::tempdir().unwrap();
    let catalog = descriptor(root.path(), false);
    local_document(root.path(), &catalog, "UD-Q4_K_XL");
    let refused = resolve_local(root.path(), "UD-Q4_K_XL");
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains(RUNTIME_REFUSAL));
    let (first_directory, first) = local_binding(root.path(), "UD-Q4_K_XL");
    let members = first["source"]["members"].as_array().unwrap();
    assert_eq!(members.len(), 4);
    for member in members {
        let path = first_directory.join(member["filename"].as_str().unwrap());
        assert!(fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(digest(&path), member["sha256"].as_str().unwrap());
    }
    local_document(root.path(), &catalog, "UD-Q4_K_M");
    let refused = resolve_local(root.path(), "UD-Q4_K_M");
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains(RUNTIME_REFUSAL));
    let (second_directory, second) = local_binding(root.path(), "UD-Q4_K_M");
    assert_eq!(first["identity"], second["identity"]);
    assert_ne!(
        first_directory, second_directory,
        "profiles sharing file_type and payloads must not alias"
    );
    let restarted = resolve_local(root.path(), "UD-Q4_K_XL");
    assert!(!restarted.status.success());
    assert!(
        String::from_utf8_lossy(&restarted.stderr).contains(RUNTIME_REFUSAL),
        "{}",
        String::from_utf8_lossy(&restarted.stderr)
    );
    assert_eq!(local_binding(root.path(), "UD-Q4_K_XL").1, first);
    let listing = command(root.path())
        .args(["cache", "list"])
        .output()
        .unwrap();
    assert!(
        listing.status.success(),
        "{}",
        String::from_utf8_lossy(&listing.stderr)
    );
    let listing = String::from_utf8(listing.stdout).unwrap();
    assert!(listing.contains("UD-Q4_K_XL") && listing.contains("UD-Q4_K_M"));
    assert!(listing.contains("unverified-local"));
}

#[test]
fn official_metadata_first_local_operand_checks_body_members_without_gaining_hub_authority() {
    let root = tempfile::tempdir().unwrap();
    let catalog = descriptor(root.path(), true);
    local_document(root.path(), &catalog, "UD-Q4_K_XL");
    let refused = resolve_local(root.path(), "UD-Q4_K_XL");
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains(RUNTIME_REFUSAL));
    let (directory, binding) = local_binding(root.path(), "UD-Q4_K_XL");
    let members = binding["source"]["members"].as_array().unwrap();
    assert_eq!(members.len(), catalog["members"].as_array().unwrap().len());
    let header = mlx_native::gguf::GgufFile::from_file(
        fs::File::open(directory.join(members[0]["filename"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    assert_eq!(
        header.metadata_string("general.architecture"),
        Some("deepseek41")
    );
    let last_path = directory.join(members.last().unwrap()["filename"].as_str().unwrap());
    let mut bytes = fs::read(&last_path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(last_path, bytes).unwrap();
    let rejected = resolve_local(root.path(), "UD-Q4_K_XL");
    assert!(!rejected.status.success());
    assert!(!String::from_utf8_lossy(&rejected.stderr).contains(RUNTIME_REFUSAL));
    assert_eq!(
        local_binding(root.path(), "UD-Q4_K_XL").1["identity"]["kind"],
        "unverified-local"
    );
    let rejected_hub_claim = fetch(root.path(), &catalog);
    assert!(!rejected_hub_claim.status.success());
    assert!(rejected_hub_claim.stdout.is_empty());
}

#[test]
fn hidden_fetch_rejects_closed_descriptor_failures_before_publication() {
    let root = tempfile::tempdir().unwrap();
    let valid = descriptor(root.path(), false);
    for failure in [
        "partial",
        "order",
        "traversal",
        "unknown",
        "revision",
        "digest",
    ] {
        let mut catalog = valid.clone();
        match failure {
            "partial" => {
                catalog["members"].as_array_mut().unwrap().pop();
            }
            "order" => catalog["members"].as_array_mut().unwrap().swap(1, 2),
            "traversal" => catalog["members"][1]["filename"] = json!("../outside.gguf"),
            "unknown" => catalog["operator_receipt"] = json!(true),
            "revision" => catalog["revision"] = json!("main"),
            "digest" => catalog["identity_sha256"] = json!("f".repeat(64)),
            _ => unreachable!(),
        }
        let rejected = fetch(root.path(), &catalog);
        assert_eq!(
            rejected.status.code(),
            Some(3),
            "{failure}: {}",
            String::from_utf8_lossy(&rejected.stderr)
        );
        assert!(rejected.stdout.is_empty());
        assert!(!root.path().join("managed/artifact-sets").exists());
    }
    for bytes in [b"{\"repository\":".as_slice(), b"{} {}".as_slice()] {
        let rejected = command(root.path())
            .args(["__fetch-hub-gguf", "--set-stdin", "--cache-root"])
            .arg(root.path().join("managed"))
            .write_stdin(bytes)
            .output()
            .unwrap();
        assert_eq!(rejected.status.code(), Some(3));
        assert!(rejected.stdout.is_empty());
    }
    let oversized = command(root.path())
        .args(["__fetch-hub-gguf", "--set-stdin", "--cache-root"])
        .arg(root.path().join("managed"))
        .write_stdin(vec![b' '; 32 * 1024 * 1024 + 1])
        .output()
        .unwrap();
    assert_eq!(oversized.status.code(), Some(3));
    assert!(oversized.stdout.is_empty());
    assert!(!root.path().join("managed/artifact-sets").exists());
}

#[test]
fn hidden_fetch_set_and_single_flags_are_mutually_exclusive_and_root_is_explicit() {
    let root = tempfile::tempdir().unwrap();
    for arguments in [
        vec!["__fetch-hub-gguf", "--set-stdin"],
        vec!["__fetch-hub-gguf", "--cache-root", "/unused"],
        vec![
            "__fetch-hub-gguf",
            "--set-stdin",
            "--cache-root",
            "/unused",
            "--artifact",
            "model.gguf",
        ],
        vec!["__fetch-hub-gguf", "--repository", REPOSITORY],
        vec![
            "__fetch-hub-gguf",
            "--set-stdin",
            "--cache-root",
            "relative",
        ],
    ] {
        let rejected = command(root.path())
            .args(arguments)
            .write_stdin(b"{}".as_slice())
            .output()
            .unwrap();
        assert!(!rejected.status.success());
        assert!(rejected.stdout.is_empty());
    }
    assert!(!root.path().join("managed/artifact-sets").exists());
}

#[test]
fn local_operand_partial_managed_binding_is_not_replaced_or_retried_as_a_download() {
    let root = tempfile::tempdir().unwrap();
    let catalog = descriptor(root.path(), false);
    local_document(root.path(), &catalog, "UD-Q4_K_XL");
    let prepared_but_refused = resolve_local(root.path(), "UD-Q4_K_XL");
    assert!(!prepared_but_refused.status.success());
    assert!(String::from_utf8_lossy(&prepared_but_refused.stderr).contains(RUNTIME_REFUSAL));
    let (directory, complete) = local_binding(root.path(), "UD-Q4_K_XL");
    let binding = directory.join("binding.json");
    fs::write(&binding, b"{\"schema_version\":").unwrap();
    let rejected = resolve_local(root.path(), "UD-Q4_K_XL");
    assert!(!rejected.status.success());
    assert!(!String::from_utf8_lossy(&rejected.stderr).contains(RUNTIME_REFUSAL));
    assert_eq!(fs::read(binding).unwrap(), b"{\"schema_version\":");
    for member in complete["source"]["members"].as_array().unwrap() {
        assert!(directory
            .join(member["filename"].as_str().unwrap())
            .is_file());
    }
}

#[test]
fn cancelling_hidden_set_fetch_before_descriptor_eof_cannot_publish_a_partial_set() {
    let root = tempfile::tempdir().unwrap();
    let catalog = descriptor(root.path(), false);
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_hf2q"))
        .args(["__fetch-hub-gguf", "--set-stdin", "--cache-root"])
        .arg(root.path().join("managed"))
        .env("HOME", root.path().join("home"))
        .env("HF_HUB_CACHE", root.path().join("hub"))
        .env("HF_HUB_OFFLINE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(&serde_json::to_vec(&catalog).unwrap())
        .unwrap();
    // Keep stdin open: even valid JSON is not a complete bounded request until
    // EOF. Cancellation therefore cannot race into payload publication.
    assert!(child.try_wait().unwrap().is_none());
    child.kill().unwrap();
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(!root.path().join("managed/artifact-sets").exists());
}
