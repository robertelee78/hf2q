//! ADR-069 B1: bind native conversion inputs, not family or serving support.
//! Hub identities are declarations until `verify_shard` checks the actual bytes.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use serde::Deserialize;

use super::{DownloadError, ShardIntegrity};

pub(crate) const REPOSITORY: &str = "Qwen/Qwen4-35B-A3B";
pub(crate) const REVISION: &str = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
const LICENSE: &str = "apache-2.0";
pub(crate) const LOCK: &str = include_str!("../../../docs/research/adr069-hub-lock.json");
const WEIGHT_BYTES: u64 = 113_646_722_552;
const SHARDS: usize = 33;

// The complete Hub listing is checked. From tokenizer-compat/ only the merges
// and the chat template are used, copied into the GGUF for other engines;
// hf2q's own tokenizer stays the original BPE. Python sources are authenticated
// data, never executed.
pub(crate) const NATIVE_METADATA: &[&str] = &[
    "LICENSE",
    "README-tokenizer.md",
    "README.md",
    "config.json",
    "configuration.json",
    "encoding_qwen4.py",
    "generation_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processing_qwen4.py",
    "processor_config.json",
    "qwen4_detector.py",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/merges.txt",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
];

#[derive(Deserialize)]
struct Lock {
    schema: String,
    target: Target,
}

#[derive(Deserialize)]
struct Target {
    repo: String,
    revision: String,
    license: String,
    files: BTreeMap<String, Member>,
}

#[derive(Deserialize)]
struct Member {
    size: u64,
    git_blob_sha1: String,
    lfs_sha256: Option<String>,
    lfs_size: Option<u64>,
}

fn mismatch(reason: impl std::fmt::Display) -> DownloadError {
    DownloadError::InvalidRepositoryInventory {
        reason: format!("ADR-069 Qwen4 source lock: {reason}"),
    }
}

fn parse_lock(raw: &str) -> Result<BTreeMap<String, Member>, String> {
    let Lock { schema, target } = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    if schema != "hf2q.hub-reference.v1"
        || target.repo != REPOSITORY
        || target.revision != REVISION
        || target.license != LICENSE
    {
        return Err("wrong schema, publisher, revision or license".into());
    }
    let files = target.files;
    for &name in NATIVE_METADATA {
        if !files.contains_key(name) {
            return Err(format!("missing native metadata `{name}`"));
        }
    }
    let mut weight_bytes = 0_u64;
    for ordinal in 1..=SHARDS {
        let name = format!("model-{ordinal:05}-of-{SHARDS:05}.safetensors");
        let file = files
            .get(&name)
            .ok_or_else(|| format!("missing `{name}`"))?;
        weight_bytes = weight_bytes
            .checked_add(file.size)
            .ok_or("weight byte total overflow")?;
    }
    if weight_bytes != WEIGHT_BYTES
        || files.keys().filter(|n| n.ends_with(".safetensors")).count() != SHARDS
    {
        return Err("wrong safetensors inventory or total extent".into());
    }
    for (name, file) in &files {
        let is_hex = |s: &str, len| s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit());
        let valid_lfs = match (&file.lfs_sha256, file.lfs_size) {
            (Some(sha), Some(size)) => is_hex(sha, 64) && size == file.size,
            (None, None) => !name.ends_with(".safetensors") && name != "tiktoken.model",
            _ => false,
        };
        if file.size == 0 || !is_hex(&file.git_blob_sha1, 40) || !valid_lfs {
            return Err(format!("invalid size or Git/LFS identity for `{name}`"));
        }
    }
    Ok(files)
}

fn files() -> Result<&'static BTreeMap<String, Member>, DownloadError> {
    static FILES: LazyLock<Result<BTreeMap<String, Member>, String>> =
        LazyLock::new(|| parse_lock(LOCK));
    FILES.as_ref().map_err(mismatch)
}

pub(super) fn check_request(repo: &str, revision: &str) -> Result<(), DownloadError> {
    if repo.eq_ignore_ascii_case(REPOSITORY) && (repo != REPOSITORY || revision != REVISION) {
        return Err(mismatch(format_args!(
            "expected `{REPOSITORY}@{REVISION}`, got `{repo}@{revision}`"
        )));
    }
    Ok(())
}

pub(super) fn check_publisher(
    requested: &str,
    returned: &str,
    card: Option<&serde_json::Value>,
) -> Result<(), DownloadError> {
    if requested != REPOSITORY && !returned.eq_ignore_ascii_case(REPOSITORY) {
        return Ok(());
    }
    if requested != REPOSITORY || returned != REPOSITORY {
        return Err(mismatch(format_args!(
            "publisher mismatch: `{requested}` resolved to `{returned}`"
        )));
    }
    if card.and_then(|c| c.get("license")).and_then(|v| v.as_str()) != Some(LICENSE) {
        return Err(mismatch("publisher license missing or not apache-2.0"));
    }
    Ok(())
}

pub(super) fn check_inventory(
    revision: &str,
    inventory: &BTreeSet<String>,
) -> Result<(), DownloadError> {
    check_request(REPOSITORY, revision)?;
    let locked = files()?;
    if let Some(name) = locked.keys().find(|name| !inventory.contains(*name)) {
        return Err(mismatch(format_args!("Hub omitted `{name}`")));
    }
    if let Some(name) = inventory.iter().find(|name| !locked.contains_key(*name)) {
        return Err(mismatch(format_args!("unexpected Hub member `{name}`")));
    }
    Ok(())
}

// The bounded index reader returns a sorted, unique set. A valid subset would
// otherwise silently omit shards even when all referenced files exist.
pub(super) fn check_index(required: &[String]) -> Result<(), DownloadError> {
    let shards = files()?
        .keys()
        .filter(|name| name.ends_with(".safetensors"));
    if !shards.eq(required) {
        return Err(mismatch("index does not select all 33 locked shards"));
    }
    Ok(())
}

// --source-ref and --source-repo enumerate local files, not the full Hub tree.
pub(super) fn check_local_selection(selected: &[String]) -> Result<(), DownloadError> {
    let shards = files()?
        .keys()
        .filter(|name| name.ends_with(".safetensors"));
    for name in NATIVE_METADATA
        .iter()
        .copied()
        .chain(shards.map(String::as_str))
    {
        if !selected.iter().any(|s| s == name) {
            return Err(mismatch(format_args!("local source omitted `{name}`")));
        }
    }
    Ok(())
}

pub(super) fn check_record(record: &ShardIntegrity) -> Result<(), DownloadError> {
    let name = &record.filename;
    let file = files()?
        .get(name)
        .ok_or_else(|| mismatch(format_args!("unlocked file `{name}`")))?;
    // On LFS files the Git blob names the pointer, not the downloaded bytes.
    let etag = file.lfs_sha256.as_ref().unwrap_or(&file.git_blob_sha1);
    if record.bytes != file.size || !record.hf_etag.eq_ignore_ascii_case(etag) {
        return Err(mismatch(format_args!(
            "size or digest mismatch for `{name}`"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
