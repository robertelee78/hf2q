//! Read exactly the B1 metadata extents; never mmap or hash a payload here.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::core::bounded_file::{read_bounded_regular_nofollow, StableRegularFile};
use crate::input::config_parser::qwen4;
use crate::input::hf_download::qwen4::{LOCK, REPOSITORY, REVISION};

use super::catalog::Catalog;

#[derive(Deserialize)]
struct Lock {
    target: Target,
}

#[derive(Deserialize)]
struct Target {
    repo: String,
    revision: String,
    files: BTreeMap<String, Member>,
    headers: BTreeMap<String, Header>,
}

#[derive(Deserialize)]
struct Member {
    size: u64,
    sha256: Option<String>,
}

#[derive(Deserialize)]
struct Header {
    header_bytes: usize,
    header_sha256: String,
    tensor_bytes: u64,
}

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
    metadata: IndexMetadata,
}

#[derive(Deserialize)]
struct IndexMetadata {
    // This checkpoint writes an integral byte count as a JSON float.
    total_size: f64,
}

#[derive(Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct Directory {
    #[serde(rename = "__metadata__")]
    metadata: BTreeMap<String, String>,
    #[serde(flatten)]
    tensors: BTreeMap<String, TensorInfo>,
}

fn check_hash(bytes: &[u8], expected: &str, name: &str) -> Result<()> {
    ensure!(format!("{:x}", Sha256::digest(bytes)) == expected, "{name}: ADR-069 B1 SHA-256 mismatch");
    Ok(())
}

fn metadata<T>(root: &Path, target: &Target, name: &str, parse: impl FnOnce(&[u8]) -> Result<T>) -> Result<T> {
    let member = &target.files[name];
    let bytes = read_bounded_regular_nofollow(&root.join(name), member.size * 2)?
        .with_context(|| format!("missing, oversized or unstable {name}"))?;
    let value = parse(&bytes)?;
    check_hash(&bytes, member.sha256.as_deref().context("missing B1 metadata hash")?, name)?;
    Ok(value)
}

pub(super) fn inspect(root: &Path) -> Result<Catalog> {
    let target = serde_json::from_str::<Lock>(LOCK)?.target;
    ensure!(target.repo == REPOSITORY && target.revision == REVISION && target.headers.len() == 33,
        "wrong Qwen4 B1 target or shard inventory");
    let plan = metadata(root, &target, "config.json", qwen4::parse)?;
    let catalog = Catalog::new(&plan)?;
    let mut expected = catalog.sources()?;
    let mut index: Index = metadata(root, &target, "model.safetensors.index.json", |bytes| {
        serde_json::from_slice(bytes).context("Qwen4 safetensors index")
    })?;
    ensure!(index.metadata.total_size == 113_646_523_896.0 && index.weight_map.len() == 1466,
        "Qwen4 index: wrong total_size or tensor count");
    for item in std::fs::read_dir(root)? {
        let name = item?.file_name();
        if name.as_encoded_bytes().ends_with(b".safetensors") {
            ensure!(name.to_str().is_some_and(|s| target.headers.contains_key(s)), "unexpected Qwen4 shard {name:?}");
        }
    }
    let mut bytes = Vec::new();
    let mut total = 0;
    for (name, header) in &target.headers {
        let source = StableRegularFile::open_exact(&root.join(name), target.files[name].size)?
            .with_context(|| format!("{name}: missing, non-regular or wrong safetensors file extent"))?;
        let mut file = source.try_clone()?;
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix).with_context(|| format!("{name} header length"))?;
        ensure!(u64::from_le_bytes(prefix) == header.header_bytes as u64,
            "{name}: wrong safetensors header length");
        ensure!(target.files[name].size == 8 + header.header_bytes as u64 + header.tensor_bytes,
            "{name}: wrong safetensors file extent");
        bytes.resize(header.header_bytes, 0);
        file.read_exact(&mut bytes)?;
        ensure!(source.is_stable()?, "{name}: source changed during inspection");
        check_hash(&bytes, &header.header_sha256, name)?;
        let dir: Directory = serde_json::from_slice(&bytes).with_context(|| format!("{name} header"))?;
        ensure!(dir.metadata.get("format").is_some_and(|v| v == "pt"), "{name}: expected pt safetensors");
        let mut ranges = Vec::with_capacity(dir.tensors.len());
        for (key, info) in dir.tensors {
            ensure!(index.weight_map.remove(&key).as_ref() == Some(name), "{name}: index mismatch for {key}");
            let (shape, dtype) = expected.remove(key.as_str())
                .with_context(|| format!("unexpected or duplicate Qwen4 tensor {key}"))?;
            ensure!(info.dtype == dtype && info.shape == shape,
                "{key}: expected {dtype} {shape:?}, got {} {:?}", info.dtype, info.shape);
            let [start, end] = info.data_offsets;
            let size = shape.iter().product::<usize>() as u64 * if dtype == "I64" { 8 } else { 2 };
            ensure!(end.checked_sub(start) == Some(size), "{key}: wrong byte extent");
            ranges.push((start, end));
        }
        ranges.sort_unstable();
        let mut cursor = 0;
        for (start, end) in ranges {
            ensure!(start == cursor, "{name}: tensor gap or overlap at {cursor}");
            cursor = end;
        }
        ensure!(cursor == header.tensor_bytes, "{name}: tensor data length mismatch");
        total += cursor;
    }
    ensure!(total == 113_646_523_896 && index.weight_map.is_empty() && expected.is_empty(),
        "incomplete Qwen4 checkpoint; first missing tensor: {:?}", expected.keys().next());
    Ok(catalog)
}
