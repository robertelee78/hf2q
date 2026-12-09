use std::io::Write;
use std::path::{Path, PathBuf};

pub const ENGRAM: &str = "per_layer_token_embd.weight";

fn string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn integer(out: &mut Vec<u8>, key: &str, value: u64) {
    string(out, key);
    out.extend_from_slice(&4_u32.to_le_bytes());
    out.extend_from_slice(&u32::try_from(value).unwrap().to_le_bytes());
}

fn text(out: &mut Vec<u8>, key: &str, value: &str) {
    string(out, key);
    out.extend_from_slice(&8_u32.to_le_bytes());
    string(out, value);
}

pub fn write_file(path: &Path, split: Option<(usize, usize, usize)>, tensors: &[(&str, usize)]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(if split.is_some() { 6_u64 } else { 3_u64 }).to_le_bytes());
    text(&mut out, "general.architecture", "deepseek41");
    integer(&mut out, "deepseek41.context_length", 1_048_576);
    // An existing diagnostic quant: architecture is still independently gated.
    integer(&mut out, "general.file_type", 15);
    if let Some((index, count, total)) = split {
        integer(&mut out, "split.no", index as u64);
        integer(&mut out, "split.count", count as u64);
        integer(&mut out, "split.tensors.count", total as u64);
    }
    let mut offset = 0_u64;
    for (name, bytes) in tensors {
        assert!(*bytes > 0 && bytes % 4 == 0);
        string(&mut out, name);
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.extend_from_slice(&(*bytes as u64 / 4).to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes()); // F32
        out.extend_from_slice(&offset.to_le_bytes());
        offset += (*bytes as u64).div_ceil(32) * 32;
    }
    out.resize(out.len().div_ceil(32) * 32, 0);
    for (_, bytes) in tensors {
        let end = out.len() + bytes;
        out.resize(end, 0);
        out.resize(out.len().div_ceil(32) * 32, 0);
    }
    std::fs::File::create(path)
        .unwrap()
        .write_all(&out)
        .unwrap();
}

pub fn member(root: &Path, prefix: &str, entry: usize, count: usize) -> PathBuf {
    root.join(format!("{prefix}-{entry:05}-of-{count:05}.gguf"))
}

pub fn split_set(root: &Path, prefix: &str) -> Vec<PathBuf> {
    let paths: Vec<_> = (1..=4)
        .map(|entry| member(root, prefix, entry, 4))
        .collect();
    // Metadata-only first shard; Engram is deliberately NOT the last shard.
    write_file(&paths[0], Some((0, 4, 4)), &[]);
    write_file(&paths[1], Some((1, 4, 4)), &[(ENGRAM, 65_536)]);
    write_file(&paths[2], Some((2, 4, 4)), &[("body.weight", 64)]);
    write_file(
        &paths[3],
        Some((3, 4, 4)),
        &[
            ("output.weight", 68),
            ("per_layer_token_embd.weight.extra", 32),
        ],
    );
    paths
}

/// The pinned fixture is an unchanged, bounded prefix containing the first 63
/// complete metadata records, not a whole Unsloth header or any real weights.
/// Keep those metadata bytes intact in a synthetic metadata-only first shard.
pub fn official_metadata_set(root: &Path) -> PathBuf {
    use mlx_native::gguf::GgufFile;
    let prefix = include_bytes!("../fixtures/deepseek41/engram-shard1.gguf-prefix");
    let mut first = prefix.to_vec();
    first[16..24].copy_from_slice(&63_u64.to_le_bytes());
    let inspection = root.join("metadata-inspection.gguf");
    let mut padded = first.clone();
    padded.resize(padded.len().div_ceil(32) * 32, 0);
    std::fs::write(&inspection, padded).unwrap();
    let header = GgufFile::from_file(std::fs::File::open(&inspection).unwrap()).unwrap();
    assert_eq!(
        header.metadata_string("general.architecture"),
        Some("deepseek41")
    );
    let integer_value = |key| {
        header.metadata(key).map(|value| match value {
            mlx_native::gguf::MetadataValue::Uint64(value) => usize::try_from(*value).unwrap(),
            mlx_native::gguf::MetadataValue::Int64(value) => usize::try_from(*value).unwrap(),
            _ => value.as_u32().unwrap() as usize,
        })
    };
    let count = integer_value("split.count").unwrap_or(4);
    let total = integer_value("split.tensors.count").unwrap_or(2);
    assert!(count >= 3 && total >= 2);
    let mut records = 63_u64;
    for (key, value) in [
        ("split.no", 0),
        ("split.count", count),
        ("split.tensors.count", total),
    ] {
        if header.metadata(key).is_none() {
            integer(&mut first, key, value as u64);
            records += 1;
        }
    }
    first[16..24].copy_from_slice(&records.to_le_bytes());
    first.resize(first.len().div_ceil(32) * 32, 0);
    let entry = member(root, "official-metadata", 1, count);
    std::fs::write(&entry, first).unwrap();
    let names: Vec<_> = (0..total - 1).map(|i| format!("body.{i}.weight")).collect();
    let tensors: Vec<_> = names.iter().map(|name| (name.as_str(), 64)).collect();
    let engram = [(ENGRAM, 65_536)];
    for index in 1..count {
        let path = member(root, "official-metadata", index + 1, count);
        let tensor_slice = if index == 1 {
            engram.as_slice()
        } else if index == count - 1 {
            tensors.as_slice()
        } else {
            &[]
        };
        write_file(&path, Some((index, count, total)), tensor_slice);
    }
    entry
}
