//! Bounded C1 inspection and retained descriptors for C2. Only conversion
//! hashes payloads. Exact source profiles share one header/extent validator.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::core::bounded_file::{read_bounded_regular_nofollow, StableRegularFile};
use crate::core::qwen4_encoding::TOKENIZER_FILES;
use crate::core::split_artifact::BundleFileRecord;
use crate::input::config_parser::qwen4;
use crate::input::hf_download::qwen4::{LOCK, NATIVE_METADATA, REPOSITORY, REVISION};

use super::catalog::{Catalog, Profile};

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
    lfs_sha256: Option<String>,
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
    #[serde(default, rename = "__metadata__")]
    metadata: BTreeMap<String, String>,
    #[serde(flatten)]
    tensors: BTreeMap<String, TensorInfo>,
}

fn check_hash(bytes: &[u8], expected: &str, name: &str) -> Result<()> {
    ensure!(
        format!("{:x}", Sha256::digest(bytes)) == expected,
        "{name}: ADR-069 B1 SHA-256 mismatch"
    );
    Ok(())
}

fn metadata<T>(
    root: &Path,
    target: &Target,
    name: &str,
    parse: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    let member = &target.files[name];
    let bytes = read_bounded_regular_nofollow(&root.join(name), member.size * 2)?
        .with_context(|| format!("missing, oversized or unstable {name}"))?;
    let value = parse(&bytes)?;
    check_hash(
        &bytes,
        member
            .sha256
            .as_deref()
            .context("missing B1 metadata hash")?,
        name,
    )?;
    Ok(value)
}

const B2_METADATA: &[&str] = &[
    "LICENSE",
    "config.json",
    "model.safetensors.index.json",
    "generation_config.json",
    "tiktoken.model",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
];

fn target(p: Profile) -> Result<Target> {
    let mut target = serde_json::from_str::<Lock>(LOCK)?.target;
    ensure!(
        target.repo == REPOSITORY && target.revision == REVISION && target.headers.len() == 33,
        "wrong Qwen4 B1 target or shard inventory"
    );
    if p == Profile::B2 {
        // scripts/adr069_oracle, verified second capture. Never infer this
        // profile from a small shape, file name, or user-supplied manifest.
        target
            .files
            .retain(|name, _| B2_METADATA.contains(&name.as_str()));
        for (name, size, hash) in [
            (
                "config.json",
                3004,
                "7b0390e4c4ae219d4cac210102544703d1eaefd0646fdc0e06e58d6521c00c15",
            ),
            (
                "model.safetensors.index.json",
                13381,
                "3c5cb607ed79b6558286fc56fa37b051cbb263fd818fe851ea59fcfbc6b8af71",
            ),
        ] {
            target.files.insert(
                name.into(),
                Member {
                    size,
                    sha256: Some(hash.into()),
                    lfs_sha256: None,
                },
            );
        }
        target.files.insert(
            "model.safetensors".into(),
            Member {
                size: 16_108_976,
                lfs_sha256: Some(
                    "476f4d9a9c532ec61590822cc17b42803b2157b937d6a7fb5adacc334141e2c9".into(),
                ),
                sha256: None,
            },
        );
        target.headers = BTreeMap::from([(
            "model.safetensors".into(),
            Header {
                header_bytes: 20752,
                header_sha256: "7bc8fa1bb95590d3fb7cb650dbf5f7021bc5b96f752dbde1a4ba41d758d3bf21"
                    .into(),
                tensor_bytes: 16_088_216,
            },
        )]);
    }
    Ok(target)
}

pub(super) fn pins(p: Profile) -> Result<Vec<BundleFileRecord>> {
    let target = target(p)?;
    let mut files = Vec::new();
    for name in p
        .pick(NATIVE_METADATA, B2_METADATA)
        .iter()
        .copied()
        .chain(target.headers.keys().map(String::as_str))
    {
        let file = &target.files[name];
        files.push(BundleFileRecord {
            name: name.into(),
            bytes: file.size,
            sha256: file
                .lfs_sha256
                .as_ref()
                .or(file.sha256.as_ref())
                .context("missing source digest")?
                .clone(),
        });
    }
    Ok(files)
}

pub(super) struct Source {
    pub catalog: Catalog,
    pub shards: BTreeMap<String, StableRegularFile>,
    pub tensors: BTreeMap<String, (usize, u64)>,
    pub files: Vec<std::fs::File>,
}

pub(super) fn verify_shards(
    shards: &mut BTreeMap<String, StableRegularFile>,
    records: &[BundleFileRecord],
) -> Result<()> {
    for (name, file) in shards {
        let record = records
            .iter()
            .find(|record| record.name == *name)
            .with_context(|| format!("missing source identity for {name}"))?;
        ensure!(
            file.sha256()?.as_deref() == Some(record.sha256.as_str()),
            "{name}: Qwen4 source SHA-256 mismatch or source changed"
        );
    }
    Ok(())
}

impl Source {
    pub fn check_stable(&self) -> Result<()> {
        for (name, file) in &self.shards {
            ensure!(
                file.is_stable()?,
                "Qwen4 shard changed during conversion: {name}"
            );
        }
        Ok(())
    }
}

pub(super) fn tokenizer(root: &Path, p: Profile) -> Result<Vec<(&'static str, String)>> {
    let target = target(p)?;
    let mut fields = Vec::with_capacity(3);
    for &name in p.pick(NATIVE_METADATA, B2_METADATA) {
        let member = &target.files[name];
        let bytes = read_bounded_regular_nofollow(&root.join(name), member.size)?
            .with_context(|| format!("missing, oversized or unstable {name}"))?;
        check_hash(
            &bytes,
            member.sha256.as_deref().context("missing metadata hash")?,
            name,
        )?;
        if let Some(&(_, key)) = TOKENIZER_FILES.iter().find(|(file, _)| *file == name) {
            fields.push((key, String::from_utf8(bytes)?));
        }
    }
    ensure!(
        fields.len() == TOKENIZER_FILES.len(),
        "missing original Qwen4 tokenizer"
    );
    fields.sort_by_key(|(key, _)| TOKENIZER_FILES.iter().position(|(_, k)| k == key));
    Ok(fields)
}

pub(super) fn inspect(root: &Path) -> Result<Catalog> {
    Ok(load(root, Profile::B1)?.catalog)
}

pub(super) fn load(root: &Path, p: Profile) -> Result<Source> {
    let target = target(p)?;
    let plan = metadata(root, &target, "config.json", |bytes| match p {
        Profile::B1 | Profile::Q8 | Profile::Q4 => qwen4::parse(bytes),
        Profile::B2 => Ok(qwen4::plan()), // exact B2 config digest checked by metadata()
    })?;
    let catalog = Catalog::for_profile(&plan, p)?;
    let mut shards = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    let mut files = Vec::with_capacity(target.headers.len());
    let mut expected = catalog.sources()?;
    let mut index: Index = metadata(root, &target, "model.safetensors.index.json", |bytes| {
        serde_json::from_slice(bytes).context("Qwen4 safetensors index")
    })?;
    let total_size = p.pick(113_646_523_896u64, 16_088_216);
    ensure!(
        index.metadata.total_size == total_size as f64 && index.weight_map.len() == expected.len(),
        "Qwen4 index: wrong total_size or tensor count"
    );
    for item in std::fs::read_dir(root)? {
        let name = item?.file_name();
        if name.as_encoded_bytes().ends_with(b".safetensors") {
            ensure!(
                name.to_str()
                    .is_some_and(|s| target.headers.contains_key(s)),
                "unexpected Qwen4 shard {name:?}"
            );
        }
    }
    let mut bytes = Vec::new();
    let mut total = 0;
    for (name, header) in &target.headers {
        let source = StableRegularFile::open_exact(&root.join(name), target.files[name].size)?
            .with_context(|| {
                format!("{name}: missing, non-regular or wrong safetensors file extent")
            })?;
        let mut file = source.try_clone()?;
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)
            .with_context(|| format!("{name} header length"))?;
        ensure!(
            u64::from_le_bytes(prefix) == header.header_bytes as u64,
            "{name}: wrong safetensors header length"
        );
        ensure!(
            target.files[name].size == 8 + header.header_bytes as u64 + header.tensor_bytes,
            "{name}: wrong safetensors file extent"
        );
        bytes.resize(header.header_bytes, 0);
        file.read_exact(&mut bytes)?;
        ensure!(
            source.is_stable()?,
            "{name}: source changed during inspection"
        );
        check_hash(&bytes, &header.header_sha256, name)?;
        let dir: Directory =
            serde_json::from_slice(&bytes).with_context(|| format!("{name} header"))?;
        let format_ok = match p {
            Profile::B1 | Profile::Q8 | Profile::Q4 => {
                dir.metadata.get("format").is_some_and(|v| v == "pt")
            }
            Profile::B2 => dir.metadata.is_empty(),
        };
        ensure!(format_ok, "{name}: unexpected safetensors metadata");
        let mut ranges = Vec::with_capacity(dir.tensors.len());
        for (key, info) in dir.tensors {
            ensure!(
                index.weight_map.remove(&key).as_ref() == Some(name),
                "{name}: index mismatch for {key}"
            );
            let (shape, dtype) = expected
                .remove(key.as_str())
                .with_context(|| format!("unexpected or duplicate Qwen4 tensor {key}"))?;
            ensure!(
                info.dtype == dtype && info.shape == shape,
                "{key}: expected {dtype} {shape:?}, got {} {:?}",
                info.dtype,
                info.shape
            );
            let [start, end] = info.data_offsets;
            let size = shape.iter().product::<usize>() as u64 * if dtype == "I64" { 8 } else { 2 };
            ensure!(
                end.checked_sub(start) == Some(size),
                "{key}: wrong byte extent"
            );
            ranges.push((start, end));
            tensors.insert(key, (files.len(), 8 + header.header_bytes as u64 + start));
        }
        ranges.sort_unstable();
        let mut cursor = 0;
        for (start, end) in ranges {
            ensure!(start == cursor, "{name}: tensor gap or overlap at {cursor}");
            cursor = end;
        }
        ensure!(
            cursor == header.tensor_bytes,
            "{name}: tensor data length mismatch"
        );
        total += cursor;
        shards.insert(name.clone(), source);
        files.push(file);
    }
    ensure!(
        total == total_size && index.weight_map.is_empty() && expected.is_empty(),
        "incomplete Qwen4 checkpoint; first missing tensor: {:?}",
        expected.keys().next()
    );
    drop(expected);
    Ok(Source {
        catalog,
        shards,
        tensors,
        files,
    })
}
