//! Physical Inkling checkpoint, not the ordinary dequantizable tensor view.
//! Catalog inspection stops at the headers; conversion authenticates both payloads.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::arch::entries::inkling2_loop::{ENTRY, REVISION};
use crate::arch::ArchRegistry;
use crate::convert::arch::inkling2_loop::catalog::{catalog, Catalog, Component, Group, Tensor};
use crate::convert::arch::inkling2_loop::schema;
use crate::core::bounded_file::{read_bounded_regular_nofollow, StableRegularFile};

pub(crate) const CONFIG_SHA: &str =
    "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2";
pub(crate) const PROCESSOR_SHA: &str =
    "d7350adce18c8be4b607f261c8f0f7eabbf720bb7aaf648a43d4f8372bbacc2d";
pub(crate) const GROUPS_SHA: &str =
    "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143";
pub(crate) const INDEX_SHA: &str =
    "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838";

pub(crate) struct Member {
    pub name: &'static str,
    pub header_bytes: usize,
    pub header_sha: &'static str,
    pub tensor_bytes: u64,
    pub lfs_sha: &'static str,
}

pub(crate) const MAIN: Member = Member {
    name: "model-00001-of-00001.safetensors",
    header_bytes: 148408,
    header_sha: "4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2",
    tensor_bytes: 19_525_870_752,
    lfs_sha: "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1",
};
pub(crate) const MTP: Member = Member {
    name: "mtp.safetensors",
    header_bytes: 5664,
    header_sha: "753b21c80ea24bce28d63e40a64e49fc27b4a9c59b855837b99e563868dc4bc1",
    tensor_bytes: 635_795_744,
    lfs_sha: "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2",
};

/// Downloads in the Hugging Face cache are links to the files.
pub(crate) fn real(path: &Path) -> std::path::PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_owned())
}

fn read_json(root: &Path, name: &str, limit: u64) -> Result<(Value, String)> {
    let bytes = read_bounded_regular_nofollow(&real(&root.join(name)), limit)?
        .with_context(|| format!("missing, unstable or oversized {name}"))?;
    let value = serde_json::from_slice(&bytes).with_context(|| format!("parse {name}"))?;
    Ok((value, hex::encode(Sha256::digest(&bytes))))
}

fn require_digest(name: &str, observed: &str, pinned: &str) -> Result<()> {
    ensure!(
        observed == pinned,
        "{name} SHA-256 differs from Inkling revision {REVISION}; refusing unbound source geometry"
    );
    Ok(())
}

/// Surface the offending field even when several independent defaults could
/// otherwise produce the same tensor count. The raw digest check also rejects
/// duplicate JSON keys and changes invisible after numeric parsing.
fn check_fields(field: &str, actual: &Value, expected: &Value) -> Result<()> {
    if let (Some(a), Some(e)) = (actual.as_object(), expected.as_object()) {
        for (key, value) in e {
            if a.get(key) != Some(value) {
                let name = format!("{field}.{key}");
                check_fields(
                    &name,
                    a.get(key).with_context(|| format!("missing {name}"))?,
                    value,
                )?;
            }
        }
        if let Some(key) = a.keys().find(|key| !e.contains_key(*key)) {
            bail!("unsupported {field}.{key}");
        }
    } else {
        ensure!(
            actual == expected,
            "unsupported {field}: expected {expected}, got {actual}"
        );
    }
    Ok(())
}

fn configuration(root: &Path) -> Result<()> {
    let (config, digest) = read_json(root, "config.json", 64 * 1024)?;
    let names = config["architectures"]
        .as_array()
        .context("missing config.json architectures")?;
    ensure!(
        names.len() == 1,
        "Inkling requires one exact HF architecture"
    );
    let entry = ArchRegistry::global().catalog_by_hf(
        names[0].as_str().context("invalid architectures[0]")?,
        config["model_type"]
            .as_str()
            .context("missing model_type")?,
    );
    ensure!(
        entry.is_some_and(|e| e.arch == ENTRY.arch),
        "inkling2_loop architecture/model_type conflict: {} / {}",
        names[0],
        config["model_type"]
    );
    if digest != CONFIG_SHA {
        // Compare through the same JSON number parser: the f64 literal for
        // H's qk_l2_clip_threshold can round differently from decimal input.
        let expected = serde_json::from_str(&schema::configuration().to_string())?;
        check_fields("config.json", &config, &expected)?;
        require_digest("config.json", &digest, CONFIG_SHA)?;
    }
    let (processor, digest) = read_json(root, "processor_config.json", 16384)?;
    if digest != PROCESSOR_SHA {
        let expected = serde_json::from_str(&schema::processor().to_string())?;
        check_fields("processor_config.json", &processor, &expected)?;
        require_digest("processor_config.json", &digest, PROCESSOR_SHA)?;
    }
    Ok(())
}

fn index(root: &Path, catalog: &Catalog) -> Result<()> {
    let name = "model.safetensors.index.json";
    let (index, digest) = read_json(root, name, 256 * 1024)?;
    ensure!(
        index["metadata"]["total_size"] == MAIN.tensor_bytes,
        "wrong {name} total_size"
    );
    let map = index["weight_map"]
        .as_object()
        .context("missing index weight_map")?;
    for (key, file) in map {
        ensure!(
            catalog
                .get(key)
                .is_some_and(|t| t.component != Component::Mtp),
            "unexpected main index tensor {key}"
        );
        ensure!(file == MAIN.name, "wrong main shard for {key}: {file}");
    }
    for (key, tensor) in catalog {
        if tensor.component != Component::Mtp {
            ensure!(map.contains_key(key), "missing index tensor {key}");
        }
    }
    require_digest(name, &digest, INDEX_SHA)
}

fn groups(root: &Path, catalog: &Catalog) -> Result<()> {
    let name = "hf_quant_config.json";
    let (mut quant, digest) = read_json(root, name, 128 * 1024)?;
    ensure!(
        quant["quant_method"] == "inkling2",
        "wrong {name} quant_method"
    );
    let mut seen = std::collections::HashSet::with_capacity(catalog.len());
    let scopes: [(&str, &[Group]); 2] =
        [("model", &schema::MODEL_GROUPS), ("mtp", &[Group::Bfloat])];
    for (scope, expected) in scopes {
        let groups = quant
            .get_mut(scope)
            .and_then(|v| v.get_mut("parameter_groups"))
            .and_then(Value::as_array_mut)
            .with_context(|| format!("missing {scope}.parameter_groups"))?;
        ensure!(
            groups.len() == expected.len(),
            "wrong {scope} parameter group count"
        );
        for (group, &kind) in groups.iter_mut().zip(expected) {
            let names = group
                .get_mut("tensors")
                .and_then(Value::as_array_mut)
                .with_context(|| format!("missing {scope} {kind:?} tensors"))?;
            for value in names.drain(..) {
                let key = value
                    .as_str()
                    .context("invalid parameter group tensor name")?;
                let (name, tensor) = catalog
                    .get_key_value(key)
                    .with_context(|| format!("unknown {scope} parameter {key}"))?;
                ensure!(
                    tensor.group == kind
                        && (scope == "mtp") == (tensor.component == Component::Mtp),
                    "{key} conflicts with {scope} {kind:?} group"
                );
                ensure!(seen.insert(name), "duplicate grouped parameter {name}");
            }
            check_fields(
                &format!("{scope}.{kind:?}"),
                group,
                &schema::parameter_group(kind),
            )?;
        }
    }
    for (key, tensor) in catalog {
        ensure!(
            tensor.group == Group::Companion || seen.contains(key),
            "missing parameter group for {key}"
        );
    }
    require_digest(name, &digest, GROUPS_SHA)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Descriptor<'a> {
    dtype: &'a str,
    shape: Vec<u32>,
    data_offsets: [u64; 2],
}

pub(crate) struct Shard {
    pub file: StableRegularFile,
    pub offsets: BTreeMap<String, u64>,
}

impl Member {
    pub(crate) fn file_bytes(&self) -> u64 {
        8 + self.header_bytes as u64 + self.tensor_bytes
    }

    fn contains(&self, tensor: &Tensor) -> bool {
        (self.name == MTP.name) == (tensor.component == Component::Mtp)
    }

    fn read_header(&self, mut file: impl Read, catalog: &Catalog) -> Result<BTreeMap<String, u64>> {
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let len = u64::from_le_bytes(prefix);
        ensure!(
            len <= self.header_bytes as u64,
            "excess header bytes: {len}, expected {}",
            self.header_bytes
        );
        let mut bytes = vec![0; len as usize];
        file.read_exact(&mut bytes)?;
        let header: std::collections::BTreeMap<&str, &serde_json::value::RawValue> =
            serde_json::from_slice(&bytes)?;
        let mut extents = Vec::with_capacity(header.len());
        for (&key, raw) in &header {
            if key == "__metadata__" {
                continue;
            }
            let spec = catalog
                .get(key)
                .filter(|t| self.contains(t))
                .with_context(|| format!("unexpected tensor {key}"))?;
            let stored: Descriptor<'_> = serde_json::from_str(raw.get())
                .with_context(|| format!("invalid descriptor {key}"))?;
            ensure!(
                stored.dtype == spec.dtype.name(),
                "{key} dtype: expected {}, got {}",
                spec.dtype.name(),
                stored.dtype
            );
            ensure!(
                stored.shape == spec.shape,
                "{key} shape: expected {:?}, got {:?}",
                spec.shape,
                stored.shape
            );
            let [start, end] = stored.data_offsets;
            ensure!(
                end <= self.tensor_bytes && end.checked_sub(start) == Some(spec.byte_len()),
                "invalid extent {key}"
            );
            extents.push((start, end, key));
        }
        for (name, tensor) in catalog {
            ensure!(
                !self.contains(tensor) || header.contains_key(name.as_str()),
                "missing tensor {name}"
            );
        }
        extents.sort_unstable_by_key(|e| e.0);
        let mut cursor = 0;
        let mut offsets = BTreeMap::new();
        for (start, end, name) in extents {
            ensure!(start == cursor, "overlap or hole at tensor {name}");
            offsets.insert(name.to_owned(), 8 + len + start);
            cursor = end;
        }
        ensure!(
            cursor == self.tensor_bytes,
            "incorrect aggregate tensor extent"
        );
        require_digest(
            self.name,
            &hex::encode(Sha256::digest(&bytes)),
            self.header_sha,
        )?;
        Ok(offsets)
    }

    fn open(&self, root: &Path, catalog: &Catalog) -> Result<Shard> {
        let member = StableRegularFile::open_exact(&root.join(self.name), self.file_bytes())?
            .with_context(|| {
                format!(
                    "missing or wrong length {} (expected {} bytes)",
                    self.name,
                    self.file_bytes()
                )
            })?;
        let offsets = self.read_header(member.try_clone()?, catalog)
            .with_context(|| self.name)?;
        ensure!(
            member.is_stable()?,
            "{} changed while reading header",
            self.name
        );
        Ok(Shard { file: member, offsets })
    }
}

fn inventory(root: &Path) -> Result<Catalog> {
    configuration(root)?;
    for entry in std::fs::read_dir(root)? {
        let path = entry?.path();
        if path.extension().is_some_and(|s| s == "safetensors") {
            ensure!(
                path.file_name()
                    .is_some_and(|s| s == MAIN.name || s == MTP.name),
                "unexpected Inkling shard {}",
                path.display()
            );
        }
    }
    let catalog = catalog();
    index(root, &catalog)?;
    groups(root, &catalog)?;
    Ok(catalog)
}

/// JSON may spell the same number as 4 or 4.0.
fn same(a: &Value, b: &Value) -> bool {
    a == b || matches!((a.as_f64(), b.as_f64()), (Some(a), Some(b)) if a == b)
}

/// Read the implemented text geometry without the preserved-control's source
/// digests or optional vision/MTP files. Offsets always address this retained
/// file; publishing code checks its stability after streaming. The flag says
/// whether the file also holds the vision tensors; it is false when they were
/// not asked for.
pub(crate) fn open_text_checkpoint(root: &Path, vision: bool) -> Result<(Catalog, Shard, bool)> {
    let (config, _) = read_json(root, "config.json", 64 * 1024)?;
    let expected = serde_json::from_str::<Value>(&schema::configuration().to_string())?;
    ensure!(
        config["model_type"] == ENTRY.model_type
            && config["architectures"]
                .as_array()
                .is_some_and(|names| names.iter().any(|name| name == ENTRY.hf_architecture)),
        "unsupported Inkling source architecture"
    );
    require(&config, &expected, "text_config")?;
    let mut found = [MAIN.name, "model.safetensors"]
        .map(|name| root.join(name))
        .into_iter()
        .filter(|path| path.is_file());
    let path = found.next().with_context(|| format!("no {} or model.safetensors in {}", MAIN.name, root.display()))?;
    ensure!(
        found.next().is_none(),
        "{} holds both {} and model.safetensors; keep the one to convert",
        root.display(),
        MAIN.name
    );
    let catalog = catalog();
    let mut with_vision = false;
    let shard = open_tensors(&path, &catalog, |header| {
        with_vision = vision
            && catalog.iter().any(|(name, spec)| {
                spec.component == Component::Vision && header(name)
            });
        if with_vision {
            require(&config, &expected, "vision_config")
                .context("--text-only converts the text model alone")?;
        }
        Ok(if with_vision { &[Component::Text, Component::Vision] } else { &[Component::Text] })
    })?;
    Ok((catalog, shard, with_vision))
}

/// The drafter that comes with the model, if there is one.
pub(crate) fn open_drafter(root: &Path, catalog: &Catalog) -> Result<Option<Shard>> {
    let path = root.join(MTP.name);
    if !path.is_file() {
        return Ok(None);
    }
    let (config, _) = read_json(root, "config.json", 64 * 1024)?;
    let expected = serde_json::from_str::<Value>(&schema::configuration().to_string())?;
    require(&config, &expected, "mtp_config")?;
    open_tensors(&path, catalog, |_| Ok(&[Component::Mtp])).map(Some)
}

fn require(config: &Value, expected: &Value, section: &str) -> Result<()> {
    for (key, value) in expected[section].as_object().into_iter().flatten() {
        // The tensors themselves say how they are stored.
        if key == "torch_dtype" {
            continue;
        }
        let got = config[section].get(key).unwrap_or(&Value::Null);
        ensure!(same(got, value), "unsupported {section}.{key}: expected {value}, got {got}");
    }
    Ok(())
}

/// Find the tensors of some components in one safetensors file. `select` gets
/// a test for tensor names and says which components to read.
fn open_tensors(
    path: &Path,
    catalog: &Catalog,
    select: impl FnOnce(&dyn Fn(&str) -> bool) -> Result<&'static [Component]>,
) -> Result<Shard> {
    let path = real(path);
    let length = std::fs::metadata(&path)?.len();
    let file = StableRegularFile::open_exact(&path, length)?
        .with_context(|| format!("missing or unstable {}", path.display()))?;
    let mut reader = file.try_clone()?;
    let mut prefix = [0; 8];
    reader.read_exact(&mut prefix)?;
    let header_length = u64::from_le_bytes(prefix);
    ensure!(
        header_length <= 2 << 20 && header_length <= length.saturating_sub(8),
        "invalid Inkling safetensors header length"
    );
    let mut bytes = vec![0; header_length as usize];
    reader.read_exact(&mut bytes)?;
    let header: BTreeMap<&str, &serde_json::value::RawValue> = serde_json::from_slice(&bytes)?;
    let components = select(&|name| header.contains_key(name))?;
    let start = 8 + header_length;
    let mut offsets = BTreeMap::new();
    let mut extents = Vec::new();
    for (name, spec) in catalog {
        if !components.contains(&spec.component) {
            continue;
        }
        let raw = header
            .get(name.as_str())
            .with_context(|| format!("missing tensor {name}"))?;
        let stored: Descriptor<'_> = serde_json::from_str(raw.get())
            .with_context(|| format!("invalid descriptor {name}"))?;
        ensure!(
            stored.dtype == spec.dtype.name() && stored.shape == spec.shape,
            "{name}: unsupported source storage or geometry"
        );
        let [lo, hi] = stored.data_offsets;
        ensure!(
            hi <= length - start && hi.checked_sub(lo) == Some(spec.byte_len()),
            "{name}: invalid source extent"
        );
        extents.push((lo, hi, name));
        offsets.insert(name.clone(), start + lo);
    }
    extents.sort_unstable_by_key(|&(lo, _, _)| lo);
    let mut end = 0;
    for (lo, hi, name) in extents {
        ensure!(lo >= end, "{name}: overlapping source tensors");
        end = hi;
    }
    ensure!(file.is_stable()?, "{} changed while reading", path.display());
    Ok(Shard { file, offsets })
}

pub(crate) fn open_checkpoint(root: &Path) -> Result<(Catalog, Shard, Shard)> {
    let catalog = inventory(root)?;
    let main = MAIN.open(root, &catalog)?;
    let mtp = MTP.open(root, &catalog)?;
    Ok((catalog, main, mtp))
}

pub(crate) fn inkling_catalog(root: &Path) -> Result<Catalog> {
    Ok(open_checkpoint(root)?.0)
}

#[cfg(test)]
pub(crate) mod tests;
