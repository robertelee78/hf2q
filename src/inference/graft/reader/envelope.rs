//! ADR-066 F3s: GGUF v3, `graft.spec_version = 2`. **Not** runtime admission.
//!
//! Compare the bank with a separately frozen family contract, never a plan
//! inferred from the bank itself. Family contracts live in submodules. A family
//! must still bind the served checkpoint through ADR-059's CheckpointIdentity
//! and prove its own write, visibility, selection and history semantics.
//!
//! `graft.region.<ordinal>.*` describes one physical allocation. Consumers
//! are read aliases, not additional writes. A (site, layer, visit) names
//! exactly one KV allocation and, only for indexed visibility, exactly one
//! independent index allocation. Their sharing groups need not coincide.
//! Tensor suffixes are `k`, `v` or `index`, in that digest order by ordinal;
//! as in v1 the digest covers raw F32 bytes, not metadata or alignment.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

use super::{parse_gguf, tensor_byte_range, GraftKind, MetaValue, Schema};
use crate::input::hf_reference::HfModelReference;

pub const SPEC_VERSION: u32 = 2;

/// Family decision pinned outside the artifact. `source_sha256` and
/// `oracle_sha256` identify the source lock and independent reference;
/// `position_config_sha256` binds tokenizer and position/RoPE configuration.
pub struct Contract<'a> {
    pub family: &'a str,
    pub family_version: u32,
    pub source_sha256: &'a str,
    pub oracle_sha256: &'a str,
    pub position_config_sha256: &'a str,
    pub repo_url: &'a str,
    pub revision: &'a str,
    pub quant_lane: &'a str,
    pub numeric_mode: &'a str,
    pub kind: GraftKind,
    pub regions: &'a [Region<'a>],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    AlwaysVisible,
    IndexBearing,
    Index,
}

/// Wire order: [graph layer, visit]. Neither coordinate is implicit.
pub type Visit = [u32; 2];

#[derive(Clone, Copy)]
pub struct Region<'a> {
    pub site: &'a str,
    pub role: Role,
    pub owner: Visit,
    /// Includes the owner. GGUF u32 array of consecutive Visit pairs.
    pub consumers: &'a [Visit],
    /// Family-defined coordinate space; one explicit signed position per
    /// bank row in tensor order. No inference from physical row numbers.
    pub coordinates: &'a str,
    pub positions: &'a [i32],
    pub real_position_base: u32,
    /// Disjoint physical row ranges within this owner's capacity.
    pub bank_start: u32,
    pub real_start: u32,
    pub real_rows: u32,
    pub capacity: u32,
    pub heads: u32,
    pub head_dim: u32,
}

/// Borrowed little-endian F32 `[positions.len(), heads, head_dim]` bytes,
/// one entry per contract ordinal. No conversion to a runtime `GraftBank`.
#[derive(Debug, PartialEq, Eq)]
pub enum Payload<'a> {
    Kv { k: &'a [u8], v: &'a [u8] },
    Index(&'a [u8]),
}

struct Fields(BTreeMap<String, MetaValue>);

impl Fields {
    fn text(&mut self, key: &str, expected: &str) -> Result<()> {
        ensure!(
            !expected.trim().is_empty()
                && matches!(self.0.remove(key), Some(MetaValue::Str(s)) if s == expected),
            "missing or incompatible {key}"
        );
        Ok(())
    }

    fn number(&mut self, key: &str, expected: u32) -> Result<()> {
        ensure!(
            matches!(self.0.remove(key), Some(MetaValue::U32(v)) if v == expected),
            "missing or incompatible {key}"
        );
        Ok(())
    }

    fn header(&mut self, contract: &Contract<'_>) -> Result<()> {
        self.number("graft.spec_version", SPEC_VERSION)?;
        self.text("graft.mode", "splice_regions")?;
        ensure!(
            matches!(self.0.remove("graft.kind"), Some(MetaValue::Str(s))
                if GraftKind::parse(&s) == Some(contract.kind)),
            "missing or incompatible graft.kind"
        );
        self.text("general.base_model.0.repo_url", contract.repo_url)?;
        let repo = HfModelReference::parse(contract.repo_url, None)?;
        ensure!(
            repo.filename().is_none() && repo.requested_revision().is_none(),
            "base model must name only the repository"
        );
        self.text("general.base_model.0.version", contract.revision)?;
        ensure!(
            contract.revision.len() == 40 && contract.revision.bytes().all(|b| b.is_ascii_hexdigit()),
            "base model must name an exact HF commit"
        );
        self.text("graft.family", contract.family)?;
        ensure!(contract.family_version != 0, "invalid family version");
        self.number("graft.family_version", contract.family_version)?;
        self.text("graft.quant_lane", contract.quant_lane)?;
        self.text("graft.numeric_mode", contract.numeric_mode)?;
        for (key, digest) in [
            ("graft.source_sha256", contract.source_sha256),
            ("graft.oracle_sha256", contract.oracle_sha256),
            ("graft.position_config_sha256", contract.position_config_sha256),
        ] {
            ensure!(
                digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid {key}"
            );
            self.text(key, digest)?;
        }
        ensure!(!contract.regions.is_empty(), "empty graft region catalog");
        self.number("graft.region_count", u32::try_from(contract.regions.len())?)
    }

    fn region(&mut self, prefix: &str, r: &Region<'_>) -> Result<()> {
        self.text(&format!("{prefix}.site"), r.site)?;
        self.text(
            &format!("{prefix}.role"),
            match r.role {
                Role::AlwaysVisible => "always_visible",
                Role::IndexBearing => "index_bearing",
                Role::Index => "index",
            },
        )?;
        ensure!(
            matches!(self.0.remove(&format!("{prefix}.owner")),
                Some(MetaValue::U32Array(v)) if v == r.owner),
            "missing or incompatible {prefix}.owner"
        );
        ensure!(
            matches!(self.0.remove(&format!("{prefix}.consumers")),
                Some(MetaValue::U32Array(v)) if v == r.consumers.as_flattened()),
            "missing or incompatible {prefix}.consumers"
        );
        self.text(&format!("{prefix}.coordinates"), r.coordinates)?;
        ensure!(
            matches!(self.0.remove(&format!("{prefix}.positions")),
                Some(MetaValue::I32Array(v)) if v == r.positions),
            "missing or incompatible {prefix}.positions"
        );
        for (key, value) in [
            ("real_position_base", r.real_position_base),
            ("bank_start", r.bank_start),
            ("real_start", r.real_start),
            ("real_rows", r.real_rows),
            ("capacity", r.capacity),
            ("heads", r.heads),
            ("head_dim", r.head_dim),
        ] {
            self.number(&format!("{prefix}.{key}"), value)?;
        }
        Ok(())
    }
}

fn validate_catalog(regions: &[Region<'_>]) -> Result<()> {
    let mut kv = BTreeMap::new();
    let mut index = BTreeSet::new();
    for (ordinal, r) in regions.iter().enumerate() {
        ensure!(r.consumers.contains(&r.owner), "region {ordinal}: missing owner");
        for &visit in r.consumers {
            let key = (r.site, visit);
            let unique = match r.role {
                Role::Index => index.insert(key),
                _ => kv.insert(key, r.role).is_none(),
            };
            ensure!(unique, "region {ordinal}: duplicate owner or alias {key:?}");
        }
        ensure!(
            r.heads > 0 && r.head_dim > 0 && !r.positions.is_empty(),
            "region {ordinal}: empty geometry"
        );
        let rows = u32::try_from(r.positions.len())?;
        let bank_end = r.bank_start.checked_add(rows).context("bank row overflow")?;
        let real_end = r.real_start.checked_add(r.real_rows).context("real row overflow")?;
        ensure!(
            bank_end <= r.capacity && real_end <= r.capacity,
            "region {ordinal}: capacity exceeded"
        );
        ensure!(
            r.real_rows == 0 || bank_end <= r.real_start || real_end <= r.bank_start,
            "region {ordinal}: bank overlaps real rows"
        );
    }
    for (key, role) in kv {
        ensure!(
            index.remove(&key) == (role == Role::IndexBearing),
            "missing or forbidden index owner for {key:?}"
        );
    }
    ensure!(index.is_empty(), "orphan index consumer");
    Ok(())
}

/// Inspect an envelope against a pinned, independently supplied contract.
/// Reject extra metadata, tensors and aliased payload extents. Index state
/// must be present in the bank itself, never derived from ordinary KV.
pub fn read<'a>(bytes: &'a [u8], contract: &Contract<'_>) -> Result<Vec<Payload<'a>>> {
    read_parsed(bytes, contract, parse_gguf(bytes, Schema::Regions)?)
}

type Parsed = (BTreeMap<String, MetaValue>, Vec<super::TensorInfo>, u64);

fn read_parsed<'a>(
    bytes: &'a [u8],
    contract: &Contract<'_>,
    (metadata, tensors, data_offset): Parsed,
) -> Result<Vec<Payload<'a>>> {
    let mut fields = Fields(metadata);
    fields.header(contract)?;
    validate_catalog(contract.regions)?;
    let alignment = match fields.0.remove("general.alignment") {
        None => 32,
        Some(MetaValue::U32(n)) if n.is_power_of_two() => u64::from(n),
        _ => anyhow::bail!("invalid general.alignment"),
    };
    let mut catalog = BTreeMap::new();
    for tensor in &tensors {
        ensure!(
            catalog.insert(tensor.name.as_str(), tensor).is_none(),
            "duplicate tensor {}",
            tensor.name
        );
    }
    let mut ranges = Vec::with_capacity(tensors.len());
    let mut payloads = Vec::with_capacity(contract.regions.len());
    for (ordinal, r) in contract.regions.iter().enumerate() {
        let prefix = format!("graft.region.{ordinal}");
        fields.region(&prefix, r)?;
        let mut data = |side: &str| -> Result<&'a [u8]> {
            let name = format!("{prefix}.{side}");
            let tensor = catalog
                .remove(name.as_str())
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                tensor.ggml_type == 0
                    && tensor.dims == [r.positions.len() as u64, r.heads.into(), r.head_dim.into()],
                "incompatible {name} dtype or geometry"
            );
            ensure!(tensor.offset % alignment == 0, "unaligned {name}");
            let (start, end) = tensor_byte_range(bytes, tensor, data_offset)?;
            ranges.push((start, end));
            Ok(&bytes[start..end])
        };
        payloads.push(match r.role {
            Role::Index => Payload::Index(data("index")?),
            _ => Payload::Kv {
                k: data("k")?,
                v: data("v")?,
            },
        });
    }
    ensure!(catalog.is_empty(), "unexpected region tensor");
    ranges.sort_unstable();
    ensure!(
        ranges.windows(2).all(|w| w[0].1 <= w[1].0),
        "overlapping region tensors"
    );
    let mut hash = Sha256::new();
    let mut absorb = |data: &[u8]| -> Result<()> {
        ensure!(
            data.chunks_exact(4)
                .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
            "nonfinite region payload"
        );
        hash.update(data);
        Ok(())
    };
    for payload in &payloads {
        match payload {
            Payload::Kv { k, v } => {
                absorb(k)?;
                absorb(v)?;
            }
            Payload::Index(data) => absorb(data)?,
        }
    }
    fields.text("graft.content_sha256", &hex::encode(hash.finalize()))?;
    if let Some(key) = fields.0.keys().next() {
        anyhow::bail!("unexpected metadata {key}");
    }
    Ok(payloads)
}

pub mod flash1214;

#[cfg(test)]
mod tests;
