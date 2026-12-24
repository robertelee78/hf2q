//! GLP GGUF reader with spec-conformance gates (spec/GLP.md "Reader
//! conformance" clauses 1–6).
//!
//! Parsing discipline follows `input/hf_download/gguf_probe.rs`: bounded
//! counts, explicit resource limits, no panics on malformed input.
//!
//! Gates enforced here (fatal = hard error, never a fallback):
//! 1. `glp.mode` absent → `add`; present must be `add` or `project`.
//! 2. `glp.hook_point` must be a spec-recognized value; the loaded value is
//!    stored on [`GlpVector`] and the family bind enforces that it matches
//!    the site that family's forward graph actually steers (spec: "a reader
//!    whose hook does not match must refuse the file rather than apply it
//!    somewhere else" — the `*_pre_residual` and `residual_stream_post_layer`
//!    hooks are different tensors and are NOT interchangeable).
//! 3. `glp.spec_version` must be 1, or newer without anything version 1 lacks.
//! 4. `direction.0` is invalid; `direction.N` applies at layer N.
//! 5. All direction tensors: fp32, 1-D, identical width.
//! 6. `project` vectors never merge with any other control vector
//!    (enforced by the loader API: one vector per engine binding).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const MAX_METADATA: u64 = 4096;
const MAX_TENSORS: u64 = 4096;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_ELEMENTS: u64 = 2_000_000;
const MAX_ALIGNMENT: u64 = 1024 * 1024;
const MAX_DIRECTION_BYTES: u64 = 64 * 1024 * 1024; // any plausible vector stack

/// Where a GLP projection is applied (spec/GLP.md "Recognised values").
///
/// These are different tensors, not synonyms: projecting a *writer* (one
/// layer's new deposit) prevents that deposit while the component
/// accumulated upstream sails through untouched — a weaker intervention by
/// construction, at an alpha whose meaning differs (spec: at the residual,
/// 1.0 removes the component exactly; at a writer, 1.0 removes that write's
/// component). A vector is calibrated for one site; the family bind refuses
/// a site outside the family's supported site set rather than applying it
/// somewhere else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlpHookPoint {
    /// The accumulated residual after the layer's writes are folded in
    /// (llama.cpp `build_cvec()` site; the vLLM overlay's site).
    ResidualStreamPostLayer,
    /// The FFN/MoE write alone, before the (hyper-connection) residual fold
    /// — the ds4 site: `ffn_out = moe + shared`, immediately before
    /// `hc_post_one()`. hf2q's DeepSeek-V4 site.
    FfnOutPreResidual,
    /// The attention write alone, before the same fold. Recognized by the
    /// spec; not implemented by any hf2q family — binding one is fatal.
    AttnOutPreResidual,
}

impl GlpHookPoint {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ResidualStreamPostLayer => "residual_stream_post_layer",
            Self::FfnOutPreResidual => "ffn_out_pre_residual",
            Self::AttnOutPreResidual => "attn_out_pre_residual",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "residual_stream_post_layer" => Some(Self::ResidualStreamPostLayer),
            "ffn_out_pre_residual" => Some(Self::FfnOutPreResidual),
            "attn_out_pre_residual" => Some(Self::AttnOutPreResidual),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlpMode {
    Add,
    Project,
}

#[derive(Debug)]
pub enum GlpError {
    Io(std::io::Error),
    Malformed(String),
    Conformance(String),
}

impl fmt::Display for GlpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "GLP read error: {e}"),
            Self::Malformed(m) => write!(f, "malformed GLP GGUF: {m}"),
            Self::Conformance(m) => write!(f, "GLP conformance failure: {m}"),
        }
    }
}

impl std::error::Error for GlpError {}
impl From<std::io::Error> for GlpError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// A loaded, conformance-checked GLP vector.
#[derive(Debug, Clone)]
pub struct GlpVector {
    pub mode: GlpMode,
    /// The declared apply site. The family bind accepts it only within the
    /// family's supported site set.
    pub hook_point: GlpHookPoint,
    /// Where the direction was captured (`glp.derived_at`). Informational
    /// per spec — it may legitimately differ from `hook_point` (the
    /// published GLP-29 is derived at the residual and applied at the ds4
    /// FFN writer) — but it is carried so provenance survives the load.
    pub derived_at: Option<String>,
    pub alpha_default: f32,
    pub rank: u32,
    /// Graph layer N → direction tensor (fp32, uniform width across
    /// layers); N >= 1. The accepted widths are per (family, hook site) —
    /// enforced at bind, not here (the DeepSeek post-layer residual site
    /// additionally accepts `hc*hidden` per-stream directions).
    pub layers: BTreeMap<u32, Vec<f32>>,
    pub width: usize,
    pub content_sha256: Option<String>,
    pub method: Option<String>,
    pub base_model_name: Option<String>,
}

enum MetaValue {
    U32(u32),
    F32(f32),
    #[allow(dead_code)]
    Bool(bool),
    Str(String),
}

pub(super) struct Reader<'a> {
    bytes: &'a [u8],
    pub(super) pos: usize,
}

impl<'a> Reader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8], GlpError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| GlpError::Malformed("offset overflow".into()))?;
        if end > self.bytes.len() {
            return Err(GlpError::Malformed("unexpected end of file".into()));
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }
    pub(super) fn u32(&mut self) -> Result<u32, GlpError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub(super) fn u64(&mut self) -> Result<u64, GlpError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, GlpError> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub(super) fn f32(&mut self) -> Result<f32, GlpError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, GlpError> {
        let len = self.u64()?;
        if len > MAX_STRING_BYTES {
            return Err(GlpError::Malformed(format!(
                "string length {len} exceeds budget"
            )));
        }
        let bytes = self.take(len as usize)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|_| GlpError::Malformed("invalid UTF-8 in string".into()))
    }
}

/// Metadata value types per GGUF v3.
fn read_meta_value(reader: &mut Reader, value_type: u32) -> Result<MetaValue, GlpError> {
    match value_type {
        4 => Ok(MetaValue::U32(reader.u32()?)),
        6 => Ok(MetaValue::F32(reader.f32()?)),
        7 => Ok(MetaValue::Bool(reader.take(1)?[0] != 0)),
        8 => Ok(MetaValue::Str(reader.string()?)),
        10 => Ok(MetaValue::U32(reader.u64()? as u32)), // u64 → store truncated
        5 => Ok(MetaValue::U32(reader.i32()? as u32)),  // i32
        _ => Err(GlpError::Malformed(format!(
            "unsupported metadata value type {value_type}"
        ))),
    }
}

fn read_string_or_skip_array(reader: &mut Reader, value_type: u32) -> Result<(), GlpError> {
    if value_type == 9 {
        // array: element type + count + elements
        let elem_type = reader.u32()?;
        let count = reader.u64()?;
        if count > MAX_ARRAY_ELEMENTS {
            return Err(GlpError::Malformed(format!(
                "array element count {count} exceeds budget"
            )));
        }
        for _ in 0..count {
            read_meta_value(reader, elem_type)?;
        }
        Ok(())
    } else {
        read_meta_value(reader, value_type).map(|_| ())
    }
}

struct TensorInfo {
    name: String,
    n_dims: u32,
    dims: Vec<u64>,
    ggml_type: u32,
    offset: u64,
}

fn parse_gguf(
    bytes: &[u8],
    envelope: bool,
) -> Result<(BTreeMap<String, MetaValue>, Vec<TensorInfo>, u64), GlpError> {
    let mut reader = Reader::new(bytes);
    if reader.take(4)? != GGUF_MAGIC {
        return Err(GlpError::Malformed("bad GGUF magic".into()));
    }
    if reader.u32()? != GGUF_VERSION {
        return Err(GlpError::Malformed("GLP requires GGUF v3".into()));
    }
    let tensor_count = reader.u64()?;
    let metadata_count = reader.u64()?;
    if tensor_count == 0 || tensor_count > MAX_TENSORS {
        return Err(GlpError::Malformed(format!(
            "tensor count {tensor_count} outside 1..={MAX_TENSORS}"
        )));
    }
    if metadata_count == 0 || metadata_count > MAX_METADATA {
        return Err(GlpError::Malformed(format!(
            "metadata count {metadata_count} outside 1..={MAX_METADATA}"
        )));
    }

    let mut metadata = BTreeMap::new();
    for _ in 0..metadata_count {
        let key = reader.string()?;
        let value_type = reader.u32()?;
        if key.starts_with("hf2q.glp.") && (!envelope || key != super::envelope::METADATA_KEY) {
            return Err(GlpError::Conformance(format!(
                "{key} requires a supported GLP site envelope"
            )));
        }
        if envelope {
            // Never drop an array-valued declaration, truncate a wire integer
            // into a valid version, or let a duplicate replace a policy field.
            let typed = match key.as_str() {
                "glp.spec_version" | "glp.rank" | "general.base_model.count" | "general.alignment" => value_type == 4,
                "glp.alpha_default" => value_type == 6,
                "glp.mode" | "glp.hook_point" | "glp.derived_at" | "glp.content_sha256"
                | super::envelope::METADATA_KEY => value_type == 8,
                _ if key.starts_with("general.base_model.0.") => value_type != 9,
                _ => true,
            };
            if !typed || metadata.contains_key(&key) {
                return Err(GlpError::Malformed(format!("duplicate or mistyped {key}")));
            }
        }
        if value_type == 9 {
            read_string_or_skip_array(&mut reader, value_type)?;
            continue;
        }
        let value = read_meta_value(&mut reader, value_type)?;
        metadata.insert(key, value);
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = reader.string()?;
        let mut n_dims = reader.u32()?;
        if n_dims == 0 || n_dims > 4 {
            return Err(GlpError::Malformed(format!(
                "tensor {name}: dim count {n_dims} outside 1..=4"
            )));
        }
        let padded = n_dims == 4;
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(reader.u64()?);
        }
        // Current llama.cpp pads every shape to four dimensions with ones.
        while padded && dims.len() > 1 && dims.last() == Some(&1) {
            dims.pop();
            n_dims -= 1;
        }
        let ggml_type = reader.u32()?;
        let offset = reader.u64()?;
        tensors.push(TensorInfo { name, n_dims, dims, ggml_type, offset });
    }

    // tensor data starts at next alignment boundary
    let alignment = match metadata.get("general.alignment") {
        Some(MetaValue::U32(a)) => *a as u64,
        _ => 32,
    };
    if alignment == 0 || alignment > MAX_ALIGNMENT {
        return Err(GlpError::Malformed(format!(
            "alignment {alignment} outside 1..={MAX_ALIGNMENT}"
        )));
    }
    let data_offset = reader.pos.div_ceil(alignment as usize) * alignment as usize;
    Ok((metadata, tensors, data_offset as u64))
}

/// Inspect real GGUF wire headers in cross-module converter tests without
/// applying GLP conformance or native runtime format-admission gates.
#[cfg(test)]
pub(crate) fn inspect_gguf_wire_headers(
    bytes: &[u8],
) -> Result<
    (impl ExactSizeIterator<Item = (String, Vec<u64>, u32, u64)>, u64),
    GlpError,
> {
    let (_, tensors, data_offset) = parse_gguf(bytes, false)?;
    Ok((
        tensors.into_iter().map(|tensor| {
            (tensor.name, tensor.dims, tensor.ggml_type, tensor.offset)
        }),
        data_offset,
    ))
}

impl GlpVector {
    /// Load and conformance-check a GLP vector from a GGUF file.
    pub fn load(path: &Path) -> Result<Self, GlpError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GlpError> {
        let (metadata, tensors, data_offset) = parse_gguf(bytes, false)?;
        Self::from_header(bytes, &metadata, &tensors, data_offset, None)
    }

    pub(super) fn read_envelope(
        bytes: &[u8],
    ) -> anyhow::Result<(Self, super::CheckpointIdentity, Option<super::envelope::Coordinates>)> {
        let (metadata, mut tensors, data_offset) = parse_gguf(bytes, true)?;
        let checkpoint = super::CheckpointIdentity::from_fields(
            matches!(metadata.get("general.base_model.count"), None | Some(MetaValue::U32(1))),
            |key| match metadata.get(key) {
                None => Ok(None),
                Some(MetaValue::Str(value)) => Ok(Some(value.as_str())),
                Some(_) => anyhow::bail!("{key} must be a string when supplied"),
            },
        )?;
        let coordinates = match metadata.get(super::envelope::METADATA_KEY) {
            Some(MetaValue::Str(json)) => {
                for required in ["glp.mode", "glp.derived_at", "glp.content_sha256", "glp.alpha_default"] {
                    anyhow::ensure!(metadata.contains_key(required), "GLP envelope missing {required}");
                }
                Some(super::envelope::Coordinates::decode(json)?)
            }
            None => None,
            Some(_) => anyhow::bail!("GLP site envelope must be a string"),
        };
        // A file cannot amplify a single payload into thousands of directions.
        // Numeric key order, not storage order, still defines content_sha256.
        tensors.sort_unstable_by_key(|tensor| tensor.offset);
        let mut end = 0;
        let mut total = 0;
        for tensor in &tensors {
            if tensor.name.starts_with("direction.") {
                let size = tensor.dims[0].checked_mul(4).filter(|&n| n <= MAX_DIRECTION_BYTES - total)
                    .ok_or_else(|| GlpError::Malformed("GLP direction stack exceeds budget".into()))?;
                anyhow::ensure!(tensor.offset >= end, "overlapping GLP directions");
                end = tensor.offset.checked_add(size)
                    .ok_or_else(|| GlpError::Malformed("GLP direction offset overflow".into()))?;
                total += size;
            }
        }
        let vector = Self::from_header(
            bytes, &metadata, &tensors, data_offset, coordinates.as_ref().map(|c| c.index),
        )?;
        Ok((vector, checkpoint, coordinates))
    }

    fn from_header(
        bytes: &[u8],
        metadata: &BTreeMap<String, MetaValue>,
        tensors: &[TensorInfo],
        data_offset: u64,
        index: Option<super::envelope::Index>,
    ) -> Result<Self, GlpError> {

        // Gate 1: mode
        let mode = match metadata.get("glp.mode") {
            None => GlpMode::Add,
            Some(MetaValue::Str(s)) if s == "add" => GlpMode::Add,
            Some(MetaValue::Str(s)) if s == "project" => GlpMode::Project,
            Some(MetaValue::Str(s)) => {
                return Err(GlpError::Conformance(format!(
                    "glp.mode {s:?} is not implemented (fatal: never fall back to add)"
                )));
            }
            Some(_) => return Err(GlpError::Malformed("glp.mode must be a string".into())),
        };

        // Gate 2: hook point — must be a spec-recognized value. The value
        // is stored; the family bind enforces the site match (a residual
        // vector on the DeepSeek FFN-writer site, or a writer vector on the
        // Qwen residual site, is refused there — not silently reapplied).
        let hook_point = match metadata.get("glp.hook_point") {
            Some(MetaValue::Str(s)) => GlpHookPoint::parse(s).ok_or_else(|| {
                GlpError::Conformance(format!(
                    "glp.hook_point {s:?} is not a spec-recognized hook \
                     (recognized: residual_stream_post_layer, \
                     ffn_out_pre_residual, attn_out_pre_residual)"
                ))
            })?,
            Some(_) => return Err(GlpError::Malformed("glp.hook_point must be a string".into())),
            None => {
                return Err(GlpError::Conformance(
                    "glp.hook_point missing; refusing to guess the apply point".into(),
                ));
            }
        };
        let derived_at = match metadata.get("glp.derived_at") {
            Some(MetaValue::Str(s)) => Some(s.clone()),
            Some(_) => {
                return Err(GlpError::Malformed(
                    "glp.derived_at must be a string".into(),
                ))
            }
            None => None,
        };

        // Gate 3: spec version
        match metadata.get("glp.spec_version") {
            Some(MetaValue::U32(1)) => {}
            // Newer files are fine here as long as they use nothing newer.
            Some(MetaValue::U32(_)) => super::standard::support::require_one_direction(bytes)?,
            Some(_) => return Err(GlpError::Malformed("glp.spec_version must be uint32".into())),
            None => {
                return Err(GlpError::Conformance(
                    "glp.spec_version missing; cannot tell which contract this file holds".into(),
                ));
            }
        }

        let alpha_default = match metadata.get("glp.alpha_default") {
            Some(MetaValue::F32(a)) => *a,
            _ => 1.0,
        };
        let rank = match metadata.get("glp.rank") {
            Some(MetaValue::U32(r)) => *r,
            _ => 1,
        };
        if rank != 1 {
            return Err(GlpError::Conformance(format!(
                "glp.rank {rank} unsupported (rank-1 vectors only at this layer)"
            )));
        }

        let content_sha256 = match metadata.get("glp.content_sha256") {
            Some(MetaValue::Str(s)) if s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) => Some(s.to_ascii_lowercase()),
            Some(_) => return Err(GlpError::Malformed("glp.content_sha256 must be a 64-hex SHA-256 string".into())),
            None => None,
        };
        let method = match metadata.get("glp.method") {
            Some(MetaValue::Str(s)) => Some(s.clone()),
            _ => None,
        };
        let base_model_name = match metadata.get("general.base_model.0.name") {
            Some(MetaValue::Str(s)) => Some(s.clone()),
            _ => None,
        };

        // Gate 4: direction tensors
        let mut layers: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        let mut direction_bytes: BTreeMap<u32, &[u8]> = BTreeMap::new();
        let mut width: Option<usize> = None;
        for tensor in tensors {
            let Some(suffix) = tensor.name.strip_prefix("direction.") else {
                if index.is_some() {
                    return Err(GlpError::Conformance(format!("undeclared GLP tensor {:?}", tensor.name)));
                }
                continue;
            };
            let suffix = match index {
                Some(axis) => axis.suffix(suffix)?,
                None => suffix,
            };
            let layer: u32 = suffix.parse().map_err(|_| {
                GlpError::Malformed(format!("direction tensor name {:?} has non-numeric suffix", tensor.name))
            })?;
            if layer == 0 && matches!(index, None | Some(super::envelope::Index::Layer)) {
                return Err(GlpError::Conformance(
                    "direction.0 is invalid; direction.N applies at graph layer N, with N >= 1".into(),
                ));
            }
            if tensor.n_dims != 1 {
                return Err(GlpError::Conformance(format!(
                    "direction.{layer} must be 1-D (got {} dims)",
                    tensor.n_dims
                )));
            }
            // GGML type 0 = F32
            if tensor.ggml_type != 0 {
                return Err(GlpError::Conformance(format!(
                    "direction.{layer} must be fp32 (ggml type {})",
                    tensor.ggml_type
                )));
            }
            // S11: all file-controlled arithmetic is checked. A malformed
            // width or offset previously multiplied/added unchecked —
            // overflow would panic a checked build or wrap past the budget
            // check in release, producing an invalid slice.
            let w_u64 = tensor.dims[0];
            let byte_len = w_u64.checked_mul(4).ok_or_else(|| {
                GlpError::Malformed(format!(
                    "direction.{layer} width {w_u64} overflows the byte length"
                ))
            })?;
            if byte_len > MAX_DIRECTION_BYTES {
                return Err(GlpError::Malformed(format!(
                    "direction.{layer} byte length {byte_len} exceeds budget"
                )));
            }
            let w = usize::try_from(w_u64).map_err(|_| {
                GlpError::Malformed(format!(
                    "direction.{layer} width {w_u64} exceeds the address space"
                ))
            })?;
            match width {
                None => width = Some(w),
                Some(existing) if existing != w => {
                    return Err(GlpError::Conformance(format!(
                        "direction.{layer} width {w} differs from earlier width {existing}"
                    )));
                }
                _ => {}
            }
            let tensor_offset = usize::try_from(tensor.offset).map_err(|_| {
                GlpError::Malformed(format!(
                    "direction.{layer} offset {} exceeds the address space",
                    tensor.offset
                ))
            })?;
            let start = (data_offset as usize).checked_add(tensor_offset).ok_or_else(|| {
                GlpError::Malformed(format!(
                    "direction.{layer} data start (offset {tensor_offset}) overflows"
                ))
            })?;
            let end = start.checked_add(byte_len as usize).ok_or_else(|| {
                GlpError::Malformed(format!(
                    "direction.{layer} data end (start {start} + {byte_len}) overflows"
                ))
            })?;
            if end > bytes.len() {
                return Err(GlpError::Malformed(format!(
                    "direction.{layer} data range exceeds file size"
                )));
            }
            let mut values = Vec::with_capacity(w);
            for chunk in bytes[start..end].chunks_exact(4) {
                values.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            if layers.insert(layer, values).is_some() {
                return Err(GlpError::Malformed(format!(
                    "duplicate direction.{layer}"
                )));
            }
            direction_bytes.insert(layer, &bytes[start..end]);
        }
        if layers.is_empty() {
            return Err(GlpError::Conformance(
                "no direction.N tensors found; not a GLP vector".into(),
            ));
        }
        if let Some(expected) = content_sha256.as_deref() {
            // Producer ordering: direction tensors by numeric graph layer,
            // raw F32 bytes, excluding metadata and GGUF alignment padding.
            // Never normalize directions before verifying their content ID.
            use sha2::{Digest, Sha256};
            let mut hasher = Sha256::new();
            for raw in direction_bytes.values() {
                hasher.update(raw);
            }
            let actual = hex::encode(hasher.finalize());
            if actual != expected {
                return Err(GlpError::Conformance(format!(
                    "glp.content_sha256 mismatch: declared {expected}, computed {actual}"
                )));
            }
        }

        if let Some(site) = derived_at
            .as_deref()
            .filter(|site| *site != hook_point.as_str())
        {
            tracing::warn!(
                derived_at = site,
                hook_point = hook_point.as_str(),
                "GLP direction was derived at a different site from its apply hook; validate this site transfer and its dose"
            );
        }

        Ok(Self {
            mode,
            hook_point,
            derived_at,
            alpha_default,
            rank,
            layers,
            width: width.unwrap_or(0),
            content_sha256,
            method,
            base_model_name,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    include!("reader_metadata_tests.rs");

    /// Minimal GGUF v3 writer for fixtures.
    fn build_gguf(
        meta: &[(&str, MetaValue)],
        tensors: &[(&str, Vec<f32>)],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.write_all(b"GGUF").unwrap();
        out.write_all(&3u32.to_le_bytes()).unwrap();
        out.write_all(&(tensors.len() as u64).to_le_bytes()).unwrap();
        out.write_all(&(meta.len() as u64).to_le_bytes()).unwrap();
        for (key, value) in meta {
            out.write_all(&(key.len() as u64).to_le_bytes()).unwrap();
            out.write_all(key.as_bytes()).unwrap();
            match value {
                MetaValue::U32(v) => {
                    out.write_all(&4u32.to_le_bytes()).unwrap();
                    out.write_all(&v.to_le_bytes()).unwrap();
                }
                MetaValue::F32(v) => {
                    out.write_all(&6u32.to_le_bytes()).unwrap();
                    out.write_all(&v.to_le_bytes()).unwrap();
                }
                MetaValue::Bool(v) => {
                    out.write_all(&7u32.to_le_bytes()).unwrap();
                    out.write_all(&[*v as u8]).unwrap();
                }
                MetaValue::Str(s) => {
                    out.write_all(&8u32.to_le_bytes()).unwrap();
                    out.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
                    out.write_all(s.as_bytes()).unwrap();
                }
            }
        }
        // tensor infos
        let mut offset = 0u64;
        for (name, values) in tensors {
            out.write_all(&(name.len() as u64).to_le_bytes()).unwrap();
            out.write_all(name.as_bytes()).unwrap();
            out.write_all(&1u32.to_le_bytes()).unwrap(); // n_dims
            out.write_all(&(values.len() as u64).to_le_bytes()).unwrap();
            out.write_all(&0u32.to_le_bytes()).unwrap(); // F32
            out.write_all(&offset.to_le_bytes()).unwrap();
            offset += (values.len() * 4) as u64;
        }
        // align to 32
        let pad = (32 - out.len() % 32) % 32;
        out.extend(std::iter::repeat(0u8).take(pad));
        for (_, values) in tensors {
            for v in values {
                out.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        out
    }

    fn base_meta() -> Vec<(&'static str, MetaValue)> {
        vec![
            ("glp.mode", MetaValue::Str("project".into())),
            ("glp.spec_version", MetaValue::U32(1)),
            ("glp.hook_point", MetaValue::Str("residual_stream_post_layer".into())),
            ("glp.alpha_default", MetaValue::F32(4.0)),
        ]
    }

    #[test]
    fn loads_a_valid_projective_vector() {
        let bytes = build_gguf(
            &base_meta(),
            &[("direction.10", vec![0.1, 0.2, 0.3]), ("direction.11", vec![0.4, 0.5, 0.6])],
        );
        let vector = GlpVector::from_bytes(&bytes).unwrap();
        assert_eq!(vector.mode, GlpMode::Project);
        assert_eq!(vector.alpha_default, 4.0);
        assert_eq!(vector.width, 3);
        assert_eq!(vector.layers.len(), 2);
        assert!(vector.layers.contains_key(&10));
        assert!((vector.layers[&11][2] - 0.6).abs() < 1e-6);
    }

    #[test]
    fn absent_mode_defaults_to_add() {
        let mut meta = base_meta();
        meta.retain(|(k, _)| *k != "glp.mode");
        let bytes = build_gguf(&meta, &[("direction.3", vec![1.0])]);
        let vector = GlpVector::from_bytes(&bytes).unwrap();
        assert_eq!(vector.mode, GlpMode::Add);
    }

    #[test]
    fn unknown_mode_is_fatal_never_falls_back() {
        let mut meta = base_meta();
        meta[0] = ("glp.mode", MetaValue::Str("ablate".into()));
        let bytes = build_gguf(&meta, &[("direction.3", vec![1.0])]);
        let err = GlpVector::from_bytes(&bytes).unwrap_err();
        assert!(matches!(err, GlpError::Conformance(_)));
    }

    #[test]
    fn wrong_hook_point_is_fatal() {
        let mut meta = base_meta();
        meta[2] = ("glp.hook_point", MetaValue::Str("attn.wo_b".into()));
        let bytes = build_gguf(&meta, &[("direction.3", vec![1.0])]);
        assert!(matches!(
            GlpVector::from_bytes(&bytes),
            Err(GlpError::Conformance(_))
        ));
    }

    #[test]
    fn all_spec_hook_points_are_recognized_and_stored() {
        for (value, expected) in [
            ("residual_stream_post_layer", GlpHookPoint::ResidualStreamPostLayer),
            ("ffn_out_pre_residual", GlpHookPoint::FfnOutPreResidual),
            ("attn_out_pre_residual", GlpHookPoint::AttnOutPreResidual),
        ] {
            let mut meta = base_meta();
            meta[2] = ("glp.hook_point", MetaValue::Str(value.into()));
            let bytes = build_gguf(&meta, &[("direction.3", vec![1.0])]);
            let vector = GlpVector::from_bytes(&bytes).unwrap();
            assert_eq!(vector.hook_point, expected, "hook {value} must parse");
        }
    }

    #[test]
    fn derived_at_is_carried_for_provenance() {
        let mut meta = base_meta();
        meta.push(("glp.derived_at", MetaValue::Str("residual_stream_post_layer".into())));
        let bytes = build_gguf(&meta, &[("direction.3", vec![1.0])]);
        let vector = GlpVector::from_bytes(&bytes).unwrap();
        assert_eq!(
            vector.derived_at.as_deref(),
            Some("residual_stream_post_layer")
        );
        // Absent derived_at means "same as hook_point" per spec; the field
        // stays None and the bind does not depend on it.
        let bytes = build_gguf(&base_meta(), &[("direction.3", vec![1.0])]);
        let vector = GlpVector::from_bytes(&bytes).unwrap();
        assert_eq!(vector.derived_at, None);
    }

    #[test]
    fn direction_zero_is_invalid() {
        let bytes = build_gguf(&base_meta(), &[("direction.0", vec![1.0])]);
        assert!(matches!(
            GlpVector::from_bytes(&bytes),
            Err(GlpError::Conformance(_))
        ));
    }

    #[test]
    fn missing_spec_version_is_fatal() {
        let mut meta = base_meta();
        meta.retain(|(k, _)| *k != "glp.spec_version");
        let bytes = build_gguf(&meta, &[("direction.3", vec![1.0])]);
        assert!(matches!(
            GlpVector::from_bytes(&bytes),
            Err(GlpError::Conformance(_))
        ));
    }

    #[test]
    fn width_mismatch_across_layers_is_fatal() {
        let bytes = build_gguf(
            &base_meta(),
            &[("direction.3", vec![1.0, 2.0]), ("direction.4", vec![1.0])],
        );
        assert!(matches!(
            GlpVector::from_bytes(&bytes),
            Err(GlpError::Conformance(_))
        ));
    }

    #[test]
    fn no_direction_tensors_is_fatal() {
        let bytes = build_gguf(&base_meta(), &[("token_embd.weight", vec![1.0])]);
        assert!(matches!(
            GlpVector::from_bytes(&bytes),
            Err(GlpError::Conformance(_))
        ));
    }

    #[test]
    fn content_hash_verifies_raw_directions_in_numeric_layer_order() {
        // Independently computed SHA-256 of little-endian F32 [1,2,-3,0.5].
        let hash = "7f7746b005589f4bc87ddec595c260984966fc8180a145533f7c955745aefbab";
        for tensors in [
            vec![("direction.3", vec![1.0, 2.0]), ("direction.11", vec![-3.0, 0.5])],
            vec![("direction.11", vec![-3.0, 0.5]), ("direction.3", vec![1.0, 2.0])],
        ] {
            let mut meta = base_meta();
            meta.push(("glp.content_sha256", MetaValue::Str(hash.to_uppercase())));
            meta.push(("glp.created", MetaValue::Str("different packaging metadata".into())));
            let vector = GlpVector::from_bytes(&build_gguf(&meta, &tensors)).unwrap();
            assert_eq!(vector.content_sha256.as_deref(), Some(hash));
        }
    }

    #[test]
    fn content_hash_rejects_changed_tensor_bytes() {
        let mut meta = base_meta();
        meta.push(("glp.content_sha256", MetaValue::Str(
            "7f7746b005589f4bc87ddec595c260984966fc8180a145533f7c955745aefbab".into(),
        )));
        let bytes = build_gguf(&meta, &[
            ("direction.3", vec![1.0, 2.0]),
            ("direction.11", vec![-3.0, 0.6]),
        ]);
        let error = GlpVector::from_bytes(&bytes).unwrap_err();
        assert!(error.to_string().contains("content_sha256 mismatch"));
    }

    #[test]
    fn malformed_content_hash_is_fatal_when_declared() {
        for value in [MetaValue::U32(1), MetaValue::Str("a".repeat(63)), MetaValue::Str("g".repeat(64))] {
            let mut meta = base_meta();
            meta.push(("glp.content_sha256", value));
            let bytes = build_gguf(&meta, &[("direction.3", vec![1.0, 2.0])]);
            assert!(GlpVector::from_bytes(&bytes).unwrap_err().to_string().contains("content_sha256"));
        }
    }

}
