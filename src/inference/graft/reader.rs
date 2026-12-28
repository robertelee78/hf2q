//! Graft GGUF reader with ADR-059 conformance gates.
//!
//! Parsing discipline mirrors `inference/glp/reader.rs` (which follows
//! `input/hf_download/gguf_probe.rs`): bounded counts, explicit resource
//! limits, checked file-controlled arithmetic, no panics on malformed
//! input.
//!
//! Gates enforced here (fatal = hard error, never a fallback):
//! 1. `graft.mode` is REQUIRED and must be `splice_prefix`. Unlike
//!    `glp.mode` (absent → `add`, per the GLP spec), a graft is
//!    cache-integrity state — a missing operation is refused, not
//!    defaulted.
//! 2. `graft.hook_point` must be a recognized splice site. Recognized
//!    but not-yet-implemented staged sites (`window_tail_kv`,
//!    `compressed_kv`, `recurrent_state`) are fatal with a named
//!    message — the reader never silently mis-splices a site it does
//!    not implement (the `glp.mode` pattern applied to sites).
//! 3. `graft.spec_version` must be 1.
//! 4. Tensors are `graft.k.<layer>` / `graft.v.<layer>`, fp32, 3-D
//!    `[n_slots, n_kv_heads, head_dim]`, row-major. Layer indices are
//!    0-based graph layers (unlike GLP's 1-based `direction.N` — a
//!    Qwen3.5 full-attention layer 3 or a Gemma-4 Full layer 0 are
//!    valid graft targets). K and V must cover identical layer sets
//!    with identical shapes; `n_kv_heads` and `head_dim` must be
//!    consistent across every tensor in the file.
//! 5. `graft.n_slots == 0` is the explicit canary artifact: no K/V
//!    tensors are permitted alongside it. `n_slots >= 1` requires at
//!    least one K/V layer pair.
//! 6. `graft.content_sha256`, when declared, is verified over raw F32
//!    bytes in a fixed order: layers ascending by numeric index, K then
//!    V within each layer — excluding metadata and GGUF alignment
//!    padding, before any device placement or normalization.
//! 7. RoPE declaration is REQUIRED (`graft.rope_theta`, f32;
//!    `graft.rotary_dim`, u32): cache K is post-RoPE, so a bank without
//!    a RoPE identity cannot be validated at bind and is refused here.
//!    `graft.position_base` (u32, default 0) and
//!    `graft.mrope_interleaved` (bool, default false) carry the family
//!    flags the bind checks.
//! 8. Site keys (ADR-059 `compressed_kv`, #308): `graft.compress_ratios`
//!    — an i32/u32 array parallel to the model's per-layer compression
//!    schedule — is REQUIRED at the `compressed_kv` site (fabricated
//!    compressed rows are meaningless without the schedule they splice
//!    into) and FORBIDDEN at every other site. The `compressed_kv` site
//!    is shared-KV MQA: bank `n_kv_heads` must be 1 and `graft.k.<layer>`
//!    must equal `graft.v.<layer>` byte-for-byte. Compressed rows are
//!    merged, positionless state, so `graft.position_base` does not
//!    apply (a declared non-zero value is fatal) and no family RoPE flag
//!    applies (`graft.mrope_interleaved=true` is fatal); the RoPE keys
//!    are validated at bind for CHECKPOINT IDENTITY only.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

/// Schema inspection only; the runtime bank reader below remains v1.
pub mod envelope;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const MAX_METADATA: u64 = 4096;
const MAX_TENSORS: u64 = 4096;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_ELEMENTS: u64 = 2_000_000;
const MAX_ALIGNMENT: u64 = 1024 * 1024;
// A phantom-kv bank for a 4B model is ~18 MB; allow generous headroom for
// larger hidden widths and deeper stacks while staying bounded.
const MAX_GRAFT_TENSOR_BYTES: u64 = 256 * 1024 * 1024;

/// Where a graft bank is spliced (ADR-059 splice-site matrix).
///
/// Sites are different cache media, not synonyms: a bank is derived for
/// one site's tensor geometry and is meaningless at another. The staged
/// sites are recognized names so a future file fails with a precise
/// "not implemented by this reader" instead of "unknown site".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraftHookPoint {
    /// Reserved leading slots of full-attention layers (global,
    /// append-only KV). Ships in v1: Qwen3.5/3.6/3.8 full-attn layers,
    /// Gemma-4 Full layers.
    FullAttnKv,
    /// Sliding-window layers: the graft rides the window tail and is
    /// re-injected as the window slides. Staged site 2 (Gemma-4
    /// Sliding layers) — not implemented; loading is fatal.
    WindowTailKv,
    /// DeepSeek-V4 compressor output region (fabricated compressed rows at
    /// the reserved leading positions of every `compress_ratios[layer] != 0`
    /// layer's compressed region; the compressor recurrence tracks real
    /// rows only). Implemented per ADR-059/#308 — DeepSeek-V4 only.
    CompressedKv,
    /// DeltaNet conv/recurrent state buffers. Staged site 4 (the site
    /// that lifts Qwen hybrid coverage beyond full-attn layers) — not
    /// implemented; loading is fatal.
    RecurrentState,
}

impl GraftHookPoint {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FullAttnKv => "full_attn_kv",
            Self::WindowTailKv => "window_tail_kv",
            Self::CompressedKv => "compressed_kv",
            Self::RecurrentState => "recurrent_state",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "full_attn_kv" => Some(Self::FullAttnKv),
            "window_tail_kv" => Some(Self::WindowTailKv),
            "compressed_kv" => Some(Self::CompressedKv),
            "recurrent_state" => Some(Self::RecurrentState),
            _ => None,
        }
    }

    fn implemented(self) -> bool {
        matches!(self, Self::FullAttnKv | Self::CompressedKv)
    }
}

/// How the bank is spliced. v1 implements prefix splicing only
/// (positions `0..N`, phantom-kv's invariant-position contract).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraftMode {
    SplicePrefix,
}

/// Provenance: how the bank was derived (phantom-kv's three kinds). All
/// three splice identically; the kind records the derivation and is
/// carried for audit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraftKind {
    /// K/V extracted from a real cached prefill.
    PrefillKv,
    /// Learned soft-prompt tokens cached as K/V.
    SoftPromptKv,
    /// Learned direct K/V bank (the phantom-kv v3 arm).
    DirectKv,
}

impl GraftKind {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "prefill_kv" => Some(Self::PrefillKv),
            "softprompt_kv" => Some(Self::SoftPromptKv),
            "direct_kv" => Some(Self::DirectKv),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub enum GraftError {
    Io(std::io::Error),
    Malformed(String),
    Conformance(String),
}

impl fmt::Display for GraftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "graft read error: {e}"),
            Self::Malformed(m) => write!(f, "malformed graft GGUF: {m}"),
            Self::Conformance(m) => write!(f, "graft conformance failure: {m}"),
        }
    }
}

impl std::error::Error for GraftError {}
impl From<std::io::Error> for GraftError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// One layer's K/V pair, flattened row-major over
/// `[n_slots, n_kv_heads, head_dim]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GraftLayerKv {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

/// A loaded, conformance-checked graft bank.
#[derive(Debug, Clone)]
pub struct GraftBank {
    pub mode: GraftMode,
    pub kind: GraftKind,
    /// The declared splice site. The family bind must match it exactly.
    pub hook_point: GraftHookPoint,
    /// Bank length N; the graft occupies cache positions `0..N`.
    /// Zero is the explicit canary artifact (no tensors).
    pub n_slots: u32,
    /// Graph layer → K/V pair. Layer indices are 0-based.
    pub layers: BTreeMap<u32, GraftLayerKv>,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// RoPE identity of the bank (cache K is post-RoPE). Required.
    pub rope_theta: f32,
    pub rotary_dim: u32,
    pub position_base: u32,
    pub mrope_interleaved: bool,
    /// The `compressed_kv` site's per-layer compression schedule
    /// (`graft.compress_ratios`), parallel to the model's per-layer
    /// `compress_ratios`. Required at that site; `None` at every other
    /// site (the key is fatal there). Validated equal on every covered
    /// layer at bind (the gemma4 per-layer-array precedent).
    pub compress_ratios: Option<Vec<u32>>,
    pub content_sha256: Option<String>,
    /// Quantization lane the bank was derived against (e.g. `bf16`,
    /// `Q4_K_M`). Informational; cross-lane loads warn at bind.
    pub quant_lane: Option<String>,
}

enum MetaValue {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    /// GGUF array of uint32 (type 9, element type 4) — the canonical
    /// schedule-array encoding this repo's own writer emits
    /// (`backends/gguf/types.rs`).
    U32Array(Vec<u32>),
    /// GGUF array of int32 (type 9, element type 5).
    I32Array(Vec<i32>),
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], GraftError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| GraftError::Malformed("offset overflow".into()))?;
        if end > self.bytes.len() {
            return Err(GraftError::Malformed("unexpected end of file".into()));
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }
    fn u32(&mut self) -> Result<u32, GraftError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, GraftError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, GraftError> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, GraftError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, GraftError> {
        let len = self.u64()?;
        if len > MAX_STRING_BYTES {
            return Err(GraftError::Malformed(format!(
                "string length {len} exceeds budget"
            )));
        }
        let bytes = self.take(len as usize)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|_| GraftError::Malformed("invalid UTF-8 in string".into()))
    }
}

/// Metadata value types per GGUF v3.
fn read_meta_value(reader: &mut Reader, value_type: u32) -> Result<MetaValue, GraftError> {
    match value_type {
        4 => Ok(MetaValue::U32(reader.u32()?)),
        6 => Ok(MetaValue::F32(reader.f32()?)),
        7 => Ok(MetaValue::Bool(reader.take(1)?[0] != 0)),
        8 => Ok(MetaValue::Str(reader.string()?)),
        10 => Ok(MetaValue::U32(reader.u64()? as u32)), // u64 → store truncated
        5 => Ok(MetaValue::U32(reader.i32()? as u32)),  // i32
        _ => Err(GraftError::Malformed(format!(
            "unsupported metadata value type {value_type}"
        ))),
    }
}

/// Read one metadata array. Integer element types are captured (the
/// `graft.compress_ratios` schedule array); every other element type is
/// consumed and skipped.
fn read_meta_array(
    reader: &mut Reader,
    elem_type: u32,
    count: u64,
) -> Result<Option<MetaValue>, GraftError> {
    if count > MAX_ARRAY_ELEMENTS {
        return Err(GraftError::Malformed(format!(
            "array element count {count} exceeds budget"
        )));
    }
    match elem_type {
        4 => {
            let mut values = Vec::with_capacity(count as usize);
            for _ in 0..count {
                values.push(reader.u32()?);
            }
            Ok(Some(MetaValue::U32Array(values)))
        }
        5 => {
            let mut values = Vec::with_capacity(count as usize);
            for _ in 0..count {
                values.push(reader.i32()?);
            }
            Ok(Some(MetaValue::I32Array(values)))
        }
        _ => {
            for _ in 0..count {
                read_meta_value(reader, elem_type)?;
            }
            Ok(None)
        }
    }
}

struct TensorInfo {
    name: String,
    n_dims: u32,
    dims: Vec<u64>,
    ggml_type: u32,
    offset: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Schema {
    Prefix,
    Regions,
}

fn parse_gguf(
    bytes: &[u8],
    schema: Schema,
) -> Result<(BTreeMap<String, MetaValue>, Vec<TensorInfo>, u64), GraftError> {
    let mut reader = Reader::new(bytes);
    if reader.take(4)? != GGUF_MAGIC {
        return Err(GraftError::Malformed("bad GGUF magic".into()));
    }
    if reader.u32()? != GGUF_VERSION {
        return Err(GraftError::Malformed("graft requires GGUF v3".into()));
    }
    let tensor_count = reader.u64()?;
    let metadata_count = reader.u64()?;
    // Zero tensors is a VALID graft file: the zero-slot canary artifact
    // (graft.n_slots=0) carries no K/V tensors by definition. The
    // graft-specific gates below reject emptiness that matters
    // (n_slots>0 with no tensors). Only the upper bound is fatal here.
    if tensor_count > MAX_TENSORS {
        return Err(GraftError::Malformed(format!(
            "tensor count {tensor_count} outside 0..={MAX_TENSORS}"
        )));
    }
    if metadata_count == 0 || metadata_count > MAX_METADATA {
        return Err(GraftError::Malformed(format!(
            "metadata count {metadata_count} outside 1..={MAX_METADATA}"
        )));
    }

    let mut metadata = BTreeMap::new();
    for _ in 0..metadata_count {
        let key = reader.string()?;
        let value_type = reader.u32()?;
        // V2 is closed and typed. In particular, neither last-key-wins nor
        // the legacy signed/wide integer conversions can select a version.
        if schema == Schema::Regions
            && (metadata.contains_key(&key) || !matches!(value_type, 4 | 8 | 9))
        {
            return Err(GraftError::Malformed(format!(
                "duplicate or wrongly typed region metadata {key}"
            )));
        }
        if value_type == 9 {
            let elem_type = reader.u32()?;
            if schema == Schema::Regions && !matches!(elem_type, 4 | 5) {
                return Err(GraftError::Malformed(format!(
                    "unsupported region array type for {key}"
                )));
            }
            let count = reader.u64()?;
            if let Some(value) = read_meta_array(&mut reader, elem_type, count)? {
                metadata.insert(key, value);
            }
            continue;
        }
        let value = read_meta_value(&mut reader, value_type)?;
        metadata.insert(key, value);
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = reader.string()?;
        let n_dims = reader.u32()?;
        if n_dims == 0 || n_dims > 4 {
            return Err(GraftError::Malformed(format!(
                "tensor {name}: dim count {n_dims} outside 1..=4"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(reader.u64()?);
        }
        let ggml_type = reader.u32()?;
        let offset = reader.u64()?;
        tensors.push(TensorInfo {
            name,
            n_dims,
            dims,
            ggml_type,
            offset,
        });
    }

    // tensor data starts at next alignment boundary
    let alignment = match metadata.get("general.alignment") {
        Some(MetaValue::U32(a)) => *a as u64,
        _ => 32,
    };
    if alignment == 0 || alignment > MAX_ALIGNMENT {
        return Err(GraftError::Malformed(format!(
            "alignment {alignment} outside 1..={MAX_ALIGNMENT}"
        )));
    }
    let data_offset = reader.pos.div_ceil(alignment as usize) * alignment as usize;
    Ok((metadata, tensors, data_offset as u64))
}

/// Raw tensor byte range for a parsed tensor, with checked arithmetic
/// and the file-size bound (S11 discipline: all file-controlled
/// arithmetic is checked).
fn tensor_byte_range(
    bytes: &[u8],
    tensor: &TensorInfo,
    data_offset: u64,
) -> Result<(usize, usize), GraftError> {
    let byte_len: u64 = tensor
        .dims
        .iter()
        .try_fold(4u64, |acc, &d| {
            acc.checked_mul(d).filter(|&v| v <= MAX_GRAFT_TENSOR_BYTES)
        })
        .ok_or_else(|| {
            GraftError::Malformed(format!(
                "tensor {:?}: byte length exceeds budget",
                tensor.name
            ))
        })?;
    let tensor_offset = usize::try_from(tensor.offset).map_err(|_| {
        GraftError::Malformed(format!(
            "tensor {:?} offset {} exceeds the address space",
            tensor.name, tensor.offset
        ))
    })?;
    let start = (data_offset as usize)
        .checked_add(tensor_offset)
        .ok_or_else(|| {
            GraftError::Malformed(format!(
                "tensor {:?} data start (offset {tensor_offset}) overflows",
                tensor.name
            ))
        })?;
    let end = start
        .checked_add(byte_len as usize)
        .ok_or_else(|| GraftError::Malformed(format!(
            "tensor {:?} data end (start {start} + {byte_len}) overflows",
            tensor.name
        )))?;
    if end > bytes.len() {
        return Err(GraftError::Malformed(format!(
            "tensor {:?} data range exceeds file size",
            tensor.name
        )));
    }
    Ok((start, end))
}

fn read_f32_tensor(bytes: &[u8], tensor: &TensorInfo, data_offset: u64) -> Result<Vec<f32>, GraftError> {
    let (start, end) = tensor_byte_range(bytes, tensor, data_offset)?;
    let count = (end - start) / 4;
    let mut values = Vec::with_capacity(count);
    for chunk in bytes[start..end].chunks_exact(4) {
        values.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(values)
}

impl GraftBank {
    /// Load and conformance-check a graft bank from a GGUF file.
    pub fn load(path: &Path) -> Result<Self, GraftError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GraftError> {
        let (mut metadata, tensors, data_offset) = parse_gguf(bytes, Schema::Prefix)?;

        // Gate 1: mode — REQUIRED (a graft is cache-integrity state; a
        // missing operation is refused, not defaulted — deliberate
        // divergence from glp.mode's absent→add spec default).
        let mode = match metadata.get("graft.mode") {
            Some(MetaValue::Str(s)) if s == "splice_prefix" => GraftMode::SplicePrefix,
            Some(MetaValue::Str(s)) => {
                return Err(GraftError::Conformance(format!(
                    "graft.mode {s:?} is not implemented (fatal: never fall back to splice_prefix)"
                )));
            }
            Some(_) => return Err(GraftError::Malformed("graft.mode must be a string".into())),
            None => {
                return Err(GraftError::Conformance(
                    "graft.mode missing; refusing to guess the splice operation".into(),
                ));
            }
        };

        // Gate 2: splice site — recognized values only; staged sites are
        // fatal with a named message.
        let hook_point = match metadata.get("graft.hook_point") {
            Some(MetaValue::Str(s)) => GraftHookPoint::parse(s).ok_or_else(|| {
                GraftError::Conformance(format!(
                    "graft.hook_point {s:?} is not a recognized splice site \
                     (recognized: full_attn_kv, window_tail_kv, compressed_kv, \
                     recurrent_state)"
                ))
            })?,
            Some(_) => {
                return Err(GraftError::Malformed(
                    "graft.hook_point must be a string".into(),
                ))
            }
            None => {
                return Err(GraftError::Conformance(
                    "graft.hook_point missing; refusing to guess the splice site".into(),
                ));
            }
        };
        if !hook_point.implemented() {
            return Err(GraftError::Conformance(format!(
                "graft.hook_point {:?} is a recognized staged site but is not \
                 implemented by this reader (ADR-059 site matrix); refusing to \
                 mis-splice it as full_attn_kv",
                hook_point.as_str()
            )));
        }

        // Gate 3: spec version.
        match metadata.get("graft.spec_version") {
            Some(MetaValue::U32(1)) => {}
            Some(MetaValue::U32(v)) => {
                return Err(GraftError::Conformance(format!(
                    "graft.spec_version {v} unsupported (this reader implements 1)"
                )));
            }
            Some(_) => {
                return Err(GraftError::Malformed(
                    "graft.spec_version must be uint32".into(),
                ))
            }
            None => {
                return Err(GraftError::Conformance(
                    "graft.spec_version missing; cannot tell which contract this file holds".into(),
                ));
            }
        }

        // Provenance kind — required, one of phantom-kv's three.
        let kind = match metadata.get("graft.kind") {
            Some(MetaValue::Str(s)) => GraftKind::parse(s).ok_or_else(|| {
                GraftError::Conformance(format!(
                    "graft.kind {s:?} is not a recognized derivation kind \
                     (recognized: prefill_kv, softprompt_kv, direct_kv)"
                ))
            })?,
            Some(_) => {
                return Err(GraftError::Malformed(
                    "graft.kind must be a string".into(),
                ))
            }
            None => {
                return Err(GraftError::Conformance(
                    "graft.kind missing; provenance is required on a cache-integrity artifact".into(),
                ));
            }
        };

        let n_slots = match metadata.get("graft.n_slots") {
            Some(MetaValue::U32(n)) => *n,
            Some(_) => {
                return Err(GraftError::Malformed(
                    "graft.n_slots must be uint32".into(),
                ))
            }
            None => {
                return Err(GraftError::Conformance(
                    "graft.n_slots missing; the bank length defines the splice region".into(),
                ));
            }
        };

        // Gate 7: RoPE declaration — required (cache K is post-RoPE).
        let rope_theta = match metadata.get("graft.rope_theta") {
            Some(MetaValue::F32(t)) => *t,
            Some(_) => {
                return Err(GraftError::Malformed(
                    "graft.rope_theta must be float32".into(),
                ))
            }
            None => {
                return Err(GraftError::Conformance(
                    "graft.rope_theta missing; a post-RoPE K bank cannot be \
                     validated at bind without its RoPE identity".into(),
                ));
            }
        };
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(GraftError::Malformed(format!(
                "graft.rope_theta {rope_theta} must be finite and positive"
            )));
        }
        let rotary_dim = match metadata.get("graft.rotary_dim") {
            Some(MetaValue::U32(d)) => *d,
            Some(_) => {
                return Err(GraftError::Malformed(
                    "graft.rotary_dim must be uint32".into(),
                ))
            }
            None => {
                return Err(GraftError::Conformance(
                    "graft.rotary_dim missing; a post-RoPE K bank cannot be \
                     validated at bind without its RoPE identity".into(),
                ));
            }
        };
        let position_base = match metadata.get("graft.position_base") {
            Some(MetaValue::U32(p)) => *p,
            Some(_) => {
                return Err(GraftError::Malformed(
                    "graft.position_base must be uint32".into(),
                ))
            }
            None => 0,
        };
        let mrope_interleaved = match metadata.get("graft.mrope_interleaved") {
            Some(MetaValue::Bool(b)) => *b,
            Some(_) => {
                return Err(GraftError::Malformed(
                    "graft.mrope_interleaved must be bool".into(),
                ))
            }
            None => false,
        };

        // Gate 8 (site keys, ADR-059 compressed_kv / #308):
        // `graft.compress_ratios` — the per-layer compression schedule
        // parallel to the model's own array. Required at the
        // `compressed_kv` site (fabricated compressed rows are
        // meaningless without the schedule they splice into); forbidden
        // at every other site (a site-specific key never travels).
        let compress_ratios = match metadata.remove("graft.compress_ratios") {
            Some(MetaValue::U32Array(values)) => Some(values),
            Some(MetaValue::I32Array(values)) => {
                if let Some(negative) = values.iter().find(|value| **value < 0) {
                    return Err(GraftError::Malformed(format!(
                        "graft.compress_ratios contains a negative entry {negative}; \
                         compression ratios are non-negative"
                    )));
                }
                Some(values.into_iter().map(|value| value as u32).collect())
            }
            Some(_) => {
                return Err(GraftError::Malformed(
                    "graft.compress_ratios must be an i32/u32 array".into(),
                ))
            }
            None => None,
        };
        match (hook_point, compress_ratios.as_ref()) {
            (GraftHookPoint::CompressedKv, None) => {
                return Err(GraftError::Conformance(
                    "graft.compress_ratios missing; the compressed_kv site requires \
                     the per-layer compression schedule parallel to the model's \
                     (a fabricated compressed row is meaningless without the \
                     schedule it splices into)"
                        .into(),
                ));
            }
            (GraftHookPoint::CompressedKv, Some(values)) if values.is_empty() => {
                return Err(GraftError::Malformed(
                    "graft.compress_ratios is empty; the schedule is parallel to the \
                     model's per-layer array"
                        .into(),
                ));
            }
            (GraftHookPoint::CompressedKv, _) => {}
            (_, Some(_)) => {
                return Err(GraftError::Conformance(format!(
                    "graft.compress_ratios is a compressed_kv-site key and is not \
                     valid at the {:?} site",
                    hook_point.as_str()
                )));
            }
            (_, None) => {}
        }
        // Compressed rows are merged, positionless state (the site's own
        // ADR-059 contract): positions exist only in the window/raw token
        // series, so `graft.position_base` does not apply at this site and
        // no family RoPE flag does either — the RoPE keys above are
        // checkpoint identity only, validated at bind.
        if hook_point == GraftHookPoint::CompressedKv {
            if position_base != 0 {
                return Err(GraftError::Conformance(
                    "graft.position_base does not apply at the compressed_kv site: \
                     compressed rows are merged, positionless state (positions \
                     exist only in the window/raw token series)"
                        .into(),
                ));
            }
            if mrope_interleaved {
                return Err(GraftError::Conformance(
                    "graft.mrope_interleaved=true does not apply at the \
                     compressed_kv site: no family RoPE flag applies to merged \
                     compressed state (the RoPE keys are checkpoint identity only)"
                        .into(),
                ));
            }
        }

        let content_sha256 = match metadata.get("graft.content_sha256") {
            Some(MetaValue::Str(s))
                if s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) =>
            {
                Some(s.to_ascii_lowercase())
            }
            Some(_) => {
                return Err(GraftError::Malformed(
                    "graft.content_sha256 must be a 64-hex SHA-256 string".into(),
                ))
            }
            None => None,
        };
        // Checkpoint identity is NOT read here: it lives in the
        // GGUF-conventional `general.base_model.0.*` keys and is
        // validated by the compatibility module through the same
        // `CheckpointIdentity` trust boundary GLP uses (ADR-059).
        let quant_lane = match metadata.get("graft.quant_lane") {
            Some(MetaValue::Str(s)) => Some(s.clone()),
            Some(_) => {
                return Err(GraftError::Malformed(
                    "graft.quant_lane must be a string".into(),
                ))
            }
            None => None,
        };

        // Gate 4/5: K/V tensors.
        let mut layers: BTreeMap<u32, (Option<Vec<f32>>, Option<Vec<f32>>)> = BTreeMap::new();
        let mut raw_bytes: BTreeMap<u32, (Vec<u8>, Vec<u8>)> = BTreeMap::new();
        let mut n_kv_heads: Option<usize> = None;
        let mut head_dim: Option<usize> = None;
        for tensor in &tensors {
            let (side, suffix) = match tensor.name.strip_prefix("graft.k.") {
                Some(suffix) => (0, suffix),
                None => match tensor.name.strip_prefix("graft.v.") {
                    Some(suffix) => (1, suffix),
                    None => continue,
                },
            };
            let layer: u32 = suffix.parse().map_err(|_| {
                GraftError::Malformed(format!(
                    "graft tensor name {:?} has non-numeric layer suffix",
                    tensor.name
                ))
            })?;
            let name = tensor.name.as_str();
            if n_slots == 0 {
                return Err(GraftError::Conformance(format!(
                    "graft.n_slots is 0 (canary artifact) but tensor {name:?} \
                     is present; a canary bank carries no K/V tensors"
                )));
            }
            if tensor.n_dims != 3 {
                return Err(GraftError::Conformance(format!(
                    "{name} must be 3-D [n_slots, n_kv_heads, head_dim] \
                     (got {} dims)",
                    tensor.n_dims
                )));
            }
            if tensor.ggml_type != 0 {
                return Err(GraftError::Conformance(format!(
                    "{name} must be fp32 (ggml type {})",
                    tensor.ggml_type
                )));
            }
            if tensor.dims[0] != n_slots as u64 {
                return Err(GraftError::Conformance(format!(
                    "{name} slot dim {} disagrees with graft.n_slots {n_slots}",
                    tensor.dims[0]
                )));
            }
            let heads = usize::try_from(tensor.dims[1]).map_err(|_| {
                GraftError::Malformed(format!(
                    "{name} n_kv_heads {} exceeds the address space",
                    tensor.dims[1]
                ))
            })?;
            let dim = usize::try_from(tensor.dims[2]).map_err(|_| {
                GraftError::Malformed(format!(
                    "{name} head_dim {} exceeds the address space",
                    tensor.dims[2]
                ))
            })?;
            if heads == 0 || dim == 0 {
                return Err(GraftError::Conformance(format!(
                    "{name} has a zero n_kv_heads or head_dim"
                )));
            }
            match n_kv_heads {
                None => n_kv_heads = Some(heads),
                Some(existing) if existing != heads => {
                    return Err(GraftError::Conformance(format!(
                        "{name} n_kv_heads {heads} differs from earlier {existing}"
                    )));
                }
                _ => {}
            }
            match head_dim {
                None => head_dim = Some(dim),
                Some(existing) if existing != dim => {
                    return Err(GraftError::Conformance(format!(
                        "{name} head_dim {dim} differs from earlier {existing}"
                    )));
                }
                _ => {}
            }
            let values = read_f32_tensor(bytes, tensor, data_offset)?;
            let entry = layers.entry(layer).or_insert((None, None));
            let slot = if side == 0 { &mut entry.0 } else { &mut entry.1 };
            if slot.is_some() {
                return Err(GraftError::Malformed(format!("duplicate {name}")));
            }
            *slot = Some(values);
            let (start, end) = tensor_byte_range(bytes, tensor, data_offset)?;
            let raw_entry = raw_bytes.entry(layer).or_insert((Vec::new(), Vec::new()));
            if side == 0 {
                raw_entry.0 = bytes[start..end].to_vec();
            } else {
                raw_entry.1 = bytes[start..end].to_vec();
            }
        }

        if n_slots == 0 {
            // Canary artifact: no tensors permitted (checked above); an
            // otherwise-valid empty bank loads for the no-op canary.
            if !layers.is_empty() {
                return Err(GraftError::Conformance(
                    "canary bank (n_slots=0) must carry no layers".into(),
                ));
            }
        } else {
            if layers.is_empty() {
                return Err(GraftError::Conformance(
                    "no graft.k.<layer>/graft.v.<layer> tensors found; not a graft bank".into(),
                ));
            }
            // The compressed_kv site is shared-KV MQA (one KV head; the
            // compressed region is a single K==V series — the #309
            // producer contract).
            if hook_point == GraftHookPoint::CompressedKv
                && n_kv_heads.unwrap_or(0) != 1
            {
                return Err(GraftError::Conformance(format!(
                    "graft n_kv_heads {} must be 1 at the compressed_kv site — \
                     DeepSeek-V4's compressed region is shared-KV MQA (one K==V series)",
                    n_kv_heads.unwrap_or(0)
                )));
            }
            for (layer, (k, v)) in &layers {
                if hook_point == GraftHookPoint::CompressedKv && k != v {
                    return Err(GraftError::Conformance(format!(
                        "layer {layer}: graft.k != graft.v — the compressed_kv site \
                         is shared-KV MQA (K == V rows); a divergent pair is a \
                         wrong-site bank"
                    )));
                }
                match (k, v) {
                    (Some(_), Some(_)) => {}
                    (Some(_), None) => {
                        return Err(GraftError::Conformance(format!(
                            "layer {layer} has graft.k but no graft.v"
                        )))
                    }
                    (None, Some(_)) => {
                        return Err(GraftError::Conformance(format!(
                            "layer {layer} has graft.v but no graft.k"
                        )))
                    }
                    (None, None) => unreachable!("entry exists only when a side was stored"),
                }
            }
        }

        // Gate 6: content hash — layers ascending, K then V within each
        // layer, raw F32 bytes, before any normalization or placement.
        if let Some(expected) = content_sha256.as_deref() {
            use sha2::{Digest, Sha256};
            let mut hasher = Sha256::new();
            for (k, v) in raw_bytes.values() {
                hasher.update(k);
                hasher.update(v);
            }
            let actual = hex::encode(hasher.finalize());
            if actual != expected {
                return Err(GraftError::Conformance(format!(
                    "graft.content_sha256 mismatch: declared {expected}, computed {actual}"
                )));
            }
        }

        let layers = layers
            .into_iter()
            .map(|(layer, (k, v))| {
                let k = k.expect("pair completeness checked above");
                let v = v.expect("pair completeness checked above");
                if k.len() != v.len() {
                    return Err(GraftError::Conformance(format!(
                        "layer {layer}: graft.k and graft.v element counts differ \
                         ({} vs {}) — shapes were validated equal, so this is a torn file",
                        k.len(),
                        v.len()
                    )));
                }
                Ok((layer, GraftLayerKv { k, v }))
            })
            .collect::<Result<BTreeMap<u32, GraftLayerKv>, GraftError>>()?;

        Ok(Self {
            mode,
            kind,
            hook_point,
            n_slots,
            layers,
            n_kv_heads: n_kv_heads.unwrap_or(0),
            head_dim: head_dim.unwrap_or(0),
            rope_theta,
            rotary_dim,
            position_base,
            mrope_interleaved,
            compress_ratios,
            content_sha256,
            quant_lane,
        })
    }
}
