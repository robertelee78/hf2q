//! Standalone GGUF emitter for mmproj — ADR-012 Decision 18.
//!
//! Writes a valid GGUF v3 file with `general.architecture = "clip"`
//! metadata + F16 vision + projector tensors. The file is consumable
//! by the peer's mtmd-cli (as a read-only reader per sovereignty)
//! and by our own `src/inference/vision/mmproj.rs` loader (Layer B's
//! round-trip gate).
//!
//! GGUF spec: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
//!
//! Byte layout (version 3):
//!
//!   [0..4]          magic "GGUF"
//!   [4..8]          version u32
//!   [8..16]         tensor_count u64
//!   [16..24]        kv_count u64
//!   [24..]          N × metadata KV
//!   [...]           N × tensor_info (name, n_dims, shape, dtype, offset)
//!   [aligned 32]    concatenated tensor data

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::path::Path;

use super::config::VisionConfig;
use super::convert::{VitTensor, VitTensorPlan};
use super::VitConvertError;
use crate::core::paired_artifact::{
    KEY_PAIR_GENERATION, KEY_PAIR_SCHEMA_VERSION, PAIR_METADATA_SCHEMA_VERSION,
};
use crate::core::provenance::{KEY_PRODUCER_VERSION, KEY_SOURCE_SHA256};

const GGUF_MAGIC: [u8; 4] = [0x47, 0x47, 0x55, 0x46]; // "GGUF"
const GGUF_VERSION: u32 = 3;
const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_F32: u32 = 0;
const ALIGNMENT: u64 = 32;

/// GGUF metadata value types (subset used by mmproj writer).
///
/// Wedge-4f (iter-224 row 6): added `Bool` + `ArrayBool` so the writer
/// can emit Qwen3-VL's `clip.use_gelu` (Bool) and
/// `clip.vision.is_deepstack_layers` (Bool[]) keys at the same byte
/// shape the peer's `add_vision_is_deepstack_layers` writer produces and
/// hf2q's loader at `src/inference/vision/mmproj.rs::read_deepstack_indexes`
/// consumes.
#[derive(Debug, Clone)]
enum MetaValue {
    String(String),
    Uint32(u32),
    Float32(f32),
    Bool(bool),
    ArrayBool(Vec<bool>),
    ArrayFloat32(Vec<f32>),
}

const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;

/// Write a mmproj GGUF file to `output` carrying `tensors` with the
/// metadata describing `vision_config`. Tensors are written in sorted
/// name order for reproducibility.
pub fn write_mmproj_gguf(
    output: &Path,
    vision_config: &VisionConfig,
    tensors: &HashMap<String, VitTensor>,
) -> Result<(), VitConvertError> {
    write_mmproj_gguf_with_provenance(output, vision_config, tensors, None)
}

/// Write a projector GGUF and, when supplied, bind it to the exact source
/// bundle used for the paired text artifact.
pub fn write_mmproj_gguf_with_provenance(
    output: &Path,
    vision_config: &VisionConfig,
    tensors: &HashMap<String, VitTensor>,
    source_sha256: Option<&str>,
) -> Result<(), VitConvertError> {
    write_mmproj_gguf_with_provenance_and_pair(output, vision_config, tensors, source_sha256, None)
}

/// Write a projector GGUF with optional source and pair-generation binding.
pub fn write_mmproj_gguf_with_provenance_and_pair(
    output: &Path,
    vision_config: &VisionConfig,
    tensors: &HashMap<String, VitTensor>,
    source_sha256: Option<&str>,
    pair_generation: Option<&str>,
) -> Result<(), VitConvertError> {
    let file = File::create(output)
        .map_err(|e| VitConvertError::GgufEmit(format!("create {:?}: {}", output, e)))?;
    let mut w = BufWriter::new(file);
    write_mmproj_to(
        &mut w,
        vision_config,
        tensors,
        source_sha256,
        pair_generation,
    )?;
    w.flush()
        .map_err(|e| VitConvertError::GgufEmit(format!("flush: {}", e)))?;
    Ok(())
}

pub(super) fn planned_mmproj_gguf_bytes_from_layout(
    vision_config: &VisionConfig,
    tensors: &HashMap<String, VitTensorPlan>,
    source_sha256: Option<&str>,
    pair_generation: Option<&str>,
) -> Result<u64, VitConvertError> {
    let mut sizing = SizingWriter::default();
    write_mmproj_to(
        &mut sizing,
        vision_config,
        tensors,
        source_sha256,
        pair_generation,
    )?;
    Ok(sizing.position)
}

trait MmprojTensorLayout {
    fn shape(&self) -> &[usize];
    fn dtype(&self) -> &crate::ir::DType;
    fn data(&self) -> Option<&[u8]>;
}

impl MmprojTensorLayout for VitTensor {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> &crate::ir::DType {
        &self.dtype
    }

    fn data(&self) -> Option<&[u8]> {
        Some(&self.data)
    }
}

impl MmprojTensorLayout for VitTensorPlan {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> &crate::ir::DType {
        &self.dtype
    }

    fn data(&self) -> Option<&[u8]> {
        None
    }
}

fn write_mmproj_to<W: Write + Seek, T: MmprojTensorLayout>(
    w: &mut W,
    vision_config: &VisionConfig,
    tensors: &HashMap<String, T>,
    source_sha256: Option<&str>,
    pair_generation: Option<&str>,
) -> Result<(), VitConvertError> {
    // Sort tensor names for deterministic output (same-input byte-identical).
    let mut names: Vec<&String> = tensors.keys().collect();
    names.sort();
    let tensor_count = names.len() as u64;

    // Metadata per clip-model.h conventions.
    let mut metadata = build_metadata(vision_config);
    if let Some(source_sha256) = source_sha256 {
        metadata.push((
            KEY_PRODUCER_VERSION.to_owned(),
            MetaValue::String(format!("hf2q {}", env!("CARGO_PKG_VERSION"))),
        ));
        metadata.push((
            KEY_SOURCE_SHA256.to_owned(),
            MetaValue::String(source_sha256.to_owned()),
        ));
    }
    if let Some(generation) = pair_generation {
        metadata.push((
            KEY_PAIR_SCHEMA_VERSION.to_owned(),
            MetaValue::String(PAIR_METADATA_SCHEMA_VERSION.to_owned()),
        ));
        metadata.push((
            KEY_PAIR_GENERATION.to_owned(),
            MetaValue::String(generation.to_owned()),
        ));
    }
    let kv_count = metadata.len() as u64;

    // --- Header ---
    w.write_all(&GGUF_MAGIC)?;
    w.write_all(&GGUF_VERSION.to_le_bytes())?;
    w.write_all(&tensor_count.to_le_bytes())?;
    w.write_all(&kv_count.to_le_bytes())?;

    // --- Metadata KV ---
    for (key, value) in &metadata {
        write_kv(w, key, value)?;
    }

    // --- Pass 1: compute tensor data offsets (writes info entries) ---
    // We need offsets relative to the start of the tensor data section.
    // Compute sizes first, then write headers + offsets, then data.
    //
    // Each tensor's F16 payload size = numel * 2.
    struct Info<'a> {
        name: &'a str,
        shape: &'a [usize],
        dtype: u32,
        size: u64,
        offset: u64,
    }

    let mut infos: Vec<Info> = Vec::with_capacity(names.len());
    let mut running_offset: u64 = 0;
    for name in &names {
        let t = &tensors[*name];
        let numel = t.shape().iter().try_fold(1_u64, |product, dimension| {
            let dimension = u64::try_from(*dimension).map_err(|_| {
                VitConvertError::GgufEmit(format!(
                    "tensor {:?} dimension does not fit in u64",
                    name
                ))
            })?;
            product.checked_mul(dimension).ok_or_else(|| {
                VitConvertError::GgufEmit(format!("tensor {:?} element count overflows u64", name))
            })
        })?;
        // ADR-021 iter-11b: honor per-tensor dtype set by the converter
        // (norms + biases are F32; weights are F16). Pre-fix this loop
        // hardcoded F16 + 2-byte size, which produced 210 wrong-dtype
        // tensors and crashed the stock peer's `clip_model_loader::warmup`
        // on `GGML_ASSERT(a->type == GGML_TYPE_F32)`.
        let (gguf_dtype, bytes_per_elem) = match t.dtype() {
            crate::ir::DType::F32 => (GGML_TYPE_F32, 4u64),
            crate::ir::DType::F16 => (GGML_TYPE_F16, 2u64),
            ref other => {
                return Err(VitConvertError::GgufEmit(format!(
                    "write_mmproj_gguf: unsupported dtype {:?} for tensor {:?} \
                     — only F32 (norms + biases) and F16 (weights) are emitted",
                    other, name
                )));
            }
        };
        let size = numel.checked_mul(bytes_per_elem).ok_or_else(|| {
            VitConvertError::GgufEmit(format!("tensor {:?} byte length overflows u64", name))
        })?;
        infos.push(Info {
            name: name.as_str(),
            shape: t.shape(),
            dtype: gguf_dtype,
            size,
            offset: running_offset,
        });
        // Align each tensor's payload to 32 bytes.
        running_offset = running_offset
            .checked_add(size)
            .map(|offset| align_up(offset, ALIGNMENT))
            .ok_or_else(|| {
                VitConvertError::GgufEmit("mmproj tensor data offsets overflow u64".into())
            })?;
    }

    for info in &infos {
        // name (gguf-string: u64 len, utf8 bytes)
        write_gguf_string(w, info.name)?;
        // n_dims u32
        w.write_all(&(info.shape.len() as u32).to_le_bytes())?;
        // shape u64 × n_dims (reverse to innermost-first per GGUF convention)
        for dim in info.shape.iter().rev() {
            w.write_all(&(*dim as u64).to_le_bytes())?;
        }
        // dtype u32
        w.write_all(&info.dtype.to_le_bytes())?;
        // offset u64 (relative to start of tensor data section)
        w.write_all(&info.offset.to_le_bytes())?;
    }

    // --- Align to 32 bytes before tensor data ---
    let header_end = current_pos(w)?;
    let data_start = align_up(header_end, ALIGNMENT);
    for _ in header_end..data_start {
        w.write_all(&[0u8])?;
    }

    // --- Pass 2: write tensor data with inter-tensor alignment ---
    for (i, info) in infos.iter().enumerate() {
        let t = &tensors[info.name];
        if let Some(data) = t.data() {
            if data.len() as u64 != info.size {
                return Err(VitConvertError::GgufEmit(format!(
                    "tensor {:?} payload is {} bytes, planned {}",
                    info.name,
                    data.len(),
                    info.size
                )));
            }
            w.write_all(data)?;
        } else {
            let delta = i64::try_from(info.size).map_err(|_| {
                VitConvertError::GgufEmit(format!(
                    "tensor {:?} planned payload exceeds i64",
                    info.name
                ))
            })?;
            w.seek(std::io::SeekFrom::Current(delta))?;
        }
        // Align to next tensor's offset boundary unless last.
        if i + 1 < infos.len() {
            let next_expected = infos[i + 1].offset;
            let written = info.offset + info.size;
            for _ in written..next_expected {
                w.write_all(&[0u8])?;
            }
        }
    }

    Ok(())
}

#[derive(Default)]
struct SizingWriter {
    position: u64,
}

impl Write for SizingWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.position = self
            .position
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| std::io::Error::other("planned mmproj size overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for SizingWriter {
    fn seek(&mut self, position: std::io::SeekFrom) -> std::io::Result<u64> {
        let next = match position {
            std::io::SeekFrom::Start(position) => Some(position),
            std::io::SeekFrom::Current(delta) => self.position.checked_add_signed(delta),
            std::io::SeekFrom::End(_) => None,
        }
        .ok_or_else(|| std::io::Error::other("invalid planned mmproj sizing seek"))?;
        self.position = next;
        Ok(next)
    }
}

fn align_up(n: u64, to: u64) -> u64 {
    let r = n % to;
    if r == 0 {
        n
    } else {
        n + (to - r)
    }
}

fn current_pos(w: &mut (impl Write + Seek)) -> std::io::Result<u64> {
    // BufWriter<File> implements Seek (transitive over W: Write + Seek), and
    // `stream_position()` flushes any buffered bytes before delegating to the
    // underlying file's position cursor. Without this real implementation the
    // 32-byte tensor-data alignment padding at lines 138-143 wrote ZERO bytes
    // (header_end was always 0 → align_up(0, 32) = 0 → empty 0..0 range), so
    // every emitted mmproj GGUF was 1 byte short and every tensor's data was
    // misaligned by one byte. Bug discovered 2026-05-07 via Wedge-4f live
    // smoke test on Qwen3-VL-2B-Instruct against ADR-021's worktree.
    w.stream_position()
}

/// Write a GGUF string: u64 length prefix + UTF-8 bytes.
fn write_gguf_string<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())
}

/// Write one KV pair: key-string + value-type-u32 + value bytes.
fn write_kv<W: Write>(w: &mut W, key: &str, value: &MetaValue) -> std::io::Result<()> {
    write_gguf_string(w, key)?;
    match value {
        MetaValue::String(s) => {
            w.write_all(&GGUF_TYPE_STRING.to_le_bytes())?;
            write_gguf_string(w, s)
        }
        MetaValue::Uint32(v) => {
            w.write_all(&GGUF_TYPE_UINT32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())
        }
        MetaValue::Float32(v) => {
            w.write_all(&GGUF_TYPE_FLOAT32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())
        }
        // Wedge-4f: Bool + ArrayBool encode as 1-byte (0|1) values per
        // GGUF spec. The mmproj loader at
        // `src/inference/vision/mmproj.rs::read_deepstack_indexes`
        // walks an `Array(Bool)` of length `block_count` and pushes
        // every `true`-flagged index into `deepstack_indexes`.
        MetaValue::Bool(v) => {
            w.write_all(&GGUF_TYPE_BOOL.to_le_bytes())?;
            w.write_all(&[*v as u8])
        }
        MetaValue::ArrayBool(arr) => {
            w.write_all(&GGUF_TYPE_ARRAY.to_le_bytes())?;
            w.write_all(&GGUF_TYPE_BOOL.to_le_bytes())?;
            w.write_all(&(arr.len() as u64).to_le_bytes())?;
            for &b in arr {
                w.write_all(&[b as u8])?;
            }
            Ok(())
        }
        MetaValue::ArrayFloat32(arr) => {
            w.write_all(&GGUF_TYPE_ARRAY.to_le_bytes())?;
            w.write_all(&GGUF_TYPE_FLOAT32.to_le_bytes())?;
            w.write_all(&(arr.len() as u64).to_le_bytes())?;
            for v in arr {
                w.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        }
    }
}

/// Build the mmproj metadata key-value list.
///
/// Keys per clip-model.h / `src/inference/vision/mmproj.rs` (load side).
///
/// Wedge-4f (iter-224 row 6) adds the Qwen3-VL-specific keys when
/// `cfg.is_qwen3vl()` returns true:
///   - `clip.use_gelu = true`               (Bool; clip-impl.h:USE_GELU)
///   - `clip.vision.spatial_merge_size`     (u32; typically 2 for Qwen3-VL)
///   - `clip.vision.is_deepstack_layers`    (Bool[block_count])
///   - `clip.vision.projection_dim`         (u32; LM hidden_size — when known)
///
/// These keys mirror the canonical converter's
/// `Qwen3VLVisionModel.set_gguf_parameters` writer.
fn build_metadata(cfg: &VisionConfig) -> Vec<(String, MetaValue)> {
    let mut kvs: Vec<(String, MetaValue)> = vec![
        (
            "general.architecture".into(),
            MetaValue::String("clip".into()),
        ),
        (
            "general.name".into(),
            MetaValue::String("hf2q-mmproj".into()),
        ),
        // ADR-021 iter-11b: the stock peer's `clip_model_loader::get_bool`
        // calls `gguf_get_val_bool` which asserts the
        // metadata type is Bool, not Uint32. Pre-fix these were emitted
        // as Uint32(0/1) and crashed the peer's mtmd-cli on
        // `GGML_ASSERT(type_to_gguf_type<T>::value == type)`. Surfaced
        // 2026-05-07 by the live peer-reference run.
        ("clip.has_vision_encoder".into(), MetaValue::Bool(true)),
        ("clip.has_text_encoder".into(), MetaValue::Bool(false)),
        (
            "clip.projector_type".into(),
            MetaValue::String(cfg.projector_type.clone()),
        ),
        (
            "clip.vision.image_size".into(),
            MetaValue::Uint32(cfg.image_size),
        ),
        (
            "clip.vision.patch_size".into(),
            MetaValue::Uint32(cfg.patch_size),
        ),
        (
            "clip.vision.embedding_length".into(),
            MetaValue::Uint32(cfg.hidden_size),
        ),
        (
            "clip.vision.feed_forward_length".into(),
            MetaValue::Uint32(cfg.intermediate_size),
        ),
        (
            "clip.vision.attention.head_count".into(),
            MetaValue::Uint32(cfg.num_attention_heads),
        ),
        (
            "clip.vision.block_count".into(),
            MetaValue::Uint32(cfg.num_hidden_layers),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            MetaValue::Float32(cfg.layer_norm_eps),
        ),
        (
            "clip.vision.image_mean".into(),
            MetaValue::ArrayFloat32(cfg.image_mean.to_vec()),
        ),
        (
            "clip.vision.image_std".into(),
            MetaValue::ArrayFloat32(cfg.image_std.to_vec()),
        ),
    ];

    if let Some(min_pixels) = cfg.image_min_pixels {
        kvs.push((
            "clip.vision.image_min_pixels".into(),
            MetaValue::Uint32(min_pixels),
        ));
    }
    if let Some(max_pixels) = cfg.image_max_pixels {
        kvs.push((
            "clip.vision.image_max_pixels".into(),
            MetaValue::Uint32(max_pixels),
        ));
    }

    // Optional `projection_dim`: emit only when present in
    // VisionConfig (HF source had `vision_config.projection_dim` OR
    // caller filled it from text_config.hidden_size). The mmproj
    // loader treats this key as Optional too (via
    // `gguf.metadata_u32(...)` without ok_or_else), so omitting it
    // is byte-compatible with non-Qwen3-VL profiles.
    if let Some(pd) = cfg.projection_dim {
        kvs.push(("clip.vision.projection_dim".into(), MetaValue::Uint32(pd)));
    }

    // ---- Qwen3-VL extension keys -------------------------------------
    //
    // Emitted only when `cfg.is_qwen3vl()` returns true. Mirrors the
    // canonical converter's `Qwen3VLVisionModel.set_gguf_parameters`
    // writer. Three keys:
    //
    //   * `clip.use_gelu = true` — the canonical `add_vision_use_gelu`
    //     helper
    //     emits a top-level `clip.use_gelu` (NOT `clip.vision.use_gelu`)
    //     per `Keys.ClipVision.USE_GELU = "clip.use_gelu"`. Selects the
    //     ViT activation function (Qwen3-VL's MLP uses GELU; Gemma 4
    //     uses approximate-tanh GELU but emits the same Bool key).
    //
    //   * `clip.vision.spatial_merge_size` — the 2×2 patch-merger
    //     degree per the canonical `add_vision_spatial_merge_size` writer.
    //     Required for Qwen3-VL because the merger fuses each 2×2
    //     patch group into a single token (4× token reduction) before
    //     the cross-modal projector. Loader reads via
    //     `MmprojConfig::from_gguf::spatial_merge_size`.
    //
    //   * `clip.vision.is_deepstack_layers` — length-block_count
    //     `Bool[]` array per `add_vision_is_deepstack_layers` at
    //     line 4895-4896. Each `true` entry flags a layer whose
    //     ViT hidden state is fed back into the LM as DeepStack
    //     augmentation. Qwen3-VL-2B uses `[5, 11, 17]` → a length-32
    //     bool array with three trues. Loader walks via
    //     `read_deepstack_indexes` at mmproj.rs:266-308 and converts
    //     to `Vec<u32>` of true-flagged indexes.
    if cfg.is_qwen3vl() {
        kvs.push(("clip.use_gelu".into(), MetaValue::Bool(true)));
        if let Some(sms) = cfg.spatial_merge_size {
            kvs.push((
                "clip.vision.spatial_merge_size".into(),
                MetaValue::Uint32(sms),
            ));
        }
        if let Some(is_ds_bools) = cfg.build_is_deepstack_layers() {
            // Only emit when `deepstack_visual_indexes` was non-`None`
            // in the HF source. Empty index list → all-false array of
            // length block_count, which the loader accepts as
            // `Some(vec![])` — equivalent to "no flagged layers".
            kvs.push((
                "clip.vision.is_deepstack_layers".into(),
                MetaValue::ArrayBool(is_ds_bools),
            ));
        }
    }

    kvs
}
