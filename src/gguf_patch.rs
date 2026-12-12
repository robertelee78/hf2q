//! Metadata-only GGUF patching utilities.
//!
//! Append one metadata KV without repacking tensors. Preserve the original
//! directory and the entire physical data region, including gaps and final
//! padding: some GGUF encodings are distinguished by their physical extents.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use mlx_native::gguf::GgufFile;
use tracing::{info, warn};

const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_VERSION: u32 = 3;
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
const GGUF_ALIGNMENT_KEY: &str = "general.alignment";
const KEY_ARCH: &str = "general.architecture";
const KEY_CHAT_TEMPLATE: &str = "tokenizer.chat_template";

const TYPE_UINT8: u32 = 0;
const TYPE_INT8: u32 = 1;
const TYPE_UINT16: u32 = 2;
const TYPE_INT16: u32 = 3;
const TYPE_UINT32: u32 = 4;
const TYPE_INT32: u32 = 5;
const TYPE_FLOAT32: u32 = 6;
const TYPE_BOOL: u32 = 7;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_UINT64: u32 = 10;
const TYPE_INT64: u32 = 11;
const TYPE_FLOAT64: u32 = 12;

#[derive(Debug)]
pub struct GgufPatchOptions {
    pub input: PathBuf,
    pub output: Option<PathBuf>,
    pub in_place: bool,
    pub dry_run: bool,
}

#[derive(Debug)]
pub enum PatchOutcome {
    Patched {
        output: PathBuf,
        arch: String,
        template_len: usize,
        tensors: usize,
    },
    DryRunWouldPatch {
        arch: String,
        template_len: usize,
        tensors: usize,
    },
    AlreadyHasChatTemplate {
        arch: Option<String>,
    },
    UnknownArch {
        arch: String,
    },
    MissingArch,
}

#[derive(Debug, Clone)]
struct MetadataKv {
    key: String,
    value: MetadataValue,
}

#[derive(Debug, Clone)]
enum MetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array {
        elem_type: u32,
        values: Vec<MetadataValue>,
    },
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

#[derive(Debug)]
struct ParsedGguf {
    metadata: Vec<MetadataKv>,
    tensor_count: usize,
    directory: std::ops::Range<u64>,
    alignment: u64,
}

pub fn patch_chat_template_from_arch(opts: GgufPatchOptions) -> Result<PatchOutcome> {
    let reader_view = GgufFile::open(&opts.input)
        .map_err(|e| anyhow!("failed to open GGUF via mlx_native reader: {e}"))?;
    let arch_from_reader = reader_view.metadata_string(KEY_ARCH).map(str::to_owned);
    let already_from_reader = reader_view.metadata_string(KEY_CHAT_TEMPLATE).is_some();

    let mut parsed = parse_gguf(&reader_view)?;
    let arch = arch_from_reader.or_else(|| metadata_string(&parsed.metadata, KEY_ARCH));

    if already_from_reader || metadata_string(&parsed.metadata, KEY_CHAT_TEMPLATE).is_some() {
        info!(
            arch = arch.as_deref().unwrap_or("<missing>"),
            input = %opts.input.display(),
            "GGUF patch: tokenizer.chat_template already present; skipping"
        );
        return Ok(PatchOutcome::AlreadyHasChatTemplate { arch });
    }

    let Some(arch) = arch else {
        warn!(
            input = %opts.input.display(),
            "GGUF patch: missing general.architecture; skipping chat_template injection"
        );
        return Ok(PatchOutcome::MissingArch);
    };

    let Some(template) = crate::core::chat_templates::arch_default_chat_template(&arch) else {
        warn!(
            arch = %arch,
            input = %opts.input.display(),
            "GGUF patch: no arch-default chat_template; skipping"
        );
        return Ok(PatchOutcome::UnknownArch { arch });
    };

    if opts.dry_run {
        info!(
            arch = %arch,
            input = %opts.input.display(),
            template_len = template.len(),
            tensors = parsed.tensor_count,
            "GGUF patch dry-run: would inject tokenizer.chat_template"
        );
        return Ok(PatchOutcome::DryRunWouldPatch {
            arch,
            template_len: template.len(),
            tensors: parsed.tensor_count,
        });
    }

    parsed.metadata.push(MetadataKv {
        key: KEY_CHAT_TEMPLATE.to_string(),
        value: MetadataValue::String(template.to_string()),
    });

    let output = resolve_output_path(&opts)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("create output directory {}", parent.display()))?;
    let mut builder = tempfile::Builder::new();
    let permissions = match fs::metadata(&output) {
        Ok(meta) => Some(meta.permissions()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            #[cfg(unix)]
            builder.permissions(fs::Permissions::from_mode(0o666));
            None
        }
        Err(e) => return Err(e).context("read GGUF destination permissions"),
    };
    let mut tmp = builder.tempfile_in(parent)?;
    write_patched_gguf(&reader_view, tmp.as_file_mut(), &parsed)
        .with_context(|| format!("write patched GGUF {}", output.display()))?;
    if let Some(permissions) = permissions {
        tmp.as_file().set_permissions(permissions)?;
    }
    tmp.persist(&output)
        .with_context(|| format!("publish patched GGUF {}", output.display()))?;

    info!(
        arch = %arch,
        input = %opts.input.display(),
        output = %output.display(),
        template_len = template.len(),
        tensors = parsed.tensor_count,
        "GGUF patch: injected tokenizer.chat_template"
    );

    Ok(PatchOutcome::Patched {
        output,
        arch,
        template_len: template.len(),
        tensors: parsed.tensor_count,
    })
}

fn resolve_output_path(opts: &GgufPatchOptions) -> Result<PathBuf> {
    if opts.in_place {
        Ok(opts.input.clone())
    } else {
        opts.output
            .clone()
            .ok_or_else(|| anyhow!("missing --output for non-in-place patch"))
    }
}

fn metadata_string(metadata: &[MetadataKv], key: &str) -> Option<String> {
    metadata.iter().find_map(|kv| {
        if kv.key == key {
            match &kv.value {
                MetadataValue::String(s) => Some(s.clone()),
                _ => None,
            }
        } else {
            None
        }
    })
}

fn parse_gguf(reader: &GgufFile) -> Result<ParsedGguf> {
    let mut file = reader.try_clone_shard_file(0)?;
    file.rewind()?;
    let mut r = BufReader::new(file);

    let magic = read_u32(&mut r)?;
    if magic != GGUF_MAGIC {
        bail!("bad GGUF magic: expected 0x{GGUF_MAGIC:08X}, got 0x{magic:08X}");
    }
    let version = read_u32(&mut r)?;
    if version != GGUF_VERSION {
        bail!("unsupported GGUF version {version}; only v3 is supported");
    }

    let tensor_count = read_u64(&mut r)? as usize;
    let metadata_count = read_u64(&mut r)? as usize;
    let mut metadata = Vec::with_capacity(metadata_count);
    for _ in 0..metadata_count {
        let key = read_gguf_string(&mut r)?;
        let value_type = read_u32(&mut r)?;
        let value = read_metadata_value(&mut r, value_type)?;
        metadata.push(MetadataKv { key, value });
    }

    let alignment = metadata
        .iter()
        .find(|kv| kv.key == GGUF_ALIGNMENT_KEY)
        .and_then(|kv| metadata_as_u64(&kv.value))
        .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
    if alignment == 0 || (alignment & (alignment - 1)) != 0 {
        bail!("invalid GGUF alignment {alignment}; expected a non-zero power of two");
    }

    let directory_start = r.stream_position()?;
    for _ in 0..tensor_count {
        let name = read_gguf_string(&mut r)?;
        // The unsplit reader defers ordinary payload bounds checks until access.
        reader.tensor_source(&name)?;
        let n_dims = read_u32(&mut r)? as usize;
        if n_dims > 8 {
            bail!("tensor '{name}' has {n_dims} dimensions; max supported is 8");
        }
        // Dimensions, type and relative offset are opaque to a metadata edit.
        r.seek_relative((8 * n_dims + 4 + 8) as i64)?;
    }
    let directory_end = r.stream_position()?;

    Ok(ParsedGguf {
        metadata,
        tensor_count,
        directory: directory_start..directory_end,
        alignment,
    })
}

fn metadata_as_u64(value: &MetadataValue) -> Option<u64> {
    match value {
        MetadataValue::Uint8(v) => Some(*v as u64),
        MetadataValue::Uint16(v) => Some(*v as u64),
        MetadataValue::Uint32(v) => Some(*v as u64),
        MetadataValue::Uint64(v) => Some(*v),
        MetadataValue::Int8(v) if *v >= 0 => Some(*v as u64),
        MetadataValue::Int16(v) if *v >= 0 => Some(*v as u64),
        MetadataValue::Int32(v) if *v >= 0 => Some(*v as u64),
        MetadataValue::Int64(v) if *v >= 0 => Some(*v as u64),
        _ => None,
    }
}

fn write_patched_gguf(input: &GgufFile, output: &mut File, parsed: &ParsedGguf) -> Result<()> {
    let shard = input.shard_info(0).context("missing GGUF input shard")?;
    let mut input_file = input.try_clone_shard_file(0)?;
    let mut w = BufWriter::new(output);

    w.write_all(&GGUF_MAGIC.to_le_bytes())?;
    w.write_all(&GGUF_VERSION.to_le_bytes())?;
    w.write_all(&(parsed.tensor_count as u64).to_le_bytes())?;
    w.write_all(&(parsed.metadata.len() as u64).to_le_bytes())?;

    for kv in &parsed.metadata {
        write_gguf_string(&mut w, &kv.key)?;
        write_metadata_value(&mut w, &kv.value)?;
    }

    copy_region(&mut input_file, &mut w, parsed.directory.clone())?;

    let header_end = w.stream_position()?;
    let new_data_start = align_up(header_end, parsed.alignment);
    write_zero_padding(&mut w, new_data_start - header_end)?;

    copy_region(&mut input_file, &mut w, shard.tensor_data_offset..shard.file_len)?;
    w.flush()?;
    Ok(())
}

fn copy_region(input: &mut File, output: &mut impl Write, region: std::ops::Range<u64>) -> Result<()> {
    let len = region.end.checked_sub(region.start).context("invalid GGUF extent")?;
    input.seek(SeekFrom::Start(region.start))?;
    if std::io::copy(&mut input.take(len), output)? != len {
        bail!("GGUF truncated while copying bytes {region:?}");
    }
    Ok(())
}

fn write_zero_padding<W: Write>(w: &mut W, len: u64) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    const ZEROS: [u8; 4096] = [0; 4096];
    let mut remaining = len;
    while remaining > 0 {
        let n = remaining.min(ZEROS.len() as u64) as usize;
        w.write_all(&ZEROS[..n])?;
        remaining -= n as u64;
    }
    Ok(())
}

fn read_metadata_value<R: Read>(r: &mut R, value_type: u32) -> Result<MetadataValue> {
    match value_type {
        TYPE_UINT8 => Ok(MetadataValue::Uint8(read_u8(r)?)),
        TYPE_INT8 => Ok(MetadataValue::Int8(read_i8(r)?)),
        TYPE_UINT16 => Ok(MetadataValue::Uint16(read_u16(r)?)),
        TYPE_INT16 => Ok(MetadataValue::Int16(read_i16(r)?)),
        TYPE_UINT32 => Ok(MetadataValue::Uint32(read_u32(r)?)),
        TYPE_INT32 => Ok(MetadataValue::Int32(read_i32(r)?)),
        TYPE_FLOAT32 => Ok(MetadataValue::Float32(read_f32(r)?)),
        TYPE_BOOL => Ok(MetadataValue::Bool(read_u8(r)? != 0)),
        TYPE_STRING => Ok(MetadataValue::String(read_gguf_string(r)?)),
        TYPE_ARRAY => {
            let elem_type = read_u32(r)?;
            if elem_type == TYPE_ARRAY {
                bail!("nested GGUF metadata arrays are not supported");
            }
            let len = read_u64(r)? as usize;
            let mut values = Vec::with_capacity(len);
            for _ in 0..len {
                values.push(read_metadata_value(r, elem_type)?);
            }
            Ok(MetadataValue::Array { elem_type, values })
        }
        TYPE_UINT64 => Ok(MetadataValue::Uint64(read_u64(r)?)),
        TYPE_INT64 => Ok(MetadataValue::Int64(read_i64(r)?)),
        TYPE_FLOAT64 => Ok(MetadataValue::Float64(read_f64(r)?)),
        other => bail!("unknown GGUF metadata value type {other}"),
    }
}

fn write_metadata_value<W: Write>(w: &mut W, value: &MetadataValue) -> Result<()> {
    match value {
        MetadataValue::Uint8(v) => {
            w.write_all(&TYPE_UINT8.to_le_bytes())?;
            w.write_all(&[*v])?;
        }
        MetadataValue::Int8(v) => {
            w.write_all(&TYPE_INT8.to_le_bytes())?;
            w.write_all(&[*v as u8])?;
        }
        MetadataValue::Uint16(v) => {
            w.write_all(&TYPE_UINT16.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::Int16(v) => {
            w.write_all(&TYPE_INT16.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::Uint32(v) => {
            w.write_all(&TYPE_UINT32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::Int32(v) => {
            w.write_all(&TYPE_INT32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::Float32(v) => {
            w.write_all(&TYPE_FLOAT32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::Bool(v) => {
            w.write_all(&TYPE_BOOL.to_le_bytes())?;
            w.write_all(&[*v as u8])?;
        }
        MetadataValue::String(s) => {
            w.write_all(&TYPE_STRING.to_le_bytes())?;
            write_gguf_string(w, s)?;
        }
        MetadataValue::Array { elem_type, values } => {
            w.write_all(&TYPE_ARRAY.to_le_bytes())?;
            w.write_all(&elem_type.to_le_bytes())?;
            w.write_all(&(values.len() as u64).to_le_bytes())?;
            for value in values {
                write_metadata_array_element(w, value)?;
            }
        }
        MetadataValue::Uint64(v) => {
            w.write_all(&TYPE_UINT64.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::Int64(v) => {
            w.write_all(&TYPE_INT64.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::Float64(v) => {
            w.write_all(&TYPE_FLOAT64.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
    }
    Ok(())
}

fn write_metadata_array_element<W: Write>(w: &mut W, value: &MetadataValue) -> Result<()> {
    match value {
        MetadataValue::Uint8(v) => w.write_all(&[*v])?,
        MetadataValue::Int8(v) => w.write_all(&[*v as u8])?,
        MetadataValue::Uint16(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::Int16(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::Uint32(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::Int32(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::Float32(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::Bool(v) => w.write_all(&[*v as u8])?,
        MetadataValue::String(s) => write_gguf_string(w, s)?,
        MetadataValue::Uint64(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::Int64(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::Float64(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::Array { .. } => bail!("nested GGUF metadata arrays are not supported"),
    }
    Ok(())
}

fn align_up(offset: u64, alignment: u64) -> u64 {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_i8<R: Read>(r: &mut R) -> Result<i8> {
    Ok(read_u8(r)? as i8)
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_i16<R: Read>(r: &mut R) -> Result<i16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(i16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    let mut bytes = vec![0u8; len];
    r.read_exact(&mut bytes)?;
    String::from_utf8(bytes).context("GGUF string is not valid UTF-8")
}

fn write_gguf_string<W: Write>(w: &mut W, s: &str) -> Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::chat_templates::QWEN3_CHATML;

    const GGML_TYPE_F32: u32 = 0;
    const GGML_TYPE_Q4_0: u32 = 2;
    const GGML_TYPE_IQ2_XXS: u32 = 16;
    const GGML_TYPE_I16: u32 = 25;

    struct TensorInfoRaw {
        name: String,
        dims: Vec<u64>,
        ggml_type: u32,
        offset: u64,
    }

    fn synthetic_gguf(path: &Path, arch: &str, chat_template: Option<&str>) -> Result<()> {
        let mut metadata = vec![
            MetadataKv {
                key: KEY_ARCH.to_string(),
                value: MetadataValue::String(arch.to_string()),
            },
            MetadataKv {
                key: GGUF_ALIGNMENT_KEY.to_string(),
                value: MetadataValue::Uint32(32),
            },
            MetadataKv {
                key: "tokenizer.ggml.tokens".to_string(),
                value: MetadataValue::Array {
                    elem_type: TYPE_STRING,
                    values: vec![
                        MetadataValue::String("<s>".to_string()),
                        MetadataValue::String("</s>".to_string()),
                    ],
                },
            },
        ];
        if let Some(template) = chat_template {
            metadata.push(MetadataKv {
                key: KEY_CHAT_TEMPLATE.to_string(),
                value: MetadataValue::String(template.to_string()),
            });
        }

        let tensors = vec![
            TensorInfoRaw {
                name: "token_embd.weight".to_string(),
                dims: vec![4, 4],
                ggml_type: GGML_TYPE_F32,
                offset: 0,
            },
            TensorInfoRaw {
                name: "blk.0.ffn_up_exps.weight".to_string(),
                dims: vec![256, 2],
                ggml_type: GGML_TYPE_IQ2_XXS,
                offset: 64,
            },
            TensorInfoRaw {
                name: "indices".to_string(),
                dims: vec![3],
                ggml_type: GGML_TYPE_I16,
                offset: 224,
            },
            TensorInfoRaw {
                name: "blk.0.attn_q.weight".to_string(),
                dims: vec![32, 1],
                ggml_type: GGML_TYPE_Q4_0,
                offset: 256,
            },
        ];
        let data0: Vec<u8> = (0..64).map(|i| i as u8).collect();
        let iq: Vec<u8> = (0..132).map(|i| 255 - i).collect();
        let indices = vec![1, 0, 2, 0, 3, 0];
        let data1: Vec<u8> = (0..18).map(|i| 200u8 - i as u8).collect();

        write_minimal_gguf(path, &metadata, &tensors, 32, &[data0, iq, indices, data1])?;
        Ok(())
    }

    fn write_minimal_gguf(
        path: &Path,
        metadata: &[MetadataKv],
        tensors: &[TensorInfoRaw],
        alignment: u64,
        payloads: &[Vec<u8>],
    ) -> Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(&GGUF_MAGIC.to_le_bytes())?;
        w.write_all(&GGUF_VERSION.to_le_bytes())?;
        w.write_all(&(tensors.len() as u64).to_le_bytes())?;
        w.write_all(&(metadata.len() as u64).to_le_bytes())?;
        for kv in metadata {
            write_gguf_string(&mut w, &kv.key)?;
            write_metadata_value(&mut w, &kv.value)?;
        }
        for tensor in tensors {
            write_gguf_string(&mut w, &tensor.name)?;
            w.write_all(&(tensor.dims.len() as u32).to_le_bytes())?;
            for dim in &tensor.dims {
                w.write_all(&dim.to_le_bytes())?;
            }
            w.write_all(&tensor.ggml_type.to_le_bytes())?;
            w.write_all(&tensor.offset.to_le_bytes())?;
        }
        let header_end = w.stream_position()?;
        let data_start = align_up(header_end, alignment);
        write_zero_padding(&mut w, data_start - header_end)?;
        for (tensor, payload) in tensors.iter().zip(payloads) {
            let target = data_start + tensor.offset;
            let current = w.stream_position()?;
            write_zero_padding(&mut w, target - current)?;
            w.write_all(payload)?;
        }
        w.flush()?;
        Ok(())
    }

    fn raw_tensor_bytes(path: &Path) -> Result<Vec<u8>> {
        let gguf = GgufFile::open(path)?;
        let start = gguf.shard_info(0).unwrap().tensor_data_offset;
        Ok(fs::read(path)?[start as usize..].to_vec())
    }

    #[test]
    fn gguf_patch_preserves_extent_classified_mxfp8_in_place() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let input = tmp.path().join("extent.gguf");
        let metadata = [
            MetadataKv {
                key: KEY_ARCH.into(),
                value: MetadataValue::String("qwen35moe".into()),
            },
            MetadataKv {
                key: GGUF_ALIGNMENT_KEY.into(),
                value: MetadataValue::Uint32(64),
            },
        ];
        let tensor = TensorInfoRaw {
            name: "weight".into(),
            dims: vec![32, 33],
            ggml_type: 43,
            offset: 0,
        };
        // 1089 bytes + 63 bytes padding disambiguates MXFP8 from plain FP8.
        let mut payload = vec![0x42; 1152];
        payload[1089..].fill(0xab);
        write_minimal_gguf(&input, &metadata, &[tensor], 64, std::slice::from_ref(&payload))?;
        #[cfg(unix)]
        fs::set_permissions(&input, fs::Permissions::from_mode(0o644))?;
        let outcome = patch_chat_template_from_arch(GgufPatchOptions {
            input: input.clone(),
            output: None,
            in_place: true,
            dry_run: false,
        })?;
        assert!(matches!(outcome, PatchOutcome::Patched { .. }));
        #[cfg(unix)]
        assert_eq!(fs::metadata(&input)?.permissions().mode() & 0o777, 0o644);
        let patched = GgufFile::open(&input)?;
        assert_eq!(patched.tensor_info("weight").unwrap().ggml_type, mlx_native::GgmlType::MXFP8);
        assert_eq!(raw_tensor_bytes(&input)?, payload);
        Ok(())
    }

    #[test]
    fn gguf_patch_truncated_f32_never_replaces_destination() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let input = tmp.path().join("truncated.gguf");
        let output = tmp.path().join("existing.gguf");
        let arch = MetadataKv {
            key: KEY_ARCH.into(),
            value: MetadataValue::String("qwen35moe".into()),
        };
        let tensor = TensorInfoRaw {
            name: "weight".into(),
            dims: vec![4],
            ggml_type: GGML_TYPE_F32,
            offset: 0,
        };
        write_minimal_gguf(&input, &[arch], &[tensor], 32, &[vec![0; 15]])?;
        let original = fs::read(&input)?;
        fs::write(&output, b"preserve")?;
        for in_place in [false, true] {
            let result = patch_chat_template_from_arch(GgufPatchOptions {
                input: input.clone(),
                output: (!in_place).then(|| output.clone()),
                in_place,
                dry_run: false,
            });
            assert!(result.is_err());
            assert_eq!(fs::read(&input)?, original);
            assert_eq!(fs::read(&output)?, b"preserve");
        }
        Ok(())
    }

    #[test]
    fn gguf_patch_injects_qwen35moe_chat_template() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("in.gguf");
        let output = tmp.path().join("out.gguf");
        synthetic_gguf(&input, "qwen35moe", None).unwrap();

        let before_tensors = raw_tensor_bytes(&input).unwrap();
        assert_eq!(before_tensors[195], 124);
        assert_eq!(&before_tensors[224..230], &[1, 0, 2, 0, 3, 0]);
        let outcome = patch_chat_template_from_arch(GgufPatchOptions {
            input: input.clone(),
            output: Some(output.clone()),
            in_place: false,
            dry_run: false,
        })
        .unwrap();

        assert!(matches!(outcome, PatchOutcome::Patched { .. }));
        let gguf = GgufFile::open(&output).unwrap();
        assert_eq!(gguf.metadata_string(KEY_ARCH), Some("qwen35moe"));
        assert_eq!(gguf.metadata_string(KEY_CHAT_TEMPLATE), Some(QWEN3_CHATML));
        assert_eq!(raw_tensor_bytes(&output).unwrap(), before_tensors);
    }

    #[test]
    fn gguf_patch_idempotent_existing_chat_template_leaves_file_unchanged() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("in.gguf");
        synthetic_gguf(&input, "qwen35moe", Some("custom-template")).unwrap();
        let before = fs::read(&input).unwrap();

        let outcome = patch_chat_template_from_arch(GgufPatchOptions {
            input: input.clone(),
            output: None,
            in_place: true,
            dry_run: false,
        })
        .unwrap();

        assert!(matches!(
            outcome,
            PatchOutcome::AlreadyHasChatTemplate { .. }
        ));
        assert_eq!(fs::read(&input).unwrap(), before);
    }

    #[test]
    fn gguf_patch_unknown_arch_warns_and_skips_gracefully() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("in.gguf");
        let output = tmp.path().join("out.gguf");
        synthetic_gguf(&input, "unknown", None).unwrap();

        let outcome = patch_chat_template_from_arch(GgufPatchOptions {
            input,
            output: Some(output.clone()),
            in_place: false,
            dry_run: false,
        })
        .unwrap();

        assert!(matches!(outcome, PatchOutcome::UnknownArch { .. }));
        assert!(!output.exists());
    }

    #[test]
    fn gguf_patch_dry_run_reports_without_writing() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("in.gguf");
        let output = tmp.path().join("out.gguf");
        synthetic_gguf(&input, "qwen35moe", None).unwrap();

        let outcome = patch_chat_template_from_arch(GgufPatchOptions {
            input,
            output: Some(output.clone()),
            in_place: false,
            dry_run: true,
        })
        .unwrap();

        assert!(matches!(outcome, PatchOutcome::DryRunWouldPatch { .. }));
        assert!(!output.exists());
    }
}
