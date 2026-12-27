//! `.imatrix.gguf` loader — round-trips files written by
//! [`super::gguf_writer::write_imatrix`] AND files written by
//! stock `llama-imatrix`.
//!
//! Pairs `<name>.in_sum2` + `<name>.counts` tensors back into the
//! per-tensor [`Accumulator`] representation. Per
//! [[feedback-no-loop-suppression-2026-05-17]] a missing half of a pair
//! is a typed hard error, not a silent skip — mirrors `llama-imatrix`'s
//! reference behavior.
//!
//! ## Out-of-scope (Phase A)
//!
//! - Legacy `.dat` format. Phase A only handles
//!   the modern GGUF format (`--output-format gguf` is the modern
//!   llama-imatrix default). If an operator hands us a `.dat`
//!   file, `mlx_native::gguf::GgufFile::open` rejects with a parse error
//!   that propagates as [`ImatrixError::Parse`].
//! - Combining multiple imatrix files (llama-imatrix's
//!   `--in-file <a> --in-file <b>` merge). The Phase A driver accepts
//!   exactly one `--imatrix <path>`.

use std::path::Path;

use mlx_native::gguf::{GgufFile, MetadataValue};

use super::accumulator::{Accumulator, AccumulatorRegistry};
use super::error::ImatrixError;
use super::gguf_writer::{KV_KEY_CHUNK_COUNT, KV_KEY_CHUNK_SIZE, KV_KEY_TYPE, KV_VALUE_TYPE};

/// Fully-loaded imatrix file: metadata header + per-tensor accumulators.
#[derive(Debug)]
pub struct LoadedImatrix {
    /// Source file path (kept for diagnostic error messages).
    pub source_path: String,
    /// `imatrix.datasets` array — kept as Vec<String> here even if
    /// MetadataValue is generic, for consumer ergonomics. Empty if the
    /// reference file didn't emit a datasets array (legal per
    /// imatrix.cpp:744-750 — it's an `if (key != -1)` check, not a
    /// hard requirement).
    pub datasets: Vec<String>,
    /// `imatrix.chunk_count` u32. Required.
    pub chunk_count: u32,
    /// `imatrix.chunk_size` u32. Required.
    pub chunk_size: u32,
    /// Per-tensor accumulators, keyed by `<weight_name>` (the
    /// `*.in_sum2 / *.counts` suffixes are stripped during loading).
    pub registry: AccumulatorRegistry,
}

impl LoadedImatrix {
    /// Load a `.imatrix.gguf` from disk. Validates the schema:
    /// `general.type` == "imatrix", `imatrix.chunk_count` + `imatrix.chunk_size`
    /// present, and every `<name>.in_sum2` has a matching `<name>.counts`.
    pub fn load_from_path(path: &Path) -> Result<Self, ImatrixError> {
        Self::load_from_path_with_source(path, path.display().to_string())
    }

    /// Load bytes from `path` while retaining a different operator-facing
    /// source label. Imported imatrices use this to parse a private immutable
    /// snapshot without leaking its temporary path into diagnostics.
    pub(super) fn load_from_path_with_source(
        path: &Path,
        source_path: String,
    ) -> Result<Self, ImatrixError> {
        let gguf = GgufFile::open(path).map_err(|e| ImatrixError::Parse {
            detail: format!("{source_path}: {e}"),
        })?;

        // --- 1. Validate `general.type` ---------------------------------
        let actual_type = gguf.metadata_string(KV_KEY_TYPE).unwrap_or("");
        if actual_type != KV_VALUE_TYPE {
            return Err(ImatrixError::NotAnImatrix {
                path: source_path,
                actual: actual_type.to_string(),
            });
        }

        // --- 2. Required header KVs ------------------------------------
        let chunk_count =
            gguf.metadata_u32(KV_KEY_CHUNK_COUNT)
                .ok_or_else(|| ImatrixError::MissingKv {
                    path: source_path.clone(),
                    key: KV_KEY_CHUNK_COUNT,
                })?;
        let chunk_size =
            gguf.metadata_u32(KV_KEY_CHUNK_SIZE)
                .ok_or_else(|| ImatrixError::MissingKv {
                    path: source_path.clone(),
                    key: KV_KEY_CHUNK_SIZE,
                })?;

        // --- 3. Datasets array (optional per imatrix.cpp:744) ----------
        // The generic metadata value is public, so preserve a valid string
        // array exactly. Absence remains legal; a present malformed value is
        // rejected because silently dropping provenance is unsafe.
        let datasets: Vec<String> = match gguf.metadata("imatrix.datasets") {
            Some(value) => extract_string_array(value).ok_or_else(|| ImatrixError::Parse {
                detail: format!(
                    "{source_path}: imatrix.datasets must be an array containing only strings"
                ),
            })?,
            None => Vec::new(),
        };

        // --- 4. Pair up `<name>.in_sum2` + `<name>.counts` tensors -----
        //
        // Mirrors imatrix.cpp:753-822. Two passes so we don't depend on
        // GGUF tensor iteration order: pass 1 registers all in_sum2,
        // pass 2 attaches counts (which must reference an existing
        // registry entry from pass 1).
        use std::collections::BTreeMap;
        let mut halves: BTreeMap<String, (bool, bool)> = BTreeMap::new();
        let mut registry = AccumulatorRegistry::new();

        let names: Vec<String> = gguf.tensor_names().iter().map(|s| s.to_string()).collect();

        // Pass 1: in_sum2 (registers each accumulator + loads values).
        for name in &names {
            let stripped = match name.strip_suffix(".in_sum2") {
                Some(s) => s,
                None => continue,
            };
            halves
                .entry(stripped.to_string())
                .or_insert((false, false))
                .0 = true;
            let info = gguf
                .tensor_info(name)
                .expect("name from tensor_names is valid");
            let (n_per_row, n_mat) = checked_shape(&info.shape).ok_or_else(|| {
                ImatrixError::Parse {
                    detail: format!("{name} has the unusable shape {:?}", info.shape),
                }
            })?;
            validate_f32_layout(info, n_per_row.checked_mul(n_mat).unwrap())?;
            let payload = read_f32_tensor(path, &gguf, info).map_err(ImatrixError::from)?;
            let acc = registry.register(stripped, n_per_row, n_mat)?;
            if payload.len() != acc.values.len() {
                return Err(ImatrixError::Parse {
                    detail: format!(
                        "{source_path}: {name} payload length {} doesn't match \
                         expected n_per_row*n_mat={}",
                        payload.len(),
                        acc.values.len(),
                    ),
                });
            }
            if payload.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return Err(ImatrixError::Parse {
                    detail: format!("{source_path}: {name} contains nonfinite or negative weights"),
                });
            }
            acc.values = payload;
        }

        // Pass 2: counts (attached to already-registered accumulators).
        for name in &names {
            let stripped = match name.strip_suffix(".counts") {
                Some(s) => s,
                None => continue,
            };
            halves
                .entry(stripped.to_string())
                .or_insert((false, false))
                .1 = true;
            let info = gguf
                .tensor_info(name)
                .expect("name from tensor_names is valid");
            // counts on-disk shape is [1, n_mat] (innermost-first per
            // imatrix.cpp:602 `ggml_new_tensor_2d(F32, 1, n_mat)`).
            // mlx_native reverses → reader-side shape is [n_mat, 1].
            // Also accept [n_mat] (some readers flatten 1-dim).
            let n_mat = match info.shape.as_slice() {
                [m, 1] => *m,
                [m] => *m,
                _ => {
                    return Err(ImatrixError::Parse {
                        detail: format!(
                            "{source_path}: counts tensor `{name}` has unexpected shape \
                             {:?}; expected [n_mat, 1] or [n_mat]",
                            info.shape
                        ),
                    });
                }
            };
            let acc =
                registry
                    .get_mut(stripped)
                    .ok_or_else(|| ImatrixError::MismatchedTensorPair {
                        path: source_path.clone(),
                        name: stripped.to_string(),
                    })?;
            if acc.n_mat != n_mat {
                return Err(ImatrixError::Parse {
                    detail: format!(
                        "{source_path}: counts/in_sum2 disagree on n_mat for `{stripped}`: \
                         in_sum2={} vs counts={}",
                        acc.n_mat, n_mat
                    ),
                });
            }
            validate_f32_layout(info, n_mat)?;
            let payload = read_f32_tensor(path, &gguf, info).map_err(ImatrixError::from)?;
            if payload.len() != n_mat {
                return Err(ImatrixError::Parse {
                    detail: format!(
                        "{source_path}: counts tensor `{name}` payload length {} != n_mat={}",
                        payload.len(),
                        n_mat
                    ),
                });
            }
            if payload.iter().any(|v| {
                !v.is_finite() || *v < 0.0 || (*v as f64).round() >= i64::MAX as f64
            }) {
                return Err(ImatrixError::Parse {
                    detail: format!("{source_path}: {name} contains invalid activation counts"),
                });
            }
            // imatrix.cpp:820: lround(((const float *) counts->data)[j])
            acc.counts = payload.iter().map(|&v| v.round() as i64).collect();
        }

        // Pair completeness check — both halves must be present.
        for (stripped, (has_sum2, has_counts)) in halves.iter() {
            if !(*has_sum2 && *has_counts) {
                return Err(ImatrixError::MismatchedTensorPair {
                    path: source_path,
                    name: stripped.clone(),
                });
            }
        }

        if registry.is_empty() {
            return Err(ImatrixError::Parse {
                detail: format!("{source_path}: empty imatrix registry"),
            });
        }
        Ok(LoadedImatrix {
            source_path,
            datasets,
            chunk_count,
            chunk_size,
            registry,
        })
    }

    /// Get raw dense or expert-major sums and counts for a weight tensor.
    /// The converter preserves dense behavior and normalizes each MoE
    /// expert independently before slicing at the quantizer boundary.
    pub fn accumulator(&self, weight_name: &str) -> Option<&Accumulator> {
        self.registry.get(weight_name)
    }

    /// Number of tensor pairs loaded.
    pub fn tensor_pair_count(&self) -> usize {
        self.registry.len()
    }
}

/// Convert a `mlx_native::gguf::TensorInfo::shape` (which is
/// outermost-first per the reader's `shape.reverse()` at
/// `mlx-native/src/gguf/mod.rs:1008`) into the accumulator's
/// `(n_per_row, n_mat)`.
///
/// On-disk GGUF wire order is `[n_per_row, n_mat]` (innermost-first,
/// matching `ggml_new_tensor_2d(F32, n_per_row, n_mat)` at
/// imatrix.cpp:601 where `ne[0]=n_per_row, ne[1]=n_mat`). The mlx_native
/// reader reverses, so what we see here is `[n_mat, n_per_row]`.
fn shape_to_n_per_row_and_n_mat(shape: &[usize]) -> (usize, usize) {
    match shape {
        // shape is [n_mat, n_per_row] after the reader's reverse.
        [n_mat, n_per_row] => (*n_per_row, *n_mat),
        [n_per_row] => (*n_per_row, 1),
        _ => unreachable!("checked_shape admits one or two dimensions"),
    }
}

fn checked_shape(shape: &[usize]) -> Option<(usize, usize)> {
    if shape.is_empty()
        || shape.len() > 2
        || shape.contains(&0)
        || shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).is_none()
    {
        return None;
    }
    Some(shape_to_n_per_row_and_n_mat(shape))
}

fn validate_f32_layout(
    info: &mlx_native::gguf::TensorInfo,
    elements: usize,
) -> Result<(), ImatrixError> {
    if info.ggml_type != mlx_native::ops::quantized_matmul_ggml::GgmlType::F32
        || elements.checked_mul(4) != Some(info.byte_len)
    {
        return Err(ImatrixError::Parse {
            detail: "imatrix payload must be F32 with an exact shape/byte length".into(),
        });
    }
    Ok(())
}

/// Extract a string array from the public mlx-native metadata value.
/// Absence remains legal, but a present non-string element is malformed
/// provenance and is rejected by the caller rather than silently discarded.
fn extract_string_array(value: &MetadataValue) -> Option<Vec<String>> {
    let MetadataValue::Array(values) = value else {
        return None;
    };
    values
        .iter()
        .map(|value| value.as_str().map(str::to_owned))
        .collect()
}

/// Read a tensor's raw F32 payload by absolute file offset.
///
/// We open the file (a second fd is cheap for one-shot use), seek to
/// `tensor_data_offset + info.offset`, and read `byte_len` bytes. The
/// payload is interpreted as little-endian f32.
fn read_f32_tensor(
    path: &Path,
    gguf: &GgufFile,
    info: &mlx_native::gguf::TensorInfo,
) -> std::io::Result<Vec<f32>> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};

    let mut f = File::open(path)?;
    let abs_offset = gguf.tensor_data_offset().checked_add(info.offset as u64)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "imatrix offset overflow"))?;
    f.seek(SeekFrom::Start(abs_offset))?;
    let file_len = f.metadata()?.len();
    if abs_offset.checked_add(info.byte_len as u64).is_none_or(|end| end > file_len) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof, "imatrix payload exceeds file length",
        ));
    }
    let mut buf = vec![0u8; info.byte_len];
    f.read_exact(&mut buf)?;
    // f32 LE
    let n = info.byte_len / 4;
    let mut out = Vec::with_capacity(n);
    for chunk in buf.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        out.push(v);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::accumulator::AccumulatorRegistry;
    use super::super::gguf_writer::write_imatrix;
    use super::*;
    use std::io::{Cursor, Write};

    #[test]
    fn rejects_invalid_shapes_before_allocating() {
        for shape in [&[][..], &[0][..], &[1, 0][..], &[usize::MAX, 2][..]] {
            assert!(checked_shape(shape).is_none());
        }
        assert_eq!(checked_shape(&[3, 4]).unwrap(), (4, 3));
    }

    #[test]
    fn loader_rejects_invalid_weights_counts_and_empty_registry() {
        for value in [f32::NAN, f32::INFINITY, -1.0] {
            let mut registry = AccumulatorRegistry::new();
            let acc = registry.register("weight", 1, 1).unwrap();
            acc.values[0] = value;
            acc.counts[0] = 1;
            let bytes = write_imatrix(Cursor::new(Vec::new()), &registry, &[], 1, 512)
                .unwrap().into_inner();
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), bytes).unwrap();
            assert!(LoadedImatrix::load_from_path(file.path()).is_err());
        }
        for count in [-1, i64::MAX] {
            let mut registry = AccumulatorRegistry::new();
            let acc = registry.register("weight", 1, 1).unwrap();
            acc.values[0] = 1.0;
            acc.counts[0] = count;
            let bytes = write_imatrix(Cursor::new(Vec::new()), &registry, &[], 1, 512)
                .unwrap().into_inner();
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), bytes).unwrap();
            assert!(LoadedImatrix::load_from_path(file.path()).is_err());
        }
        let bytes = write_imatrix(Cursor::new(Vec::new()), &AccumulatorRegistry::new(), &[], 1, 512)
            .unwrap().into_inner();
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), bytes).unwrap();
        assert!(LoadedImatrix::load_from_path(file.path()).is_err());
    }
    #[test]
    fn loader_checks_raw_count_finiteness_and_range_before_integer_cast() {
        let mut registry = AccumulatorRegistry::new();
        let acc = registry.register("weight", 1, 1).unwrap();
        acc.values[0] = 2.0;
        acc.counts[0] = 1;
        let bytes = write_imatrix(Cursor::new(Vec::new()), &registry, &[], 1, 512)
            .unwrap().into_inner();
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), &bytes).unwrap();
        let gguf = GgufFile::open(file.path()).unwrap();
        let offset = (gguf.tensor_data_offset() + gguf.tensor_info("weight.counts").unwrap().offset) as usize;
        drop(gguf);
        for value in [f32::NAN, f32::INFINITY, -0.25, i64::MAX as f32] {
            let mut malformed = bytes.clone();
            malformed[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            std::fs::write(file.path(), malformed).unwrap();
            assert!(LoadedImatrix::load_from_path(file.path()).is_err());
        }
        // Generic imports retain reference rounding and legal unrouted experts.
        for (value, expected) in [(1.5f32, 2), (0.0, 0)] {
            let mut admitted = bytes.clone();
            admitted[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            std::fs::write(file.path(), admitted).unwrap();
            let loaded = LoadedImatrix::load_from_path(file.path()).unwrap();
            assert_eq!(loaded.accumulator("weight").unwrap().counts, [expected]);
        }
    }


    #[test]
    fn dataset_metadata_accepts_only_string_arrays() {
        let valid = MetadataValue::Array(vec![
            MetadataValue::String("agentic".to_string()),
            MetadataValue::String("multilingual".to_string()),
        ]);
        assert_eq!(
            extract_string_array(&valid),
            Some(vec!["agentic".to_string(), "multilingual".to_string()])
        );

        let invalid = MetadataValue::Array(vec![MetadataValue::Uint32(7)]);
        assert_eq!(extract_string_array(&invalid), None);
        assert_eq!(extract_string_array(&MetadataValue::Uint32(7)), None);
    }

    #[test]
    fn loader_rejects_present_non_string_dataset_metadata() {
        use crate::backends::gguf::types::MetaValue;
        use crate::backends::gguf::writer::GgufWriter;

        let mut writer = GgufWriter::new(Cursor::new(Vec::new()));
        writer.write_header(0, 4).unwrap();
        writer
            .write_metadata_kv(KV_KEY_TYPE, &MetaValue::String(KV_VALUE_TYPE.to_string()))
            .unwrap();
        writer
            .write_metadata_kv("imatrix.datasets", &MetaValue::ArrayU32(vec![7]))
            .unwrap();
        writer
            .write_metadata_kv(KV_KEY_CHUNK_COUNT, &MetaValue::U32(1))
            .unwrap();
        writer
            .write_metadata_kv(KV_KEY_CHUNK_SIZE, &MetaValue::U32(512))
            .unwrap();
        writer.pad_to_alignment().unwrap();
        writer.finalize().unwrap();
        let bytes = writer.into_inner().into_inner();
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), bytes).unwrap();

        let error = LoadedImatrix::load_from_path(file.path()).unwrap_err();
        let ImatrixError::Parse { detail } = error else {
            panic!("expected Parse, got {error:?}");
        };
        assert!(detail.contains("imatrix.datasets must be an array containing only strings"));
    }

    /// End-to-end: write an imatrix → load it back → assert the
    /// accumulator values + counts round-trip exactly.
    #[test]
    fn round_trip_imatrix_file() {
        let mut reg = AccumulatorRegistry::new();
        let acc = reg.register("blk.0.attn_q.weight", 4, 1).unwrap();
        acc.absorb_dense(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        acc.absorb_dense(&[2.0, 2.0, 2.0, 2.0]).unwrap();
        let expected_values = acc.values.clone();
        let expected_counts = acc.counts.clone();

        let buf = Cursor::new(Vec::new());
        let inner = write_imatrix(buf, &reg, &["cdv3".to_string()], 1, 512).unwrap();
        let bytes = inner.into_inner();

        let tmp = tempfile::NamedTempFile::new().unwrap();
        {
            let mut f = std::fs::File::create(tmp.path()).unwrap();
            f.write_all(&bytes).unwrap();
            f.flush().unwrap();
        }

        let loaded = LoadedImatrix::load_from_path(tmp.path()).unwrap();
        assert_eq!(loaded.chunk_count, 1);
        assert_eq!(loaded.chunk_size, 512);
        assert_eq!(loaded.datasets, ["cdv3"]);
        assert_eq!(loaded.tensor_pair_count(), 1);
        let acc = loaded.accumulator("blk.0.attn_q.weight").unwrap();
        assert_eq!(acc.n_per_row, 4);
        assert_eq!(acc.n_mat, 1);
        assert_eq!(acc.values, expected_values);
        assert_eq!(acc.counts, expected_counts);
    }

    /// MoE round-trip — per-expert layout preserved.
    #[test]
    fn round_trip_moe_imatrix_file() {
        let mut reg = AccumulatorRegistry::new();
        let acc = reg.register("blk.0.ffn_gate_exps.weight", 3, 4).unwrap();
        acc.absorb_moe(0, &[1.0, 2.0, 3.0]).unwrap();
        acc.absorb_moe(2, &[1.0, 1.0, 1.0]).unwrap();
        acc.absorb_moe(2, &[2.0, 2.0, 2.0]).unwrap();
        let expected_values = acc.values.clone();
        let expected_counts = acc.counts.clone();

        let buf = Cursor::new(Vec::new());
        let inner = write_imatrix(buf, &reg, &["cdv3".to_string()], 1, 512).unwrap();
        let bytes = inner.into_inner();

        let tmp = tempfile::NamedTempFile::new().unwrap();
        {
            let mut f = std::fs::File::create(tmp.path()).unwrap();
            f.write_all(&bytes).unwrap();
            f.flush().unwrap();
        }

        let loaded = LoadedImatrix::load_from_path(tmp.path()).unwrap();
        let acc = loaded.accumulator("blk.0.ffn_gate_exps.weight").unwrap();
        assert_eq!(acc.n_per_row, 3);
        assert_eq!(acc.n_mat, 4);
        assert_eq!(acc.values, expected_values);
        assert_eq!(acc.counts, expected_counts);
    }

    /// Loading a non-imatrix GGUF errors with `NotAnImatrix`.
    #[test]
    fn rejects_non_imatrix_gguf() {
        use crate::backends::gguf::types::MetaValue;
        use crate::backends::gguf::writer::GgufWriter;
        use crate::quantize::ggml_quants::GgmlType;
        // Build a tiny GGUF with general.type="model" (not imatrix).
        let buf = Cursor::new(Vec::new());
        let mut w = GgufWriter::new(buf);
        w.write_header(0, 1).unwrap();
        w.write_metadata_kv(
            "general.type",
            &MetaValue::String("not_imatrix".to_string()),
        )
        .unwrap();
        w.pad_to_alignment().unwrap();
        w.finalize().unwrap();
        let bytes = w.into_inner().into_inner();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        {
            let mut f = std::fs::File::create(tmp.path()).unwrap();
            f.write_all(&bytes).unwrap();
            f.flush().unwrap();
        }
        let err = LoadedImatrix::load_from_path(tmp.path()).unwrap_err();
        match err {
            ImatrixError::NotAnImatrix { actual, .. } => {
                assert_eq!(actual, "not_imatrix");
            }
            other => panic!("expected NotAnImatrix, got {other:?}"),
        }
        // Silence unused-import warnings in this scope.
        let _ = GgmlType::F32;
    }

    /// Missing chunk_count is a typed `MissingKv` error.
    #[test]
    fn rejects_missing_chunk_count() {
        use crate::backends::gguf::types::MetaValue;
        use crate::backends::gguf::writer::GgufWriter;
        let buf = Cursor::new(Vec::new());
        let mut w = GgufWriter::new(buf);
        w.write_header(0, 2).unwrap();
        w.write_metadata_kv("general.type", &MetaValue::String("imatrix".to_string()))
            .unwrap();
        // Has chunk_size but NOT chunk_count.
        w.write_metadata_kv("imatrix.chunk_size", &MetaValue::U32(512))
            .unwrap();
        w.pad_to_alignment().unwrap();
        w.finalize().unwrap();
        let bytes = w.into_inner().into_inner();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        {
            let mut f = std::fs::File::create(tmp.path()).unwrap();
            f.write_all(&bytes).unwrap();
            f.flush().unwrap();
        }
        let err = LoadedImatrix::load_from_path(tmp.path()).unwrap_err();
        match err {
            ImatrixError::MissingKv { key, .. } => assert_eq!(key, "imatrix.chunk_count"),
            other => panic!("expected MissingKv, got {other:?}"),
        }
    }

    /// ADR-033 §Pi Phase A acceptance gate — cross-validates hf2q's
    /// loader + writer against a real `.imatrix.gguf` produced by stock
    /// `llama-imatrix`. Gated behind env var `HF2Q_IMATRIX_REAL_REF`
    /// (path to the reference file) so CI / regular `cargo test` runs
    /// skip it cleanly; setting the env var makes the test load the
    /// real ref, round-trip it through `ImatrixData::write_gguf` +
    /// `ImatrixData::load_from_path` again, and assert the second load
    /// matches the first exactly (no arithmetic in the round-trip).
    ///
    /// Usage:
    ///   HF2Q_IMATRIX_REAL_REF=/path/to/ref.imatrix.gguf \
    ///     cargo test --bin hf2q imatrix_real_load_round_trip -- --nocapture
    #[test]
    fn imatrix_real_load_round_trip_byte_cmp() {
        let Some(ref_path) = std::env::var_os("HF2Q_IMATRIX_REAL_REF") else {
            eprintln!(
                "skip: HF2Q_IMATRIX_REAL_REF not set — provide path to a \
                 real .imatrix.gguf produced by stock llama-imatrix to run \
                 the byte-cmp acceptance gate"
            );
            return;
        };
        let ref_path = std::path::PathBuf::from(ref_path);
        eprintln!("loading reference imatrix: {}", ref_path.display());

        use crate::quantize::imatrix::ImatrixData;
        let data1 = ImatrixData::load_from_path(&ref_path)
            .expect("hf2q load_from_path must parse stock llama-imatrix output");
        let loaded1 = &data1.loaded;
        eprintln!(
            "  loaded {} tensor pairs, datasets={:?}, chunk_count={}, chunk_size={}",
            loaded1.registry.len(),
            loaded1.datasets,
            loaded1.chunk_count,
            loaded1.chunk_size,
        );
        assert!(
            !loaded1.registry.is_empty(),
            "reference imatrix must have at least one tensor"
        );
        assert!(
            loaded1.chunk_count > 0,
            "reference imatrix must have non-zero chunk_count"
        );

        // Round-trip via hf2q's writer + reload. `imatrix_data_round_trip_is_byte_stable`
        // already pins schema-internal byte-stability; this real-ref gate
        // adds the cross-validation that the stock writer's KV/tensor
        // layout matches what hf2q's loader expects.
        let tmp = tempfile::NamedTempFile::new().unwrap();
        data1
            .write_gguf(tmp.path(), &loaded1.datasets)
            .expect("hf2q write_gguf must succeed on data derived from stock ref");

        let data2 = ImatrixData::load_from_path(tmp.path())
            .expect("hf2q load_from_path must parse hf2q's own writer output");
        let loaded2 = &data2.loaded;

        assert_eq!(loaded2.datasets, loaded1.datasets);
        assert_eq!(loaded2.chunk_count, loaded1.chunk_count);
        assert_eq!(loaded2.chunk_size, loaded1.chunk_size);
        assert_eq!(
            loaded2.registry.len(),
            loaded1.registry.len(),
            "tensor count must match across round-trip"
        );

        // Per-tensor payload comparison. AccumulatorRegistry::iter()
        // returns entries in insertion order; both writer + loader
        // preserve order so positional iteration is sound for the
        // round-trip case.
        for ((name1, acc1), (name2, acc2)) in loaded1.registry.iter().zip(loaded2.registry.iter()) {
            assert_eq!(name1, name2, "tensor name mismatch");
            assert_eq!(
                acc1.n_per_row, acc2.n_per_row,
                "tensor `{name1}` n_per_row mismatch"
            );
            assert_eq!(acc1.n_mat, acc2.n_mat, "tensor `{name1}` n_mat mismatch");
            assert_eq!(
                acc1.values, acc2.values,
                "tensor `{name1}` in_sum2 payload (values) mismatch"
            );
            assert_eq!(
                acc1.counts, acc2.counts,
                "tensor `{name1}` counts payload mismatch"
            );
        }

        eprintln!(
            "byte-cmp PASS: hf2q load+write+reload matches stock llama-imatrix output \
             ({} tensor pairs, {} chunks)",
            loaded1.registry.len(),
            loaded1.chunk_count
        );
    }

    /// ADR-033 §Pi Risk 2 spike — measure numeric divergence between
    /// stock llama-imatrix outputs from the CPU vs Metal backends on
    /// the same model + corpus. Gated by two env vars
    /// `HF2Q_IMATRIX_CPU_REF` + `HF2Q_IMATRIX_METAL_REF`; both must
    /// point to existing `.imatrix.gguf` files. Reports per-tensor
    /// max-abs-error + max-rel-error to inform the Pi Phase B
    /// acceptance-gate decision (byte-cmp vs numeric-tolerance).
    ///
    /// Outcome from 2026-05-19 run on Gemma 4 26B + cdv3 corpus:
    ///   CPU vs Metal output differ at byte 38017 of 54MB (header
    ///   matches, payload diverges). Per-tensor numeric magnitude
    ///   pinned by this test on first run.
    ///
    /// Usage:
    ///   HF2Q_IMATRIX_CPU_REF=/opt/hf2q/tmp/byte-cmp/cdv3-cpu.imatrix.gguf \
    ///   HF2Q_IMATRIX_METAL_REF=/opt/hf2q/tmp/byte-cmp/cdv3-ref.imatrix.gguf \
    ///     cargo test --bin hf2q imatrix_risk2_cpu_vs_metal -- --nocapture
    #[test]
    fn imatrix_risk2_cpu_vs_metal_numeric_diff() {
        let (Some(cpu_path), Some(metal_path)) = (
            std::env::var_os("HF2Q_IMATRIX_CPU_REF"),
            std::env::var_os("HF2Q_IMATRIX_METAL_REF"),
        ) else {
            eprintln!(
                "skip: set HF2Q_IMATRIX_CPU_REF + HF2Q_IMATRIX_METAL_REF to run \
                 the Risk 2 numeric-divergence spike"
            );
            return;
        };
        use crate::quantize::imatrix::ImatrixData;
        let cpu = ImatrixData::load_from_path(&std::path::PathBuf::from(&cpu_path))
            .expect("load CPU ref");
        let metal = ImatrixData::load_from_path(&std::path::PathBuf::from(&metal_path))
            .expect("load Metal ref");

        assert_eq!(
            cpu.loaded.registry.len(),
            metal.loaded.registry.len(),
            "CPU + Metal must enumerate the same tensor set"
        );

        let mut worst_abs: f64 = 0.0;
        let mut worst_rel: f64 = 0.0;
        let mut worst_abs_tensor = String::new();
        let mut worst_rel_tensor = String::new();
        let mut total_elements: u64 = 0;
        let mut nonzero_diff_elements: u64 = 0;
        let mut rel_errs: Vec<f64> = Vec::new();

        for ((name_c, acc_c), (name_m, acc_m)) in
            cpu.loaded.registry.iter().zip(metal.loaded.registry.iter())
        {
            assert_eq!(name_c, name_m, "tensor name mismatch");
            assert_eq!(
                acc_c.values.len(),
                acc_m.values.len(),
                "tensor `{name_c}` values len differs"
            );
            for (v_c, v_m) in acc_c.values.iter().zip(acc_m.values.iter()) {
                total_elements += 1;
                let a = f64::from(*v_c);
                let b = f64::from(*v_m);
                let abs_err = (a - b).abs();
                if abs_err > 0.0 {
                    nonzero_diff_elements += 1;
                }
                if abs_err > worst_abs {
                    worst_abs = abs_err;
                    worst_abs_tensor = name_c.to_string();
                }
                let denom = a.abs().max(b.abs()).max(1e-30);
                let rel_err = abs_err / denom;
                if rel_err > worst_rel {
                    worst_rel = rel_err;
                    worst_rel_tensor = name_c.to_string();
                }
                rel_errs.push(rel_err);
            }
        }

        // Distributional stats for the ADR amendment.
        rel_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = rel_errs.len();
        let p50 = rel_errs[n / 2];
        let p90 = rel_errs[(n as f64 * 0.90) as usize];
        let p99 = rel_errs[(n as f64 * 0.99) as usize];
        let p999 = rel_errs[(n as f64 * 0.999) as usize];
        let mean: f64 = rel_errs.iter().sum::<f64>() / n as f64;

        eprintln!(
            "Risk 2 numeric divergence (CPU vs Metal stock llama-imatrix):\n  \
             tensors compared: {}\n  \
             elements compared: {}\n  \
             elements with non-zero diff: {} ({:.3}%)\n  \
             worst abs error:  {:.6e}  on tensor `{}`\n  \
             worst rel error:  {:.6e}  on tensor `{}`\n  \
             rel-error distribution: mean {:.6e}  p50 {:.6e}  p90 {:.6e}  p99 {:.6e}  p99.9 {:.6e}",
            cpu.loaded.registry.len(),
            total_elements,
            nonzero_diff_elements,
            100.0 * nonzero_diff_elements as f64 / total_elements as f64,
            worst_abs,
            worst_abs_tensor,
            worst_rel,
            worst_rel_tensor,
            mean,
            p50,
            p90,
            p99,
            p999,
        );
        // This test is diagnostic — it never panics on numeric mismatch.
        // The point is to MEASURE the divergence so the operator can
        // decide the Pi Phase B acceptance threshold (byte-cmp is
        // unsatisfiable across CPU/Metal due to FP non-associativity;
        // measured rel-error informs the numeric-cmp tolerance choice).
    }
}
