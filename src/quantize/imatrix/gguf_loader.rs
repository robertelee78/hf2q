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
            let (n_per_row, n_mat) = checked_shape(&info.shape)?;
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
        _ => (shape.iter().product(), 1),
    }
}

fn checked_shape(shape: &[usize]) -> Result<(usize, usize), ImatrixError> {
    if shape.is_empty()
        || shape.contains(&0)
        || shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).is_none()
    {
        return Err(ImatrixError::Parse {
            detail: format!("invalid imatrix tensor shape {shape:?}"),
        });
    }
    Ok(shape_to_n_per_row_and_n_mat(shape))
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
