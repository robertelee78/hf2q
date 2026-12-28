//! `.imatrix.gguf` writer — produces the exact schema that
//! `llama-imatrix` emits.
//!
//! Per ADR-033 §Pi the on-disk schema is:
//!
//! * **KV header**:
//!   * `general.type` = `"imatrix"` (string)
//!   * `imatrix.datasets` (array of strings — calibration corpora labels)
//!   * `imatrix.chunk_count` (u32) — last_chunk count, ≈ tokens / chunk_size
//!   * `imatrix.chunk_size`  (u32) — `n_ctx / n_parallel`
//!
//! * **Per source-tensor pair**:
//!   * `<tensor_name>.in_sum2` — f32 tensor, shape `[n_per_row, n_mat]`
//!     (in PyTorch order; GGUF writes innermost-first so the on-disk
//!     dims are `[n_per_row, n_mat]` literally — see
//!     [`super::accumulator::Accumulator`]).
//!   * `<tensor_name>.counts`  — f32 tensor, shape `[1, n_mat]`
//!     (stored as float, matching `llama-imatrix` output).
//!
//! ## Wire-format details (cross-validated against `llama-imatrix` output)
//!
//! * `general.type` is written as a STRING KV pair (not part of any
//!   enum).
//! * `imatrix.datasets` is written as a STRING ARRAY.
//! * `imatrix.chunk_count` and `imatrix.chunk_size` are u32 LE.
//! * Tensor name order on disk is sorted-name order —
//!   our [`AccumulatorRegistry`] iterates in BTreeMap (sorted) order.
//!
//! Per [[feedback-no-loop-suppression-2026-05-17]]: writer failures are
//! typed; never silent fallback.
//!
//! ## Phase A note
//!
//! Phase A v1 writes a STRICT-SCHEMA `.imatrix.gguf` that's byte-cmpable
//! against `llama-imatrix --output-format gguf -o ...` modulo FP
//! accumulation order. Byte-cmp gating is documented in ADR-033 §Pi
//! "Acceptance gate"; the gate is manual / CI-tagged in v1 (no
//! `llama-imatrix` binary lives in this repo's checked-in build tree
//! by default, so the gate runs against an externally-built reference).

use std::io::{Seek, Write};

use crate::backends::gguf::types::MetaValue;
use crate::backends::gguf::writer::GgufWriter;
use crate::quantize::ggml_quants::GgmlType;

use super::accumulator::{Accumulator, AccumulatorRegistry};
use super::error::ImatrixError;

/// Canonical KV keys — the names stock imatrix consumers require.
pub const KV_KEY_TYPE: &str = "general.type";
pub const KV_KEY_DATASETS: &str = "imatrix.datasets";
pub const KV_KEY_CHUNK_COUNT: &str = "imatrix.chunk_count";
pub const KV_KEY_CHUNK_SIZE: &str = "imatrix.chunk_size";
pub const KV_VALUE_TYPE: &str = "imatrix";

/// Render an [`AccumulatorRegistry`] into a `.imatrix.gguf` on disk.
///
/// `datasets` is the list of corpus labels propagated into
/// `imatrix.datasets` (typically a single-element vec containing the
/// `CorpusSource::dataset_label`).
///
/// `chunk_count` is the cumulative number of `chunk_size`-token chunks
/// processed across the corpus run; `chunk_size` is `n_ctx / n_parallel`
/// per ADR-033 §Pi. (At Phase A these are typically `1` and `n_ctx`
/// respectively, threaded from the driver.)
///
/// The writer wraps any `Write + Seek` sink. Use `std::fs::File` for
/// real I/O; `Cursor<Vec<u8>>` for unit tests + byte-cmp.
pub fn write_imatrix<W: Write + Seek>(
    sink: W,
    registry: &AccumulatorRegistry,
    datasets: &[String],
    chunk_count: u32,
    chunk_size: u32,
) -> Result<W, ImatrixError> {
    let mut w = GgufWriter::new(sink);

    // ---- KV section ----------------------------------------------------
    //
    // 4 KV pairs: general.type, imatrix.datasets, imatrix.chunk_count,
    // imatrix.chunk_size. Plus 2 tensor-info entries per source tensor
    // (the in_sum2 + counts pair).
    //
    // llama-imatrix filters out zero-count tensors. We
    // mirror that: any accumulator with `!has_data()` is skipped so
    // the file stays consistent with llama-imatrix output (which writes
    // entries even with partial data). For Phase A we follow the more
    // conservative rule of skipping completely-empty tensors so that
    // a partial Phase B run produces a valid file.
    let storable: Vec<(&str, &Accumulator)> =
        registry.iter().filter(|(_, acc)| acc.has_data()).collect();
    let tensor_count = storable.len() as u64 * 2; // each pair contributes 2 tensors
    let kv_count: u64 = 4;
    w.write_header(tensor_count, kv_count)?;

    // general.type = "imatrix"
    w.write_metadata_kv(KV_KEY_TYPE, &MetaValue::String(KV_VALUE_TYPE.to_string()))?;

    // imatrix.datasets = [<corpora>]  (array of strings)
    w.write_metadata_kv(KV_KEY_DATASETS, &MetaValue::ArrayString(datasets.to_vec()))?;

    // imatrix.chunk_count = <u32>
    w.write_metadata_kv(KV_KEY_CHUNK_COUNT, &MetaValue::U32(chunk_count))?;

    // imatrix.chunk_size = <u32>
    w.write_metadata_kv(KV_KEY_CHUNK_SIZE, &MetaValue::U32(chunk_size))?;

    // ---- Tensor-info reservations -------------------------------------
    //
    // Wire shapes (must match llama-imatrix output):
    //   in_sum2 = F32 [n_per_row, n_mat]
    //   counts  = F32 [1, n_mat]
    //
    // GGUF stores dims innermost-first; PyTorch shape [n_per_row, n_mat]
    // → GGUF dims [n_per_row, n_mat] (already innermost-first since
    // n_per_row is the row stride).
    //
    // We record (idx_in_sum2, idx_counts) per accumulator so the streaming
    // step below knows which tensor index each payload belongs to.
    let mut payload_idx: Vec<(usize, usize)> = Vec::with_capacity(storable.len());
    for (_, acc) in &storable {
        let in_sum2_name = format!("{}.in_sum2", acc.name);
        let counts_name = format!("{}.counts", acc.name);

        // in_sum2: shape [n_per_row, n_mat], F32
        let in_sum2_idx = w.reserve_tensor_info(
            &in_sum2_name,
            &[acc.n_per_row as u64, acc.n_mat as u64],
            GgmlType::F32,
        )?;
        // counts: shape [1, n_mat], F32
        let counts_idx =
            w.reserve_tensor_info(&counts_name, &[1u64, acc.n_mat as u64], GgmlType::F32)?;
        payload_idx.push((in_sum2_idx, counts_idx));
    }

    // ---- Pad to ALIGNMENT before tensor data block ---------------------
    w.pad_to_alignment()?;

    // ---- Stream tensor payloads ---------------------------------------
    //
    // Note counts is stored as f32, not i64. This matches llama-imatrix's
    // GGUF schema (legacy DAT format stores int32 ncalls; GGUF promotes
    // to f32).
    for ((_, acc), (in_sum2_idx, counts_idx)) in storable.iter().zip(payload_idx.iter()) {
        // in_sum2 payload (f32 LE)
        let mut in_sum2_bytes = Vec::with_capacity(acc.values.len() * 4);
        for v in &acc.values {
            in_sum2_bytes.extend_from_slice(&v.to_le_bytes());
        }
        w.stream_tensor_payload(*in_sum2_idx, &in_sum2_bytes)?;

        // counts payload (i64 → f32 LE, matching llama-imatrix)
        let mut counts_bytes = Vec::with_capacity(acc.counts.len() * 4);
        for &c in &acc.counts {
            counts_bytes.extend_from_slice(&(c as f32).to_le_bytes());
        }
        w.stream_tensor_payload(*counts_idx, &counts_bytes)?;
    }

    w.finalize()?;
    Ok(w.into_inner())
}

/// Convenience: write to a file path.
pub fn write_imatrix_to_path(
    path: &std::path::Path,
    registry: &AccumulatorRegistry,
    datasets: &[String],
    chunk_count: u32,
    chunk_size: u32,
) -> Result<(), ImatrixError> {
    let f = std::fs::File::create(path)?;
    write_imatrix(f, registry, datasets, chunk_count, chunk_size)?;
    Ok(())
}

/// Estimate the metadata-KV section size in bytes (used by Phase B's
/// progress prints; not load-bearing). Each KV pair encodes as
/// `u64 LE key_len | key bytes | u32 LE type | <payload>`.
pub fn estimate_kv_bytes(datasets: &[String]) -> usize {
    fn str_size(s: &str) -> usize {
        8 + s.len()
    }
    let mut bytes = 0;
    // general.type = "imatrix"
    bytes += str_size(KV_KEY_TYPE) + 4 + str_size(KV_VALUE_TYPE);
    // imatrix.datasets array-string: key + u32 type + u32 elem_type +
    // u64 elem_count + sum(str_size(elem))
    bytes += str_size(KV_KEY_DATASETS) + 4 + 4 + 8;
    for d in datasets {
        bytes += str_size(d);
    }
    // imatrix.chunk_count u32: key + u32 type + 4 bytes value
    bytes += str_size(KV_KEY_CHUNK_COUNT) + 4 + 4;
    // imatrix.chunk_size u32: key + u32 type + 4 bytes value
    bytes += str_size(KV_KEY_CHUNK_SIZE) + 4 + 4;
    bytes
}
