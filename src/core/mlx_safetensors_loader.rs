//! ADR-020 iter-16 — hf2q reader for mlx-lm DWQ-quantized model files.
//!
//! Direct port of mlx-lm's affine-quantized save format
//! (`mlx-lm/mlx_lm/utils.py:save_model` + `mlx/ops.cpp:4762-4798`
//! `affine_quantize`):
//!
//! For each `nn.QuantizedLinear(in=K, out=N, bits=4, group_size=GS,
//! mode="affine")`, the safetensors file contains three tensors per
//! quantized Linear:
//!
//! | tensor          | dtype                        | shape       |
//! |-----------------|------------------------------|-------------|
//! | `<path>.weight` | `U32`                        | `[N, K/8]`  |
//! | `<path>.scales` | original weight dtype (BF16/F16/F32) | `[N, K/GS]` |
//! | `<path>.biases` | same as scales               | `[N, K/GS]` |
//!
//! The `K/8` packing factor at bits=4: each u32 holds 8 nibbles,
//! element `i` (0..7 within one u32) at bits `[i*bits, (i+1)*bits)`.
//! The lowest-index element occupies the LOW bits of the uint32
//! (`mlx/ops.cpp:4762-4772` left_shift loop).  This matches the GPU
//! dequant at `mlx/backend/metal/kernels/quantized.h:521-526` (`b &
//! 0x0f` = even byte index, `(b & 0xf0) >> 4` = odd byte index).
//!
//! `config.json` contains `quantization.{bits, group_size, mode}` and
//! a duplicate `quantization_config.{bits, group_size, mode}` per
//! `mlx-lm/mlx_lm/utils.py:813-846`.  Per-layer overrides may be
//! present as `quantization.{path}: bool | dict`
//! (`mlx-lm/mlx_lm/utils.py:351-352`).
//!
//! For integration with iter-13b / iter-15 / iter-15b, this loader
//! UNPACKS the u32-packed weight into one-byte-per-code uint8 layout
//! (the iter-13b layout) and CASTS scales/biases to f32 (the kernel
//! input convention).  Bit-packed read kernels (matching mlx's GPU
//! dequant directly without a host-side unpack pass) are deferred to
//! iter-16b — once iter-15 / iter-15b are validated against the
//! unpacked format.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use rayon::prelude::*;
use safetensors::{tensor::Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

/// Top-level mlx-lm quantization config (read from `config.json`).
///
/// Captures both the global default and any per-layer overrides.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MlxQuantConfig {
    /// Default bits-per-weight (`config.quantization.bits`).
    pub bits: u32,
    /// Default group size (`config.quantization.group_size`).
    pub group_size: u32,
    /// Quantization mode — must equal `"affine"` for this loader.
    pub mode: String,
    /// Per-path overrides.  Value is either `bool` (to enable/disable
    /// quantization for that path against the global default) or a
    /// dict of param overrides — represented here as a flexible JSON
    /// blob so future modes can ride along.
    pub per_path: BTreeMap<String, serde_json::Value>,
}

impl MlxQuantConfig {
    /// Parse `config.json` from a model directory and extract the
    /// quantization metadata.  Returns `Ok(None)` if the model has no
    /// quantization key (i.e. unquantized FP model).
    pub fn from_config_json(model_dir: &Path) -> Result<Option<Self>> {
        let path = model_dir.join("config.json");
        if !path.exists() {
            return Err(anyhow!(
                "MlxQuantConfig: config.json not found at {}",
                path.display()
            ));
        }
        let raw =
            std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let v: serde_json::Value =
            serde_json::from_str(&raw).with_context(|| format!("parse json {}", path.display()))?;

        // Prefer "quantization", fall back to "quantization_config"
        // (both are written identically per mlx_lm/utils.py:914-915,
        // but legacy models may have only one).
        let q = v
            .get("quantization")
            .or_else(|| v.get("quantization_config"));
        let Some(q) = q else {
            return Ok(None);
        };
        let q_obj = q
            .as_object()
            .ok_or_else(|| anyhow!("'quantization' is not a JSON object: {q}"))?;

        let bits = q_obj
            .get("bits")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| anyhow!("missing/invalid 'bits' in quantization config"))?
            as u32;
        let group_size = q_obj
            .get("group_size")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| anyhow!("missing/invalid 'group_size' in quantization config"))?
            as u32;
        let mode = q_obj
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("affine")
            .to_string();

        // Per-path overrides: any key in q_obj that is NOT one of the
        // global keys is a path override.
        const GLOBAL_KEYS: &[&str] = &["bits", "group_size", "mode"];
        let mut per_path = BTreeMap::new();
        for (k, v) in q_obj {
            if GLOBAL_KEYS.contains(&k.as_str()) {
                continue;
            }
            per_path.insert(k.clone(), v.clone());
        }

        Ok(Some(Self {
            bits,
            group_size,
            mode,
            per_path,
        }))
    }
}

/// One affine-quantized Linear loaded into hf2q's runtime layout.
///
/// `q_int` is UNPACKED (one byte per code, value in `[0, 2^bits)`)
/// to match iter-13b / iter-15 / iter-15b.  `scales` and `biases`
/// are cast to f32 regardless of source dtype.  `n` is the output
/// dim; `k` is the input dim; `group_size` is the per-group axis
/// length along K.
#[derive(Debug, Clone)]
pub struct MlxAffineLinear {
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
    pub bits: u32,
    pub q_int: Vec<u8>,
    pub scales: Vec<f32>,
    pub biases: Vec<f32>,
}

impl MlxAffineLinear {
    /// Load one affine-quantized Linear from a safetensors view.
    /// Caller passes the stem `path` (e.g. `"model.layers.0.self_attn.q_proj"`)
    /// and the loader pulls `<path>.weight`, `<path>.scales`,
    /// `<path>.biases` from the same `SafeTensors` instance.
    pub fn from_safetensors(
        st: &SafeTensors,
        path: &str,
        bits: u32,
        group_size: usize,
    ) -> Result<Self> {
        if !(bits == 4 || bits == 8) {
            return Err(anyhow!(
                "MlxAffineLinear: only bits=4 and bits=8 supported in iter-16; got {bits}"
            ));
        }
        let weight_key = format!("{path}.weight");
        let scales_key = format!("{path}.scales");
        let biases_key = format!("{path}.biases");

        let w_t = st
            .tensor(&weight_key)
            .map_err(|e| anyhow!("missing {weight_key}: {e:?}"))?;
        let s_t = st
            .tensor(&scales_key)
            .map_err(|e| anyhow!("missing {scales_key}: {e:?}"))?;
        let b_t = st
            .tensor(&biases_key)
            .map_err(|e| anyhow!("missing {biases_key}: {e:?}"))?;

        if w_t.dtype() != Dtype::U32 {
            return Err(anyhow!(
                "MlxAffineLinear: {weight_key} dtype {:?} != U32 (mlx affine packed weight is uint32)",
                w_t.dtype()
            ));
        }
        let w_shape = w_t.shape();
        if w_shape.len() != 2 {
            return Err(anyhow!(
                "MlxAffineLinear: {weight_key} shape {:?} not 2-D",
                w_shape
            ));
        }
        let n = w_shape[0];
        let pack_factor = 32 / bits as usize; // 8 for bits=4, 4 for bits=8
        let k = w_shape[1] * pack_factor;
        let groups_per_row = k / group_size;

        // Validate scales/biases shapes.
        for (label, t) in [("scales", &s_t), ("biases", &b_t)] {
            let sh = t.shape();
            if sh.len() != 2 || sh[0] != n || sh[1] != groups_per_row {
                return Err(anyhow!(
                    "MlxAffineLinear: {label} shape {:?} != [{}, {}] (n, k/group_size)",
                    sh,
                    n,
                    groups_per_row
                ));
            }
        }

        let q_int = unpack_u32_packed(w_t.data(), n * w_shape[1], bits)?;
        debug_assert_eq!(q_int.len(), n * k);
        let scales = read_floats_to_f32(s_t.data(), s_t.dtype())?;
        let biases = read_floats_to_f32(b_t.data(), b_t.dtype())?;
        if scales.len() != n * groups_per_row {
            return Err(anyhow!(
                "MlxAffineLinear: scales element count {} != {}",
                scales.len(),
                n * groups_per_row
            ));
        }
        if biases.len() != n * groups_per_row {
            return Err(anyhow!(
                "MlxAffineLinear: biases element count {} != {}",
                biases.len(),
                n * groups_per_row
            ));
        }

        Ok(Self {
            n,
            k,
            group_size,
            bits,
            q_int,
            scales,
            biases,
        })
    }

    /// Dequantize the affine-DWQ Linear back to row-major flat F32:
    ///
    ///   `w[i * k + j] = scales[i, j / group_size] * q_int[i, j] as f32
    ///                 + biases[i, j / group_size]`
    ///
    /// Returns a `Vec<f32>` of length `n * k`.  Pure CPU computation;
    /// no GPU.  Used by the AC#7 round-trip drift benchmark
    /// (`q4_0_round_trip_drift`) and by `Qwen35Model::apply_dwq_overlay`'s
    /// lm_head Vec<f32> overwrite path.
    pub fn dequantize_to_f32(&self) -> Vec<f32> {
        let groups_per_row = self.k / self.group_size;
        let mut w = vec![0f32; self.n * self.k];
        for i in 0..self.n {
            for j in 0..self.k {
                let g = j / self.group_size;
                let scale = self.scales[i * groups_per_row + g];
                let bias = self.biases[i * groups_per_row + g];
                w[i * self.k + j] = scale * (self.q_int[i * self.k + j] as f32) + bias;
            }
        }
        w
    }

    /// ADR-020 AC#7 foundation F2 — measure drift introduced by routing
    /// this DWQ-trained Linear's dequantized values through hf2q's
    /// production Q4_0 codec (`crate::quantize::q_legacy::quantize_row_q4_0_to_bytes`
    /// + `dequantize_row_q4_0_bytes`).
    ///
    /// This is the lossiness incurred by `Qwen35Model::apply_dwq_overlay`'s
    /// iter-B1 lm_head path: the trained `(s, b, q_int)` are dequantized
    /// to a row of f32, which is later re-quantized to Q4_0 by
    /// `forward_gpu.rs::ensure_gpu_cache_primed::upload_q4_0_from_f32`.
    /// Q4_0 has no per-group bias term, so any non-zero `biases[g]`
    /// in the DWQ output is necessarily LOST in the round-trip — this
    /// helper quantifies how much drift that introduces in absolute
    /// element-space, per row.
    ///
    /// See `RoundTripDrift` for the metrics returned.
    ///
    /// Errors if `k` is not a multiple of the Q4_0 block size (32) —
    /// the same alignment requirement that `quantize_row_q4_0` enforces.
    pub fn q4_0_round_trip_drift(&self) -> Result<RoundTripDrift> {
        use crate::quantize::ggml_quants::q4_0::{
            quantize as q4_0_quantize, BLOCK_BYTES as Q4_0_BLOCK_BYTES, QK4_0,
        };
        use half::f16;

        let qk = QK4_0; // 32 — production Q4_0 codec constant.
        if self.k % qk != 0 {
            return Err(anyhow!(
                "q4_0_round_trip_drift: k={} not a multiple of Q4_0 block size {}",
                self.k,
                qk
            ));
        }

        let w_dwq = self.dequantize_to_f32();
        let mut max_abs_drift = 0f32;
        let mut sum_abs_drift = 0.0f64;
        let mut sum_sq_drift = 0.0f64;
        let mut sum_sq_signal = 0.0f64;
        let total_elems = self.n * self.k;

        // Per-row Q4_0 round-trip — production codec is row-aligned to
        // QK4_0.  For each row of length k we quantize → bytes → dequant
        // and accumulate drift. The dequantize is a trivial unpack of the
        // 18-byte block (2-byte f16 scale + 16-byte nibble payload), so
        // we inline it here rather than re-introducing a legacy helper.
        let mut w_rt_row = vec![0f32; self.k];
        for i in 0..self.n {
            let row = &w_dwq[i * self.k..(i + 1) * self.k];
            let q4_0_bytes = q4_0_quantize(row, self.k, None);
            // Dequantize each block: bytes = [d_lo, d_hi, qs_0..qs_15].
            // For j ∈ [0, qk/2): y[j] = ((qs[j] & 0xF) - 8) × d
            //                   y[j + qk/2] = ((qs[j] >> 4) - 8) × d
            let nb = self.k / qk;
            for b in 0..nb {
                let blk = &q4_0_bytes[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..2 + qk / 2];
                for j in 0..(qk / 2) {
                    let x0 = ((qs[j] & 0x0F) as i32 - 8) as f32;
                    let x1 = ((qs[j] >> 4) as i32 - 8) as f32;
                    w_rt_row[b * qk + j] = x0 * d;
                    w_rt_row[b * qk + j + qk / 2] = x1 * d;
                }
            }
            for j in 0..self.k {
                let signal = row[j];
                let drift = (signal - w_rt_row[j]).abs();
                if drift > max_abs_drift {
                    max_abs_drift = drift;
                }
                sum_abs_drift += drift as f64;
                sum_sq_drift += (drift as f64) * (drift as f64);
                sum_sq_signal += (signal as f64) * (signal as f64);
            }
        }

        let mean_abs_drift = (sum_abs_drift / total_elems as f64) as f32;
        let rms_drift = ((sum_sq_drift / total_elems as f64).sqrt()) as f32;
        let rms_signal = ((sum_sq_signal / total_elems as f64).sqrt()) as f32;
        let relative_rms = if rms_signal.abs() > f32::EPSILON {
            rms_drift / rms_signal
        } else {
            f32::NAN
        };

        // Bias-explained fraction: how much of the DWQ output's energy
        // comes specifically from the per-group bias term.  If biases
        // are all zero this is 0.0 and Q4_0 round-trip is information-
        // preserving on the (s, code) part.  If biases dominate, the
        // round-trip is going to discard most of that energy.
        let groups_per_row = self.k / self.group_size;
        let mut sum_sq_bias_signal = 0.0f64;
        for i in 0..self.n {
            for g in 0..groups_per_row {
                let b = self.biases[i * groups_per_row + g] as f64;
                sum_sq_bias_signal += b * b * (self.group_size as f64);
            }
        }
        let rms_bias = ((sum_sq_bias_signal / total_elems as f64).sqrt()) as f32;
        let bias_fraction = if rms_signal.abs() > f32::EPSILON {
            rms_bias / rms_signal
        } else {
            f32::NAN
        };

        Ok(RoundTripDrift {
            n: self.n,
            k: self.k,
            group_size: self.group_size,
            bits: self.bits,
            mean_abs_drift,
            max_abs_drift,
            rms_drift,
            rms_signal,
            relative_rms,
            rms_bias,
            bias_fraction,
        })
    }
}

/// ADR-020 AC#7 foundation F2 — drift metrics from
/// [`MlxAffineLinear::q4_0_round_trip_drift`].
///
/// All fields are in element space (f32 absolute drift between the
/// DWQ-dequantized values and the Q4_0-roundtripped values).
///
/// `relative_rms = rms_drift / rms_signal` is the dimensionless
/// quantity to read first:
///   - `< 0.1` ⇒ Q4_0 round-trip is preserving most of the DWQ signal
///   - `~ 0.5` ⇒ half the signal is being destroyed by the round-trip
///   - `~ 1.0+` ⇒ Q4_0 is essentially randomizing the values
///
/// `bias_fraction = rms_bias / rms_signal` quantifies how much of the
/// DWQ output's energy is in the per-group bias term that Q4_0 cannot
/// represent — high `bias_fraction` paired with high `relative_rms`
/// indicates the lm_head Vec<f32> overwrite path is fundamentally
/// inadequate and the iter-B2 affine kernel route is required.
#[derive(Debug, Clone, PartialEq)]
pub struct RoundTripDrift {
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
    pub bits: u32,
    pub mean_abs_drift: f32,
    pub max_abs_drift: f32,
    pub rms_drift: f32,
    pub rms_signal: f32,
    pub relative_rms: f32,
    pub rms_bias: f32,
    pub bias_fraction: f32,
}

/// Unpack a u32-packed buffer of `[..., n_u32]` codes into one byte per
/// code (size `n_u32 * pack_factor` bytes).  Element at flat index
/// `i_u32 * pack_factor + j` (j in 0..pack_factor) reads the j-th
/// `bits`-wide slot of `u32_buf[i_u32]`, with `j=0` at the LOW bits
/// (matches mlx's `left_shift(i*bits)` packing at `mlx/ops.cpp:4762-4772`).
pub fn unpack_u32_packed(bytes: &[u8], n_u32: usize, bits: u32) -> Result<Vec<u8>> {
    if bytes.len() != n_u32 * 4 {
        return Err(anyhow!(
            "unpack_u32_packed: bytes.len()={} != n_u32 * 4 = {}",
            bytes.len(),
            n_u32 * 4
        ));
    }
    if !(bits == 4 || bits == 8) {
        return Err(anyhow!(
            "unpack_u32_packed: bits must be 4 or 8 in iter-16; got {bits}"
        ));
    }
    let pack_factor = 32 / bits as usize;
    let mask: u32 = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity(n_u32 * pack_factor);
    for chunk in bytes.chunks_exact(4) {
        // Safetensors raw bytes are little-endian u32.
        let word = u32::from_le_bytes(chunk.try_into().unwrap());
        for j in 0..pack_factor {
            let v = (word >> (j as u32 * bits)) & mask;
            out.push(v as u8);
        }
    }
    Ok(out)
}

/// Read raw safetensors bytes of `Dtype::{F32, F16, BF16}` into a
/// `Vec<f32>`.  All inputs are little-endian per the safetensors
/// spec.
pub fn read_floats_to_f32(bytes: &[u8], dtype: Dtype) -> Result<Vec<f32>> {
    // Parallel BF16/F16/F32 → F32 conversion. Profile of Qwen 3.5 35B
    // convert (2026-05-21, `sample(1)` PID 80984) showed this function
    // consumes ~40% of the main-thread wall-time (1803 / 4500 main-thread
    // samples) — bigger contributor than F16 round-trip or BakeOps. The
    // per-element transform is pure (no shared state, no FP ordering
    // hazards), so par_chunks_exact preserves byte-identity vs the
    // serial loop. par_chunks_exact's default work-stealing chunk size
    // (≥1) means small tensors stay effectively serial; only the multi-
    // GB safetensors chunks pay any rayon overhead.
    //
    // `with_min_len(1024)` batching was tested 2026-05-21 → only -2.4%
    // wall (within ~6.6% noise band); reverted. The 14915 worker samples
    // in `rayon::bridge_producer_consumer` reported by the post-opt
    // profile turned out NOT to be reducible by simple batching at this
    // call-site; further investigation would need controlled multi-run
    // statistics not a single bench.
    match dtype {
        Dtype::F32 => {
            if bytes.len() % 4 != 0 {
                return Err(anyhow!(
                    "read_floats_to_f32: F32 byte len {} not a multiple of 4",
                    bytes.len()
                ));
            }
            Ok(bytes
                .par_chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        }
        Dtype::F16 => {
            if bytes.len() % 2 != 0 {
                return Err(anyhow!(
                    "read_floats_to_f32: F16 byte len {} not a multiple of 2",
                    bytes.len()
                ));
            }
            Ok(bytes
                .par_chunks_exact(2)
                .map(|c| half::f16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect())
        }
        Dtype::BF16 => {
            if bytes.len() % 2 != 0 {
                return Err(anyhow!(
                    "read_floats_to_f32: BF16 byte len {} not a multiple of 2",
                    bytes.len()
                ));
            }
            Ok(bytes
                .par_chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect())
        }
        other => Err(anyhow!(
            "read_floats_to_f32: dtype {other:?} not supported (expected F32/F16/BF16)"
        )),
    }
}

/// Pack a flat `[bits]`-wide code stream into mlx's u32-packed
/// little-endian byte layout — inverse of [`unpack_u32_packed`].
///
/// `codes.len() % pack_factor` must be 0, where `pack_factor = 32 /
/// bits` (8 for bits=4, 4 for bits=8).  Element index `j` within a
/// pack group occupies bits `[j*bits, (j+1)*bits)` of the resulting
/// u32, LOW bits first — matches mlx's `left_shift(i*bits)` packing
/// at `mlx/ops.cpp:4762-4772`.  Bytes are emitted little-endian
/// per safetensors raw-tensor convention.
///
/// Returns the byte buffer that the caller can wrap in a
/// `safetensors::tensor::TensorView` of dtype `Dtype::U32`.
pub fn pack_u32_codes(codes: &[u8], bits: u32) -> Result<Vec<u8>> {
    if !(bits == 4 || bits == 8) {
        return Err(anyhow!(
            "pack_u32_codes: bits must be 4 or 8 in iter-16/16b; got {bits}"
        ));
    }
    let pack_factor = (32 / bits) as usize;
    if codes.len() % pack_factor != 0 {
        return Err(anyhow!(
            "pack_u32_codes: codes.len()={} not divisible by pack_factor={}",
            codes.len(),
            pack_factor
        ));
    }
    let mask: u32 = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity(codes.len() / pack_factor * 4);
    for chunk in codes.chunks_exact(pack_factor) {
        let mut word: u32 = 0;
        for (j, &c) in chunk.iter().enumerate() {
            if (c as u32) > mask {
                return Err(anyhow!(
                    "pack_u32_codes: code {} at chunk position {j} exceeds {bits}-bit mask {mask}",
                    c
                ));
            }
            word |= ((c as u32) & mask) << (j as u32 * bits);
        }
        out.extend_from_slice(&word.to_le_bytes());
    }
    Ok(out)
}

/// Cast a `Vec<f32>` to safetensors-ready raw bytes in the requested
/// dtype.  `dtype` must be one of `F32`, `F16`, `BF16` — the same
/// types accepted by [`read_floats_to_f32`].  Bytes are little-endian.
pub fn write_floats_from_f32(values: &[f32], dtype: Dtype) -> Result<Vec<u8>> {
    match dtype {
        Dtype::F32 => Ok(values.iter().flat_map(|f| f.to_le_bytes()).collect()),
        Dtype::F16 => Ok(values
            .iter()
            .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
            .collect()),
        Dtype::BF16 => Ok(values
            .iter()
            .flat_map(|f| half::bf16::from_f32(*f).to_le_bytes())
            .collect()),
        other => Err(anyhow!(
            "write_floats_from_f32: dtype {other:?} not supported (expected F32/F16/BF16)"
        )),
    }
}

/// Owned safetensors-ready byte buffers + shape/dtype metadata for
/// one mlx affine-quantized Linear.  Caller wraps these into
/// `TensorView`s via [`MlxAffineLinear::to_safetensors_views`] and
/// passes them to `safetensors::serialize`.  The owned buffers must
/// outlive the views.
pub struct MlxAffineLinearBytes {
    pub weight: Vec<u8>,
    pub scales: Vec<u8>,
    pub biases: Vec<u8>,
    pub n: usize,
    pub k_packed: usize, // K * bits / 32  — last dim of weight
    pub n_groups: usize, // K / group_size — last dim of scales/biases
    pub float_dtype: Dtype,
}

impl MlxAffineLinear {
    /// Serialize this Linear's `(weight, scales, biases)` triplet
    /// into safetensors-ready owned byte buffers + shape metadata.
    /// `float_dtype` controls the on-disk dtype of `scales` and
    /// `biases` — mlx-lm typically saves at `BF16`
    /// (`mlx-lm/quant/dwq.py:78` `dtype: mx.Dtype = mx.bfloat16`).
    ///
    /// Caller wraps the resulting `MlxAffineLinearBytes` via
    /// [`MlxAffineLinear::to_safetensors_views`] (or directly
    /// constructs `TensorView`s) and concatenates with views from
    /// other layers before calling `safetensors::serialize`.
    pub fn to_safetensors_bytes(&self, float_dtype: Dtype) -> Result<MlxAffineLinearBytes> {
        // Validate q_int range against the bit-width.
        let max_code = (1u32 << self.bits) as usize - 1;
        for (i, &c) in self.q_int.iter().enumerate() {
            if c as usize > max_code {
                return Err(anyhow!(
                    "to_safetensors_bytes: q_int[{i}]={c} exceeds {}-bit max {max_code}",
                    self.bits
                ));
            }
        }
        let pack_factor = (32 / self.bits) as usize;
        if self.k % pack_factor != 0 {
            return Err(anyhow!(
                "to_safetensors_bytes: K ({}) must be divisible by pack_factor {pack_factor}",
                self.k
            ));
        }
        let weight = pack_u32_codes(&self.q_int, self.bits)?;
        let n_groups = self.k / self.group_size;
        let scales = write_floats_from_f32(&self.scales, float_dtype)?;
        let biases = write_floats_from_f32(&self.biases, float_dtype)?;
        Ok(MlxAffineLinearBytes {
            weight,
            scales,
            biases,
            n: self.n,
            k_packed: self.k / pack_factor,
            n_groups,
            float_dtype,
        })
    }
}

impl MlxAffineLinearBytes {
    /// Wrap the owned byte buffers into `TensorView`s ready for
    /// `safetensors::serialize`.  The returned views borrow from
    /// `self`; `self` must live until `serialize` returns.
    ///
    /// Returns `(weight_view, scales_view, biases_view)` ready to be
    /// keyed by `<path>.weight`, `<path>.scales`, `<path>.biases` per
    /// mlx-lm's flat-parameter naming convention.
    pub fn to_safetensors_views(
        &self,
    ) -> Result<(
        safetensors::tensor::TensorView<'_>,
        safetensors::tensor::TensorView<'_>,
        safetensors::tensor::TensorView<'_>,
    )> {
        use safetensors::tensor::TensorView;
        let w = TensorView::new(Dtype::U32, vec![self.n, self.k_packed], &self.weight)
            .map_err(|e| anyhow!("weight TensorView: {e:?}"))?;
        let s = TensorView::new(self.float_dtype, vec![self.n, self.n_groups], &self.scales)
            .map_err(|e| anyhow!("scales TensorView: {e:?}"))?;
        let b = TensorView::new(self.float_dtype, vec![self.n, self.n_groups], &self.biases)
            .map_err(|e| anyhow!("biases TensorView: {e:?}"))?;
        Ok((w, s, b))
    }
}

/// Discover the model.safetensors shard files in a directory.
/// Returns the index map (tensor_name → shard_filename) if a sharded
/// `model.safetensors.index.json` is present, or a single `[(*, "model.safetensors")]`
/// equivalent if the model is a single-file save.  Mirrors mlx-lm's
/// `save_model` output convention (utils.py:728-771).
pub fn discover_shards(model_dir: &Path) -> Result<BTreeMap<String, PathBuf>> {
    let single = model_dir.join("model.safetensors");
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let raw = std::fs::read_to_string(&index_path)
            .with_context(|| format!("read {}", index_path.display()))?;
        let v: serde_json::Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", index_path.display()))?;
        let map = v
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| anyhow!("index has no 'weight_map' object"))?;
        let mut out = BTreeMap::new();
        for (k, shard) in map {
            let shard_name = shard
                .as_str()
                .ok_or_else(|| anyhow!("weight_map[{k}] not a string"))?;
            out.insert(k.clone(), model_dir.join(shard_name));
        }
        Ok(out)
    } else if single.exists() {
        // Single-file: caller will deserialize once + iterate; we
        // signal "single file" with an empty map sentinel via an
        // explicit marker below.  Since we don't have the tensor
        // names without parsing the file, just return an empty map
        // and let the caller use the single-file fast path.
        let mut out = BTreeMap::new();
        out.insert("__single__".to_string(), single);
        Ok(out)
    } else {
        Err(anyhow!(
            "discover_shards: neither model.safetensors.index.json nor model.safetensors found in {}",
            model_dir.display()
        ))
    }
}
