//! `float8_e4m3fn` (1-bit sign + 4-bit exponent + 3-bit mantissa, no
//! Inf, single NaN encoding) dequantizer with HF block-wise scaling.
//!
//! Used by [`crate::convert::source_reader::HfModelSource::open`] when
//! `config.json::quantization_config.quant_method == "fp8"`. This is the
//! source format DeepSeek-V3, MiniMax-M2.7, and similar large-MoE
//! releases publish; the convert pipeline upcasts to F32 in-memory
//! before quantizing to the user-chosen GGUF type.
//!
//! Wire format (per the HF / PyTorch `float8_e4m3fn` spec — distinct
//! from `e4m3fnuz` and `e5m2`):
//!
//! ```text
//!  bit:  7    6  5  4  3    2  1  0
//!       [s]  [   exp   ]   [ mant ]
//! ```
//!
//! - `bias = 7` (exponent bias).
//! - Normal numbers: `(-1)^s * 2^(exp - 7) * 1.mant_frac`.
//! - Subnormals (exp == 0): `(-1)^s * 2^(1 - 7) * 0.mant_frac` =
//!   `(-1)^s * 2^-6 * mant/8`.
//! - **No Infinity**: the all-ones exponent slot (`exp == 0b1111`) is
//!   NOT used for Inf. Instead, the single NaN encoding is `0x7f`
//!   (`s=0, exp=1111, mant=111`) and `0xff` (`s=1, exp=1111, mant=111`).
//!   Every other `exp == 1111` pattern is a finite normal number with
//!   the largest representable magnitude (`+/- 448` for `mant=110`).
//! - Zero: `0x00` (+0) and `0x80` (-0) — both decode to 0.0.
//!
//! Block scaling (HF convention; mirrors `transformers/models/deepseek/`
//! and the per-tensor `weight_scale_inv` sidecar in MiniMax-M2.7
//! releases):
//!
//! - The on-disk FP8 tensor has PyTorch shape `[rows, cols]`.
//! - The sibling `<name>.weight_scale_inv` tensor is F32, shape
//!   `[ceil(rows / block_rows), ceil(cols / block_cols)]`.
//! - Each block of `block_rows × block_cols` FP8 elements shares ONE
//!   F32 inverse-scale.
//! - Dequant rule per element at `(r, c)`:
//!   `f32 = decode_e4m3fn(byte) * scale_inv[r / block_rows, c / block_cols]`.
//!
//! Per [[feedback-no-loop-suppression-2026-05-17]]: every length
//! mismatch is a typed error — no silent truncation, no NaN-fills, no
//! zero-padding. Callers either supply correctly-sized scales or get
//! [`Fp8Error`].

use std::fmt;

/// One element of `block_size` describes a `(rows, cols)` block shape
/// shared by one F32 inverse-scale entry. The HF schema names this
/// field `weight_block_size`; common values include `[128, 128]`
/// (DeepSeek-V3, MiniMax-M2.7) and `[1, 128]` (per-row variants).
pub type BlockSize = (usize, usize);

/// Errors raised by [`dequantize_fp8_block`]. Each variant carries
/// enough context to identify the offending tensor at the caller side
/// without re-deriving the math.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fp8Error {
    /// `block_size` has a zero component — division by zero would
    /// follow.
    InvalidBlockSize { block: BlockSize },
    /// `shape = [rows, cols]` doesn't have exactly 2 dims, or has a
    /// zero dim.
    InvalidShape { shape: Vec<usize> },
    /// `payload.len() != rows * cols`. FP8 is exactly 1 byte per
    /// element so the byte count must equal the element count.
    PayloadLengthMismatch {
        expected_bytes: usize,
        got_bytes: usize,
    },
    /// `scale_inv.len() != ceil_div(rows, block_rows) * ceil_div(cols, block_cols)`.
    ScaleLengthMismatch {
        expected: usize,
        got: usize,
        rows: usize,
        cols: usize,
        block: BlockSize,
    },
}

impl fmt::Display for Fp8Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fp8Error::InvalidBlockSize { block } => {
                write!(f, "fp8/block_size: invalid block {:?} (no zero dims)", block)
            }
            Fp8Error::InvalidShape { shape } => {
                write!(
                    f,
                    "fp8/shape: expected 2-D [rows, cols] with non-zero dims, got {:?}",
                    shape
                )
            }
            Fp8Error::PayloadLengthMismatch {
                expected_bytes,
                got_bytes,
            } => write!(
                f,
                "fp8/payload: expected {} bytes (1 per element), got {}",
                expected_bytes, got_bytes
            ),
            Fp8Error::ScaleLengthMismatch {
                expected,
                got,
                rows,
                cols,
                block,
            } => write!(
                f,
                "fp8/scale_inv: expected {} F32 entries for [{rows}, {cols}] with block {:?}, got {}",
                expected, block, got
            ),
        }
    }
}

impl std::error::Error for Fp8Error {}

/// Decode one `float8_e4m3fn` byte to F32.
///
/// Returns `f32::NAN` for the two NaN encodings (`0x7f`, `0xff`).
/// Returns signed-zero (`0.0` or `-0.0`) for `0x00` / `0x80`.
/// Otherwise: normal `(-1)^s * 2^(exp-7) * 1.mant_frac` or subnormal
/// `(-1)^s * 2^-6 * mant/8`.
#[inline]
pub fn decode_e4m3fn(byte: u8) -> f32 {
    let sign = (byte >> 7) & 0x01;
    let exp = ((byte >> 3) & 0x0f) as i32;
    let mant = (byte & 0x07) as u32;

    // NaN: exp==1111 AND mant==111. Spec is "single NaN encoding" but
    // both sign bits are valid (0x7f, 0xff); we collapse to one NaN.
    if exp == 0b1111 && mant == 0b111 {
        return f32::NAN;
    }

    let sign_mul: f32 = if sign == 0 { 1.0 } else { -1.0 };

    if exp == 0 {
        // Subnormal — including +0 / -0 when mant == 0.
        // value = sign * 2^(1 - bias) * (mant / 2^mant_bits)
        //       = sign * 2^-6 * (mant / 8)
        let mant_f = mant as f32 / 8.0;
        sign_mul * mant_f * (1.0_f32 / 64.0) // 2^-6
    } else {
        // Normal — value = sign * 2^(exp - 7) * (1 + mant / 8).
        let mant_f = 1.0 + (mant as f32 / 8.0);
        // 2^(exp - 7), exp ∈ [1, 15] → power ∈ [-6, 8]. Use bit-fiddle
        // to avoid `powi` overhead: build the F32 directly with exp
        // field `(exp - 7) + 127`. exp - 7 + 127 ∈ [121, 135] which is
        // a valid normal F32 exponent.
        let pow_bits: u32 = ((exp - 7 + 127) as u32) << 23;
        let pow = f32::from_bits(pow_bits);
        sign_mul * pow * mant_f
    }
}

#[inline]
fn ceil_div(a: usize, b: usize) -> usize {
    (a + b - 1) / b
}

/// Dequantize a 2-D `float8_e4m3fn` tensor with HF block-wise inverse
/// scales to a flat row-major F32 buffer.
///
/// # Arguments
///
/// * `payload` — `rows * cols` FP8 bytes in row-major order.
/// * `scale_inv` — F32 inverse-scales, row-major over the block grid.
///   Length must equal `ceil_div(rows, block.0) * ceil_div(cols, block.1)`.
/// * `shape` — `[rows, cols]` in PyTorch order.
/// * `block` — `(block_rows, block_cols)` per HF `weight_block_size`.
///
/// # Returns
///
/// A `Vec<f32>` of length `rows * cols`, row-major. Each element is
/// `decode_e4m3fn(byte) * scale_inv[row / block_rows, col / block_cols]`.
///
/// # Errors
///
/// Returns [`Fp8Error`] for any length / shape mismatch; never panics
/// on user-controlled inputs. Per
/// [[feedback-no-loop-suppression-2026-05-17]]: no silent fallback.
pub fn dequantize_fp8_block(
    payload: &[u8],
    scale_inv: &[f32],
    shape: &[usize],
    block: BlockSize,
) -> Result<Vec<f32>, Fp8Error> {
    // ----- validate -------------------------------------------------------
    if block.0 == 0 || block.1 == 0 {
        return Err(Fp8Error::InvalidBlockSize { block });
    }
    if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
        return Err(Fp8Error::InvalidShape {
            shape: shape.to_vec(),
        });
    }
    let rows = shape[0];
    let cols = shape[1];

    let expected_bytes = rows * cols;
    if payload.len() != expected_bytes {
        return Err(Fp8Error::PayloadLengthMismatch {
            expected_bytes,
            got_bytes: payload.len(),
        });
    }

    let scale_rows = ceil_div(rows, block.0);
    let scale_cols = ceil_div(cols, block.1);
    let expected_scales = scale_rows * scale_cols;
    if scale_inv.len() != expected_scales {
        return Err(Fp8Error::ScaleLengthMismatch {
            expected: expected_scales,
            got: scale_inv.len(),
            rows,
            cols,
            block,
        });
    }

    // ----- dequant --------------------------------------------------------
    // Row-major iteration; per row we cache the row-block index. Inner
    // loop walks columns and recomputes the col-block index only when
    // it crosses a block boundary (avoids `/` per element).
    let mut out: Vec<f32> = Vec::with_capacity(expected_bytes);
    for r in 0..rows {
        let row_block = r / block.0;
        let row_scale_base = row_block * scale_cols;
        let mut col_block = 0usize;
        let mut col_block_end = block.1.min(cols);
        let mut scale = scale_inv[row_scale_base];
        for c in 0..cols {
            if c >= col_block_end {
                col_block += 1;
                col_block_end = ((col_block + 1) * block.1).min(cols);
                scale = scale_inv[row_scale_base + col_block];
            }
            let byte = payload[r * cols + c];
            out.push(decode_e4m3fn(byte) * scale);
        }
    }

    Ok(out)
}
