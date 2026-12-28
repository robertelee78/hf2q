//! Q8_0 quantizer — ADR-033 P0 pure-Rust port of the peer's
//! `quantize_row_q8_0_ref`.
//!
//! Block layout (byte-identical to the peer's):
//! ```text
//! #define QK8_0 32
//! typedef struct {
//!     ggml_half d;       // 2 bytes, F16, little-endian
//!     int8_t  qs[QK8_0]; // 32 bytes
//! } block_q8_0;
//! static_assert(sizeof(block_q8_0) == sizeof(ggml_half) + QK8_0);
//! ```
//!
//! The dispatcher at `ggml-quants.c:2219` (`quantize_q8_0`) explicitly
//! discards the `quant_weights` (imatrix) argument — Q8_0 has no
//! imatrix-adaptive variant. The `noim` and `im` fixtures are
//! byte-identical (verified at fixture-generation time).

use super::error::QuantizeError;
use half::f16;
use rayon::prelude::*;

pub const QK8_0: usize = 32;
pub const BLOCK_BYTES: usize = 2 + QK8_0; // 34

/// Quantize an F32 buffer to Q8_0 bytes.
///
/// `src.len()` must be a multiple of `n_per_row`, and `n_per_row` must
/// be a multiple of `QK8_0`. The `imatrix` argument is accepted for
/// API symmetry with other types but is ignored per
/// `ggml-quants.c:2220` (`(void)quant_weights`).
pub fn quantize(
    src: &[f32],
    n_per_row: usize,
    _imatrix: Option<&[f32]>,
) -> Result<Vec<u8>, QuantizeError> {
    assert!(
        n_per_row % QK8_0 == 0,
        "n_per_row {} not multiple of QK8_0 {}",
        n_per_row,
        QK8_0
    );
    assert!(
        src.len() % n_per_row == 0,
        "src len {} not multiple of n_per_row {}",
        src.len(),
        n_per_row
    );

    let total_blocks = src.len() / QK8_0;
    // ADR-036 Layer A: Q8_0 blocks are fully independent (no cross-block
    // state). Parallelize per block. par_chunks_exact_mut on a
    // pre-allocated output preserves block ordering.
    let mut out = vec![0u8; total_blocks * BLOCK_BYTES];
    out.par_chunks_exact_mut(BLOCK_BYTES)
        .enumerate()
        .try_for_each(|(block_idx, dst)| {
            let block = &src[block_idx * QK8_0..(block_idx + 1) * QK8_0];

            let mut amax = 0.0f32;
            for &v in block {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }

            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };

            let d_f16 = f16::from_f32(d);
            if !d_f16.is_finite() {
                return Err(QuantizeError::NonFiniteQ8Scale { block: block_idx });
            }
            dst[0..2].copy_from_slice(&d_f16.to_le_bytes());

            for (i, &v) in block.iter().enumerate() {
                let q = (v * id).round() as i8;
                dst[2 + i] = q as u8;
            }
            Ok(())
        })?;

    Ok(out)
}
