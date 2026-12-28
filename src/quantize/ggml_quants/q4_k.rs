//! Q4_K quantizer — ADR-033 P0 pure-Rust port of the peer's
//! `quantize_row_q4_K_ref`,
//! `quantize_row_q4_K_impl`, and the dispatcher
//! `quantize_q4_K`.
//!
//! Block layout (byte-identical to the peer's):
//! ```text
//! #define QK_K 256
//! #define K_SCALE_SIZE 12
//! typedef struct {
//!     union { struct { ggml_half d; ggml_half dmin; }; ggml_half2 dm; };
//!     uint8_t scales[K_SCALE_SIZE]; // 8 sub-block scales + 8 sub-block mins,
//!                                   // each 6-bit, packed via the q3/q4/q5_K
//!                                   // shared encoding (`get_scale_min_k4`).
//!     uint8_t qs[QK_K/2];           // 128 nibble bytes
//! } block_q4_K;                     // sizeof == 2*2 + 12 + 128 == 144
//! ```
//!
//! Helpers (ported byte-for-byte from the peer):
//! * `nearest_int`
//! * `make_qkx2_quants` (used by `_ref`)
//! * `make_qkx3_quants` (used by `_impl`)
//! * `make_qp_quants` (used by `_impl` for
//!   the super-block-level d / m positive quantization to 6 bits)
//!
//! 6-bit scale packing (8 sub-block scales `ls[0..8]` + 8 mins `lm[0..8]`)
//! lives in `y[i].scales[0..12]`.
//! Bytes 0..3 hold the low 6 bits of `ls[0..4]`; bytes 4..7
//! hold the low 6 bits of `lm[0..4]`; bytes 8..11 hold the low 4 bits of
//! `ls[4..8]` (low nibble) and `lm[4..8]` (high nibble), with the high 2
//! bits of `ls[4..8]` and `lm[4..8]` OR'd into the top 2 bits of bytes
//! 0..3 and 4..7 respectively.

use half::f16;
use rayon::prelude::*;

use super::common::{make_qkx2_quants, make_qkx3_quants, make_qp_quants, nearest_int};

pub const QK_K: usize = 256;
pub const K_SCALE_SIZE: usize = 12;
pub const BLOCK_BYTES: usize = 2 + 2 + K_SCALE_SIZE + QK_K / 2; // 144

/// Quantize an F32 buffer to Q4_K bytes.
///
/// Mirrors the peer's dispatcher `quantize_q4_K`. When
/// `imatrix` is `Some`, the `_impl` path runs per row with `quant_weights`
/// aliased to the same row-length slice each iteration (the C dispatcher
/// reuses the same `quant_weights` pointer for every row).
pub fn quantize(src: &[f32], n_per_row: usize, imatrix: Option<&[f32]>) -> Vec<u8> {
    assert!(
        n_per_row % QK_K == 0,
        "n_per_row {} not multiple of QK_K {}",
        n_per_row,
        QK_K
    );
    assert!(
        src.len() % n_per_row == 0,
        "src len {} not multiple of n_per_row {}",
        src.len(),
        n_per_row
    );
    if let Some(qw) = imatrix {
        assert_eq!(
            qw.len(),
            n_per_row,
            "imatrix len {} must equal n_per_row {} (dispatcher reuses pointer per row)",
            qw.len(),
            n_per_row
        );
    }

    let n_rows = src.len() / n_per_row;
    let row_blocks = n_per_row / QK_K;
    let row_bytes = row_blocks * BLOCK_BYTES;
    // ADR-036 Layer A: each row's quantization is independent (per-row
    // scratch state, no cross-row reads/writes). Parallelize via rayon
    // par_chunks_exact_mut into a pre-allocated output. Byte output is
    // unchanged — the §P1 byte-cmp regression gate validates.
    let mut out = vec![0u8; n_rows * row_bytes];
    out.par_chunks_exact_mut(row_bytes)
        .enumerate()
        .for_each(|(row, dst)| {
            let row_x = &src[row * n_per_row..(row + 1) * n_per_row];
            let mut tmp = Vec::with_capacity(row_bytes);
            match imatrix {
                None => quantize_row_ref(row_x, &mut tmp),
                Some(qw) => quantize_row_impl(row_x, qw, &mut tmp),
            }
            debug_assert_eq!(tmp.len(), row_bytes);
            dst.copy_from_slice(&tmp);
        });

    out
}

/// `quantize_row_q4_K_ref` — `ggml-quants.c:1395-1465`.
fn quantize_row_ref(x: &[f32], out: &mut Vec<u8>) {
    debug_assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;

    let mut l_arr = [0u8; QK_K];
    let mut l_aux = [0u8; 32];
    let mut weights = [0.0f32; 32];
    let mut mins = [0.0f32; QK_K / 32];
    let mut scales = [0.0f32; QK_K / 32];

    for i in 0..nb {
        let xb = &x[i * QK_K..(i + 1) * QK_K];

        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for j in 0..QK_K / 32 {
            let sub = &xb[32 * j..32 * (j + 1)];
            // sum_x2 accumulation. Bit-neutral whether `.mul_add()` or
            // plain `+=` is used here (verified on real-model Gemma 4
            // ffn_gate_up_exps block 1055656 sub-block 7, 2026-05-20). The
            // remaining 120-byte Q4_K residual on Gemma 4 originates in
            // make_qkx2_quants's iterative refinement, NOT in this sum.
            let mut sum_x2 = 0.0f32;
            for &v in sub {
                sum_x2 = v.mul_add(v, sum_x2);
            }
            let av_x = (sum_x2 / 32.0).sqrt();
            for l in 0..32 {
                weights[l] = av_x + sub[l].abs();
            }
            let (l_chunk, _) = l_arr[32 * j..].split_at_mut(32);
            scales[j] = make_qkx2_quants(
                32,
                15,
                sub,
                &weights,
                l_chunk,
                &mut mins[j],
                &mut l_aux,
                -1.0,
                0.1,
                20,
                false,
            );
            let scale = scales[j];
            if scale > max_scale {
                max_scale = scale;
            }
            let min = mins[j];
            if min > max_min {
                max_min = min;
            }
        }

        let inv_scale = if max_scale > 0.0 {
            63.0 / max_scale
        } else {
            0.0
        };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };

        let mut scales_packed = [0u8; K_SCALE_SIZE];
        for j in 0..QK_K / 32 {
            // C: uint8_t ls = nearest_int(inv_scale*scales[j]);
            //    ls = MIN(63, ls);
            // Truncating cast i32 -> u8 then MIN(63, ls) — but ls is u8 so
            // we keep the value in u8 throughout.
            let ls_i = nearest_int(inv_scale * scales[j]);
            let lm_i = nearest_int(inv_min * mins[j]);
            let mut ls = ls_i as u8;
            let mut lm = lm_i as u8;
            if ls > 63 {
                ls = 63;
            }
            if lm > 63 {
                lm = 63;
            }
            if j < 4 {
                scales_packed[j] = ls;
                scales_packed[j + 4] = lm;
            } else {
                scales_packed[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                scales_packed[j - 4] |= (ls >> 4) << 6;
                scales_packed[j] |= (lm >> 4) << 6;
            }
        }

        let d_blk = max_scale / 63.0;
        let dmin_blk = max_min / 63.0;
        let d_f16 = f16::from_f32(d_blk);
        let dmin_f16 = f16::from_f32(dmin_blk);

        // Second-stage L[] recomputation uses the just-stored f16 d/dmin,
        // so we convert back through f16 to match C bit-for-bit.
        let d_dq = d_f16.to_f32();
        let dmin_dq = dmin_f16.to_f32();
        for j in 0..QK_K / 32 {
            let (sc, m) = get_scale_min_k4(j, &scales_packed);
            let d = d_dq * sc as f32;
            if d == 0.0 {
                continue;
            }
            let dm = dmin_dq * m as f32;
            for ii in 0..32 {
                let l_raw = nearest_int((xb[32 * j + ii] + dm) / d);
                let li = l_raw.max(0).min(15) as u8;
                l_arr[32 * j + ii] = li;
            }
        }

        // Write block: d (2B) + dmin (2B) + scales (12B) + qs (128B).
        out.extend_from_slice(&d_f16.to_le_bytes());
        out.extend_from_slice(&dmin_f16.to_le_bytes());
        out.extend_from_slice(&scales_packed);

        // qs: per the C loop `for (j = 0; j < QK_K; j += 64)`, each 64-byte
        // group of L[] becomes 32 nibble bytes packing low=L[j+l],
        // high=L[j+l+32].
        let mut j = 0;
        while j < QK_K {
            for l in 0..32 {
                let lo = l_arr[j + l];
                let hi = l_arr[j + l + 32];
                out.push(lo | (hi << 4));
            }
            j += 64;
        }
    }
}

/// `quantize_row_q4_K_impl` — `ggml-quants.c:1491-1562`.
fn quantize_row_impl(x: &[f32], quant_weights: &[f32], out: &mut Vec<u8>) {
    debug_assert_eq!(x.len() % QK_K, 0);
    debug_assert_eq!(quant_weights.len(), x.len());

    let nb = x.len() / QK_K;

    let mut l_arr = [0u8; QK_K];
    let mut l_aux = [0u8; 32];
    let mut ls_arr = [0u8; QK_K / 32];
    let mut lm_arr = [0u8; QK_K / 32];
    let mut weights = [0.0f32; 32];
    let mut sw = [0.0f32; QK_K / 32];
    let mut mins = [0.0f32; QK_K / 32];
    let mut scales = [0.0f32; QK_K / 32];

    for i in 0..nb {
        let xb = &x[i * QK_K..(i + 1) * QK_K];

        let mut sum_x2 = 0.0f32;
        for &v in xb {
            sum_x2 = v.mul_add(v, sum_x2);
        }
        let sigma2 = 2.0 * sum_x2 / QK_K as f32;
        let _av_x = sigma2.sqrt();

        for j in 0..QK_K / 32 {
            let sub = &xb[32 * j..32 * (j + 1)];
            // C: `quant_weights + QK_K*i + 32*j` — the row-level pointer
            // dispatcher passes is the WHOLE row, indexed by block-i.
            let qw = &quant_weights[QK_K * i + 32 * j..QK_K * i + 32 * (j + 1)];
            for l in 0..32 {
                weights[l] = qw[l] * (sigma2 + sub[l] * sub[l]).sqrt();
            }
            let mut sumw = 0.0f32;
            for &w in &weights {
                sumw += w;
            }
            sw[j] = sumw;
            let (l_chunk, _) = l_arr[32 * j..].split_at_mut(32);
            scales[j] = make_qkx3_quants(
                32,
                15,
                sub,
                Some(&weights),
                l_chunk,
                &mut mins[j],
                &mut l_aux,
                -0.9,
                0.05,
                36,
                false,
            );
        }

        let d_block = make_qp_quants(QK_K / 32, 63, &scales, &mut ls_arr, &sw);
        let m_block = make_qp_quants(QK_K / 32, 63, &mins, &mut lm_arr, &sw);

        let mut scales_packed = [0u8; K_SCALE_SIZE];
        for j in 0..QK_K / 32 {
            let ls = ls_arr[j];
            let lm = lm_arr[j];
            if j < 4 {
                scales_packed[j] = ls;
                scales_packed[j + 4] = lm;
            } else {
                scales_packed[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                scales_packed[j - 4] |= (ls >> 4) << 6;
                scales_packed[j] |= (lm >> 4) << 6;
            }
        }

        let d_f16 = f16::from_f32(d_block);
        let dmin_f16 = f16::from_f32(m_block);
        let d_dq = d_f16.to_f32();
        let dmin_dq = dmin_f16.to_f32();

        for j in 0..QK_K / 32 {
            let (sc, m) = get_scale_min_k4(j, &scales_packed);
            let d = d_dq * sc as f32;
            if d == 0.0 {
                continue;
            }
            let dm = dmin_dq * m as f32;
            for ii in 0..32 {
                let l_raw = nearest_int((xb[32 * j + ii] + dm) / d);
                let li = l_raw.max(0).min(15) as u8;
                l_arr[32 * j + ii] = li;
            }
        }

        out.extend_from_slice(&d_f16.to_le_bytes());
        out.extend_from_slice(&dmin_f16.to_le_bytes());
        out.extend_from_slice(&scales_packed);

        let mut j = 0;
        while j < QK_K {
            for l in 0..32 {
                let lo = l_arr[j + l];
                let hi = l_arr[j + l + 32];
                out.push(lo | (hi << 4));
            }
            j += 64;
        }
    }
}

/// `get_scale_min_k4` — `ggml-quants.c:818-825`. Unpacks the (d, m) pair
/// for sub-block `j` from the 12-byte packed `scales` array.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8; K_SCALE_SIZE]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}
