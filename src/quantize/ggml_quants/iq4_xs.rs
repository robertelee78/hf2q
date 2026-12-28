//! IQ4_XS quantizer — ADR-033 §Pi pure-Rust port of the peer's
//! `quantize_row_iq4_nl_impl(super_block_size=QK_K=256, block_size=32, ...)`.
//!
//! IQ4_XS shares the inner kernel with [`super::iq4_nl`]; the only
//! difference is multi-sub-block scale packing. Where IQ4_NL has one
//! F16 scale per 32-element block, IQ4_XS has a single super-block F16
//! scale `d` plus a 6-bit per-sub-block scale stored as 4-bit
//! `scales_l` + 2-bit `scales_h` packed across 8 sub-blocks of 32
//! elements each. Total: 136 bytes per 256-element super-block = 4.25
//! bits per weight.
//!
//! Block layout from `ggml-common.h` (`block_iq4_xs`):
//! ```text
//! #define QK_K 256
//! typedef struct {
//!     ggml_half d;             // 2 bytes, F16 super-block scale
//!     uint16_t scales_h;       // 2 bytes, 2-bit×8 sub-block scale top
//!     uint8_t  scales_l[QK_K/64];  // 4 bytes (8 sub-blocks × 4 bits, two per byte)
//!     uint8_t  qs[QK_K/2];     // 128 bytes, nibble-packed codebook indices
//! } block_iq4_xs;            // 136 bytes total
//! ```
//!
//! Two callers in C:
//!   - `quantize_row_iq4_xs_ref` (`:4963`) → calls `quantize_iq4_xs` with
//!     `quant_weights = NULL`, ntry=7 inside.
//!   - `quantize_iq4_xs`         (`:4943`) → calls `_impl(QK_K, 32, ..., qw, ntry=7)`.
//!
//! Both paths use ntry=7 — the convert pipeline ALWAYS routes through
//! `ggml_quantize_chunk` → `quantize_iq4_xs`, with NULL `quant_weights`
//! when no imatrix is provided. So `ntry=7` is the production path on
//! both fixture variants and on every real on-disk conversion we emit.
//! We unify on that.

use half::f16;
use rayon::prelude::*;

use super::common::{best_index_int8, nearest_int, GROUP_MAX_EPS};

/// IQ4_XS super-block size — matches `QK_K` in `ggml-common.h:213`.
pub const QK_K: usize = 256;
/// Per-sub-block size — fixed at 32 by the C dispatcher's
/// `quantize_iq4_nl_impl(QK_K, 32, ...)` call.
pub const SUB_BLOCK: usize = 32;
/// Block byte layout: 2 (d:f16) + 2 (scales_h:u16) + 4 (scales_l[QK_K/64]) + 128 (qs[QK_K/2]).
pub const BLOCK_BYTES: usize = 2 + 2 + QK_K / 64 + QK_K / 2;

/// `kvalues_iq4nl` codebook (`ggml-common.h:1110`). Shared with
/// [`super::iq4_nl`] — the IQ4_XS kernel maps every per-sub-block
/// quantized 4-bit nibble through this same table at dequantize time.
/// Must be monotonic non-decreasing for `best_index_int8`'s bisection.
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Per-super-block kernel. Mirrors `quantize_row_iq4_nl_impl(QK_K, 32, ...)`
/// at `ggml-quants.c:4794` exactly, with the multi-sub-block branch at
/// `:4865-4887` always taken.
///
/// FMA-contraction policy: `.mul_add()` everywhere the C source emits
/// an `a*b+c` pattern in the hot loops. The §P1 closure (ADR-033)
/// established that rustc's `--release` default `fp-contract=off` plus
/// clang's `-O3 -march=native` default `-ffp-contract=on` create
/// systematic 1-ULP drift unless mirrored. IQ4_NL's byte-identity
/// closure (`src/quantize/ggml_quants/iq4_nl.rs:127-128 + 148-149`)
/// proved the contraction policy for THIS kernel — IQ4_XS reuses the
/// same inner kernel so the same policy applies.
fn quantize_block_iq4_xs(
    x: &[f32],                     // length QK_K = 256
    out: &mut [u8],                // length BLOCK_BYTES = 136
    values: &[i8],                 // KVALUES_IQ4NL
    quant_weights: Option<&[f32]>, // length QK_K when Some
    ntry: i32,
) {
    debug_assert_eq!(x.len(), QK_K);
    debug_assert_eq!(out.len(), BLOCK_BYTES);
    debug_assert_eq!(values.len(), 16);

    let super_block_size = QK_K;
    let block_size = SUB_BLOCK; // 32
    let n_sub = super_block_size / block_size; // 8

    // sigma2 = (2/super_block_size) * sum(x^2)  — :4801-4803
    // Same FMA contraction policy as iq4_nl.rs (verified by §P1 byte-identity).
    let mut sigma2 = 0.0f32;
    for &v in x.iter() {
        sigma2 = v.mul_add(v, sigma2);
    }
    sigma2 *= 2.0 / (super_block_size as f32);

    // q4 cleared and dh=0 at :4805-4806 — we zero `out` lazily in the
    // write at the end. Keep a working L buffer for the entire 256
    // elements (per-sub-block writes into L[ib*32..(ib+1)*32]).
    let mut l_buf = [0u8; QK_K];
    // Per-sub-block scales — :4796 `float * scales` (length n_sub).
    let mut scales = [0.0f32; 8];

    // Per-sub-block weight buffer (length block_size). Lives across
    // iterations but always fully overwritten — :4796 `float * weight`.
    let mut weight = [0.0f32; SUB_BLOCK];

    // ----- First pass: per-sub-block scale fit — :4808-4863 -----
    let mut max_scale = 0.0f32;
    let mut amax_scale = 0.0f32;
    for ib in 0..n_sub {
        let xb_start = ib * block_size;
        let xb = &x[xb_start..xb_start + block_size];
        if let Some(qw) = quant_weights {
            let qwb = &qw[xb_start..xb_start + block_size];
            // weight[j] = qw[j] * sqrt(sigma2 + xb[j]^2)  — :4814
            for j in 0..block_size {
                weight[j] = qwb[j] * (sigma2 + xb[j] * xb[j]).sqrt();
            }
        } else {
            // weight[j] = xb[j]^2  — :4816
            for j in 0..block_size {
                weight[j] = xb[j] * xb[j];
            }
        }

        // amax / max scan — :4818-4824
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for j in 0..block_size {
            let ax = xb[j].abs();
            if ax > amax {
                amax = ax;
                max = xb[j];
            }
        }
        if amax < GROUP_MAX_EPS {
            // :4825-4827 — zero-block: scales[ib] = 0, continue (L stays 0 here,
            // but the L re-fill at :4878 will overwrite with the codebook-closest
            // index later in the multi-sub-block branch).
            scales[ib] = 0.0;
            continue;
        }

        // Initial scale estimate — :4829-4830
        let mut d = if ntry > 0 {
            -max / (values[0] as f32)
        } else {
            max / (values[0] as f32)
        };
        let mut id = 1.0 / d;

        // First pass: fill Lb from id*xb[j], accumulate sumqx/sumq2 — :4831-4841
        let lb = &mut l_buf[xb_start..xb_start + block_size];
        let mut sumqx = 0.0f32;
        let mut sumq2 = 0.0f32;
        for j in 0..block_size {
            let al = id * xb[j];
            let l = best_index_int8(values, al);
            lb[j] = l as u8;
            let q = values[l] as f32;
            let w = weight[j];
            sumqx = (w * q).mul_add(xb[j], sumqx);
            sumq2 = (w * q).mul_add(q, sumq2);
        }
        d = if sumq2 > 0.0 { sumqx / sumq2 } else { 0.0 };
        let mut best = d * sumqx;

        // Refinement loop — :4843-4857. `for (int itry = -ntry; itry <= ntry; ++itry)`.
        let lo = -ntry;
        let hi = ntry;
        for itry in lo..=hi {
            id = ((itry as f32) + (values[0] as f32)) / max;
            let mut sumqx_t = 0.0f32;
            let mut sumq2_t = 0.0f32;
            for j in 0..block_size {
                let al = id * xb[j];
                let l = best_index_int8(values, al);
                let q = values[l] as f32;
                let w = weight[j];
                sumqx_t = (w * q).mul_add(xb[j], sumqx_t);
                sumq2_t = (w * q).mul_add(q, sumq2_t);
            }
            if sumq2_t > 0.0 && sumqx_t * sumqx_t > best * sumq2_t {
                d = sumqx_t / sumq2_t;
                best = d * sumqx_t;
            }
        }

        scales[ib] = d;
        let abs_d = d.abs();
        if abs_d > amax_scale {
            amax_scale = abs_d;
            max_scale = d;
        }
    }

    // ----- Multi-sub-block branch — :4865-4887 -----
    // super_block_size/block_size = n_sub = 8 > 1, so this branch always taken.
    let mut scales_h_acc: u16 = 0;
    let mut scales_l_buf = [0u8; QK_K / 64]; // 4 bytes for 8 sub-blocks (2 sub-blocks per byte)

    let d = -max_scale / 32.0;
    let dh = f16::from_f32(d);
    let id_super = if d != 0.0 { 1.0 / d } else { 0.0 };

    for ib in 0..n_sub {
        // Quantize per-sub-block scale to 6-bit signed [-32, 31] — :4872-4873
        let mut l_signed = nearest_int(id_super * scales[ib]);
        if l_signed < -32 {
            l_signed = -32;
        } else if l_signed > 31 {
            l_signed = 31;
        }
        let dl = d * (l_signed as f32);
        let idl = if dl != 0.0 { 1.0 / dl } else { 0.0 };

        // Re-fill Lb using the QUANTIZED sub-block scale — :4876-4880.
        // UNCONDITIONAL — covers the all-zero case (idl=0 → best_index_int8(0)
        // returns the codebook index closest to 0, = 8 for KVALUES_IQ4NL).
        let xb_start = ib * block_size;
        let xb = &x[xb_start..xb_start + block_size];
        let lb = &mut l_buf[xb_start..xb_start + block_size];
        for j in 0..block_size {
            lb[j] = best_index_int8(values, idl * xb[j]) as u8;
        }

        // Pack the 6-bit scale: l = l_signed + 32 ∈ [0, 63] — :4881-4886.
        // Split into 4-bit l_l (low nibble of scales_l[ib/2]) and 2-bit l_h
        // (shifted into scales_h at 2*ib position).
        let l_unsigned: u8 = (l_signed + 32) as u8;
        let l_l = l_unsigned & 0xf;
        let l_h = l_unsigned >> 4; // 2 bits
        if ib % 2 == 0 {
            scales_l_buf[ib / 2] = l_l;
        } else {
            scales_l_buf[ib / 2] |= l_l << 4;
        }
        scales_h_acc |= (l_h as u16) << (2 * ib);
    }

    // Nibble-pack L into qs — :4898-4902.
    // for i in 0..n_sub:
    //   for j in 0..16:
    //     qs[16*i + j] = L[32*i + j] | (L[32*i + 16 + j] << 4);
    let mut qs = [0u8; QK_K / 2]; // 128
    for i in 0..n_sub {
        let base = i * SUB_BLOCK;
        for j in 0..16 {
            qs[16 * i + j] = l_buf[base + j] | (l_buf[base + 16 + j] << 4);
        }
    }

    // Emit block: [d:f16(2) | scales_h:u16(2) | scales_l(4) | qs(128)] = 136 bytes.
    out[0..2].copy_from_slice(&dh.to_le_bytes());
    out[2..4].copy_from_slice(&scales_h_acc.to_le_bytes());
    out[4..8].copy_from_slice(&scales_l_buf);
    out[8..].copy_from_slice(&qs);
}

/// Quantize an F32 buffer to IQ4_XS bytes.
///
/// `src.len()` must be a multiple of `n_per_row`, and `n_per_row` must
/// be a multiple of `QK_K = 256`. Both production paths invoke the
/// same `_impl` with `ntry=7` — the `quantize_iq4_xs` dispatcher at
/// `ggml-quants.c:4943` reached through `ggml_quantize_chunk`. The
/// only difference is whether the imatrix participates in
/// weighted scale selection (the `weight[j] = qw[j] * sqrt(...)`
/// branch above).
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
    if let Some(im) = imatrix {
        assert_eq!(
            im.len(),
            n_per_row,
            "imatrix len {} must equal n_per_row {} (per-row weights)",
            im.len(),
            n_per_row,
        );
    }

    // `quantize_iq4_xs` (`ggml-quants.c:4954`) always passes ntry=7, mirroring
    // its IQ4_NL sibling. This is the path taken by `ggml_quantize_chunk`
    // used by our fixture harness and by every real conversion call site.
    let ntry: i32 = 7;
    let nblock_per_row = n_per_row / QK_K;
    let nrows = src.len() / n_per_row;
    let row_bytes = nblock_per_row * BLOCK_BYTES;
    // ADR-036 Layer A: rows are independent; the iq4_xs per-block kernel
    // writes into the slice the caller passes — no shared output state
    // between blocks. Parallelize across rows; mirrors iq4_nl.rs.
    let mut out = vec![0u8; nrows * row_bytes];
    out.par_chunks_exact_mut(row_bytes)
        .enumerate()
        .for_each(|(row, row_dst)| {
            let row_src = &src[row * n_per_row..(row + 1) * n_per_row];
            for ibl in 0..nblock_per_row {
                let xb = &row_src[ibl * QK_K..(ibl + 1) * QK_K];
                let qw_block = imatrix.map(|im| &im[ibl * QK_K..(ibl + 1) * QK_K]);
                let blk_out = &mut row_dst[ibl * BLOCK_BYTES..(ibl + 1) * BLOCK_BYTES];
                quantize_block_iq4_xs(xb, blk_out, &KVALUES_IQ4NL, qw_block, ntry);
            }
        });

    out
}
