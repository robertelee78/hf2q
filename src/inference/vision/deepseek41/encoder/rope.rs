//! The pinned ARM oracle uses SLEEF u35 vector sin/cos, not scalar libm.
//! A one-ULP difference before a cancellation in RoPE changes BF16 routing.
//! Adapted from SLEEF 5a1d179d xsinf/xcosf, Copyright Naoki Shibata and
//! contributors 2010 - 2024, Boost Software License 1.0 (see NOTICE).
use super::{DType, MlxBuffer, MlxDevice, Result, ROPE_THETA};

// All positions are nonnegative. Even the widest admitted grid has < 3064
// columns, so only the short and medium reductions can occur here.
fn component(angle: f32, short: bool, cosine: bool) -> f32 {
    let shift = if cosine { 0.5 } else { 0.0 };
    let n = (angle * std::f32::consts::FRAC_1_PI - shift).round_ties_even();
    let q = -(n + shift);
    let d = if short {
        let d = q.mul_add(3.141_479_5, angle);
        let d = q.mul_add(0.000_113_159_42, d);
        q.mul_add(1.984_187_3e-9, d)
    } else {
        let d = q.mul_add(3.140_625, angle);
        let d = q.mul_add(0.000_967_025_76, d);
        let d = q.mul_add(6.277_114e-7, d);
        q.mul_add(1.215_420_1e-10, d)
    };
    let d = if (n as i32 & 1 == 0) == cosine { -d } else { d };
    let s = d * d;
    let p = 2.608_316e-6_f32.mul_add(s, -0.000_198_106_91);
    let p = p.mul_add(s, 0.008_333_079).mul_add(s, -0.166_666_6);
    d + s * (p * d)
}

/// Both axes and all heads/layers share a single position table.
pub(super) fn table(device: &MlxDevice, positions: usize) -> Result<MlxBuffer> {
    let inv: [f32; 16] = std::array::from_fn(|i| 1. / ROPE_THETA.powf(i as f32 / 16.));
    let mut data = device.alloc_buffer(positions * 32 * 4, DType::F32, vec![positions, 16, 2])?;
    for (pos, row) in data
        .as_logical_mut_slice::<f32>()?
        .chunks_exact_mut(32)
        .enumerate()
    {
        for (i, pair) in row.chunks_exact_mut(2).enumerate() {
            // One range choice per NEON vector. Its first frequency is largest.
            let short = pos as f32 * inv[i & !3] < 125.;
            let angle = pos as f32 * inv[i];
            pair[0] = component(angle, short, true);
            pair[1] = component(angle, short, false);
        }
    }
    Ok(data)
}

/// The served encoder forms each phase in double precision and stores
/// the interleaved cosine/sine pair in F32 for both axes.
pub(super) fn served_table(device: &MlxDevice, positions: usize) -> Result<MlxBuffer> {
    let inv: [f64; 16] = std::array::from_fn(|i| f64::from(ROPE_THETA).powf(-(i as f64) / 16.));
    let mut data = device.alloc_buffer(positions * 32 * 4, DType::F32, vec![positions, 16, 2])?;
    for (pos, row) in data
        .as_logical_mut_slice::<f32>()?
        .chunks_exact_mut(32)
        .enumerate()
    {
        for (pair, freq) in row.chunks_exact_mut(2).zip(&inv) {
            let (sin, cos) = (pos as f64 * freq).sin_cos();
            pair[0] = cos as f32;
            pair[1] = sin as f32;
        }
    }
    Ok(data)
}
