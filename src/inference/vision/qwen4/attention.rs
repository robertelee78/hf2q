//! Axial RoPE and unmasked attention over *one temporal pair* at a time.
//! Split queries only. Every softmax sees the full frame; no quadratic arena.

use anyhow::Result;
use mlx_native::ops::ordered_math::{rotary_sin_cos, softmax_exp};
use mlx_native::ops::ordered_mm::Reduction;
use mlx_native::MlxBuffer;

use super::dense::Compute;
use super::{Arithmetic, Grid};

pub(super) struct Positions {
    angles: Vec<(f32, f32)>,
    head: usize,
}

impl Positions {
    pub fn new(grid: Grid, head: usize) -> Self {
        let quarter = head / 4;
        let freq: Vec<_> = (0..quarter)
            .map(|j| 10000_f32.powf(j as f32 / quarter as f32).recip())
            .collect();
        let mut angles = Vec::with_capacity(grid.height * grid.width * head / 2);
        for i in 0..grid.height * grid.width {
            for axis in grid.coords(i) {
                angles.extend(freq.iter().map(|f| rotary_sin_cos(axis as f32 * f)));
            }
        }
        Self { angles, head }
    }

    fn rotate(&self, row: usize, src: &[f32], dst: &mut [f32], mode: Arithmetic) {
        let d = self.head / 2;
        for (j, &(sin, cos)) in self.angles[row * d..(row + 1) * d].iter().enumerate() {
            dst[j] = mode.cast(src[j] * cos - src[d + j] * sin);
            dst[d + j] = mode.cast(src[d + j] * cos + src[j] * sin);
        }
        dst[self.head..].fill(0.);
    }
}

fn softmax(row: &mut [f32], count: usize, scale: f32, mode: Arithmetic) {
    let (active, padding) = row.split_at_mut(count);
    padding.fill(0.);
    let mut peak = f32::NEG_INFINITY;
    for score in active.iter_mut() {
        // Eager attention materializes the dot product before scaling, then
        // explicitly widens to F32 for softmax and casts probabilities back.
        *score = mode.cast(mode.cast(*score) * scale);
        peak = peak.max(*score);
    }
    let mut lanes = [0.0; 4];
    for (i, score) in active.iter_mut().enumerate() {
        *score = softmax_exp(*score - peak);
        lanes[i % 4] += *score;
    }
    let inv = ((lanes[0] + lanes[2]) + (lanes[1] + lanes[3])).recip();
    for score in active {
        *score = mode.cast(*score * inv);
    }
}

pub(super) fn attend(
    ctx: &mut Compute,
    fused: &MlxBuffer,
    positions: &Positions,
    heads: usize,
    cancelled: &dyn Fn() -> bool,
) -> Result<MlxBuffer> {
    let d = positions.head;
    let hidden = heads * d;
    let qkv = fused.as_slice::<f32>()?;
    let rows = qkv.len() / (3 * hidden);
    let n = rows.max(32);
    let k = d.max(32);
    let scale = (d as f64).sqrt().recip() as f32;
    let mut keys = ctx.alloc(heads * n, k)?;
    let mut values_t = ctx.alloc(hidden, n)?;
    let ks = keys.as_mut_slice::<f32>()?;
    let vs = values_t.as_mut_slice::<f32>()?;
    for h in 0..heads {
        for i in 0..rows {
            let base = i * 3 * hidden + h * d + hidden;
            let target = (h * n + i) * k;
            positions.rotate(
                i,
                &qkv[base..base + d],
                &mut ks[target..target + k],
                ctx.mode,
            );
            for j in 0..d {
                vs[(h * d + j) * n + i] = qkv[base + hidden + j];
            }
        }
        if n > rows {
            ks[(h * n + rows) * k..(h + 1) * n * k].fill(0.);
            for j in 0..d {
                let start = (h * d + j) * n;
                vs[start + rows..start + n].fill(0.);
            }
        }
    }
    let mut result = ctx.alloc(rows, hidden)?;
    let dst = result.as_mut_slice::<f32>()?;
    let tile = (64 * 1024 * 1024 / (heads * n * 4)).min(rows);
    for start in (0..rows).step_by(tile) {
        anyhow::ensure!(!cancelled(), super::Cancelled);
        let m = (rows - start).min(tile);
        let mut queries = ctx.alloc(heads * m, k)?;
        for (idx, query) in queries
            .as_mut_slice::<f32>()?
            .chunks_exact_mut(k)
            .enumerate()
        {
            let row = start + idx % m;
            let base = row * 3 * hidden + (idx / m) * d;
            positions.rotate(row, &qkv[base..base + d], query, ctx.mode);
        }
        let mut scores = ctx.product(
            &queries,
            &keys,
            [heads, m, n, k],
            Reduction::ThirtyTwo,
            cancelled,
        )?;
        for row in scores.as_mut_slice::<f32>()?.chunks_exact_mut(n) {
            softmax(row, rows, scale, ctx.mode);
        }
        let weighted = ctx.product(
            &scores,
            &values_t,
            [heads, m, d, n],
            Reduction::Four,
            cancelled,
        )?;
        for (idx, head) in weighted.as_slice::<f32>()?.chunks_exact(d).enumerate() {
            let base = (start + idx % m) * hidden + (idx / m) * d;
            for (x, y) in head.iter().zip(&mut dst[base..base + d]) {
                *y = ctx.mode.cast(*x);
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axial_neox_rotates_across_halves_not_neighbors() {
        let pos = Positions::new(
            Grid {
                temporal: 1,
                height: 2,
                width: 4,
            },
            8,
        );
        let mut out = [0.; 8];
        pos.rotate(
            1,
            &[1., 2., 3., 4., 5., 6., 7., 8.],
            &mut out,
            Arithmetic::F32,
        );
        assert_eq!([out[0], out[1], out[4], out[5]], [1., 2., 5., 6.]);
        assert!((out[2] - (3. * 1_f32.cos() - 7. * 1_f32.sin())).abs() < 1e-6);
        assert!((out[7] - (8. * 0.01_f32.cos() + 4. * 0.01_f32.sin())).abs() < 1e-6);
    }

    #[test]
    fn tile_padding_never_becomes_context() {
        let mut row = [-1000., -1000., 1e6, 1e6];
        softmax(&mut row, 2, 1., Arithmetic::Bf16);
        assert_eq!(row, [0.5, 0.5, 0., 0.]);
    }
}
