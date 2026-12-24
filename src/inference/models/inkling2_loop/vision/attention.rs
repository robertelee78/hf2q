use anyhow::Result;
use mlx_native::ops::ordered_math::{rotary_sin_cos, softmax_exp};
use mlx_native::MlxBuffer;

use super::image::position;
use super::math::{bf, Compute, Trace};
use super::Dimensions;

pub(super) struct Rotary {
    angles: Vec<(f32, f32)>,
    dims: Dimensions,
}

impl Rotary {
    pub fn new(grid: [usize; 3], dims: Dimensions, trace: &mut Trace<'_>) -> Result<Self> {
        let [_, height, width] = grid;
        let count = 1 + 4 * height * width;
        let quarter = dims.width / dims.heads / 4;
        let freq: Vec<_> = (0..quarter)
            .map(|j| 10000f32.powf(j as f32 / quarter as f32).recip())
            .collect();
        let mut angles = Vec::with_capacity(count * 2 * quarter);
        let mut tape = trace.enabled().then(|| Vec::with_capacity(count * 2));
        for i in 0..count {
            let [y, x] = position(i, width);
            if let Some(coords) = &mut tape {
                coords.extend([y as i64, x as i64]);
            }
            // Width rotates the first half. Unlike NeoX, pairs are adjacent.
            for axis in [x, y] {
                angles.extend(freq.iter().map(|f| rotary_sin_cos(axis as f32 * f)));
            }
        }
        if let Some(coords) = tape {
            trace.i64("position", &[count, 2], &coords)?;
        }
        Ok(Self { angles, dims })
    }

    /// The sine and cosine for each pair of values in a head, row by row.
    pub fn pairs(&self) -> Vec<f32> {
        self.angles.iter().flat_map(|&(s, c)| [s, c]).collect()
    }

    pub fn rotate(&self, input: &mut [f32]) {
        let d = self.dims.width / self.dims.heads;
        for (row, angles) in input
            .chunks_exact_mut(self.dims.width)
            .zip(self.angles.chunks_exact(d / 2))
        {
            for head in row.chunks_exact_mut(d) {
                for (pair, &(s, c)) in head.chunks_exact_mut(2).zip(angles) {
                    let (a, b) = (pair[0], pair[1]);
                    pair[0] = bf(a * c - b * s);
                    pair[1] = bf(b * c + a * s);
                }
            }
        }
    }
}

pub(super) fn normalize(scores: &mut [f32], rows: usize, scale: f32) {
    let (active, pad) = scores.split_at_mut(rows);
    pad.fill(0.);
    let mut max = f32::NEG_INFINITY;
    for v in active.iter_mut() {
        *v = bf(bf(*v) * scale);
        max = max.max(*v);
    }
    let mut sum = [0.; 4];
    for (i, v) in active.iter_mut().enumerate() {
        *v = softmax_exp(*v - max);
        sum[i % 4] += *v;
    }
    let inverse = ((sum[0] + sum[2]) + (sum[1] + sum[3])).recip();
    for v in active {
        *v = bf(*v * inverse);
    }
}

// Split only between complete query rows. The maximum, four accumulator
// chains and final BF16 rounding must stay in their original lane order.
fn normalize_rows(scores: &mut [f32], stride: usize, rows: usize, scale: f32) {
    use rayon::prelude::*;
    let grain = (16 * 1024usize).div_ceil(stride) * stride;
    let run = |block: &mut [f32]| {
        for row in block.chunks_exact_mut(stride) {
            normalize(row, rows, scale);
        }
    };
    if scores.len() <= grain {
        run(scores);
    } else {
        scores.par_chunks_mut(grain).for_each(run);
    }
}

/// One complete image, including its own class. Only queries are tiled;
/// each softmax sees all and only the keys of this image.
pub(super) fn attend(
    ctx: &mut Compute,
    dims: Dimensions,
    q: MlxBuffer,
    k: MlxBuffer,
    v: MlxBuffer,
) -> Result<MlxBuffer> {
    let rows = q.shape()[0];
    let heads = dims.heads;
    let w = dims.width;
    let d = w / heads;
    let stride = d.next_multiple_of(32);
    let n = rows.next_multiple_of(32);
    let mut keys = ctx.alloc(heads * n, stride)?;
    let mut values_t = ctx.alloc(w, n)?;
    let ks = keys.as_mut_slice::<f32>()?;
    let vs = values_t.as_mut_slice::<f32>()?;
    for (idx, (key, value)) in k
        .as_slice::<f32>()?
        .chunks_exact(d)
        .zip(v.as_slice::<f32>()?.chunks_exact(d))
        .enumerate()
    {
        let (row, head) = (idx / heads, idx % heads);
        let start = (head * n + row) * stride;
        ks[start..start + d].copy_from_slice(key);
        for (j, &x) in value.iter().enumerate() {
            vs[(head * d + j) * n + row] = x;
        }
    }
    drop((k, v));
    let scale = (d as f64).sqrt().recip() as f32;
    let mut mix = ctx.alloc(rows, w)?;
    let dst = mix.as_mut_slice::<f32>()?;
    let src = q.as_slice::<f32>()?;
    let tile = dims.query_tile(rows);
    for start in (0..rows).step_by(tile) {
        let m = tile.min(rows - start);
        let mut queries = ctx.alloc(heads * m, stride)?;
        for (i, head) in queries
            .as_mut_slice::<f32>()?
            .chunks_exact_mut(stride)
            .enumerate()
        {
            let offset = (start + i % m) * w + (i / m) * d;
            head[..d].copy_from_slice(&src[offset..offset + d]);
        }
        let mut scores = ctx.product(&queries, &keys, heads, false)?;
        drop(queries);
        normalize_rows(scores.as_mut_slice::<f32>()?, n, rows, scale);
        let weighted = ctx.product(&scores, &values_t, heads, false)?;
        for (i, head) in weighted.as_slice::<f32>()?.chunks_exact(d).enumerate() {
            let offset = (start + i % m) * w + (i / m) * d;
            for (out, &x) in dst[offset..offset + d].iter_mut().zip(head) {
                *out = bf(x);
            }
        }
    }
    Ok(mix)
}

#[test]
fn ragged_score_grains_keep_head_boundaries_and_exclude_padding() {
    for (rows, count) in [(5usize, 16), (513, 69), (16385, 3)] {
        let stride = rows.next_multiple_of(32);
        let mut scores = vec![f32::NAN; count * stride];
        for (i, row) in scores.chunks_exact_mut(stride).enumerate() {
            for (j, x) in row[..rows].iter_mut().enumerate() {
                *x = ((i * 513 + j) % 503) as f32 - 250.;
            }
        }
        let mut expected = scores.clone();
        for row in expected.chunks_exact_mut(stride) {
            normalize(row, rows, 0.125);
        }
        normalize_rows(&mut scores, stride, rows, 0.125);
        assert_eq!(
            scores
                .iter()
                .zip(&expected)
                .position(|(a, b)| a.to_bits() != b.to_bits()),
            None
        );
    }
}
