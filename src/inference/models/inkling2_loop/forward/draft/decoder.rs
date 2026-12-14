use super::*;
use mlx_native::ops::ordered_math::{rotary_sin_cos, softmax_exp};

pub(super) struct Layer {
    pub dflare: Vec<f32>,
    pub input: Vec<f32>,
    pub post: Vec<f32>,
    pub gate: MlxBuffer,
    pub up: MlxBuffer,
    pub down: MlxBuffer,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub context_norm: Vec<f32>,
    pub q: MlxBuffer,
    pub k: MlxBuffer,
    pub v: MlxBuffer,
    pub context_k: MlxBuffer,
    pub context_v: MlxBuffer,
    pub out: MlxBuffer,
}

// All three histories publish with the target cursor; local rings have the
// same physical modulus but never share storage. The block is not a ring write.
pub(super) struct History {
    key: MlxBuffer,
    value: MlxBuffer,
    rows: usize,
}

impl History {
    pub fn new(d: &MlxDevice, rows: usize) -> Result<Self> {
        let plane = || alloc(d, DType::BF16, &[rows, KV]);
        Ok(Self {
            key: plane()?,
            value: plane()?,
            rows,
        })
    }

    pub fn destinations(&mut self, position: usize) -> Result<(&mut [bf16], &mut [bf16])> {
        let start = position % self.rows * KV;
        Ok((
            &mut self.key.as_mut_slice::<bf16>()?[start..start + KV],
            &mut self.value.as_mut_slice::<bf16>()?[start..start + KV],
        ))
    }
}

type Angles = [(f32, f32); DIM / 2];

pub(super) fn angles(position: usize) -> Angles {
    static FREQ: std::sync::LazyLock<[f32; DIM / 2]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|i| 1e6_f32.powf(-(i as f32) / (DIM / 2) as f32))
    });
    std::array::from_fn(|i| rotary_sin_cos(position as f32 * FREQ[i]))
}

fn rotate(row: &mut [f32], angles: &Angles) {
    for head in row.chunks_exact_mut(DIM) {
        let (a, b) = head.split_at_mut(DIM / 2);
        for ((x, y), &(sin, cos)) in a.iter_mut().zip(b).zip(angles) {
            (*x, *y) = (bf(*x * cos - *y * sin), bf(*y * cos + *x * sin));
        }
    }
}

pub(super) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sums = [0.; 4];
    for (i, v) in x.iter_mut().enumerate() {
        *v = softmax_exp(*v - max);
        sums[i % 4] += *v;
    }
    let inverse = ((sums[0] + sums[2]) + (sums[1] + sums[3])).recip();
    for v in x {
        *v *= inverse;
    }
}

fn narrow(x: &[f32]) -> Result<Vec<bf16>> {
    ensure!(x.iter().all(|v| v.is_finite()), "nonfinite DSpark KV");
    Ok(x.iter().map(|&v| bf16::from_f32(v)).collect())
}

// Two slices expose chronological committed history across a ring wrap.
// Concatenation with the eight new rows is logical only, even at 1M.
fn segments<'a>(plane: &'a [bf16], position: usize, block: &'a [bf16]) -> [&'a [bf16]; 3] {
    let rows = plane.len() / KV;
    let start = position.saturating_sub(rows) % rows * KV;
    let end = position.min(rows) * KV;
    [&plane[start..end], &plane[..start], block]
}

fn heads<'a>(planes: [&'a [bf16]; 3], h: usize) -> impl Iterator<Item = &'a [bf16]> {
    let start = h / (QUERY / KV) * DIM;
    planes
        .into_iter()
        .flat_map(|s| s.chunks_exact(KV))
        .map(move |row| &row[start..start + DIM])
}

fn attention(
    q: &[f32],
    cache: &History,
    position: usize,
    k: &[bf16],
    v: &[bf16],
    trace: &mut Trace,
) -> Result<Vec<f32>> {
    let keys = segments(cache.key.as_slice()?, position, k);
    let values = segments(cache.value.as_slice()?, position, v);
    if trace.enabled() {
        for (name, plane) in [("committed_k", keys), ("committed_v", values)] {
            let ordered: Vec<_> = plane[..2]
                .iter()
                .flat_map(|part| part.iter())
                .map(|x| x.to_f32())
                .collect();
            trace.record(name, &ordered);
        }
    }
    let scale = (DIM as f64).sqrt().recip() as f32;
    let mut output = vec![0.; BLOCK * QUERY];
    let mut scores = vec![0.; position.min(cache.rows) + BLOCK];
    // Unmasked inside the block. One complete F32 softmax, never a per-tile
    // or context-only softmax. No materialized repetitions of GQA heads.
    for (index, (query, out)) in q
        .chunks_exact(DIM)
        .zip(output.chunks_exact_mut(DIM))
        .enumerate()
    {
        let h = index % (QUERY / DIM);
        for (score, key) in scores.iter_mut().zip(heads(keys, h)) {
            *score = query
                .iter()
                .zip(key)
                .fold(0., |s, (&a, b)| a.mul_add(b.to_f32(), s))
                * scale;
        }
        softmax(&mut scores);
        for (&p, value) in scores.iter().zip(heads(values, h)) {
            for (sum, v) in out.iter_mut().zip(value) {
                *sum = p.mul_add(v.to_f32(), *sum);
            }
        }
        for x in out {
            *x = bf(*x);
        }
    }
    Ok(output)
}

impl Layer {
    pub fn project(
        &self,
        o: &Ops<'_>,
        x: &[f32],
        angles: &Angles,
    ) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let mut k = matrix(o, &self.context_k, x, true)?;
        normalize(&mut k, &self.context_norm);
        rotate(&mut k, angles);
        let v = matrix(o, &self.context_v, x, true)?;
        Ok((narrow(&k)?, narrow(&v)?))
    }

    pub fn decode(
        &self,
        o: &Ops<'_>,
        mut x: Vec<f32>,
        cache: &History,
        position: usize,
        trace: &mut Trace,
    ) -> Result<Vec<f32>> {
        // Norm sees the unrounded sum left by the previous layer; only the
        // residual branch rounds first. The post-attention sum behaves alike.
        let residual: Vec<_> = x.iter().map(|&v| bf(v)).collect();
        trace.record("residual", &residual);
        normalize(&mut x, &self.input);
        let mut q = matrix(o, &self.q, &x, true)?;
        let mut k = matrix(o, &self.k, &x, true)?;
        let v = matrix(o, &self.v, &x, true)?;
        normalize(&mut q, &self.q_norm);
        normalize(&mut k, &self.k_norm);
        for (i, (query, key)) in q
            .chunks_exact_mut(QUERY)
            .zip(k.chunks_exact_mut(KV))
            .enumerate()
        {
            let angles = angles(position + i);
            rotate(query, &angles);
            rotate(key, &angles);
        }
        trace.record("query", &q);
        trace.record("block_k", &k);
        let mixed = attention(&q, cache, position, &narrow(&k)?, &narrow(&v)?, trace)?;
        trace.record("attention", &mixed);
        let mut summed = matrix(o, &self.out, &mixed, true)?;
        for (v, r) in summed.iter_mut().zip(residual) {
            *v += r;
        }
        trace.record("pre_norm", &summed);
        x.copy_from_slice(&summed);
        normalize(&mut x, &self.post);
        trace.record("mlp_input", &x);
        let mut gate = matrix(o, &self.gate, &x, true)?;
        let up = matrix(o, &self.up, &x, true)?;
        for (g, u) in gate.iter_mut().zip(up) {
            *g = bf((*g / (1. + (-*g).exp())) * u);
        }
        let mut output = matrix(o, &self.down, &gate, true)?;
        for (v, s) in output.iter_mut().zip(summed) {
            *v += bf(s);
        }
        trace.record("output", &output);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_history_precedes_the_whole_unmasked_block() {
        let plane: Vec<_> = [3., 4., 2.]
            .into_iter()
            .flat_map(|v| [bf16::from_f32(v); KV])
            .collect();
        let block = vec![bf16::from_f32(5.); BLOCK * KV];
        let row = |p| {
            heads(segments(&plane, p, &block), 23)
                .map(|v| v[0].to_f32())
                .collect::<Vec<_>>()
        };
        assert_eq!(row(5), [2., 3., 4., 5., 5., 5., 5., 5., 5., 5., 5.]);
        assert_eq!(row(2), [3., 4., 5., 5., 5., 5., 5., 5., 5., 5.]);
    }
}
