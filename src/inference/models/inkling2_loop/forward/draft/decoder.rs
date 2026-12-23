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
    // B2 CPU: (1e6 ** (-torch.arange(64).float() / 64)).view(torch.int32).
    // Scalar powf differs by one ULP in four lanes before position scaling.
    const FREQ_BITS: [u32; DIM / 2] = [
        0x3f80_0000,
        0x3f4e_4bac,
        0x3f26_3de0,
        0x3f05_f6ee,
        0x3ed7_e89b,
        0x3ead_fcff,
        0x3e8c_3504,
        0x3e61_f836,
        0x3e36_1887,
        0x3e12_bd91,
        0x3dec_7fd5,
        0x3dbe_94c6,
        0x3d99_940e,
        0x3d77_8512,
        0x3d47_763f,
        0x3d20_bc1d,
        0x3d01_86e2,
        0x3cd0_c1a8,
        0x3ca8_398b,
        0x3c87_9008,
        0x3c5a_7bf1,
        0x3c30_1052,
        0x3c0d_e12d,
        0x3be4_aa46,
        0x3bb8_449c,
        0x3b94_7dae,
        0x3b6f_520d,
        0x3b40_dac5,
        0x3b1b_690c,
        0x3afa_78f1,
        0x3ac9_d75c,
        0x3aa2_a6f6,
        0x3a83_126f,
        0x3a53_3f27,
        0x3a2a_3b44,
        0x3a09_2e02,
        0x39dd_1726,
        0x39b2_29fb,
        0x398f_9272,
        0x3967_6491,
        0x393a_7753,
        0x3916_4323,
        0x38f2_2ce3,
        0x38c3_27b5,
        0x389d_43a4,
        0x387d_75d5,
        0x384c_3fbd,
        0x3824_97ab,
        0x3804_a2b3,
        0x37d5_c442,
        0x37ac_431d,
        0x378a_d0ed,
        0x375f_ba4f,
        0x3734_4a0e,
        0x3711_48e2,
        0x36ea_2731,
        0x36bc_b0c0,
        0x3698_0e02,
        0x3675_1070,
        0x3645_7bab,
        0x361f_23e4,
        0x3600_3dec,
        0x35ce_af79,
        0x35a6_8e4c,
    ];
    std::array::from_fn(|i| rotary_sin_cos(position as f32 * f32::from_bits(FREQ_BITS[i])))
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
    // For [8, 128] @ [128, n], B2's arm64 CPU matmul splits the dot
    // only for complete eight-column tiles when n <= 24. The tail and
    // wider matrices accumulate in increasing channel order.
    let paired = if scores.len() <= 24 {
        scores.len() / 8 * 8
    } else {
        0
    };
    // Unmasked inside the block. One complete F32 softmax, never a per-tile
    // or context-only softmax. No materialized repetitions of GQA heads.
    for (index, (query, out)) in q
        .chunks_exact(DIM)
        .zip(output.chunks_exact_mut(DIM))
        .enumerate()
    {
        let h = index % (QUERY / DIM);
        let mut key_heads = heads(keys, h);
        for (score, key) in scores[..paired].iter_mut().zip(&mut key_heads) {
            // Merge the odd channels into the running even sum every 64
            // channels. Only the odd accumulator resets at that boundary.
            let mut even = 0.;
            for start in [0, DIM / 2] {
                let mut odd = 0.;
                for i in (start..start + DIM / 2).step_by(2) {
                    even = query[i].mul_add(key[i].to_f32(), even);
                    odd = query[i + 1].mul_add(key[i + 1].to_f32(), odd);
                }
                even += odd;
            }
            *score = even * scale;
        }
        for (score, key) in scores[paired..].iter_mut().zip(key_heads) {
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
