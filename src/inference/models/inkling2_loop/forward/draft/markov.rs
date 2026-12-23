use super::*;
use rayon::prelude::*;

pub(super) struct Head {
    pub dflare: Vec<f32>,
    lookup: MlxBuffer,
    fixed: MlxBuffer,
    recurrent: MlxBuffer,
    offset: Vec<f32>,
    pub folded: MlxBuffer,
    pub bias: MlxBuffer,
}

// F64 is preparation, not a widened runtime vocabulary head. Work on at
// most 256 output rows in parallel, reusing each projection row for eight
// independent reductions. Each sum runs in increasing hidden-coordinate order.
fn fold(
    head: &[bf16],
    projection: &[bf16],
    bias: &[bf16],
    weights: &mut [bf16],
    offsets: &mut [bf16],
) {
    let projection: Vec<_> = projection.iter().map(|v| v.to_f64()).collect();
    for ((input, output), out_bias) in head
        .chunks(256 * WIDTH)
        .zip(weights.chunks_mut(256 * RANK))
        .zip(offsets.chunks_mut(256))
    {
        input
            .par_chunks(8 * WIDTH)
            .zip(output.par_chunks_mut(8 * RANK))
            .zip(out_bias.par_chunks_mut(8))
            .for_each(|((rows, dst), dst_bias)| {
                let mut sums = [[0.0_f64; RANK]; 8];
                let mut b = [0.0_f64; 8];
                for (j, p) in projection.chunks_exact(RANK).enumerate() {
                    for i in 0..dst_bias.len() {
                        let a = rows[i * WIDTH + j].to_f64();
                        b[i] += a * bias[j].to_f64();
                        for (acc, &value) in sums[i].iter_mut().zip(p) {
                            *acc += a * value;
                        }
                    }
                }
                for (i, row) in dst.chunks_exact_mut(RANK).enumerate() {
                    // Direct F64 -> BF16 is not this checkpoint's fold.
                    dst_bias[i] = bf16::from_f32(b[i] as f32);
                    for (v, &value) in row.iter_mut().zip(&sums[i]) {
                        *v = bf16::from_f32(value as f32);
                    }
                }
            });
    }
}

// One transient ordered projection tile aliases neither the persistent
// BF16 head nor the folded correction. Never select or softcap a padded row.
fn base_logits(o: &Ops<'_>, head: &MlxBuffer, hidden: &[f32]) -> Result<[Vec<f32>; STEPS]> {
    let mut base = std::array::from_fn(|_| Vec::with_capacity(VOCAB));
    let mut tile = alloc(o.device, DType::F32, &[HEAD_TILE, WIDTH])?;
    for rows in head.as_slice::<bf16>()?[..VOCAB * WIDTH].chunks(HEAD_TILE * WIDTH) {
        let n = rows.len() / WIDTH;
        weights::widen(rows, &mut tile.as_mut_slice::<f32>()?[..rows.len()]);
        let view = tile.slice_view(0, rows.len()).with_shape(vec![n, WIDTH])?;
        let part = matrix(o, &view, hidden, true)?;
        for (dst, row) in base.iter_mut().zip(part.chunks_exact(n)) {
            dst.extend_from_slice(row);
        }
    }
    Ok(base)
}

fn recurrence(raw: &[f32], state: &mut [f32; RANK], latent: &mut [f32; RANK]) {
    for i in 0..RANK {
        let gate = bf(1. / (1. + (-bf(raw[i])).exp()));
        let candidate = bf(bf(raw[RANK + i]).tanh());
        state[i] = bf(bf(gate * state[i]) + bf(bf(1. - gate) * candidate));
        latent[i] = bf(bf(raw[2 * RANK + i]).tanh());
    }
}

fn correct(base: &mut [f32], correction: &mut [f32], bias: &[bf16]) -> Result<u32> {
    let mut best = 0;
    for (i, (delta, offset)) in correction.iter_mut().zip(bias).enumerate() {
        *delta = bf(*delta + offset.to_f32());
        let x = bf(base[i] + *delta);
        ensure!(x.is_finite(), "nonfinite DSpark logit");
        base[i] = bf((x / 30.).tanh() * 30.);
        if base[i] > base[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

impl Head {
    pub fn load(w: &mut weights::Loader<'_>, head: &MlxBuffer) -> Result<Self> {
        let d = w.device;
        let projection = w.take("mtp.markov_head.hidden_out.weight", &[WIDTH, RANK])?;
        let offset = w.take("mtp.markov_head.hidden_out.bias", &[WIDTH])?;
        let mut folded = alloc(d, DType::BF16, &[VOCAB, RANK])?;
        let mut bias = alloc(d, DType::BF16, &[VOCAB])?;
        fold(
            &head.as_slice::<bf16>()?[..VOCAB * WIDTH],
            projection.as_slice()?,
            offset.as_slice()?,
            folded.as_mut_slice()?,
            bias.as_mut_slice()?,
        );
        let proj = w.take(
            "mtp.markov_head.rnn_proj.weight",
            &[3 * RANK, 2 * (RANK + WIDTH)],
        )?;
        let mut recurrent = alloc(d, DType::BF16, &[3 * RANK, 2 * RANK])?;
        let mut fixed = alloc(d, DType::F32, &[3 * RANK, 2 * WIDTH])?;
        for ((src, r), f) in proj
            .as_slice::<bf16>()?
            .chunks_exact(2 * (RANK + WIDTH))
            .zip(recurrent.as_mut_slice::<bf16>()?.chunks_exact_mut(2 * RANK))
            .zip(fixed.as_mut_slice::<f32>()?.chunks_exact_mut(2 * WIDTH))
        {
            let (dynamic, context) = src.split_at(2 * RANK);
            r.copy_from_slice(dynamic);
            weights::widen(context, f);
        }
        Ok(Self {
            dflare: w.vector("mtp.markov_head.dflare_norm.weight", WIDTH)?,
            lookup: w.take("mtp.markov_head.markov_w1.weight", &[PADDED, RANK])?,
            fixed,
            recurrent,
            offset: w.vector("mtp.markov_head.rnn_proj.bias", 3 * RANK)?,
            folded,
            bias,
        })
    }

    pub fn predict(
        &self,
        o: &mut Ops<'_>,
        head: &MlxBuffer,
        hidden: &[f32],
        feature: &[f32],
        anchor: u32,
        trace: &mut Trace,
    ) -> Result<([u32; STEPS], [Vec<f32>; STEPS])> {
        let mut pairs = Vec::with_capacity(STEPS * 2 * WIDTH);
        for row in hidden.chunks_exact(WIDTH) {
            pairs.extend_from_slice(row);
            pairs.extend_from_slice(feature);
        }
        let mut context = matrix(o, &self.fixed, &pairs, false)?;
        for row in context.chunks_exact_mut(3 * RANK) {
            for (x, b) in row.iter_mut().zip(&self.offset) {
                *x += b;
            }
        }
        if trace.enabled() {
            trace.path = "draft/markov".into();
            trace.record("context", &context);
        }
        let mut logits = base_logits(o, head, hidden)?;
        let mut tokens = [0; STEPS];
        let mut previous = anchor as usize;
        let mut state = [0.; RANK];
        let mut latent = [0.; RANK];
        let mut input = [0.; 2 * RANK];
        let lookup = self.lookup.as_slice::<bf16>()?;
        for (i, fixed) in context.chunks_exact(3 * RANK).enumerate() {
            input[..RANK].copy_from_slice(&state);
            let start = previous * RANK;
            weights::widen(&lookup[start..start + RANK], &mut input[RANK..]);
            let mut raw = o.linear(&self.recurrent, &input, false)?;
            for (v, add) in raw.iter_mut().zip(fixed) {
                *v += add;
            }
            ensure!(
                raw.iter().all(|x| x.is_finite()),
                "nonfinite DSpark recurrence"
            );
            recurrence(&raw, &mut state, &mut latent);
            let mut correction = o.linear(&self.folded, &latent, false)?;
            if trace.enabled() {
                trace.path = format!("draft/markov/step{i}");
                trace.record("base", &logits[i]);
                trace.record("raw", &raw);
                trace.record("state", &state);
                trace.record("latent", &latent);
            }
            tokens[i] = correct(&mut logits[i], &mut correction, self.bias.as_slice()?)?;
            previous = tokens[i] as usize;
            trace.record("correction", &correction);
            trace.record("logits", &logits[i]);
            trace.ints("proposal", &[tokens[i] as i64]);
        }
        Ok((tokens, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folding_preserves_f32_midpoint_before_bfloat_rounding() {
        let mut input = [bf16::ZERO; WIDTH];
        input[..3].fill(bf16::ONE);
        let mut bias = [bf16::ZERO; WIDTH];
        let mut p = vec![bf16::ZERO; WIDTH * RANK];
        // Just above a BF16 midpoint, but below half of one F32 ulp.
        for (i, v) in [1., 1. / 256., 2_f32.powi(-26)].into_iter().enumerate() {
            bias[i] = bf16::from_f32(v);
            p[i * RANK] = bias[i];
        }
        let mut weight = [bf16::ZERO; RANK];
        let mut offset = [bf16::ZERO];
        fold(&input, &p, &bias, &mut weight, &mut offset);
        assert_eq!((weight[0], offset[0]), (bf16::ONE, bf16::ONE));
    }

    #[test]
    fn late_cap_selects_first_rounded_maximum() -> Result<()> {
        let mut base = [30., 29., 32.];
        let mut correction = [10., 11., 0.];
        assert_eq!(correct(&mut base, &mut correction, &[bf16::ZERO; 3])?, 0);
        assert_eq!(base[0], bf((40_f32 / 30.).tanh() * 30.));
        assert_eq!(base[0], base[1]);
        Ok(())
    }
}
