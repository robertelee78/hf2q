//! Qwen4 sparse and shared experts (T:647–743).

use super::*;

// Rank the full F32 softmax, not logits: distinct logits can tie after softmax.
// Both pinned profiles have norm_topk_prob=true (B2 reference.config).
pub(super) fn route(
    dtype: DType,
    logits: Vec<f32>,
    rows: usize,
    k: usize,
) -> Result<(Vec<i64>, Vec<f32>)> {
    route_on(dtype, logits, rows, k, None)
}

pub(super) fn route_on(
    dtype: DType,
    mut logits: Vec<f32>,
    rows: usize,
    k: usize,
    workers: Option<&rayon::ThreadPool>,
) -> Result<(Vec<i64>, Vec<f32>)> {
    let n = logits.len() / rows;
    let mut experts = vec![0; rows * k];
    let mut weights = vec![-1.0; rows * k];
    let skip = rows > 1 && measure::variant(measure::PREFILL_ROUTE);
    let one = |((row, ids), top): ((&mut [f32], &mut [i64]), &mut [f32])| {
        if skip {
            rank::<true>(dtype, row, ids, top)
        } else {
            rank::<false>(dtype, row, ids, top)
        }
    };
    if let Some(pool) = workers {
        use rayon::prelude::*;
        // Only rows may be reordered. Each row retains the exact F32 mass
        // and tie order, and writes its own contiguous eight slots.
        pool.install(|| {
            logits
                .par_chunks_exact_mut(n)
                .zip(experts.par_chunks_exact_mut(k))
                .zip(weights.par_chunks_exact_mut(k))
                .with_min_len(4)
                .try_for_each(one)
        })?;
    } else {
        logits
            .chunks_exact_mut(n)
            .zip(experts.chunks_exact_mut(k))
            .zip(weights.chunks_exact_mut(k))
            .try_for_each(one)?;
    }
    Ok((experts, weights))
}

pub(super) fn rank<const SKIP: bool>(
    dtype: DType,
    row: &mut [f32],
    ids: &mut [i64],
    top: &mut [f32],
) -> Result<()> {
    let k = top.len();
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut mass = 0.0;
    for x in &mut *row {
        *x = (*x - max).exp();
        mass += *x;
    }
    ensure!(mass.is_finite(), "non-finite Qwen4 router softmax");
    let inv = mass.recip();
    for (id, &x) in row.iter().enumerate() {
        let p = x * inv;
        if SKIP && p <= top[k - 1] {
            continue;
        }
        // Insert after equal scores: lower IDs arrived first. Empty
        // slots rank below even an underflowed zero probability.
        let rank = top.partition_point(|&w| w >= p);
        if rank < k {
            top.copy_within(rank..k - 1, rank + 1);
            ids.copy_within(rank..k - 1, rank + 1);
            top[rank] = p;
            ids[rank] = id as i64;
        }
    }
    let selected = top.iter().sum::<f32>();
    for p in top {
        *p = round(dtype, *p / selected);
    }
    Ok(())
}

fn swiglu(dtype: DType, gate: f32, up: f32) -> f32 {
    let silu = round(dtype, gate / (1.0 + (-gate).exp()));
    round(dtype, silu * up)
}

fn routed<S>(
    b: &mut Block<'_, S>,
    x: &[f32],
    experts: &[i64],
    weights: &[f32],
    k: usize,
) -> Result<Vec<f32>> {
    if b.dtype == DType::BF16 && b.h == 2048 && x.len() > b.h {
        return single::routed(b, x, experts, weights);
    }
    // T visits experts in ascending ID, then torch.where on [rank, token].
    // Keep that order for both the batched projections and rounded index_add_.
    let mut slots: Vec<_> = (0..experts.len()).collect();
    slots.sort_unstable_by_key(|&s| (experts[s], s % k, s / k));
    let mut out = vec![0.0; x.len()];
    let mut gathered = Vec::new();
    let offset = |slot: usize| slot / k * b.h;
    for group in slots.chunk_by(|&a, &c| experts[a] == experts[c]) {
        let expert = experts[group[0]] as usize;
        let input = if let &[slot] = group {
            let start = offset(slot);
            &x[start..start + b.h]
        } else {
            gathered.clear();
            gathered.reserve(group.len() * b.h);
            for &slot in group {
                let start = offset(slot);
                gathered.extend_from_slice(&x[start..start + b.h]);
            }
            &gathered
        };
        let mut packed = b.expert("ffn_gate_up_exps.weight", expert, input)?;
        // Each packed row is [gate | up]. Compact its product in place.
        let width = packed.len() / (2 * group.len());
        for row in 0..group.len() {
            for col in 0..width {
                let i = 2 * row * width + col;
                packed[row * width + col] = swiglu(b.dtype, packed[i], packed[i + width]);
            }
        }
        let down = b.expert("ffn_down_exps.weight", expert, &packed[..packed.len() / 2])?;
        for (&slot, y) in group.iter().zip(down.chunks_exact(b.h)) {
            let start = offset(slot);
            for (dst, &value) in out[start..start + b.h].iter_mut().zip(y) {
                let weighted = round(b.dtype, value * weights[slot]);
                *dst = round(b.dtype, *dst + weighted);
            }
        }
    }
    Ok(out)
}

pub(super) fn apply<S>(b: &mut Block<'_, S>, x: &[f32]) -> Result<Vec<f32>> {
    if b.h == 2048 && b.dtype == DType::BF16 && x.len() > b.h && measure::enabled(measure::SHARED) {
        return single::shared_rows(b, x);
    }
    let shared = {
        let mut gate = b.linear("ffn_gate_shexp.weight", x)?;
        let up = b.linear("ffn_up_shexp.weight", x)?;
        for (g, u) in gate.iter_mut().zip(up) {
            *g = swiglu(b.dtype, *g, u);
        }
        b.linear("ffn_down_shexp.weight", &gate)?
    };
    let logits = b.linear("ffn_gate_inp.weight", x)?;
    b.capture("router", &logits);
    let k = if b.h == 16 { 2 } else { 8 };
    let (experts, weights) = route(b.dtype, logits, x.len() / b.h, k)?;
    b.capture("weights", &weights);
    b.integers("experts", &experts);
    super::measure::mark("routed", b.layer);
    let mut out = routed(b, x, &experts, &weights, k)?;
    super::measure::mark("shared_gate", b.layer);
    let gates = b.linear("ffn_gate_inp_shexp.weight", x)?;
    for ((dst, row), gate) in out
        .chunks_exact_mut(b.h)
        .zip(shared.chunks_exact(b.h))
        .zip(gates)
    {
        let scale = round(b.dtype, sigmoid(gate));
        for (y, &s) in dst.iter_mut().zip(row) {
            *y = round(b.dtype, *y + round(b.dtype, scale * s));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ragged_router_keeps_token_order_and_f32_ties() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build()?;
        let mut data = vec![0.; 249 * 256];
        for (i, row) in data.chunks_exact_mut(256).enumerate() {
            for j in 0..7 {
                row[(i + j) % 256] = 2.;
            }
            row[(i + 128) % 256] = [0., 1e-9, 1e-5][i % 3];
        }
        let serial = route(DType::BF16, data.clone(), 249, 8)?;
        assert_eq!(
            route_on(DType::BF16, data.clone(), 249, 8, Some(&pool))?,
            serial
        );
        *data.last_mut().unwrap() = f32::NAN;
        assert!(route_on(DType::BF16, data, 249, 8, Some(&pool)).is_err());
        Ok(())
    }

    #[test]
    fn router_breaks_only_exact_probability_ties_by_id() -> Result<()> {
        // Seven joint leaders. The last column ties at the cutoff, then
        // differs only in logits, then wins in F32 but not BF16 probability.
        let mut logits = vec![0.0; 3 * 256];
        for (row, delta) in logits.chunks_exact_mut(256).zip([0.0, 1e-9, 1e-5]) {
            row[..7].fill(2.0);
            row[255] = bf16::from_f32(delta).to_f32();
        }
        for row in logits.chunks_exact(256) {
            let reference = route(DType::BF16, row.to_vec(), 1, 8)?;
            let mut values = [0.0; 256];
            values.copy_from_slice(row);
            let mut ids = [0; 8];
            let mut weights = [-1.0; 8];
            rank::<true>(DType::BF16, &mut values, &mut ids, &mut weights)?;
            assert_eq!(ids.as_slice(), reference.0);
            assert_eq!(weights.as_slice(), reference.1);
        }
        let (ids, weights) = route(DType::BF16, logits, 3, 8)?;
        for (row, cutoff) in ids.chunks_exact(8).zip([7, 7, 255]) {
            assert_eq!(row, [0, 1, 2, 3, 4, 5, 6, cutoff]);
        }
        let tail = (-2.0_f32).exp();
        let leader = bf16::from_f32(1.0 / (7.0 + tail)).to_f32();
        let last = bf16::from_f32(tail / (7.0 + tail)).to_f32();
        assert_eq!(&weights[..7], &[leader; 7]);
        assert_eq!(weights[7], last);
        Ok(())
    }
}
