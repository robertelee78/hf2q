//! Serial depth control. The few residual rows stay in F32. The ordered
//! vector primitive projects the controller weights without an intervening
//! BF16 rounding; only the learned RMS output rounds through BF16.
use super::*;
use crate::arch::entries::inkling2_loop::GLOBAL;

const QKV_NORMS: [&str; 3] = [
    "q_input_norm.weight",
    "k_input_norm.weight",
    "v_input_norm.weight",
];
const DOWN: [&str; 4] = [
    "loop_attn_down.weight",
    "loop_k_down.weight",
    "loop_v_down.weight",
    "loop_mlp_down.weight",
];
const FORGET_GAIN: [&str; 8] = [
    "loop_attn_forget.weight",
    "loop_attn_gain.weight",
    "loop_k_forget.weight",
    "loop_k_gain.weight",
    "loop_v_forget.weight",
    "loop_v_gain.weight",
    "loop_mlp_forget.weight",
    "loop_mlp_gain.weight",
];

// Single-query depth has only a handful of scores, with both inputs
// and all consumers on the host. Preserve the ordered GEMV reduction:
// 64 strided FMA chains, halves down to four, then a left fold.
fn depth_score(q: &[f32], row: &[f32]) -> f32 {
    #[cfg(test)]
    if q.len() == 32 {
        return short_dot(q, row);
    }
    let mut lanes = [0f32; 64];
    for (xs, ys) in q.chunks(64).zip(row.chunks(64)) {
        for ((acc, &x), &y) in lanes.iter_mut().zip(xs).zip(ys) {
            *acc = x.mul_add(y, *acc);
        }
    }
    for half in [32, 16, 8, 4] {
        for i in 0..half {
            lanes[i] += lanes[i + half];
        }
    }
    lanes[0] + lanes[1] + lanes[2] + lanes[3]
}

fn mix(query: &MlxBuffer, blocks: &[Vec<f32>], live: &[f32]) -> Result<Vec<Vec<f32>>> {
    let width = live.len();
    let count = blocks.len() + 1;
    let mut values = Vec::with_capacity(width * count);
    for x in blocks.iter().map(Vec::as_slice).chain([live]) {
        ensure!(x.len() == width, "invalid depth stream");
        values.extend(rms(x));
    }
    let queries = query.as_logical_slice::<f32>()?;
    let scale = (width as f32).sqrt().recip();
    let mut out = Vec::with_capacity(queries.len() / width);
    for q in queries.chunks_exact(width) {
        let mut scores: Vec<_> = values
            .chunks_exact(width)
            .map(|v| {
                if queries.len() == width {
                    depth_score(q, v)
                } else {
                    // Multiple queries contract in increasing K order.
                    q.iter().zip(v).fold(0., |s, (&x, &y)| x.mul_add(y, s))
                }
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max) * scale;
        for s in &mut scores {
            *s = (*s * scale - max).exp();
        }
        let inv = scores.iter().sum::<f32>().recip();
        let mut row = vec![0.; width];
        for (score, v) in scores.into_iter().zip(values.chunks_exact(width)) {
            let coeff = score * inv;
            for (dst, &value) in row.iter_mut().zip(v) {
                *dst = coeff.mul_add(value, *dst);
            }
        }
        out.push(row);
    }
    Ok(out)
}

// The three attention controllers use independent weights and the same
// message bank. Submit them together; the FFN controller runs later, after
// attention. Keep each rank-64 intermediate in F32 for both GPU readers.
fn normalized<const N: usize>(
    o: &mut Ops<'_>,
    w: &Weights,
    xs: [&[f32]; N],
    gamma: [&str; N],
    messages: Option<&[Vec<f32>]>,
    start: usize,
) -> Result<[Vec<f32>; N]> {
    use mlx_native::ops::deepseek41_projection::dispatch_deepseek41_projection;
    let mut values = xs.map(rms);
    if let Some(bank) = messages {
        let apply = |j: usize, state: &mut [f32], gains: &[f32]| {
            let x = xs[j];
            let message = &bank[start + j];
            for k in 0..x.len() {
                state[k] = (1. - state[k].tanh()) * x[k] + gains[k].tanh() * message[k];
            }
            rms(state)
        };
        let mut work = Vec::with_capacity(N);
        let mut cmd = None;
        for (j, pair) in values.iter_mut().enumerate() {
            let i = start + j;
            pair.extend(rms(&bank[i]));
            let down = w.get(DOWN[i])?;
            let forget = w.get(FORGET_GAIN[2 * i])?;
            let gain = w.get(FORGET_GAIN[2 * i + 1])?;
            #[cfg(test)]
            if w.width() == 32 {
                let mid = o.linear(down, pair, false)?;
                let mut state = o.linear(forget, &mid, false)?;
                *pair = apply(j, &mut state, &o.linear(gain, &mid, false)?);
                continue;
            }
            let input = upload(o.device, DType::F32, &[1, pair.len()], pair)?;
            let mid = alloc(o.device, DType::F32, &[1, 64])?;
            let state = alloc(o.device, DType::F32, &[1, w.width()])?;
            let gains = alloc(o.device, DType::F32, &[1, w.width()])?;
            let encoder = match &mut cmd {
                Some(e) => e,
                None => cmd.insert(o.device.command_encoder()?),
            };
            let mut registry = o.registry.borrow_mut();
            for (src, weight, dst) in [
                (&input, down, &mid),
                (&mid, forget, &state),
                (&mid, gain, &gains),
            ] {
                dispatch_deepseek41_projection(encoder, &mut registry, o.device, src, weight, dst)?;
            }
            work.push((input, mid, state, gains));
        }
        if let Some(mut cmd) = cmd {
            cmd.commit_and_wait()?;
            for (j, (_, _, mut state, gains)) in work.into_iter().enumerate() {
                values[j] = apply(j, state.as_logical_mut_slice()?, gains.as_logical_slice()?);
            }
        }
    }
    for (row, norm) in values.iter_mut().zip(gamma) {
        for (v, g) in row.iter_mut().zip(w.get(norm)?.as_logical_slice::<bf16>()?) {
            *v = bf(*v * g.to_f32());
        }
    }
    Ok(values)
}

pub(super) fn prepare(
    o: &mut Ops<'_>,
    w: &Weights,
    live: &[f32],
    blocks: &[Vec<f32>],
    bank: Option<&[Vec<f32>]>,
    trace: &mut Trace,
) -> Result<(Vec<Vec<f32>>, Option<Vec<Vec<f32>>>)> {
    let global = GLOBAL.contains(&(w.physical() as u32));
    let depth = if w.physical() == 0 {
        None
    } else {
        Some(mix(w.get("attn_depth_query")?, blocks, live)?)
    };
    let messages = if let Some(bank) = bank {
        ensure!(
            bank.len() == 2,
            "expected the prior pass's later block and live stream"
        );
        if trace.enabled() {
            trace.record("bank", &vecs(bank));
        }
        Some(mix(w.get("message_query")?, &bank[..1], &bank[1])?)
    } else {
        None
    };
    let stream = |i: usize| {
        depth
            .as_ref()
            .map_or(live, |rows| rows[if global { i } else { 0 }].as_slice())
    };
    let inputs = if global || messages.is_some() {
        let gamma = if global {
            QKV_NORMS
        } else {
            ["attn_norm.weight"; 3]
        };
        Vec::from(normalized(
            o,
            w,
            std::array::from_fn(stream),
            gamma,
            messages.as_deref(),
            0,
        )?)
    } else {
        Vec::from(normalized(
            o,
            w,
            [stream(0)],
            ["attn_norm.weight"],
            None,
            0,
        )?)
    };
    if trace.enabled() {
        if let Some(rows) = &depth {
            trace.record("depth", &vecs(rows));
        } else {
            trace.record("depth", live);
        }
        if let Some(rows) = &messages {
            trace.record("messages", &vecs(rows));
        }
        if inputs.len() == 1 {
            trace.record("attention_inputs", &inputs[0].repeat(3));
        } else {
            trace.record("attention_inputs", &vecs(&inputs));
        }
    }
    Ok((inputs, messages))
}

pub(super) fn ffn(
    o: &mut Ops<'_>,
    w: &Weights,
    residual: &[f32],
    blocks: &[Vec<f32>],
    messages: Option<&[Vec<f32>]>,
    trace: &mut Trace,
) -> Result<Vec<f32>> {
    let x = mix(w.get("ffn_depth_query")?, blocks, residual)?;
    let [out] = normalized(o, w, [&x[0]], ["ffn_norm.weight"], messages, 3)?;
    trace.record("mlp_input", &out);
    Ok(out)
}

pub(super) fn terminal(
    o: &mut Ops<'_>,
    w: &Weights,
    live: &[f32],
    blocks: &[Vec<f32>],
) -> Result<Vec<f32>> {
    let x = mix(w.get("output_depth_query")?, blocks, live)?;
    let [out] = normalized(o, w, [&x[0]], ["output_norm.weight"], None, 0)?;
    Ok(out)
}
