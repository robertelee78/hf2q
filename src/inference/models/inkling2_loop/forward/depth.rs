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

// The rank-64 intermediate has two GPU readers and no host reader. Keep
// it in F32 and use the ordered projection's output barrier between dots.
fn controlled(
    o: &mut Ops<'_>,
    w: &Weights,
    i: usize,
    pair: &[f32],
    x: &[f32],
    message: &[f32],
) -> Result<Vec<f32>> {
    use mlx_native::ops::deepseek41_projection::dispatch_deepseek41_projection;
    let down = w.get(DOWN[i])?;
    let forget = w.get(FORGET_GAIN[2 * i])?;
    let gain = w.get(FORGET_GAIN[2 * i + 1])?;
    let apply = |state: &mut [f32], g: &[f32]| {
        for j in 0..x.len() {
            state[j] = (1. - state[j].tanh()) * x[j] + g[j].tanh() * message[j];
        }
        rms(state)
    };
    #[cfg(test)]
    if w.width() == 32 {
        let mid = o.linear(down, pair, false)?;
        let mut state = o.linear(forget, &mid, false)?;
        return Ok(apply(&mut state, &o.linear(gain, &mid, false)?));
    }
    let input = upload(o.device, DType::F32, &[1, pair.len()], pair)?;
    let mid = alloc(o.device, DType::F32, &[1, 64])?;
    let mut state = alloc(o.device, DType::F32, &[1, x.len()])?;
    let gains = alloc(o.device, DType::F32, &[1, x.len()])?;
    let mut cmd = o.device.command_encoder()?;
    let mut registry = o.registry.borrow_mut();
    for (src, weight, dst) in [
        (&input, down, &mid),
        (&mid, forget, &state),
        (&mid, gain, &gains),
    ] {
        dispatch_deepseek41_projection(&mut cmd, &mut registry, o.device, src, weight, dst)?;
    }
    cmd.commit_and_wait()?;
    Ok(apply(
        state.as_logical_mut_slice()?,
        gains.as_logical_slice()?,
    ))
}

fn normalized(
    o: &mut Ops<'_>,
    w: &Weights,
    x: &[f32],
    gamma: &str,
    messages: Option<&[Vec<f32>]>,
    i: usize,
) -> Result<Vec<f32>> {
    let mut values = if let Some(bank) = messages {
        let message = &bank[i];
        let mut pair = rms(x);
        pair.extend(rms(message));
        controlled(o, w, i, &pair, x, message)?
    } else {
        rms(x)
    };
    for (v, g) in values
        .iter_mut()
        .zip(w.get(gamma)?.as_logical_slice::<bf16>()?)
    {
        *v = bf(*v * g.to_f32());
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
    let streams = if global || messages.is_some() { 3 } else { 1 };
    let mut inputs = Vec::with_capacity(streams);
    for (i, &norm) in QKV_NORMS.iter().take(streams).enumerate() {
        let gamma = if global { norm } else { "attn_norm.weight" };
        let x = depth
            .as_ref()
            .map_or(live, |rows| &rows[if global { i } else { 0 }]);
        inputs.push(normalized(o, w, x, gamma, messages.as_deref(), i)?);
    }
    if trace.enabled() {
        if let Some(rows) = &depth {
            trace.record("depth", &vecs(rows));
        } else {
            trace.record("depth", live);
        }
        if let Some(rows) = &messages {
            trace.record("messages", &vecs(rows));
        }
        if streams == 1 {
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
    let out = normalized(o, w, &x[0], "ffn_norm.weight", messages, 3)?;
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
    normalized(o, w, &x[0], "output_norm.weight", None, 0)
}
