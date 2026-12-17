//! Depth control for single rows and prompt tiles. The ordered
//! vector primitive projects the controller weights without an intervening
//! BF16 rounding; only the learned RMS output rounds through BF16.
use super::*;
use crate::arch::entries::inkling2_loop::GLOBAL;
use rayon::prelude::*;

pub(super) const QKV_NORMS: [&str; 3] = [
    "q_input_norm.weight",
    "k_input_norm.weight",
    "v_input_norm.weight",
];
pub(super) const DOWN: [&str; 4] = [
    "loop_attn_down.weight",
    "loop_k_down.weight",
    "loop_v_down.weight",
    "loop_mlp_down.weight",
];
pub(super) const FORGET_GAIN: [&str; 8] = [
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

// Destination planes start at zero. Each token keeps the original RMS,
// query contraction, softmax and accumulation order.
fn mix_into<'a>(
    queries: &[f32],
    blocks: &[Vec<f32>],
    live: &[f32],
    out: impl IntoIterator<Item = &'a mut [f32]>,
) -> Result<()> {
    let width = live.len();
    let count = blocks.len() + 1;
    let mut values = Vec::with_capacity(width * count);
    for x in blocks.iter().map(Vec::as_slice).chain([live]) {
        ensure!(x.len() == width, "invalid depth stream");
        values.extend(normalized_values(x));
    }
    let scale = (width as f32).sqrt().recip();
    for (q, row) in queries.chunks_exact(width).zip(out) {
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
        for (score, v) in scores.into_iter().zip(values.chunks_exact(width)) {
            let coeff = score * inv;
            for (dst, &value) in row.iter_mut().zip(v) {
                *dst = coeff.mul_add(value, *dst);
            }
        }
    }
    Ok(())
}

fn mix(query: &MlxBuffer, blocks: &[Vec<f32>], live: &[f32]) -> Result<Vec<Vec<f32>>> {
    let queries = query.as_logical_slice::<f32>()?;
    let mut out: Vec<_> = (0..queries.len() / live.len())
        .map(|_| vec![0.; live.len()])
        .collect();
    mix_into(queries, blocks, live, out.iter_mut().map(Vec::as_mut_slice))?;
    Ok(out)
}

// Split only the destination rows. Hand workers disjoint slices, not
// Metal buffers, and never materialize a second token-major matrix.
fn mix_tile<'a, const N: usize>(
    queries: &[f32],
    count: usize,
    width: usize,
    source: impl Fn(usize) -> Result<(&'a [Vec<f32>], &'a [f32])> + Sync,
) -> Result<[Vec<f32>; N]> {
    ensure!(queries.len() == N * width, "invalid depth query width");
    let mut out = std::array::from_fn(|_| vec![0.; count * width]);
    let mut planes = out.each_mut().map(|v| v.chunks_exact_mut(width));
    let mut rows = (0..count).map(|i| (i, planes.each_mut().map(|p| p.next().unwrap())));
    let apply = |(i, dst)| {
        let (blocks, live) = source(i)?;
        mix_into(queries, blocks, live, dst)
    };
    // Scheduling dominates short single-query tails. Multi-query streams
    // do a serial K reduction per score and cross over much sooner.
    if count * N >= 48 {
        rows.par_bridge().try_for_each(apply)?;
    } else {
        rows.try_for_each(apply)?;
    }
    Ok(out)
}

fn blend(state: &mut [f32], gains: &[f32], x: &[f32], message: &[f32]) {
    for k in 0..state.len() {
        state[k] = (1. - state[k].tanh()) * x[k] + gains[k].tanh() * message[k];
    }
}

// Host blend is only used for a single split or traced row. Multirow
// messages stay on the device until the learned RMS has rounded to BF16.
fn normalized<const N: usize>(
    _o: &mut Ops<'_>,
    w: &Weights,
    xs: [&[f32]; N],
    gamma: [&str; N],
    messages: Option<&[Vec<f32>]>,
    start: usize,
) -> Result<[Vec<f32>; N]> {
    let width = w.width();
    let rows = xs[0].len() / width;
    let norm = |x: &[f32]| {
        if rows == 1 {
            return rms(x);
        }
        let mut y = Vec::with_capacity(x.len());
        for row in x.chunks_exact(width) {
            y.extend(normalized_values(row));
        }
        y
    };
    let mut values: [Vec<f32>; N] = std::array::from_fn(|_| Vec::new());
    if let Some(bank) = messages {
        let apply = |j: usize, state: &mut [f32], gains: &[f32]| {
            blend(state, gains, xs[j], &bank[start + j]);
            norm(state)
        };
        ensure!(rows == 1, "multirow messages require the prompt controller");
        for (j, x) in xs.iter().enumerate() {
            let i = start + j;
            let down = w.get(DOWN[i])?;
            let forget = w.get(FORGET_GAIN[2 * i])?;
            let gain = w.get(FORGET_GAIN[2 * i + 1])?;
            #[cfg(test)]
            if width == 32 {
                let pair: Vec<_> = normalized_values(x)
                    .chain(normalized_values(&bank[i]))
                    .collect();
                let mid = _o.linear(down, &pair, false)?;
                let mut state = _o.linear(forget, &mid, false)?;
                values[j] = apply(j, &mut state, &_o.linear(gain, &mid, false)?);
                continue;
            }
            let mut pair = [0.; 2 * WIDTH];
            for (dst, v) in pair
                .iter_mut()
                .zip(normalized_values(x).chain(normalized_values(&bank[i])))
            {
                *dst = v;
            }
            let mut state = [0.; WIDTH];
            let mut gains = [0.; WIDTH];
            state::controller_row(&pair, down, forget, gain, &mut state, &mut gains)?;
            values[j] = apply(j, &mut state, &gains);
        }
    } else {
        values = xs.map(norm);
    }
    for (stream, name) in values.iter_mut().zip(gamma) {
        let weights = w.get(name)?.as_logical_slice::<bf16>()?;
        for row in stream.chunks_exact_mut(width) {
            for (v, g) in row.iter_mut().zip(weights) {
                *v = bf(*v * g.to_f32());
            }
        }
    }
    Ok(values)
}

fn streams(
    w: &Weights,
    live: &[f32],
    blocks: &[Vec<f32>],
    bank: Option<&[Vec<f32>]>,
    trace: &mut Trace,
) -> Result<(Option<Vec<Vec<f32>>>, Option<Vec<Vec<f32>>>)> {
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
    Ok((depth, messages))
}

fn attention_inputs(
    o: &mut Ops<'_>,
    w: &Weights,
    live: &[f32],
    depth: Option<&[Vec<f32>]>,
    messages: Option<&[Vec<f32>]>,
) -> Result<Vec<Vec<f32>>> {
    let global = GLOBAL.contains(&(w.physical() as u32));
    let stream = |i: usize| depth.map_or(live, |rows| rows[if global { i } else { 0 }].as_slice());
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
            messages,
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
    Ok(inputs)
}

pub(super) fn prepare(
    o: &mut Ops<'_>,
    w: &Weights,
    live: &[f32],
    blocks: &[Vec<f32>],
    bank: Option<&[Vec<f32>]>,
    trace: &mut Trace,
) -> Result<(Vec<Vec<f32>>, Option<Vec<Vec<f32>>>)> {
    let (depth, messages) = streams(w, live, blocks, bank, trace)?;
    let inputs = attention_inputs(o, w, live, depth.as_deref(), messages.as_deref())?;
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

// Keep each stream's device storage for the lifetime of this prompt tile.
// All three attention streams share one fence; FFN reuses stream zero.
#[derive(Default)]
pub(super) struct Gates(Vec<Gate>);

pub(super) struct Gate {
    x: MlxBuffer,
    message: MlxBuffer,
    pair: MlxBuffer,
    mid: MlxBuffer,
    forget: MlxBuffer,
    gain: MlxBuffer,
    pub(super) result: MlxBuffer,
}

impl Gate {
    pub(super) fn check(&self) -> Result<()> {
        for buf in [
            &self.x,
            &self.message,
            &self.pair,
            &self.mid,
            &self.forget,
            &self.gain,
        ] {
            sequence::finite("prompt controller", buf.as_logical_slice()?)?;
        }
        ensure!(
            sequence::finite_bf16(self.result.as_logical_slice()?),
            "nonfinite prompt blend"
        );
        Ok(())
    }
}

impl Gates {
    fn encode<const N: usize>(
        &mut self,
        o: &Ops<'_>,
        w: &Weights,
        ctl: &state::ordered::gate::Controller,
        xs: [&[f32]; N],
        gamma: [&str; N],
        messages: &[Vec<f32>],
        start: usize,
    ) -> Result<mlx_native::CommandEncoder> {
        let d = o.device;
        let rows = xs[0].len() / WIDTH;
        let shape = [rows, WIDTH];
        let plane = || alloc(d, DType::F32, &shape);
        while self.0.len() < N {
            self.0.push(Gate {
                x: plane()?,
                message: plane()?,
                pair: alloc(d, DType::F32, &[rows, 2 * WIDTH])?,
                mid: alloc(d, DType::F32, &[rows, 64])?,
                forget: plane()?,
                gain: plane()?,
                result: alloc(d, DType::BF16, &shape)?,
            });
        }
        let mut e = d.command_encoder()?;
        let mut registry = o.registry.borrow_mut();
        for (j, gate) in self.0[..N].iter_mut().enumerate() {
            let i = start + j;
            gate.x.as_logical_mut_slice::<f32>()?.copy_from_slice(xs[j]);
            gate.message
                .as_logical_mut_slice::<f32>()?
                .copy_from_slice(&messages[i]);
            ctl.tile(
                &mut e,
                &mut registry,
                d,
                &gate.x,
                &gate.message,
                &gate.pair,
                &gate.mid,
                &gate.forget,
                &gate.gain,
                w.get(gamma[j])?,
                w.get(DOWN[i])?,
                w.get(FORGET_GAIN[2 * i])?,
                w.get(FORGET_GAIN[2 * i + 1])?,
                &gate.result,
            )?;
        }
        Ok(e)
    }
}

// Keep the producer and its buffers alive until the expert writer drains.
pub(super) enum Ffn<'a> {
    Host(Vec<f32>),
    Gated(&'a Gate, mlx_native::CommandEncoder),
}

// The writer drains the gate producer and the projections together.
pub(super) enum Streams<'a> {
    Host(Vec<Vec<f32>>),
    Gated(&'a [Gate; 3], mlx_native::CommandEncoder),
}

// Keep one token-major matrix per source stream. A local controller
// broadcasts the same depth plane to Q, K and V, not three copies.
pub(super) fn tile_attention<'a>(
    o: &mut Ops<'_>,
    gates: &'a mut Gates,
    ctl: &state::ordered::gate::Controller,
    w: &Weights,
    v: Visit,
    rows: &mut [Pending],
    trace: &mut Trace,
) -> Result<(Vec<f32>, Streams<'a>, Option<Vec<Vec<f32>>>)> {
    let width = w.width();
    let mut live = Vec::with_capacity(rows.len() * width);
    for p in rows.iter_mut() {
        p.enter(v)?;
        live.extend_from_slice(&p.live);
    }
    let depth = if v.physical == 0 {
        None
    } else {
        let queries = w.get("attn_depth_query")?.as_logical_slice::<f32>()?;
        let source = |i: usize| Ok((rows[i].blocks.as_slice(), rows[i].live.as_slice()));
        Some(if v.global {
            Vec::from(mix_tile::<3>(queries, rows.len(), width, source)?)
        } else {
            Vec::from(mix_tile::<1>(queries, rows.len(), width, source)?)
        })
    };
    let messages = if v.pass > 1 {
        let queries = w.get("message_query")?.as_logical_slice::<f32>()?;
        let bank = |i: usize| {
            rows[i]
                .bank
                .as_deref()
                .context("missing prompt message bank")
        };
        if trace.enabled() {
            for i in 0..rows.len() {
                trace.record("bank", &vecs(bank(i)?));
            }
        }
        Some(Vec::from(mix_tile::<4>(queries, rows.len(), width, |i| {
            let b = bank(i)?;
            ensure!(
                b.len() == 2,
                "expected the prior pass's later block and live stream"
            );
            Ok((&b[..1], b[1].as_slice()))
        })?))
    } else {
        None
    };
    if v.physical % 6 == 0 {
        for p in rows {
            p.blocks.push(std::mem::take(&mut p.live));
        }
    }
    let inputs = if let Some(messages) = &messages {
        let planes = depth.as_deref().context("missing prompt depth streams")?;
        let xs = std::array::from_fn(|j| planes[if v.global { j } else { 0 }].as_slice());
        let gamma = if v.global {
            QKV_NORMS
        } else {
            ["attn_norm.weight"; 3]
        };
        let cmd = gates.encode(o, w, ctl, xs, gamma, messages, 0)?;
        Streams::Gated(gates.0.first_chunk().unwrap(), cmd)
    } else {
        Streams::Host(attention_inputs(o, w, &live, depth.as_deref(), None)?)
    };
    Ok((live, inputs, messages))
}

pub(super) fn tile_ffn<'a>(
    o: &mut Ops<'_>,
    gates: &'a mut Gates,
    ctl: &state::ordered::gate::Controller,
    w: &Weights,
    residual: &[f32],
    rows: &[Pending],
    messages: Option<&[Vec<f32>]>,
) -> Result<Ffn<'a>> {
    let width = w.width();
    let query = w.get("ffn_depth_query")?.as_logical_slice::<f32>()?;
    let [x] = mix_tile::<1>(query, rows.len(), width, |i| {
        Ok((
            rows[i].blocks.as_slice(),
            &residual[i * width..(i + 1) * width],
        ))
    })?;
    if let Some(messages) = messages {
        let cmd = gates.encode(o, w, ctl, [&x], ["ffn_norm.weight"], messages, 3)?;
        Ok(Ffn::Gated(&gates.0[0], cmd))
    } else {
        let [out] = normalized(o, w, [&x], ["ffn_norm.weight"], None, 3)?;
        Ok(Ffn::Host(out))
    }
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
