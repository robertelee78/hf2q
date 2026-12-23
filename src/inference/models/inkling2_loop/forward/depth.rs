//! Depth control for single rows and prompt tiles. The ordered
//! vector primitive projects the controller weights without an intervening
//! BF16 rounding; only the learned RMS output rounds through BF16.
use super::*;
use crate::arch::entries::inkling2_loop::GLOBAL;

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
    let mut values: [Vec<f32>; N] = std::array::from_fn(|_| Vec::new());
    if let Some(bank) = messages {
        let apply = |j: usize, state: &mut [f32], gains: &[f32]| {
            blend(state, gains, xs[j], &bank[start + j]);
            rms(state)
        };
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
        values = xs.map(rms);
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

// Query-major planes keep every token of a stream contiguous for the
// learned gates. Only the active prefix belongs to this half-visit.
struct Mix {
    values: MlxBuffer,
    stats: MlxBuffer,
    rows: usize,
    used: usize,
    pairs: usize,
    wide: bool,
}

impl Mix {
    fn new(d: &MlxDevice, rows: usize, queries: usize, sources: usize, wide: bool) -> Result<Self> {
        Ok(Self {
            values: alloc(d, DType::F32, &[queries * rows, WIDTH])?,
            stats: alloc(d, DType::F32, &[queries * rows, 2 * sources])?,
            rows,
            used: 0,
            pairs: 0,
            wide,
        })
    }
    fn plane(&self, i: usize) -> Result<MlxBuffer> {
        let n = self.rows * WIDTH;
        Ok(self
            .values
            .slice_view((4 * i * n) as u64, n)
            .with_shape(vec![self.rows, WIDTH])?)
    }
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        ctl: &state::ordered::gate::Controller,
        sources: &[&MlxBuffer],
        query: &MlxBuffer,
    ) -> Result<()> {
        self.used = query.element_count() / WIDTH * self.rows;
        self.pairs = self.used * sources.len();
        let stats = self
            .stats
            .slice_view(0, self.pairs * 2)
            .with_shape(vec![self.used, 2 * sources.len()])?;
        let dest = self
            .values
            .slice_view(0, self.used * WIDTH)
            .with_shape(vec![self.used, WIDTH])?;
        if self.wide {
            wide::mix(e, r, d, sources, query, &stats, &dest)
        } else {
            Ok(ctl.chain_mix(e, r, d, sources, query, &stats, &dest)?)
        }
    }
    fn check_stats(&self) -> Result<()> {
        for pair in self.stats.as_logical_slice::<f32>()?[..2 * self.pairs].chunks_exact(2) {
            ensure!(
                pair[0] > 0. && pair[0].is_finite() && pair[1].is_finite(),
                "invalid prompt depth statistics"
            );
        }
        Ok(())
    }
    fn check(&self) -> Result<()> {
        self.check_stats()?;
        sequence::finite(
            "prompt mix",
            &self.values.as_logical_slice::<f32>()?[..self.used * WIDTH],
        )
    }
}

// Exactly the mixes emitted by this half-visit. A previous pass can leave
// arbitrary data in every other plane.
#[derive(Clone, Copy)]
pub(super) struct Mixes<'a> {
    depth: Option<&'a Mix>,
    messages: Option<&'a Mix>,
}

impl Mixes<'_> {
    #[cfg(test)]
    pub(super) fn nonfinite_values(self, follow: &Follow) -> Result<bool> {
        for mix in [Some(&follow.mix), self.depth, self.messages]
            .into_iter()
            .flatten()
        {
            if mix.values.as_logical_slice::<f32>()?[..mix.used * WIDTH]
                .iter()
                .any(|v| !v.is_finite())
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(super) fn check(self, values_checked: bool) -> Result<()> {
        for mix in [self.depth, self.messages].into_iter().flatten() {
            if values_checked {
                mix.check_stats()?;
            } else {
                mix.check()?;
            }
        }
        Ok(())
    }

    pub(super) fn encode_check(
        self,
        batch: state::Batch,
        e: &mut mlx_native::CommandEncoder,
        o: &mut Ops<'_>,
        follow: &Follow,
    ) -> Result<()> {
        batch.dispatch_prompt_check(
            e,
            &mut o.registry.borrow_mut(),
            o.device,
            &follow.residual,
            &follow.mix.values,
            self.depth.map(|x| (&x.values, x.used / x.rows)),
            self.messages.map(|x| &x.values),
            o.scratch.status()?,
        )?;
        Ok(())
    }
}

pub(super) struct Gates {
    depth: Mix,
    messages: Mix,
    paths: [Gate; 3],
}

pub(super) struct Gate {
    pair: MlxBuffer,
    mid: MlxBuffer,
    forget: MlxBuffer,
    gain: MlxBuffer,
    pub(super) result: MlxBuffer,
    gated: bool,
    // Set by the wide kernels themselves, which need no separate scan.
    status: Option<MlxBuffer>,
}
impl Gate {
    fn new(d: &MlxDevice, rows: usize, wide: bool) -> Result<Gate> {
        Ok(Gate {
            pair: wide::padded(d, DType::F32, &[rows, 2 * WIDTH])?,
            mid: wide::padded(d, DType::F32, &[rows, 64])?,
            forget: alloc(d, DType::F32, &[rows, WIDTH])?,
            gain: alloc(d, DType::F32, &[rows, WIDTH])?,
            result: alloc(d, DType::BF16, &[rows, WIDTH])?,
            gated: false,
            status: wide.then(|| alloc(d, DType::U32, &[1])).transpose()?,
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        ctl: &state::ordered::gate::Controller,
        w: &Weights,
        x: &MlxBuffer,
        gamma: &MlxBuffer,
        i: usize,
        msg: Option<&MlxBuffer>,
    ) -> Result<()> {
        self.gated = msg.is_some();
        if let Some(status) = &mut self.status {
            status.as_mut_slice::<u32>()?[0] = 0;
            let Some(message) = msg else {
                return wide::norm(e, r, d, x, gamma, &self.result, status);
            };
            let gate = wide::Gate {
                pair: &self.pair,
                mid: &self.mid,
                forget: &self.forget,
                gain: &self.gain,
                weights: [
                    w.get(DOWN[i])?,
                    w.get(FORGET_GAIN[2 * i])?,
                    w.get(FORGET_GAIN[2 * i + 1])?,
                ],
            };
            return wide::gate(e, r, d, x, message, &gate, gamma, &self.result, status);
        }
        if let Some(message) = msg {
            ctl.tile(
                e,
                r,
                d,
                x,
                message,
                &self.pair,
                &self.mid,
                &self.forget,
                &self.gain,
                gamma,
                w.get(DOWN[i])?,
                w.get(FORGET_GAIN[2 * i])?,
                w.get(FORGET_GAIN[2 * i + 1])?,
                &self.result,
            )?;
        } else {
            ctl.chain_norm(e, r, d, x, gamma, &self.result)?;
        }

        Ok(())
    }

    // A separate GPU scan loses to the vectorized host check on short tiles.
    // The existing half-visit fence also drains this check on longer prompts.
    pub(super) fn device_check(&self) -> bool {
        self.gated && self.status.is_none() && self.result.shape()[0] >= 60
    }
    pub(super) fn encode_check(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        status: &MlxBuffer,
    ) -> Result<()> {
        state::ordered::gate::dispatch_gate_check(
            e,
            r,
            d,
            &self.pair,
            &self.mid,
            &self.forget,
            &self.gain,
            &self.result,
            status,
        )?;
        Ok(())
    }
    pub(super) fn check(&self) -> Result<()> {
        if let Some(status) = &self.status {
            if status.as_slice::<u32>()?[0] == 0 {
                return Ok(());
            }
        }
        if self.gated {
            for buf in [&self.pair, &self.mid, &self.forget, &self.gain] {
                sequence::finite("prompt controller", buf.as_logical_slice()?)?;
            }
        }
        ensure!(
            sequence::finite_bf16(self.result.as_logical_slice()?),
            "nonfinite prompt blend"
        );
        ensure!(
            self.status.is_none(),
            "Inkling gate validation disagrees with host"
        );
        Ok(())
    }
}

// The writer drains the depth producer and its consumers together.
pub(super) enum Ffn<'a> {
    Host(Vec<f32>),
    Gated(&'a Gate, mlx_native::CommandEncoder),
}
pub(super) enum Streams<'a> {
    Host(Vec<Vec<f32>>),
    Gated(&'a [Gate], mlx_native::CommandEncoder),
}

// The FFN can consume the fourth message before the attention fence.
// Keep both mixes and all checked gate intermediates distinct until then.
pub(super) struct Follow {
    mix: Mix,
    pub(super) gate: Gate,
    pub(super) residual: MlxBuffer,
}
impl Follow {
    pub(super) fn new(d: &MlxDevice, n: usize, wide: bool) -> Result<Self> {
        Ok(Self {
            mix: Mix::new(d, n, 1, 5, wide)?,
            gate: Gate::new(d, n, wide)?,
            residual: alloc(d, DType::F32, &[n, WIDTH])?,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &mut self,
        e: &mut mlx_native::CommandEncoder,
        o: &Ops<'_>,
        ctl: &state::ordered::gate::Controller,
        w: &Weights,
        blocks: &[MlxBuffer],
        live: &MlxBuffer,
        message: Option<&MlxBuffer>,
    ) -> Result<&MlxBuffer> {
        let d = o.device;
        let r = &mut *o.registry.borrow_mut();
        let mut planes = [&self.residual; 5];
        for (dst, src) in planes.iter_mut().zip(blocks) {
            *dst = src;
        }
        // At a boundary the incoming live plane is also the next saved
        // block. Bind it directly; every lane still owns its host copy.
        let mut n = blocks.len();
        if w.physical() % 6 == 0 {
            planes[n] = live;
            n += 1;
        }
        self.mix
            .encode(e, r, d, ctl, &planes[..=n], w.get("ffn_depth_query")?)?;
        self.gate.encode(
            e,
            r,
            d,
            ctl,
            w,
            &self.mix.plane(0)?,
            w.get("ffn_norm.weight")?,
            3,
            message,
        )?;
        Ok(&self.gate.result)
    }
    pub(super) fn check(&self) -> Result<()> {
        self.check_mix()?;
        self.gate.check()
    }
    pub(super) fn check_stats(&self) -> Result<()> {
        self.mix.check_stats()
    }
    pub(super) fn check_mix(&self) -> Result<()> {
        self.mix.check()
    }
}

impl Gates {
    pub(super) fn ffn_message(&self) -> Result<MlxBuffer> {
        self.messages.plane(3)
    }

    pub(super) fn new(d: &MlxDevice, rows: usize, wide: bool) -> Result<Self> {
        let gate = || Gate::new(d, rows, wide);
        Ok(Self {
            depth: Mix::new(d, rows, 3, 5, wide)?,
            messages: Mix::new(d, rows, 4, 2, wide)?,
            paths: [gate()?, gate()?, gate()?],
        })
    }

    // A joint wave may yield to a different cohort or a serial continuation.
    // Detach this row's messages before the shared scratch can be reused.
    pub(super) fn lane_messages(&self, row: usize) -> Result<Vec<Vec<f32>>> {
        let values = self.messages.values.as_logical_slice::<f32>()?;
        Ok(values[..self.messages.used * WIDTH]
            .chunks_exact(self.messages.rows * WIDTH)
            .map(|plane| plane[row * WIDTH..(row + 1) * WIDTH].to_vec())
            .collect())
    }

    // The FFN can resume with a different packed width or lane order.
    pub(super) fn restore_ffn(&mut self, row: usize, message: &[f32]) -> Result<()> {
        ensure!(message.len() == WIDTH, "invalid joint FFN message");
        let offset = (3 * self.messages.rows + row) * WIDTH;
        self.messages.values.as_logical_mut_slice::<f32>()?[offset..offset + WIDTH]
            .copy_from_slice(message);
        Ok(())
    }

    // Message four is consumed by FFN, potentially after a scheduler yield.
    // Do not reuse its plane when overwriting the attention depth mix.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &mut self,
        o: &Ops<'_>,
        ctl: &state::ordered::gate::Controller,
        w: &Weights,
        v: Visit,
        blocks: &[MlxBuffer],
        live: &MlxBuffer,
        bank: &[MlxBuffer],
        ffn: bool,
    ) -> Result<(&[Gate], mlx_native::CommandEncoder, Mixes<'_>)> {
        let d = o.device;
        let mut e = d.command_encoder()?;
        let r = &mut *o.registry.borrow_mut();
        let gated = v.pass > 1;
        if !ffn && gated {
            let [a, b] = bank else {
                anyhow::bail!("missing prompt message bank")
            };
            self.messages
                .encode(&mut e, r, d, ctl, &[a, b], w.get("message_query")?)?;
        }
        if !blocks.is_empty() {
            let mut planes = [live; 5];
            for (dst, src) in planes.iter_mut().zip(blocks) {
                *dst = src;
            }
            let q = if ffn {
                "ffn_depth_query"
            } else {
                "attn_depth_query"
            };
            self.depth
                .encode(&mut e, r, d, ctl, &planes[..=blocks.len()], w.get(q)?)?;
        }
        let count = if !ffn && (gated || v.global) { 3 } else { 1 };
        let paths = &mut self.paths[..count];
        for (j, path) in paths.iter_mut().enumerate() {
            let mixed;
            let x = if blocks.is_empty() {
                live
            } else {
                mixed = self.depth.plane(if !ffn && v.global { j } else { 0 })?;
                &mixed
            };
            let gamma = w.get(if ffn {
                "ffn_norm.weight"
            } else if v.global {
                QKV_NORMS[j]
            } else {
                "attn_norm.weight"
            })?;
            let i = if ffn { 3 } else { j };
            let message = gated.then(|| self.messages.plane(i)).transpose()?;
            path.encode(&mut e, r, d, ctl, w, x, gamma, i, message.as_ref())?;
        }
        let mixes = Mixes {
            depth: (!blocks.is_empty()).then_some(&self.depth),
            messages: (!ffn && gated).then_some(&self.messages),
        };
        Ok((paths, e, mixes))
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
