//! Single-row BF16 path. Each independent history has its own scratch in a
//! command, including its own deferred routing witness and state generation.
use super::*;
use mlx_native::DType::{BF16, F32, I32};
use mlx_native::MlxBuffer as B;
use mlx_native::{
    ops::grouped_delta::{
        self as gd,
        single::{FeedForward, Kernels},
    },
    CommandEncoder,
};

struct Mixer {
    mixed: B,
    inject: B,
    output: B,
}

impl Mixer {
    fn new(d: &MlxDevice) -> Result<Self> {
        Ok(Self {
            mixed: empty(d, BF16, &[1, 2048])?,
            inject: empty(d, BF16, &[1, 4])?,
            output: empty(d, BF16, &[1, 8192])?,
        })
    }

    fn write(&self, b: &mut Block<'_>, enc: &mut CommandEncoder, x: &B, branch: &B) -> Result<()> {
        enc.memory_barrier();
        gd::dispatch_residual_write(
            enc,
            b.registry,
            b.device,
            gd::Rows::full(1),
            x,
            &self.inject,
            branch,
            &self.output,
        )?;
        Ok(())
    }
}

struct Delta {
    input: B,
    z: B,
    alpha: B,
    logits: B,
    history: B,
    next: B,
    initial: B,
    state: B,
    qkv: B,
    decay: B,
    beta: B,
    core: B,
    gated: B,
}

impl Delta {
    fn new(d: &MlxDevice) -> Result<Self> {
        let row = |n| empty(d, BF16, &[1, n]);
        Ok(Self {
            input: row(8192)?,
            z: row(4096)?,
            alpha: row(32)?,
            logits: row(32)?,
            history: empty(d, BF16, &[8192, 4])?,
            next: empty(d, BF16, &[8192, 4])?,
            initial: empty(d, F32, &[32, 128, 128])?,
            state: empty(d, F32, &[32, 128, 128])?,
            qkv: row(8192)?,
            decay: empty(d, F32, &[1, 32])?,
            beta: empty(d, F32, &[1, 32])?,
            core: empty(d, BF16, &[1, 32, 128])?,
            gated: row(4096)?,
        })
    }

    fn encode(
        &mut self,
        b: &mut Block<'_>,
        enc: &mut CommandEncoder,
        k: &Kernels,
        x: &B,
        out: &B,
    ) -> Result<()> {
        let dev = b.device;
        let w = b.weights;
        let rows = gd::Rows::full(1);
        for (key, dst) in [
            ("attn_qkv.weight", &self.input),
            ("attn_gate.weight", &self.z),
            ("ssm_beta.weight", &self.logits),
            ("ssm_alpha.weight", &self.alpha),
        ] {
            k.project(enc, dev, w.get(key)?, x, dst)?;
        }
        for (key, buf) in [
            (Component::Convolution(b.layer), &mut self.history),
            (Component::Recurrent(b.layer), &mut self.initial),
        ] {
            let committed = b.cache.read(key)?;
            let dst = buf.as_logical_mut_slice::<u8>()?;
            if committed.is_empty() {
                dst.fill(0);
            } else {
                ensure!(committed.len() == dst.len(), Refusal::History);
                dst.copy_from_slice(committed);
            }
        }
        enc.memory_barrier();
        gd::dispatch_causal_conv(
            enc,
            b.registry,
            dev,
            rows,
            gd::CausalConv {
                input: &self.input,
                weight: &w.get("ssm_conv1d.weight")?.with_shape(vec![8192, 4])?,
                ple_gated: None,
                history: &self.history,
                next_history: &self.next,
                output: &self.qkv,
            },
        )?;
        gd::dispatch_delta_gates(
            enc,
            b.registry,
            dev,
            rows,
            gd::DeltaGates {
                a: &self.alpha,
                b: &self.logits,
                a_log: w.get("ssm_a")?,
                dt_bias: w.get("ssm_dt.bias")?,
                log_decay: &self.decay,
                beta: &self.beta,
            },
        )?;
        enc.memory_barrier();
        gd::dispatch_delta_scan(
            enc,
            b.registry,
            dev,
            rows,
            gd::DeltaScan {
                qkv: gd::Qkv::Packed(&self.qkv),
                log_decay: &self.decay,
                beta: &self.beta,
                initial: &self.initial,
                state: &self.state,
                output: &self.core,
                capture: None,
            },
        )?;
        enc.memory_barrier();
        gd::dispatch_output_gate(
            enc,
            b.registry,
            dev,
            &self.core.with_shape(vec![32, 128])?,
            &self.z.with_shape(vec![32, 128])?,
            w.get("ssm_norm.weight")?,
            &self.gated.with_shape(vec![32, 128])?,
        )?;
        enc.memory_barrier();
        k.project(enc, dev, w.get("ssm_out.weight")?, &self.gated, out)?;
        Ok(())
    }
}

struct Experts {
    silu: B,
    sigmoid: B,
    logits: B,
    ids: B,
    weights: B,
    order: B,
    gate: B,
    up: B,
    scale: B,
    hidden: B,
    shared: B,
    pair: B,
    activated: B,
    down: B,
    writer: B,
}

impl Experts {
    fn new(d: &MlxDevice) -> Result<Self> {
        let mut silu = empty(d, BF16, &[65536])?;
        let mut scale = empty(d, BF16, &[65536])?;
        let s = silu.as_logical_mut_slice::<bf16>()?;
        let a = scale.as_logical_mut_slice::<bf16>()?;
        for bits in 0..=u16::MAX {
            let x = bf16::from_bits(bits).to_f32();
            let den = 1.0 + (-x).exp();
            s[bits as usize] = bf16::from_f32(x / den);
            a[bits as usize] = bf16::from_f32(1.0 / den);
        }
        let row = |n| empty(d, BF16, &[1, n]);
        Ok(Self {
            silu,
            sigmoid: scale,
            logits: row(256)?,
            ids: empty(d, I32, &[8])?,
            weights: empty(d, BF16, &[8])?,
            order: empty(d, I32, &[8])?,
            gate: row(512)?,
            up: row(512)?,
            scale: row(1)?,
            hidden: row(512)?,
            shared: row(2048)?,
            pair: empty(d, BF16, &[8, 1024])?,
            activated: empty(d, BF16, &[8, 512])?,
            down: empty(d, BF16, &[8, 2048])?,
            writer: row(2048)?,
        })
    }

    fn encode(&self, b: &Block<'_>, enc: &mut CommandEncoder, k: &Kernels, x: &B) -> Result<()> {
        let w = b.weights;
        k.feed_forward(
            enc,
            b.device,
            FeedForward {
                input: x,
                router: w.get("ffn_gate_inp.weight")?,
                shared_gate: w.get("ffn_gate_shexp.weight")?,
                shared_up: w.get("ffn_up_shexp.weight")?,
                shared_down: w.get("ffn_down_shexp.weight")?,
                shared_scale: &w
                    .get("ffn_gate_inp_shexp.weight")?
                    .with_shape(vec![1, 2048])?,
                gate_up_bank: w.get("ffn_gate_up_exps.weight")?,
                down_bank: w.get("ffn_down_exps.weight")?,
                silu: &self.silu,
                sigmoid: &self.sigmoid,
                logits: &self.logits,
                ids: &self.ids,
                weights: &self.weights,
                order: &self.order,
                gate: &self.gate,
                up: &self.up,
                scale: &self.scale,
                hidden: &self.hidden,
                shared: &self.shared,
                pair: &self.pair,
                activated: &self.activated,
                down: &self.down,
                output: &self.writer,
            },
        )?;
        Ok(())
    }

    fn verified(&self, b: &mut Block<'_>) -> Result<bool> {
        // The device's precise::exp is not the platform libm contract.
        // Gate both routing and the actual rounded contributions before G1.
        let logits = floats(&self.logits)?;
        let (ids, weights) = moe::route(BF16, logits, 1, 8)?;
        let actual = self.ids.as_logical_slice::<i32>()?;
        let scores = self.weights.as_logical_slice::<bf16>()?;
        if ids.iter().zip(actual).any(|(&a, &v)| a != i64::from(v))
            || weights
                .iter()
                .zip(scores)
                .any(|(&a, &v)| a.to_bits() != v.to_f32().to_bits())
        {
            return Ok(false);
        }
        if b.observer.is_some() {
            b.capture("router", &floats(&self.logits)?);
        }
        b.capture("weights", &weights);
        b.integers("experts", &ids);
        Ok(true)
    }
}

pub(super) struct Single {
    kernels: Kernels,
    input: B,
    normalized: B,
    low: B,
    attn: Mixer,
    delta: Delta,
    qsa: [B; 5],
    gated: B,
    branch: B,
    ffn: Mixer,
    experts: Experts,
    prefill: Option<Prefill>,
}

impl Single {
    fn new(d: &MlxDevice, registry: &mut KernelRegistry) -> Result<Self> {
        Ok(Self {
            kernels: Kernels::new(d, registry)?,
            input: empty(d, BF16, &[1, 8192])?,
            normalized: empty(d, BF16, &[1, 8192])?,
            low: empty(d, BF16, &[1, 256])?,
            attn: Mixer::new(d)?,
            delta: Delta::new(d)?,
            qsa: [
                empty(d, BF16, &[1, 8192])?,
                empty(d, BF16, &[1, 512])?,
                empty(d, BF16, &[1, 512])?,
                empty(d, BF16, &[1, 512])?,
                empty(d, BF16, &[1, 128])?,
            ],
            gated: empty(d, BF16, &[1, 4096])?,
            branch: empty(d, BF16, &[1, 2048])?,
            ffn: Mixer::new(d)?,
            experts: Experts::new(d)?,
            prefill: None,
        })
    }

    fn read(
        &self,
        b: &mut Block<'_>,
        enc: &mut CommandEncoder,
        residual: Option<&B>,
    ) -> Result<()> {
        let w = b.weights;
        let (site, input, norm, down, up, inject) = if let Some(residual) = residual {
            (
                &self.attn,
                residual,
                "hc_attn_norm.weight",
                "hc_attn_down.weight",
                "hc_attn_up.weight",
                "hc_attn_inject.weight",
            )
        } else {
            (
                &self.ffn,
                &self.attn.output,
                "hc_ffn_norm.weight",
                "hc_ffn_down.weight",
                "hc_ffn_up.weight",
                "hc_ffn_inject.weight",
            )
        };
        gd::dispatch_residual_read(
            enc,
            b.registry,
            b.device,
            gd::Rows::full(1),
            gd::ResidualRead {
                input,
                norm: w.get(norm)?,
                down: w.get(down)?,
                up: w.get(up)?,
                injection: Some((w.get(inject)?, &site.inject)),
                normalized: &self.normalized,
                low: &self.low,
                mixed: &site.mixed,
            },
        )?;
        enc.memory_barrier();
        Ok(())
    }

    fn encode(
        &mut self,
        b: &mut Block<'_>,
        kind: Layer,
        mut enc: CommandEncoder,
        source: Option<&B>,
    ) -> Result<CommandEncoder> {
        let residual = source.unwrap_or(&self.input);
        self.read(b, &mut enc, Some(residual))?;
        match kind {
            Layer::DeltaNet => {
                self.delta
                    .encode(b, &mut enc, &self.kernels, &self.attn.mixed, &self.branch)?
            }
            Layer::Qsa => {
                for (name, dst) in [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "indexer.q_proj.weight",
                    "indexer.k_proj.weight",
                ]
                .into_iter()
                .zip(&self.qsa)
                {
                    self.kernels.project(
                        &mut enc,
                        b.device,
                        b.weight(name)?,
                        &self.attn.mixed,
                        dst,
                    )?;
                }
                enc.commit_and_wait()?;
                let [q, k, v, iq, ik] = &self.qsa;
                let y = attention::gated(
                    b,
                    [floats(q)?, floats(k)?, floats(v)?, floats(iq)?, floats(ik)?],
                )?;
                put(&mut self.gated, &y)?;
                enc = b.device.command_encoder()?;
                self.kernels.project(
                    &mut enc,
                    b.device,
                    b.weight("attn_output.weight")?,
                    &self.gated,
                    &self.branch,
                )?;
            }
        }
        self.attn.write(b, &mut enc, residual, &self.branch)?;
        enc.memory_barrier();
        self.read(b, &mut enc, None)?;
        self.experts
            .encode(b, &mut enc, &self.kernels, &self.ffn.mixed)?;
        self.ffn
            .write(b, &mut enc, &self.attn.output, &self.experts.writer)?;
        Ok(enc)
    }

    fn complete(&self, b: &mut Block<'_>, kind: Layer) -> Result<Option<Vec<f32>>> {
        if matches!(kind, Layer::DeltaNet) {
            b.update_bytes(Component::Convolution(b.layer), bytes(&self.delta.next)?)?;
            b.update_bytes(Component::Recurrent(b.layer), bytes(&self.delta.state)?)?;
        }
        if b.observer.is_some() {
            for (name, buf) in [
                ("attn.mixed", &self.attn.mixed),
                ("attn.inject", &self.attn.inject),
                ("branch", &self.branch),
                ("ffn.input", &self.attn.output),
                ("ffn.mixed", &self.ffn.mixed),
                ("ffn.inject", &self.ffn.inject),
            ] {
                b.capture(name, &floats(buf)?);
            }
        }
        if !self.experts.verified(b)? {
            // A last-bit difference can change a cutoff or BF16 rounding.
            // Discard the entire unpublished expert result, not just its IDs.
            measure::mark("route_correction", b.layer);
            let writer = moe::apply(b, &floats(&self.ffn.mixed)?)?;
            b.capture("writer", &writer);
            let post = mixer::write(
                b,
                &floats(&self.attn.output)?,
                &writer,
                &floats(&self.ffn.inject)?,
            )?;
            b.capture("post", &post);
            return Ok(Some(post));
        }
        if b.observer.is_some() {
            b.capture("writer", &floats(&self.experts.writer)?);
        }
        Ok(None)
    }

    fn copy_result(&self, x: &mut [f32]) -> Result<()> {
        for (dst, &v) in x
            .iter_mut()
            .zip(self.ffn.output.as_logical_slice::<bf16>()?)
        {
            *dst = v.to_f32();
        }
        Ok(())
    }
}

fn put(buf: &mut B, values: &[f32]) -> Result<()> {
    let output = buf.as_logical_mut_slice::<bf16>()?;
    ensure!(values.len() == output.len(), Refusal::History);
    for (dst, &v) in output.iter_mut().zip(values) {
        *dst = bf16::from_f32(v);
    }
    Ok(())
}

fn workspace<'g, S>(
    b: &mut Block<'g, S>,
    count: usize,
) -> Result<std::cell::RefMut<'g, Vec<Single>>> {
    let mut states = b.dense.single.borrow_mut();
    while states.len() < count {
        states.push(Single::new(b.device, b.registry)?);
    }
    Ok(states)
}

pub(super) fn run(b: &mut Block<'_>, kind: Layer, mut x: Vec<f32>) -> Result<Vec<f32>> {
    let state = &mut workspace(b, 1)?[0];
    put(&mut state.input, &x)?;
    let enc = b.device.command_encoder()?;
    state.encode(b, kind, enc, None)?.commit_and_wait()?;
    if let Some(corrected) = state.complete(b, kind)? {
        return Ok(corrected);
    }
    state.copy_result(&mut x)?;
    b.capture("post", &x);
    Ok(x)
}

// The first layer may contain QSA and its two host cuts. Only independent
// DeltaNet histories follow it. Each layer owns its own route witness,
// convolution and recurrent destination until the whole command settles.
pub(super) fn chain<'g>(
    b: &mut Block<'g>,
    banks: &'g [Bank],
    kinds: &[Layer],
    mut hidden: Vec<f32>,
    cancel: &AtomicBool,
    #[cfg(test)] mut after_command: impl FnMut(&mut [Single]) -> Result<()>,
) -> Result<Vec<f32>> {
    let start = b.layer;
    let mut states = workspace(b, banks.len())?;
    let states = &mut states[..banks.len()];
    let mut first = 0;
    while first < banks.len() {
        put(&mut states[first].input, &hidden)?;
        let mut enc = b.device.command_encoder()?;
        for index in first..banks.len() {
            ensure!(!cancel.load(Ordering::Relaxed), "cancelled Qwen4 forward");
            b.layer = start + index;
            measure::mark("chain_encode", b.layer);
            b.weights = Weights(&banks[index]);
            let (prev, slot) = states.split_at_mut(index);
            let source = if index == first {
                None
            } else {
                enc.memory_barrier();
                Some(&prev[index - 1].ffn.output)
            };
            enc = slot[0].encode(b, kinds[index], enc, source)?;
        }
        measure::mark("chain_wait", start + first);
        enc.commit_and_wait()?;
        #[cfg(test)]
        after_command(&mut states[first..])?;
        // Validate from left to right. Never examine a later route until all
        // inputs to it have passed. On a mismatch, the current mixer's state
        // is valid (it precedes the router), but all later outputs are stale.
        for index in first..banks.len() {
            b.layer = start + index;
            measure::mark(
                match kinds[index] {
                    Layer::Qsa => "attention_block",
                    Layer::DeltaNet => "delta_block",
                },
                b.layer,
            );
            b.weights = Weights(&banks[index]);
            first = index + 1;
            if let Some(corrected) = states[index].complete(b, kinds[index])? {
                hidden = corrected;
                break;
            }
            if first == banks.len() {
                states[index].copy_result(&mut hidden)?;
            }
        }
    }
    measure::retire();
    measure::mark("between", b.layer);
    Ok(hidden)
}

#[cfg(test)]
pub(super) fn poison_route(states: &mut [Single], index: usize) -> Result<()> {
    states[index].experts.ids.as_logical_mut_slice::<i32>()?[0] = -1;
    for (offset, slot) in states[index..].iter_mut().enumerate() {
        slot.ffn
            .output
            .as_logical_mut_slice::<bf16>()?
            .fill(bf16::NAN);
        if offset > 0 {
            slot.experts
                .logits
                .as_logical_mut_slice::<bf16>()?
                .fill(bf16::NAN);
            slot.delta
                .state
                .as_logical_mut_slice::<f32>()?
                .fill(f32::NAN);
            slot.delta
                .next
                .as_logical_mut_slice::<bf16>()?
                .fill(bf16::NAN);
        }
    }
    Ok(())
}

// One live shape for the entire graph, not an allocation per expert,
// layer or tail. Discard a mismatched shape before reserving its successor.
struct Prefill {
    input: B,
    packed: B,
    pair: B,
    activated: B,
    output: B,
}
impl Prefill {
    fn new(d: &MlxDevice, rows: usize) -> Result<Self> {
        let slots = rows * 8;
        Ok(Self {
            input: empty(d, BF16, &[rows, 2048])?,
            packed: empty(d, BF16, &[slots, 2048])?,
            pair: empty(d, BF16, &[slots, 1024])?,
            activated: empty(d, BF16, &[slots, 512])?,
            output: empty(d, BF16, &[rows, 2048])?,
        })
    }
}

/// Multi-row prefill uses host routing. A disputed single-row router
/// still falls through to the independent per-expert implementation.
pub(super) fn routed<S>(
    b: &mut Block<'_, S>,
    x: &[f32],
    experts: &[i64],
    weights: &[f32],
) -> Result<Vec<f32>> {
    use mlx_native::ops::grouped_delta::single::Packed;
    let d = b.device;
    let rows = x.len() / 2048;
    let state = &mut workspace(b, 1)?[0];
    if state
        .prefill
        .as_ref()
        .is_none_or(|s| s.input.shape()[0] != rows)
    {
        state.prefill = None;
        state.prefill = Some(Prefill::new(d, rows)?);
    }
    let s = state.prefill.as_mut().unwrap();
    for (dst, &src) in s.input.as_logical_mut_slice::<bf16>()?.iter_mut().zip(x) {
        *dst = bf16::from_f32(src);
    }
    let mut enc = d.command_encoder()?;
    state.kernels.routed(
        &mut enc,
        d,
        experts,
        weights,
        Packed {
            input: &s.input,
            gate_up_bank: b.weight("ffn_gate_up_exps.weight")?,
            down_bank: b.weight("ffn_down_exps.weight")?,
            silu: &state.experts.silu,
            packed: &s.packed,
            pair: &s.pair,
            activated: &s.activated,
            output: &s.output,
        },
    )?;
    enc.commit_and_wait()?;
    floats(&s.output)
}
