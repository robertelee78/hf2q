//! Single-row BF16 path. Each independent history has its own scratch in a
//! command, including its own deferred routing witness and state generation.
pub(super) mod wide;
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
fn depth(four: bool) -> gd::single::Depth {
    if four {
        gd::single::Depth::Four
    } else {
        gd::single::Depth::Two
    }
}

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
    fn new(d: &MlxDevice, t: usize) -> Result<Self> {
        let row = |n| empty(d, BF16, &[t, n]);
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
            decay: empty(d, F32, &[t, 32])?,
            beta: empty(d, F32, &[t, 32])?,
            core: empty(d, BF16, &[t, 32, 128])?,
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
        let t = x.shape()[0];
        let rows = gd::Rows::full(t as u32);
        let siblings = [
            ("attn_qkv.weight", &self.input),
            ("attn_gate.weight", &self.z),
            ("ssm_beta.weight", &self.logits),
            ("ssm_alpha.weight", &self.alpha),
        ];
        // The two short grids have a full 2048-wide dependency chain.
        // Issue them before, not behind, the large independent projections.
        let order = if t == 1 { [2, 3, 0, 1] } else { [0, 1, 2, 3] };
        for i in order {
            let (key, dst) = siblings[i];
            if t == 1 && i == 0 {
                if let Some(exact) = &w.0.exact {
                    let pairs = measure::experiment(measure::PAIRED_QKV);
                    if b.layer == 0 {
                        measure::mark(if pairs { "paired_qkv" } else { "exact_qkv" }, 0);
                    }
                    exact.project(enc, dev, x, dst, pairs)?;
                    continue;
                }
            }
            k.project_ordered(
                enc,
                dev,
                w.get(key)?,
                x,
                dst,
                false,
                t == 1 && key == "attn_qkv.weight" && measure::variant(measure::QUERY_AHEAD),
                (t == 1
                    && key != "attn_qkv.weight"
                    && measure::experiment(if key == "attn_gate.weight" {
                        measure::TILE_Z
                    } else {
                        measure::TILE_ALPHA
                    }))
                .then_some(gd::single::Depth::Two),
            )?;
        }
        let committed = b.cache.read(Component::Convolution(b.layer))?;
        let dst = self.history.as_logical_mut_slice::<u8>()?;
        if committed.is_empty() {
            dst.fill(0);
        } else {
            ensure!(committed.len() == dst.len(), Refusal::History);
            dst.copy_from_slice(committed);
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
        b.history.cache.scan_row(
            b.layer,
            enc,
            b.registry,
            dev,
            &mut self.initial,
            super::super::cache::ScanRow {
                qkv: &self.qkv,
                log_decay: &self.decay,
                beta: &self.beta,
                state: &self.state,
                output: &self.core,
            },
        )?;
        enc.memory_barrier();
        gd::dispatch_output_gate(
            enc,
            b.registry,
            dev,
            &self.core.with_shape(vec![t * 32, 128])?,
            &self.z.with_shape(vec![t * 32, 128])?,
            w.get("ssm_norm.weight")?,
            &self.gated.with_shape(vec![t * 32, 128])?,
        )?;
        enc.memory_barrier();
        k.project_ordered(
            enc,
            dev,
            w.get("ssm_out.weight")?,
            &self.gated,
            out,
            false,
            t == 1 && measure::variant(measure::OUT_AHEAD),
            (t == 1 && measure::experiment(measure::TILE_OUT))
                .then(|| depth(measure::variant(measure::DEEP_OUT))),
        )?;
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
        k.feed_forward_ordered(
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
            measure::variant(measure::SIBLINGS),
            [true, false, true],
            gd::single::FeedTiles {
                siblings: measure::experiment(measure::TILE_SIBLINGS)
                    .then(|| depth(measure::variant(measure::DEEP_SIBLINGS))),
                shared: measure::experiment(measure::TILE_SHARED).then_some(gd::single::Depth::Two),
                expert: false,
                scale: measure::experiment(measure::TILE_SCALE),
            },
            [
                measure::experiment(measure::FUSE_GATE),
                true,
                measure::experiment(measure::FUSE_WRITER),
            ],
        )?;
        Ok(())
    }

    fn verified(&self, b: &mut Block<'_>) -> Result<bool> {
        // The device's precise::exp is not the platform libm contract.
        // Gate both routing and the actual rounded contributions before G1.
        if b.observer.is_none() && measure::variant(measure::STACK_ROUTE) {
            let mut logits = [0f32; 256];
            let mut ids = [0i64; 8];
            let mut weights = [-1f32; 8];
            for (dst, &value) in logits
                .iter_mut()
                .zip(self.logits.as_logical_slice::<bf16>()?)
            {
                *dst = value.to_f32();
            }
            moe::rank::<true>(BF16, &mut logits, &mut ids, &mut weights)?;
            measure::routes(b.layer, &ids);
            return self.matches(&ids, &weights);
        }
        let logits = floats(&self.logits)?;
        let (ids, weights) = moe::route(BF16, logits, 1, 8)?;
        measure::routes(b.layer, &ids);
        if !self.matches(&ids, &weights)? {
            return Ok(false);
        }
        if b.observer.is_some() {
            b.capture("router", &floats(&self.logits)?);
        }
        b.capture("weights", &weights);
        b.integers("experts", &ids);
        Ok(true)
    }

    fn matches(&self, ids: &[i64], weights: &[f32]) -> Result<bool> {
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
        Ok(true)
    }
}

pub(super) struct Single {
    ple: Option<mixer::PleRow>,
    kernels: Kernels,
    input: B,
    normalized: B,
    low: B,
    attn: Mixer,
    delta: Delta,
    qsa: [B; 5],
    pending: Option<attention::Pending>,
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
            ple: None,
            input: empty(d, BF16, &[1, 8192])?,
            normalized: empty(d, BF16, &[1, 8192])?,
            low: empty(d, BF16, &[1, 256])?,
            attn: Mixer::new(d)?,
            delta: Delta::new(d, 1)?,
            qsa: [
                empty(d, BF16, &[1, 8192])?,
                empty(d, BF16, &[1, 512])?,
                empty(d, BF16, &[1, 512])?,
                empty(d, BF16, &[1, 512])?,
                empty(d, BF16, &[1, 128])?,
            ],
            pending: None,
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
        preceding: Option<gd::ResidualWrite<'_>>,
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
        gd::dispatch_residual_fixed(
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
            preceding,
            [
                measure::experiment(measure::FIXED_DOWN),
                measure::experiment(measure::FIXED_READ),
            ],
        )?;
        enc.memory_barrier();
        Ok(())
    }

    fn encode(
        &mut self,
        b: &mut Block<'_>,
        kind: Layer,
        mut enc: CommandEncoder,
        source: Option<&Single>,
        defer_write: bool,
    ) -> Result<CommandEncoder> {
        let fused = measure::variant(measure::JOIN);
        let residual = source.map_or(&self.input, |s| &s.ffn.output);
        // A joined producer materializes the unnormalized residual too:
        // correction and the attention branch both still consume it.
        let incoming =
            source
                .filter(|_| fused && b.layer != PLE_LAYER)
                .map(|s| gd::ResidualWrite {
                    original: &s.attn.output,
                    injection: &s.ffn.inject,
                    branch: &s.experts.writer,
                });
        self.read(b, &mut enc, Some(residual), incoming)?;
        match kind {
            Layer::DeltaNet => {
                self.delta
                    .encode(b, &mut enc, &self.kernels, &self.attn.mixed, &self.branch)?
            }
            Layer::Qsa => {
                let names = [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "indexer.q_proj.weight",
                    "indexer.k_proj.weight",
                ];
                let order = if measure::experiment(measure::QSA_EARLY) {
                    [1, 2, 3, 4, 0]
                } else {
                    [0, 1, 2, 3, 4]
                };
                for i in order {
                    let name = names[i];
                    let dst = &self.qsa[i];
                    if i == 0 && measure::variant(measure::EXACT_QSA) {
                        if let Some(exact) = &b.weights.0.exact {
                            if b.layer == 3 {
                                measure::mark("exact_qsa", b.layer);
                            }
                            exact.project(&mut enc, b.device, &self.attn.mixed, dst, false)?;
                            continue;
                        }
                    }
                    self.kernels.project_ordered(
                        &mut enc,
                        b.device,
                        b.weight(name)?,
                        &self.attn.mixed,
                        dst,
                        false,
                        name == "attn_q.weight" && measure::variant(measure::QUERY_AHEAD),
                        (name != "attn_q.weight" && measure::experiment(measure::TILE_KV))
                            .then_some(gd::single::Depth::Two),
                    )?;
                }
                if measure::enabled(measure::GATE) {
                    let pending = if measure::enabled(measure::HEADS) {
                        attention::heads(b, &self.qsa, &mut enc, None)?
                    } else {
                        enc.commit_and_wait()?;
                        let [q, k, v, iq, ik] = &self.qsa;
                        enc = b.device.command_encoder()?;
                        attention::enqueue(
                            b,
                            [floats(q)?, floats(k)?, floats(v)?, floats(iq)?, floats(ik)?],
                            &mut enc,
                        )?
                    };
                    self.kernels.attention_gate(
                        &mut enc,
                        b.device,
                        &pending.work.output,
                        &self.qsa[0],
                        &self.experts.sigmoid,
                        &self.gated,
                    )?;
                    self.pending = Some(pending);
                } else {
                    enc.commit_and_wait()?;
                    let [q, k, v, iq, ik] = &self.qsa;
                    let y = attention::gated(
                        b,
                        [floats(q)?, floats(k)?, floats(v)?, floats(iq)?, floats(ik)?],
                    )?;
                    put(&mut self.gated, &y)?;
                    enc = b.device.command_encoder()?;
                }
                self.kernels.project_ordered(
                    &mut enc,
                    b.device,
                    b.weight("attn_output.weight")?,
                    &self.gated,
                    &self.branch,
                    false,
                    measure::variant(measure::OUT_AHEAD),
                    measure::experiment(measure::TILE_OUT)
                        .then(|| depth(measure::variant(measure::DEEP_OUT))),
                )?;
            }
        }
        let preceding = if fused {
            Some(gd::ResidualWrite {
                original: residual,
                injection: &self.attn.inject,
                branch: &self.branch,
            })
        } else {
            self.attn.write(b, &mut enc, residual, &self.branch)?;
            None
        };
        enc.memory_barrier();
        self.read(b, &mut enc, None, preceding)?;
        self.experts
            .encode(b, &mut enc, &self.kernels, &self.ffn.mixed)?;
        if !fused || !defer_write {
            self.ffn
                .write(b, &mut enc, &self.attn.output, &self.experts.writer)?;
        }
        Ok(enc)
    }

    fn complete(
        &mut self,
        b: &mut Block<'_>,
        kind: Layer,
        staged: Option<&mut Staged<'_>>,
    ) -> Result<Option<Vec<f32>>> {
        if matches!(kind, Layer::DeltaNet) {
            b.update_bytes(Component::Convolution(b.layer), bytes(&self.delta.next)?)?;
            if let Some(rows) = staged {
                rows.keep(b.device, b.layer, &mut self.delta.state)?;
            } else {
                b.update_bytes(Component::Recurrent(b.layer), bytes(&self.delta.state)?)?;
            }
        } else if let Some(pending) = self.pending.take() {
            pending.finish(b)?;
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

    // No observer is attached on the chained path. After the writer, the
    // normalization, low-rank and attention branch scratch is dead, even for
    // route correction: that only needs attn.output and ffn.{mixed,inject}.
    fn classify(
        &self,
        b: &mut Block<'_>,
        enc: &mut CommandEncoder,
        w: Weights<'_>,
        out: &B,
    ) -> Result<()> {
        enc.memory_barrier();
        gd::dispatch_residual_fixed(
            enc,
            b.registry,
            b.device,
            gd::Rows::full(1),
            gd::ResidualRead {
                input: &self.ffn.output,
                norm: w.get("output_hc_norm.weight")?,
                down: w.get("output_hc_down.weight")?,
                up: w.get("output_hc_up.weight")?,
                injection: None,
                normalized: &self.normalized,
                low: &self.low,
                mixed: &self.branch,
            },
            None,
            [
                measure::experiment(measure::FIXED_DOWN),
                measure::experiment(measure::FIXED_READ),
            ],
        )?;
        enc.memory_barrier();
        if let Some(exact) = &w.0.exact {
            measure::mark("exact_head", b.layer);
            exact.project(enc, b.device, &self.branch, out, false)?;
            return Ok(());
        }
        self.kernels.project_ordered(
            enc,
            b.device,
            w.get("output.weight")?,
            &self.branch,
            out,
            false,
            false,
            None,
        )?;
        Ok(())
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
    state.encode(b, kind, enc, None, false)?.commit_and_wait()?;
    if let Some(corrected) = state.complete(b, kind, None)? {
        return Ok(corrected);
    }
    state.copy_result(&mut x)?;
    b.capture("post", &x);
    Ok(x)
}

// Only the serial target graph owns these destinations. A multi-lane
// forward can retain several outstanding generations, so it keeps its own
// staging. Swap only settled planes, never live cache or disputed suffixes.
pub(super) struct Staged<'a> {
    used: usize,
    slots: &'a mut Vec<(usize, B)>,
}
impl<'a> Staged<'a> {
    pub(super) fn new(slots: &'a mut Vec<(usize, B)>) -> Self {
        Self { slots, used: 0 }
    }
    fn keep(&mut self, dev: &MlxDevice, layer: usize, state: &mut B) -> Result<()> {
        if self.slots.len() == self.used {
            self.slots.push((layer, empty(dev, F32, &[32, 128, 128])?));
        }
        let (owner, spare) = &mut self.slots[self.used];
        // On the first exchange an ordinary cache allocation comes back as
        // a flattened plane. The next scan writes it in native head order.
        if spare.shape() != state.shape() {
            *spare = spare.with_shape(state.shape().to_vec())?;
        }
        *owner = layer;
        std::mem::swap(spare, state);
        self.used += 1;
        Ok(())
    }
    pub(super) fn split(self, exchange: bool) -> (&'a mut [(usize, B)], Option<Self>) {
        if exchange {
            (&mut self.slots[..self.used], None)
        } else {
            (&mut [], Some(self))
        }
    }
    pub(super) fn get(&self, c: Component) -> Result<Option<Payload<'_>>> {
        let Component::Recurrent(layer) = c else {
            return Ok(None);
        };
        let Some((_, buffer)) = self.slots[..self.used].iter().find(|(n, _)| *n == layer) else {
            return Ok(None);
        };
        Ok(Some(Payload::Host(bytes(buffer)?)))
    }
}

/// First producer only. Its scratch remains in the serial workspace. The
/// same tracked queue orders the PLE residual read in the rest of the chain.
pub(super) fn start_zero(
    b: &mut Block<'_>,
    kind: Layer,
    x: &[f32],
    layers: usize,
) -> Result<CommandEncoder> {
    ensure!(
        b.layer == 0 && matches!(kind, Layer::DeltaNet),
        "invalid Qwen4 lead command"
    );
    let mut w = workspace(b, layers)?;
    let state = &mut w[0];
    // Unlike an encoder barrier, the tracked shared residual orders a
    // producer and consumer in *different* command buffers on this queue.
    ensure!(
        state.ffn.output.metal_buffer().hazard_tracking_mode()
            == mlx_native::metal::MTLHazardTrackingMode::Tracked,
        "untracked Qwen4 residual"
    );
    put(&mut state.input, x)?;
    measure::mark("launch_zero", 0);
    let enc = b.device.command_encoder()?;
    let mut enc = state.encode(b, kind, enc, None, false)?;
    enc.commit();
    Ok(enc)
}
// With on-device QSA preparation every layer may be chained. Retain each
// layer's independent outputs until left-to-right route confirmation.
pub(super) fn chain<'g>(
    b: &mut Block<'g>,
    banks: &'g [Bank],
    kinds: &[Layer],
    mut hidden: Vec<f32>,
    cancel: &AtomicBool,
    mut staged: Option<&mut Staged<'_>>,
    mut ple: Option<(&[u16], &mut Option<B>)>,
    early: &mut Option<CommandEncoder>,
    head: Option<(Weights<'g>, &mut Option<B>)>,
    #[cfg(test)] mut after_command: Option<&mut dyn FnMut(&mut [Single]) -> Result<()>>,
) -> Result<Vec<f32>> {
    let start = b.layer;
    let mut states = workspace(b, banks.len())?;
    let states = &mut states[..banks.len()];
    let mut logits = head
        .as_ref()
        .map(|_| empty(b.device, BF16, &[1, 248320]))
        .transpose()?;
    let mut first = 0;
    while first < banks.len() {
        if early.is_none() {
            put(&mut states[first].input, &hidden)?;
        }
        // Transfer ownership only after every fallible setup operation.
        // Replay starts at a corrected residual, never a second layer zero.
        let zero = early.take();
        let begin = first + usize::from(zero.is_some());
        // Give body encoding enough independent GPU work even when the
        // first layer is already in flight during the SSD read.
        let prefix = if measure::experiment(measure::PREFIX_FIVE) {
            5
        } else {
            3
        };
        let pipeline = measure::enabled(measure::PIPE) && banks.len() - first > prefix;
        // Bridge only the original layer-zero handoff. Keep the five-layer
        // runway for encoding the body, including on a corrected suffix.
        let bridge =
            zero.is_some() && pipeline && prefix == 5 && measure::experiment(measure::BRIDGE);
        let mut middle = None;
        let mut submitted = None;
        let mut classifying = None;
        let suffix = (|| -> Result<()> {
            let mut enc = b.device.command_encoder()?;
            for index in begin..banks.len() {
                ensure!(!cancel.load(Ordering::Relaxed), "cancelled Qwen4 forward");
                let handoff = bridge && index == first + 3;
                if handoff || (pipeline && index == first + prefix) {
                    let stage = if handoff {
                        "bridge_three"
                    } else if prefix == 5 {
                        "cut_five"
                    } else {
                        "cut_three"
                    };
                    measure::mark(stage, b.layer);
                    let next = b.device.command_encoder()?;
                    enc.commit();
                    if handoff {
                        middle = Some(enc);
                    } else {
                        submitted = Some(enc);
                    }
                    enc = next;
                }
                b.layer = start + index;
                measure::mark("chain_encode", b.layer);
                b.weights = Weights(&banks[index]);
                let (prev, slot) = states.split_at_mut(index);
                let source = if index == first {
                    None
                } else {
                    enc.memory_barrier();
                    Some(&prev[index - 1])
                };
                if let (PLE_LAYER, Some((values, norm))) = (b.layer, ple.as_mut()) {
                    // A corrected layer zero invalidates both PLE outputs. If
                    // replay starts later, retain the already verified history.
                    let state = &mut slot[0];
                    if state.ple.is_none() {
                        state.ple = Some(mixer::PleRow::new(b.device)?);
                    }
                    let x = source.map_or(&state.input, |prev| &prev.ffn.output);
                    measure::mark("ple_device", b.layer);
                    **norm = Some(state.ple.as_mut().context(Refusal::History)?.encode(
                        b,
                        &mut enc,
                        &state.kernels,
                        x,
                        values,
                    )?);
                }
                // PLE consumes an already-rounded residual, not a deferred writer.
                let defer = index + 1 < banks.len() && b.layer + 1 != PLE_LAYER;
                enc = slot[0].encode(b, kinds[index], enc, source, defer)?;
            }
            if let (Some((w, _)), Some(dst)) = (&head, &logits) {
                if measure::experiment(measure::OVERLAP_HEAD) {
                    // Same input and tracked queue. Only the final slot and
                    // classifier output remain live on the GPU during checks.
                    let mut classifier = b.device.command_encoder()?;
                    measure::mark("head_body", start + first);
                    enc.commit();
                    let encoded = states[banks.len() - 1].classify(b, &mut classifier, *w, dst);
                    if encoded.is_ok() {
                        measure::mark("head_overlap", start + first);
                        classifier.commit();
                        classifying = Some(classifier);
                    }
                    measure::mark("chain_wait", start + first);
                    settle(Some(enc))?;
                    return encoded;
                }
                states[banks.len() - 1].classify(b, &mut enc, *w, dst)?;
            }
            measure::mark("chain_wait", start + first);
            enc.commit_and_wait()?;
            Ok(())
        })();
        // A suffix error/cancellation cannot retire resources used by the
        // prefix. Nor can a successful suffix attest the first GPU status.
        let confirmed = (|| -> Result<()> {
            join(zero, join(middle, join(submitted, suffix)))?;
            #[cfg(test)]
            if let Some(inject) = after_command.as_mut() {
                // Fault injection can overwrite even the classifier input.
                settle(classifying.take())?;
                inject(&mut states[first..])?;
            }
            // Validate from left to right. Never examine a later route until all
            // inputs to it have passed. On a mismatch, the current mixer's state
            // is valid (it precedes the router), but all later outputs are stale.
            for index in first..banks.len() {
                if index + 1 == banks.len() && classifying.is_some() {
                    measure::mark("head_join", start + index);
                    settle(classifying.take())?;
                }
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
                if let Some(corrected) =
                    states[index].complete(b, kinds[index], staged.as_deref_mut())?
                {
                    hidden = corrected;
                    // The next pass overwrites the classifier if any suffix
                    // remains. A final-layer correction needs the ordinary head.
                    if first == banks.len() {
                        logits = None;
                    }
                    break;
                }
                if first == banks.len() {
                    states[index].copy_result(&mut hidden)?;
                }
            }
            Ok(())
        })();
        // Early rejection or an error must not release scratch or launch a
        // replay until the unconfirmed classification also stops using it.
        settle(classifying)?;
        confirmed?;
    }
    if let Some((_, dst)) = head {
        *dst = logits;
    }
    measure::retire();
    measure::mark("between", b.layer);
    Ok(hidden)
}

// Keep device and host errors when cancellation races a GPU failure.
pub(super) fn join<T>(command: Option<CommandEncoder>, result: Result<T>) -> Result<T> {
    match (settle(command), result) {
        (Ok(()), r) => r,
        (Err(gpu), Ok(_)) => Err(gpu),
        (Err(gpu), Err(host)) => {
            Err(gpu.context(format!("Qwen4 prefix failed alongside {host:#}")))
        }
    }
}

fn settle(command: Option<CommandEncoder>) -> Result<()> {
    if let Some(cmd) = command {
        cmd.wait_until_completed()?;
        cmd.accumulate_gpu_busy();
    }
    Ok(())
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
    delta: Delta,
    gate: B,
    up: B,
    activation: B,
    scale: B,
    shared: B,
    router: B,
    stream: Option<wide::Stream>,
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
            delta: Delta::new(d, rows)?,
            gate: empty(d, BF16, &[rows, 512])?,
            up: empty(d, BF16, &[rows, 512])?,
            activation: empty(d, BF16, &[rows, 512])?,
            scale: empty(d, BF16, &[rows, 1])?,
            shared: empty(d, BF16, &[rows, 2048])?,
            router: empty(d, BF16, &[rows, 256])?,
            stream: None,
        })
    }
}

impl Single {
    fn prepare_rows(&mut self, d: &MlxDevice, rows: usize) -> Result<()> {
        if self
            .prefill
            .as_ref()
            .is_none_or(|s| s.input.shape()[0] != rows)
        {
            self.prefill = None;
            self.prefill = Some(Prefill::new(d, rows)?);
        }
        Ok(())
    }
}

// The four projections share one input, the scan consumes their BF16
// outputs directly, and only the final branch crosses the host boundary.
pub(super) fn delta(b: &mut Block<'_>, x: &[f32]) -> Result<Vec<f32>> {
    let d = b.device;
    let state = &mut workspace(b, 1)?[0];
    state.prepare_rows(d, b.tokens.len())?;
    let s = state.prefill.as_mut().unwrap();
    put(&mut s.input, x)?;
    let mut enc = d.command_encoder()?;
    s.delta
        .encode(b, &mut enc, &state.kernels, &s.input, &s.output)?;
    enc.commit_and_wait()?;
    b.update_bytes(Component::Convolution(b.layer), bytes(&s.delta.next)?)?;
    b.update_bytes(Component::Recurrent(b.layer), bytes(&s.delta.state)?)?;
    floats(&s.output)
}

pub(super) fn shared_rows<S>(b: &mut Block<'_, S>, x: &[f32]) -> Result<Vec<f32>> {
    let d = b.device;
    let rows = x.len() / 2048;
    let state = &mut workspace(b, 1)?[0];
    state.prepare_rows(d, rows)?;
    let s = state.prefill.as_mut().unwrap();
    let k = &state.kernels;
    put(&mut s.input, x)?;
    let enc = d.command_encoder()?;
    let enc = shared_dispatch(b, k, &state.experts, s, enc)?;
    let mut enc = routed_dispatch(b, k, &state.experts, s, enc, None)?;
    enc.commit_and_wait()?;
    floats(&s.output)
}

fn shared_dispatch<S>(
    b: &Block<'_, S>,
    k: &Kernels,
    tables: &Experts,
    s: &Prefill,
    mut enc: CommandEncoder,
) -> Result<CommandEncoder> {
    let d = b.device;
    for (key, dst) in [
        ("ffn_gate_inp.weight", &s.router),
        ("ffn_gate_shexp.weight", &s.gate),
        ("ffn_up_shexp.weight", &s.up),
    ] {
        k.project(&mut enc, d, b.weight(key)?, &s.input, dst)?;
    }
    k.project(
        &mut enc,
        d,
        &b.weight("ffn_gate_inp_shexp.weight")?
            .with_shape(vec![1, 2048])?,
        &s.input,
        &s.scale,
    )?;
    enc.memory_barrier();
    k.activate_shared(&mut enc, d, &s.gate, &s.up, &tables.silu, &s.activation)?;
    enc.memory_barrier();
    k.project(
        &mut enc,
        d,
        b.weight("ffn_down_shexp.weight")?,
        &s.activation,
        &s.shared,
    )?;
    Ok(enc)
}

fn routed_dispatch<S>(
    b: &mut Block<'_, S>,
    k: &Kernels,
    tables: &Experts,
    s: &Prefill,
    mut enc: CommandEncoder,
    workers: Option<&rayon::ThreadPool>,
) -> Result<CommandEncoder> {
    use mlx_native::ops::grouped_delta::single::Packed;
    let d = b.device;
    let rows = s.input.shape()[0];
    enc.commit_and_wait()?;
    let logits = floats(&s.router)?;
    b.capture("router", &logits);
    let pool = workers.filter(|_| measure::experiment(measure::PARALLEL_ROUTING));
    if pool.is_some() {
        measure::mark("route_rows", b.layer);
    }
    let (experts, weights) = moe::route_on(BF16, logits, rows, 8, pool)?;
    b.capture("weights", &weights);
    b.integers("experts", &experts);
    measure::mark("routed", b.layer);
    let mut enc = d.command_encoder()?;
    k.routed_layout(
        &mut enc,
        d,
        &experts,
        &weights,
        Packed {
            input: &s.input,
            gate_up_bank: b.weight("ffn_gate_up_exps.weight")?,
            down_bank: b.weight("ffn_down_exps.weight")?,
            silu: &tables.silu,
            packed: &s.packed,
            pair: &s.pair,
            activated: &s.activated,
            output: &s.output,
        },
        [
            measure::experiment(measure::FULL_GATE),
            measure::experiment(measure::FULL_DOWN),
        ],
    )?;
    enc.memory_barrier();
    k.add_shared(&mut enc, d, &s.shared, &s.scale, &tables.sigmoid, &s.output)?;
    Ok(enc)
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
    state.prepare_rows(d, rows)?;
    let s = state.prefill.as_mut().unwrap();
    put(&mut s.input, x)?;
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
