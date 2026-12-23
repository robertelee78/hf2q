//! Single-row BF16 path. Each independent history has its own scratch in a
//! command, including its own deferred routing witness and state generation.
pub(super) mod submit;
pub(super) mod wide;
use super::gdn::Delta;
use super::*;
use mlx_native::DType::{BF16, F32, I32};
use mlx_native::MlxBuffer as B;
use mlx_native::{
    ops::grouped_delta::{
        self as gd,
        single::{FeedForward, Kernels, Projection},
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

struct Experts {
    // Only for banks that stay in the file's block format.
    blocks: Option<experts::Scratch>,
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
    activated: B,
    writer: B,
}

impl Experts {
    fn tables(d: &MlxDevice) -> Result<(B, B)> {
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
        Ok((silu, scale))
    }

    fn new(d: &MlxDevice, first: Option<&Self>) -> Result<Self> {
        // Every layer reads the same immutable libm-rounded BF16 tables.
        let (silu, scale) = match first {
            Some(e) => (e.silu.slice_view(0, 65536), e.sigmoid.slice_view(0, 65536)),
            None => Self::tables(d)?,
        };
        let row = |n| empty(d, BF16, &[1, n]);
        Ok(Self {
            blocks: None,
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
            activated: empty(d, BF16, &[8, 512])?,
            writer: row(2048)?,
        })
    }

    fn encode(
        &mut self,
        b: &mut Block<'_>,
        enc: &mut CommandEncoder,
        k: &Kernels,
        x: &B,
    ) -> Result<()> {
        let w = b.weights;
        if let Some(bank) = w.blocks() {
            if self.blocks.is_none() {
                self.blocks = Some(experts::Scratch::new(b.device, 1)?);
            }
            let scratch = self.blocks.as_ref().context(Refusal::Artifact)?;
            let shared = experts::Shared {
                router: &self.logits,
                gate: &self.gate,
                up: &self.up,
                scale: &self.scale,
                activation: &self.hidden,
                output: &self.shared,
            };
            shared.project(enc, b.device, k, w, x)?;
            experts::route(
                enc,
                b.registry,
                b.device,
                [&self.logits, &self.ids, &self.weights, &self.order],
            )?;
            shared.finish(enc, b.device, k, w, &self.silu)?;
            enc.memory_barrier();
            let ids = self.ids.view_dtype(DType::U32)?;
            return scratch.encode(
                enc,
                b.registry,
                b.device,
                bank,
                x,
                (&ids, &self.weights),
                &shared,
                &self.writer,
            );
        }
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
                gate_up_bank: w.experts().context(Refusal::Artifact)?,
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
                activated: &self.activated,
                output: &self.writer,
            },
        )?;
        Ok(())
    }

    fn verified(&self, b: &mut Block<'_>) -> Result<bool> {
        // The device's precise::exp is not the platform libm contract.
        // Gate both routing and the actual rounded contributions before G1.
        if b.observer.is_none() {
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
            return self.matches(&ids, &weights);
        }
        let logits = floats(&self.logits)?;
        let (ids, weights) = moe::route(BF16, logits, 1, 8)?;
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
    prefill: Option<wide::Prefill>,
}

impl Single {
    fn new(d: &MlxDevice, registry: &mut KernelRegistry, first: Option<&Self>) -> Result<Self> {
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
            experts: Experts::new(d, first.map(|s| &s.experts))?,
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
        let residual = source.map_or(&self.input, |s| &s.ffn.output);
        // A joined producer materializes the unnormalized residual too:
        // correction and the attention branch both still consume it.
        let incoming = source
            .filter(|_| b.layer != PLE_LAYER)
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
                for i in [1, 2, 3, 4, 0] {
                    let name = names[i];
                    let dst = &self.qsa[i];
                    if i == 0 {
                        b.weights.exact(name).context(Refusal::Artifact)?.project(
                            &mut enc,
                            b.device,
                            &self.attn.mixed,
                            dst,
                        )?;
                        continue;
                    }
                    self.kernels.project_ordered(
                        &mut enc,
                        b.device,
                        b.weight(name)?,
                        &self.attn.mixed,
                        dst,
                        Projection::BroadcastTwo,
                    )?;
                }
                let pending = attention::heads(b, &self.qsa, &mut enc, None)?;
                self.kernels.attention_gate(
                    &mut enc,
                    b.device,
                    &pending.work.output,
                    &self.qsa[0],
                    &self.experts.sigmoid,
                    &self.gated,
                )?;
                self.pending = Some(pending);
                self.kernels.project_ordered(
                    &mut enc,
                    b.device,
                    b.weight("attn_output.weight")?,
                    &self.gated,
                    &self.branch,
                    Projection::BroadcastFour,
                )?;
            }
        }
        let preceding = Some(gd::ResidualWrite {
            original: residual,
            injection: &self.attn.inject,
            branch: &self.branch,
        });
        enc.memory_barrier();
        self.read(b, &mut enc, None, preceding)?;
        self.experts
            .encode(b, &mut enc, &self.kernels, &self.ffn.mixed)?;
        if !defer_write {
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
            let mixed = floats(&self.ffn.mixed)?;
            let writer = if b.weights.blocks().is_some() {
                self.rows(b, &mixed)?
            } else {
                moe::apply(b, &mixed)?
            };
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
        )?;
        enc.memory_barrier();
        w.exact("output.weight")
            .context(Refusal::Artifact)?
            .project(enc, b.device, &self.branch, out)?;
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
        let state = Single::new(b.device, b.registry, states.first())?;
        states.push(state);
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
    pub(super) fn into_rows(self) -> &'a mut [(usize, B)] {
        &mut self.slots[..self.used]
    }
}
