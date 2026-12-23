//! G2 wide prefill. Keep both four-stream residuals and each branch in
//! BF16 across layers; only the authoritative router and cache publication
//! need completed Metal work. No speculative reads from a later position.
use super::*;

// One live shape for the entire graph, not an allocation per expert,
// layer or tail. Discard a mismatched shape before reserving its successor.
pub(super) struct Prefill {
    input: B,
    exact: Option<Exact>,
    blocks: Option<experts::Scratch>,
    output: B,
    delta: Delta,
    gate: B,
    up: B,
    activation: B,
    scale: B,
    shared: B,
    router: B,
    stream: Option<Stream>,
}
/// Compact expert rows of a BF16 bank.
struct Exact {
    packed: B,
    pair: B,
    activated: B,
}
impl Exact {
    fn new(d: &MlxDevice, slots: usize) -> Result<Self> {
        Ok(Self {
            packed: empty(d, BF16, &[slots, 2048])?,
            pair: empty(d, BF16, &[slots, 1024])?,
            activated: empty(d, BF16, &[slots, 512])?,
        })
    }
}
impl Prefill {
    fn new(d: &MlxDevice, rows: usize) -> Result<Self> {
        Ok(Self {
            input: empty(d, BF16, &[rows, 2048])?,
            exact: None,
            blocks: None,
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
pub(in super::super) fn delta(b: &mut Block<'_>, x: &[f32]) -> Result<Vec<f32>> {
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

pub(in super::super) fn shared_rows<S>(b: &mut Block<'_, S>, x: &[f32]) -> Result<Vec<f32>> {
    workspace(b, 1)?[0].rows(b, x)
}

impl Single {
    pub(super) fn rows<S>(&mut self, b: &mut Block<'_, S>, x: &[f32]) -> Result<Vec<f32>> {
        let d = b.device;
        self.prepare_rows(d, x.len() / 2048)?;
        let s = self.prefill.as_mut().unwrap();
        let k = &self.kernels;
        put(&mut s.input, x)?;
        let enc = d.command_encoder()?;
        let enc = shared_dispatch(b, k, &self.experts, s, enc)?;
        let mut enc = routed_dispatch(b, k, &self.experts, s, enc, None)?;
        enc.commit_and_wait()?;
        floats(&s.output)
    }
}

impl Prefill {
    fn shared(&self) -> experts::Shared<'_> {
        experts::Shared {
            router: &self.router,
            gate: &self.gate,
            up: &self.up,
            scale: &self.scale,
            activation: &self.activation,
            output: &self.shared,
        }
    }
}

fn shared_dispatch<S>(
    b: &Block<'_, S>,
    k: &Kernels,
    tables: &Experts,
    s: &Prefill,
    mut enc: CommandEncoder,
) -> Result<CommandEncoder> {
    let (d, w) = (b.device, b.weights);
    s.shared().project(&mut enc, d, k, w, &s.input)?;
    s.shared().finish(&mut enc, d, k, w, &tables.silu)?;
    Ok(enc)
}

fn routed_dispatch<S>(
    b: &mut Block<'_, S>,
    k: &Kernels,
    tables: &Experts,
    s: &mut Prefill,
    mut enc: CommandEncoder,
    workers: Option<&rayon::ThreadPool>,
) -> Result<CommandEncoder> {
    use mlx_native::ops::grouped_delta::single::Packed;
    let d = b.device;
    let rows = s.input.shape()[0];
    enc.commit_and_wait()?;
    let logits = floats(&s.router)?;
    b.capture("router", &logits);
    let (ids, weights) = moe::route_on(BF16, logits, rows, 8, workers)?;
    b.capture("weights", &weights);
    b.integers("experts", &ids);
    let mut enc = d.command_encoder()?;
    if let Some(bank) = b.weights.blocks() {
        if s.blocks.is_none() {
            s.blocks = Some(experts::Scratch::new(d, rows)?);
        }
        let scratch = s.blocks.as_mut().context(Refusal::Artifact)?;
        let (ids, weights) = scratch.routes(&ids, &weights)?;
        s.blocks.as_ref().context(Refusal::Artifact)?.encode(
            &mut enc,
            b.registry,
            d,
            bank,
            &s.input,
            (&ids, &weights),
            &s.shared(),
            &s.output,
        )?;
        return Ok(enc);
    }
    if s.exact.is_none() {
        s.exact = Some(Exact::new(d, rows * 8)?);
    }
    let scratch = s.exact.as_ref().context(Refusal::Artifact)?;
    k.routed(
        &mut enc,
        d,
        &ids,
        &weights,
        Packed {
            input: &s.input,
            gate_up_bank: b.weights.experts().context(Refusal::Artifact)?,
            down_bank: b.weight("ffn_down_exps.weight")?,
            silu: &tables.silu,
            packed: &scratch.packed,
            pair: &scratch.pair,
            activated: &scratch.activated,
            output: &s.output,
        },
    )?;
    enc.memory_barrier();
    k.add_shared(&mut enc, d, &s.shared, &s.scale, &tables.sigmoid, &s.output)?;
    Ok(enc)
}

struct Stream {
    hidden: B,
    residual: B,
    normalized: B,
    low: B,
    inject: B,
    attention: Option<Attention>,
}

struct Attention {
    planes: [B; 5],
    gated: B,
}

impl Attention {
    fn new(d: &MlxDevice, t: usize) -> Result<Self> {
        let row = |n| empty(d, BF16, &[t, n]);
        Ok(Self {
            planes: [row(8192)?, row(512)?, row(512)?, row(512)?, row(128)?],
            gated: row(4096)?,
        })
    }

    fn encode(
        &self,
        b: &mut Block<'_>,
        s: &Prefill,
        k: &Kernels,
        table: &B,
        enc: &mut CommandEncoder,
        scratch: Option<attention::Scratch>,
    ) -> Result<attention::Pending> {
        let d = b.device;
        for (key, dst) in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "indexer.q_proj.weight",
            "indexer.k_proj.weight",
        ]
        .into_iter()
        .zip(&self.planes)
        {
            if let Some(packed) = b.weights.exact(key) {
                packed.project(enc, d, &s.input, dst)?;
            } else {
                k.project(enc, d, b.weight(key)?, &s.input, dst)?;
            }
        }
        let pending = attention::heads(b, &self.planes, enc, scratch)?;
        k.attention_gate(
            enc,
            d,
            &pending.work.output,
            &self.planes[0],
            table,
            &self.gated,
        )?;
        k.project(
            enc,
            d,
            b.weight("attn_output.weight")?,
            &self.gated,
            &s.output,
        )?;
        Ok(pending)
    }
}

impl Stream {
    fn new(d: &MlxDevice, t: usize) -> Result<Self> {
        let row = |n| empty(d, BF16, &[t, n]);
        Ok(Self {
            hidden: row(8192)?,
            residual: row(8192)?,
            normalized: row(8192)?,
            low: row(256)?,
            inject: row(4)?,
            attention: None,
        })
    }

    fn read(
        &self,
        b: &mut Block<'_>,
        s: &Prefill,
        enc: &mut CommandEncoder,
        ffn: bool,
    ) -> Result<()> {
        let (input, norm, down, up, inj) = if ffn {
            (
                &self.residual,
                "hc_ffn_norm.weight",
                "hc_ffn_down.weight",
                "hc_ffn_up.weight",
                "hc_ffn_inject.weight",
            )
        } else {
            (
                &self.hidden,
                "hc_attn_norm.weight",
                "hc_attn_down.weight",
                "hc_attn_up.weight",
                "hc_attn_inject.weight",
            )
        };
        let w = b.weights;
        gd::dispatch_residual_read_rows(
            enc,
            b.registry,
            b.device,
            gd::Rows::full(b.history.tokens.len() as u32),
            gd::ResidualRead {
                input,
                norm: w.get(norm)?,
                down: w.get(down)?,
                up: w.get(up)?,
                injection: Some((w.get(inj)?, &self.inject)),
                normalized: &self.normalized,
                low: &self.low,
                mixed: &s.input,
            },
        )?;
        enc.memory_barrier();
        Ok(())
    }

    fn write(
        &self,
        b: &mut Block<'_>,
        s: &Prefill,
        enc: &mut CommandEncoder,
        ffn: bool,
    ) -> Result<()> {
        let (input, out) = if ffn {
            (&self.residual, &self.hidden)
        } else {
            (&self.hidden, &self.residual)
        };
        enc.memory_barrier();
        gd::dispatch_residual_write(
            enc,
            b.registry,
            b.device,
            gd::Rows::full(b.history.tokens.len() as u32),
            input,
            &self.inject,
            &s.output,
            out,
        )?;
        Ok(())
    }
}

pub(in super::super) fn layers<'g>(
    b: &mut Block<'g>,
    banks: &'g [Bank],
    kinds: &[Layer],
    mut hidden: Vec<f32>,
    cancel: &AtomicBool,
    mut staged: Option<&mut Staged<'_>>,
    workers: Option<&rayon::ThreadPool>,
) -> Result<Vec<f32>> {
    let start = b.layer;
    let d = b.device;
    let t = b.tokens.len();
    let state = &mut workspace(b, 1)?[0];
    state.prepare_rows(d, t)?;
    let s = state.prefill.as_mut().unwrap();
    let k = &state.kernels;
    let mut stream = match s.stream.take() {
        Some(stream) => stream,
        None => Stream::new(d, t)?,
    };
    put(&mut stream.hidden, &hidden)?;
    let mut previous: Option<CommandEncoder> = None;
    let mut scratch = None;
    for (i, (bank, &kind)) in banks.iter().zip(kinds).enumerate() {
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled Qwen4 forward");
        b.layer = start + i;
        b.weights = Weights(bank);
        // Route descriptors are copied by the encoder. Until the next CPU
        // routing boundary only the GPU touches the FFN scratch and hidden
        // stream. The next host routing happens after a checked wait.
        let mut enc = if let Some(mut enc) = previous.take() {
            enc.memory_barrier();
            enc
        } else {
            d.command_encoder()?
        };
        stream.read(b, s, &mut enc, false)?;
        let mut pending = None;
        match kind {
            Layer::DeltaNet => s.delta.encode(b, &mut enc, k, &s.input, &s.output)?,
            Layer::Qsa => {
                if stream.attention.is_none() {
                    stream.attention = Some(Attention::new(d, t)?);
                }
                pending = Some(stream.attention.as_ref().unwrap().encode(
                    b,
                    s,
                    k,
                    &state.experts.sigmoid,
                    &mut enc,
                    scratch.take(),
                )?);
            }
        }
        stream.write(b, s, &mut enc, false)?;
        enc.memory_barrier();
        stream.read(b, s, &mut enc, true)?;
        let enc = shared_dispatch(b, k, &state.experts, s, enc)?;
        // Consume the previous command before reading router logits. The
        // next command only touches FFN scratch, not the completed KV/GDN.
        let mut enc = routed_dispatch(b, k, &state.experts, s, enc, workers)?;
        if let Some(q) = pending {
            q.finish(b)?;
            // The router boundary waits for attention, and finish copies the
            // live suffix. Keep only layer-independent storage in this window.
            scratch = Some(q.work);
        }
        if matches!(kind, Layer::DeltaNet) {
            b.update_bytes(Component::Convolution(b.layer), bytes(&s.delta.next)?)?;
            // routed_dispatch waited for the mixer. No later FFN reader uses
            // this recurrent plane. Publish only through the window transaction.
            if let Some(rows) = staged.as_deref_mut() {
                rows.keep(d, b.layer, &mut s.delta.state)?;
            } else {
                b.update_bytes(Component::Recurrent(b.layer), bytes(&s.delta.state)?)?;
            }
        }
        stream.write(b, s, &mut enc, true)?;
        if i + 1 < banks.len() {
            previous = Some(enc);
        } else {
            enc.commit_and_wait()?;
        }
    }
    for (v, &a) in hidden
        .iter_mut()
        .zip(stream.hidden.as_logical_slice::<bf16>()?)
    {
        *v = a.to_f32();
    }
    s.stream = Some(stream);
    Ok(hidden)
}
