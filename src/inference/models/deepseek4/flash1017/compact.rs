//! Steered prompts with the compact stream. Steering leaves values that BF16
//! cannot hold, so the four streams keep what the expansion rounded and the
//! row's coefficient waits beside them in the arena. The kernel that reads
//! them next subtracts `coefficient * direction`: the same values as in F32,
//! at half the memory traffic.
use super::*;
use mlx_native::ops::deepseek41_served_hc::{dispatch_served_hc_split_sinkhorn, ServedHcSteer};
use mlx_native::ops::deepseek41_served_hc_held::{
    dispatch_served_hc_held_dot, dispatch_served_hc_held_norm, dispatch_served_hc_held_post,
    dispatch_served_hc_held_settle, HeldSteer, ServedHcHeld,
};
use mlx_native::ops::deepseek41_served_norm::CollapseNormOutput;
use mlx_native::ops::deepseek_hyper_connection::DEEPSEEK_HC_MULT as LANES;

/// The steering that the values of a stream still wait for.
type Held<'h> = Option<ServedHcHeld<'h>>;

impl BoundStandard {
    fn step(&self, layer: usize) -> Option<ServedHcSteer<'_>> {
        self.bank(layer as u32).map(|bank| ServedHcSteer {
            direction: &bank.directions,
            probe: bank.probes.as_ref(),
            bias: &bank.biases,
            strength: &bank.strengths,
            relu: self.relu,
            streams: false,
        })
    }

    /// What a finished layer left for its readers.
    fn held<'h>(&'h self, layer: usize, coeff: &'h MlxBuffer) -> Held<'h> {
        let bank = self.bank(layer as u32)?;
        Some(ServedHcHeld {
            direction: &bank.directions,
            coeff,
        })
    }

    fn held_before<'h>(&'h self, layer: usize, coeff: &'h MlxBuffer) -> Held<'h> {
        layer.checked_sub(1).and_then(|last| self.held(last, coeff))
    }
}

/// Whether prompts keep the BF16 stream with this policy.
pub(super) fn compacts(glp: &Option<BoundPolicy>) -> bool {
    match glp {
        None => true,
        Some(BoundPolicy::Standard(bound)) => bound.single(),
        Some(BoundPolicy::Native(_)) => false,
    }
}

/// The same for the hook of a running prompt.
pub(super) fn keeps(glp: Option<steering::Hook<'_>>) -> bool {
    glp.is_none_or(|hook| matches!(hook, steering::Hook::Standard(bound) if bound.single()))
}

impl Encode<'_, '_> {
    /// `layer` for a wide prompt whose stream is BF16.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compact_layer(
        &mut self,
        layer: usize,
        scratch: &mut MlxBufferPool,
        storage: &Storage,
        pass: &mut Forward<'_>,
        input: MlxBuffer,
        selected: LayerRows<'_>,
        width: usize,
        flash: bool,
        bound: &BoundStandard,
    ) -> Result<MlxBuffer> {
        let _layer = LayerScratch::enter(scratch);
        let [out_coeff, mid_coeff] = pass.steering();
        let mut before = bound.held_before(layer, &out_coeff);
        if before.is_some() && self.reads_engram(layer) {
            // The Engram gate rounds the steered stream to BF16 anyway.
            self.settle(&input, before.take().expect("steered input"), None)?;
        }
        let injected = self.layer_engram(layer, &input, selected, width, None)?;
        if injected.is_some() {
            self.reclaim();
        }
        let state = injected.as_ref().unwrap_or(&input);

        let mid = {
            let forms = self.attention_forms(layer)?;
            let (x, packed, post, comb) = pass.attention_pre_mix(layer, |prev, next| {
                self.hc_pre_held(layer, "attn", state, before, prev, next, forms)
            })?;
            let x = linear::ProjectionInput::with_other(&x, packed);
            let buffers = storage.layer(layer, self.start + self.rows)?;
            let y = self
                .attention(layer, x, pass, &buffers, flash, &mut None)
                .with_context(|| format!("V4.1 attention at layer {layer}"))?;
            let mid = self.hc_output(state)?;
            let steer = match bound.step(layer) {
                None => HeldSteer::None,
                Some(step) if bound.joined() => HeldSteer::Lifted(step, &mid_coeff),
                Some(step) => HeldSteer::Update(step, &mid_coeff),
            };
            self.hc_post_held(state, before, &y, &post, &comb, &mid, steer)?;
            mid
        };
        let before = bound.held(layer, &mid_coeff).filter(|_| bound.joined());
        self.reclaim();

        let forms = self.ffn_forms(layer)?;
        let (x, packed, post, comb) = pass.ffn_pre_mix(layer, |prev, next| {
            self.hc_pre_held(layer, "ffn", &mid, before, prev, next, forms)
        })?;
        let x = linear::ProjectionInput::with_other(&x, packed);
        let y = self
            .ffn(layer, x, None, &mut None, None)
            .with_context(|| format!("V4.1 FFN at layer {layer}"))?;
        let steer = match bound.step(layer) {
            None => HeldSteer::None,
            Some(step) if bound.joined() => HeldSteer::Row(step, &out_coeff),
            Some(step) => HeldSteer::Streams(step, &out_coeff),
        };
        // Attention has consumed the old stream.
        self.hc_post_held(&mid, before, &y, &post, &comb, &input, steer)?;
        self.session.barrier();
        Ok(input)
    }

    fn reads_engram(&self, layer: usize) -> bool {
        matches!(
            self.cfg.layer_plans[layer],
            LayerPlan::Flash1017 {
                engram_slot: Some(_),
                ..
            }
        )
    }

    /// `hc_pre_with` for a stream that may still wait for its steering.
    #[allow(clippy::too_many_arguments)]
    fn hc_pre_held(
        &mut self,
        layer: usize,
        sub: &str,
        residual: &MlxBuffer,
        held: Held<'_>,
        previous: &MlxBuffer,
        next: &MlxBuffer,
        forms: (bool, bool),
    ) -> Result<(MlxBuffer, Option<MlxBuffer>, MlxBuffer, MlxBuffer)> {
        let Some(held) = held else {
            let prepare = Self::decode_input;
            return self.hc_pre_with(layer, sub, residual, previous, next, forms, prepare);
        };
        let prefix = format!("blk.{layer}.hc_{sub}");
        let weight = self.weights.raw_matrix(&format!("{prefix}_fn.weight"))?;
        let make = |shape, name| alloc(self.device, DType::F32, shape, name);
        let mixes = make(
            vec![self.rows, (2 + LANES) * LANES],
            "served HC projections",
        )?;
        self.session
            .barrier_between(&[residual, weight, held.coeff], &[&mixes]);
        dispatch_served_hc_held_dot(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            residual,
            held,
            weight,
            &mixes,
            self.cfg.rms_norm_eps,
        )?;
        let scale = self.weights.f32_state(&format!("{prefix}_scale.weight"))?;
        let base = self.weights.f32_state(&format!("{prefix}_base.weight"))?;
        let post = make(vec![self.rows, LANES], "HC post")?;
        let comb = make(vec![self.rows, LANES, LANES], "HC comb")?;
        self.session
            .barrier_between(&[&mixes, scale, base], &[next, &post, &comb]);
        dispatch_served_hc_split_sinkhorn(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            &mixes,
            scale,
            base,
            next,
            &post,
            &comb,
            self.rows as u32,
        )?;
        let name = format!("blk.{layer}.{sub}_norm.weight");
        let (x, beside) = self.held_norm(residual, held, previous, &name, forms)?;
        Ok((x, beside, post, comb))
    }

    /// Collapse and norm in one step, in the forms that the caller reads.
    fn held_norm(
        &mut self,
        residual: &MlxBuffer,
        held: ServedHcHeld<'_>,
        previous: &MlxBuffer,
        name: &str,
        (wide, packed): (bool, bool),
    ) -> Result<(MlxBuffer, Option<MlxBuffer>)> {
        let weight = self.weights.f32_state(name)?;
        let shape = vec![self.rows, self.shape.hidden_dim()];
        let make = |kind| alloc(self.device, kind, shape.clone(), name);
        let out = make(if wide || !packed {
            DType::F32
        } else {
            DType::BF16
        })?;
        let beside = (wide && packed).then(|| make(DType::BF16)).transpose()?;
        self.session.barrier_between(
            &[residual, previous, weight, held.coeff],
            &[&out, beside.as_ref().unwrap_or(&out)],
        );
        let output = match &beside {
            Some(narrow) => CollapseNormOutput::Both(&out, narrow),
            None if out.dtype() == DType::BF16 => CollapseNormOutput::Bf16(&out),
            None => CollapseNormOutput::F32(&out),
        };
        dispatch_served_hc_held_norm(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            residual,
            held,
            previous,
            weight,
            output,
            self.cfg.rms_norm_eps,
        )?;
        Ok((out, beside))
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_post_held(
        &mut self,
        residual: &MlxBuffer,
        held: Held<'_>,
        y: &MlxBuffer,
        post: &MlxBuffer,
        comb: &MlxBuffer,
        output: &MlxBuffer,
        steer: HeldSteer<'_>,
    ) -> Result<()> {
        if held.is_none() && matches!(steer, HeldSteer::None) {
            return self.hc_post_into(residual, y, post, comb, output);
        }
        // The coefficients pass through this barrier too.
        self.session.barrier();
        dispatch_served_hc_held_post(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            y,
            residual,
            held,
            post,
            comb,
            output,
            steer,
        )?;
        Ok(())
    }

    fn settle(
        &mut self,
        stream: &MlxBuffer,
        held: ServedHcHeld<'_>,
        output: Option<&MlxBuffer>,
    ) -> Result<()> {
        self.session.barrier();
        dispatch_served_hc_held_settle(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            stream,
            held,
            output,
        )?;
        self.session.barrier();
        Ok(())
    }

    /// The normalized input of the compressor before `layer`, if the stream
    /// still waits for the steering of the layer before.
    pub(super) fn compressor_input(
        &mut self,
        layer: usize,
        stream: &MlxBuffer,
        previous: &MlxBuffer,
        coeff: &MlxBuffer,
        glp: Option<steering::Hook<'_>>,
    ) -> Result<Option<MlxBuffer>> {
        let Some(steering::Hook::Standard(bound)) = glp else {
            return Ok(None);
        };
        let held = bound.held_before(layer, coeff);
        let Some(held) = held.filter(|_| stream.dtype() == DType::BF16) else {
            return Ok(None);
        };
        let name = format!("blk.{layer}.attn_norm.weight");
        let (x, _) = self.held_norm(stream, held, previous, &name, (true, false))?;
        Ok(Some(x))
    }

    /// The last rows of a steered BF16 stream as the F32 values that the
    /// decoder and the draft taps read.
    pub(super) fn wide_tail(
        &mut self,
        layer: usize,
        stream: MlxBuffer,
        coeff: &MlxBuffer,
        glp: Option<steering::Hook<'_>>,
    ) -> Result<MlxBuffer> {
        let Some(steering::Hook::Standard(bound)) = glp else {
            return Ok(stream);
        };
        if stream.dtype() != DType::BF16 {
            return Ok(stream);
        }
        let Some(held) = bound.held_before(layer, coeff) else {
            return self.f32(&stream);
        };
        let shape = stream.shape().to_vec();
        let out = alloc(self.device, DType::F32, shape, "steered replay window")?;
        self.settle(&stream, held, Some(&out))?;
        Ok(out)
    }
}
