//! F1: steer the writer or complete residual, never the lagged pre-mix.
//! The same target layer runs for solo, cohort, replay and verification.
use super::*;
use crate::inference::glp::{apply_layer_gpu_in_session, apply_layer_gpu_mhc_in_session};
use mlx_native::ops::deepseek41_served_hc::{dispatch_served_hc_post_steered, ServedHcSteer};

/// A calibration hook is borrowed for one cold prompt, never installed on
/// the loaded model or published as part of any reusable prefix.
#[derive(Clone, Copy)]
pub(crate) enum Hook<'a> {
    Apply(&'a BoundGlp),
    Standard(&'a BoundStandard),
    Capture(&'a Capture),
    Imatrix(&'a imatrix::Tap),
}

impl<'a> Hook<'a> {
    pub(super) fn from_policy(policy: &'a BoundPolicy) -> Self {
        match policy {
            BoundPolicy::Native(bound) => Self::Apply(bound),
            BoundPolicy::Standard(bound) => Self::Standard(bound),
        }
    }

    /// Calibration observes the plain graph and never takes its fast paths.
    pub(super) fn calibrates(self) -> bool {
        matches!(self, Self::Capture(_) | Self::Imatrix(_))
    }

    /// Whether the loaded file changes this layer's attention output before
    /// HC expansion. A joined kernel would leave no output to steer.
    pub(super) fn steers_attention(self, layer: usize) -> bool {
        matches!(self, Self::Standard(bound) if !bound.is_identity(layer as u32))
    }

    /// The same for the FFN output.
    pub(super) fn steers_ffn(self, layer: usize) -> bool {
        matches!(self, Self::Apply(bound)
            if bound.alpha != 0.0
                && bound.steers_ffn_output()
                && bound.direction_for(layer as u32).is_some())
    }
}

pub(crate) struct Capture {
    layer: usize,
    site: GlpHookPoint,
    output: MlxBuffer,
    written: std::cell::Cell<bool>,
}

impl Capture {
    pub(crate) fn new(device: &MlxDevice, layer: usize, site: GlpHookPoint) -> Result<Self> {
        let streams = match site {
            GlpHookPoint::FfnOutPreResidual => 1,
            GlpHookPoint::ResidualStreamPostLayer => 4,
            GlpHookPoint::AttnOutPreResidual => {
                anyhow::bail!("unsupported Flash-1214 capture site")
            }
        };
        let width = streams * 5120;
        let output = device.alloc_buffer(width * size_of::<f32>(), DType::F32, vec![width])?;
        Ok(Self {
            layer,
            site,
            output,
            written: false.into(),
        })
    }

    pub(crate) fn values(&self) -> Result<&[f32]> {
        ensure!(
            self.written.get(),
            "Flash-1214 final activation was not captured"
        );
        let values = self.output.as_logical_slice::<f32>()?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite Flash-1214 calibration activation"
        );
        Ok(values)
    }
}

impl Flash1017 {
    pub(crate) fn calibration_chunk<'a>(
        &mut self,
        tokens: &[u32],
        remaining: usize,
        scratch: &mut PromptScratch<'a>,
        hook: Option<Hook<'a>>,
    ) -> Result<Option<MlxBuffer>> {
        ensure!(
            self.glp.is_none() && self.served.is_some(),
            "calibration requires unsteered served Flash-1214"
        );
        if let Some(Hook::Capture(capture)) = hook {
            // The served recovery split leaves exactly one final ID. Never
            // accept the observation of a preceding CED window as its value.
            capture.written.set(false);
        }
        scratch.calibration = hook;
        self.prompt_chunk(tokens, &[], remaining, None, scratch)
    }
}

impl Encode<'_, '_> {
    pub(super) fn standard_coefficients(
        &self,
        layer: usize,
        glp: Option<Hook<'_>>,
    ) -> Result<Option<MlxBuffer>> {
        let Some(Hook::Standard(bound)) = glp else {
            return Ok(None);
        };
        let layer = u32::try_from(layer)?;
        let Some(rank) = bound.rank(layer) else {
            return Ok(None);
        };
        if bound.is_identity(layer) {
            return Ok(None);
        }
        // One layer-owned bank is reused by ordered writer/fold stages.
        // Independently submitted groups never share mutable coefficients.
        Ok(Some(alloc(
            self.device,
            DType::F32,
            vec![self.rows, rank],
            "Flash-1214 GLP coefficients",
        )?))
    }

    /// Whether one kernel can expand this layer's updates and steer them.
    /// The others take the separate steps, with the same bits. Directions over
    /// the four streams have no such kernel.
    pub(super) fn joins_steering(
        &self,
        layer: usize,
        glp: Option<Hook<'_>>,
        state: &MlxBuffer,
    ) -> bool {
        #[cfg(test)]
        if trace::capturing() {
            return false;
        }
        matches!(glp, Some(Hook::Standard(bound))
            if bound.rank(layer as u32) == Some(1) && !bound.is_identity(layer as u32) && !bound.joined())
            && self.served.is_some()
            && matches!(self.shape, DeepSeek41Shape::Main)
            && state.dtype() == DType::F32
    }

    /// The residual between a steered layer's attention and FFN. Expansion has
    /// rounded it to BF16 already, so a wide prompt stores it that way.
    pub(super) fn steered_mid(&self, state: &MlxBuffer) -> Result<MlxBuffer> {
        if self.rows < super::joint::MIN_SLICE {
            return self.hc_output(state);
        }
        alloc(
            self.device,
            DType::BF16,
            state.shape().to_vec(),
            "HC expansion",
        )
    }

    /// `hc_post_into` and the layer's steering before (the attention output)
    /// or after it (`streams`, the finished layer).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_post_steered(
        &mut self,
        layer: usize,
        glp: Option<Hook<'_>>,
        residual: &MlxBuffer,
        y: &MlxBuffer,
        post: &MlxBuffer,
        comb: &MlxBuffer,
        output: &MlxBuffer,
        streams: bool,
    ) -> Result<()> {
        let Some(Hook::Standard(bound)) = glp else {
            anyhow::bail!("joined steering without a GLP file");
        };
        let bank = bound
            .bank(layer as u32)
            .context("joined steering of a plain layer")?;
        self.session
            .barrier_between(&[y, residual, post, comb], &[output]);
        dispatch_served_hc_post_steered(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            y,
            residual,
            post,
            comb,
            output,
            ServedHcSteer {
                direction: &bank.directions,
                probe: bank.probes.as_ref(),
                bias: &bank.biases,
                strength: &bank.strengths,
                relu: bound.relu,
                streams,
            },
            u32::try_from(self.rows)?,
            self.cfg.hidden_size,
        )?;
        Ok(())
    }

    pub(super) fn steer_standard(
        &mut self,
        layer: usize,
        glp: Option<Hook<'_>>,
        coefficients: Option<&MlxBuffer>,
        activation: &MlxBuffer,
        fold: bool,
    ) -> Result<()> {
        let Some(Hook::Standard(bound)) = glp else {
            return Ok(());
        };
        let layer = u32::try_from(layer)?;
        if bound.rank(layer).is_none() || (!fold && bound.joined()) {
            return Ok(());
        }
        #[cfg(test)]
        let label = format!(
            "blk.{layer}.glp_standard.{}",
            if fold { "fold" } else { "writer" }
        );
        #[cfg(test)]
        if trace::capturing() {
            self.session.barrier();
            trace::snapshot(self, &format!("{label}.before"), activation)?;
        }
        if bound.is_identity(layer) {
            #[cfg(test)]
            if trace::capturing() {
                self.session.barrier();
                trace::snapshot(self, &format!("{label}.after"), activation)?;
            }
            return Ok(());
        }
        let coefficients = coefficients.context("missing layer-owned GLP coefficients")?;
        self.session.barrier();
        let rows = u32::try_from(self.rows)?;
        if fold {
            bound.apply_fold(
                self.session,
                self.registry,
                activation,
                coefficients,
                layer,
                rows,
                self.cfg.hidden_size,
            )?;
        } else {
            bound.apply_writer(
                self.session,
                self.registry,
                activation,
                coefficients,
                layer,
                rows,
                self.cfg.hidden_size,
            )?;
        }
        self.session.barrier();
        #[cfg(test)]
        if trace::capturing() {
            trace::snapshot(self, &format!("{label}.after"), activation)?;
        }
        Ok(())
    }

    /// The attention output `y` for directions that span the four streams.
    /// Such a direction cannot act on `y` itself. It acts on what the
    /// expansion has just added to each stream of `state`: `post * y`.
    pub(super) fn steer_lifted(
        &mut self,
        layer: usize,
        glp: Option<Hook<'_>>,
        coefficients: Option<&MlxBuffer>,
        state: &MlxBuffer,
        y: &MlxBuffer,
        post: &MlxBuffer,
    ) -> Result<()> {
        let Some(Hook::Standard(bound)) = glp else {
            return Ok(());
        };
        let layer = u32::try_from(layer)?;
        if !bound.joined() || bound.rank(layer).is_none() {
            return Ok(());
        }
        if !bound.is_identity(layer) {
            let coefficients = coefficients.context("missing layer-owned GLP coefficients")?;
            self.session.barrier();
            bound.apply_lifted_writer(
                self.session,
                self.registry,
                state,
                y,
                post,
                coefficients,
                layer,
                u32::try_from(self.rows)?,
                self.cfg.hidden_size,
            )?;
        }
        self.session.barrier();
        Ok(())
    }

    pub(super) fn steer(
        &mut self,
        layer: usize,
        glp: Option<Hook<'_>>,
        site: GlpHookPoint,
        activation: &MlxBuffer,
    ) -> Result<()> {
        let bound = match glp {
            Some(Hook::Capture(c)) if self.rows == 1 && c.layer == layer && c.site == site => {
                let width = c.output.element_count();
                ensure!(
                    activation.dtype() == DType::F32 && activation.element_count() == width,
                    "unexpected Flash-1214 GLP calibration geometry"
                );
                self.session.barrier_between(&[activation], &[&c.output]);
                mlx_native::ops::copy::dispatch_copy_f32(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device.metal_device(),
                    activation,
                    &c.output,
                    0,
                    0,
                    width,
                )?;
                self.session.barrier();
                c.written.set(true);
                return Ok(());
            }
            Some(Hook::Apply(bound)) if bound.vector.hook_point == site => bound,
            _ => return Ok(()),
        };
        let Some(direction) = bound.direction_for(layer as u32) else {
            return Ok(());
        };
        #[cfg(test)]
        if trace::capturing() {
            self.session.barrier();
            trace::snapshot(self, &format!("blk.{layer}.glp_input"), activation)?;
        }
        if bound.alpha == 0.0 {
            return Ok(());
        }
        let rows = self.rows as u32;
        let hidden = self.cfg.hidden_size;
        self.session.barrier();
        match site {
            GlpHookPoint::FfnOutPreResidual => apply_layer_gpu_in_session(
                self.session,
                self.registry,
                activation,
                direction,
                bound.mode(),
                bound.alpha,
                rows,
                hidden,
            )?,
            GlpHookPoint::ResidualStreamPostLayer => apply_layer_gpu_mhc_in_session(
                self.session,
                self.registry,
                activation,
                direction,
                bound.alpha,
                rows,
                4,
                hidden,
            )?,
            GlpHookPoint::AttnOutPreResidual => anyhow::bail!("unsupported Flash-1017 GLP site"),
        }
        self.session.barrier();
        Ok(())
    }
}
