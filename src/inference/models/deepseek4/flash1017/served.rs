//! The served target and the draft share exactly one affine vocabulary head.
//! Keep the source BF16 view alive for the authenticated draft binding.
use super::super::forward_support::alloc_persistent;
use super::super::layer_plan::Source;
use super::*;
use mlx_native::ops::deepseek41_head::{
    dispatch_deepseek41_head, dispatch_deepseek41_head_quantize,
};

impl Encode<'_, '_> {
    // Adjacent full spans use the same dense reduction. Keep their single
    // dispatch and split only a tail whose arithmetic depends on its width.
    pub(super) fn project_spans(
        &mut self,
        input: &MlxBuffer,
        weights: &MlxBuffer,
        out: &MlxBuffer,
        tail: usize,
        vector: bool,
    ) -> Result<()> {
        use mlx_native::ops::deepseek41_served_dense::dispatch_deepseek41_served_dense as dense;
        use mlx_native::ops::deepseek41_served_qmv::dispatch_deepseek41_served_qmv as qmv;
        self.session.barrier_between(&[input, weights], &[out]);
        let last = if vector { qmv } else { dense };
        let rows = input.shape()[0];
        if tail == 0 || tail == rows {
            last(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                input,
                weights,
                out,
            )?;
            return Ok(());
        }
        let split = |b: &MlxBuffer| -> Result<_> {
            let cols = b.shape()[1];
            let prefix = (rows - tail) * cols;
            Ok((
                b.slice_view(0, prefix).with_shape(vec![rows - tail, cols])?,
                b.slice_view((prefix * b.dtype().size_of()) as u64, tail * cols)
                    .with_shape(vec![tail, cols])?,
            ))
        };
        let (x, xt) = split(input)?;
        let (y, yt) = split(out)?;
        dense(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            &x,
            weights,
            &y,
        )?;
        last(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            &xt,
            weights,
            &yt,
        )?;
        Ok(())
    }
}

pub(super) struct Served {
    pub(super) split: usize,
    pub(super) graft: Option<graft::Bound>,
    periods: Periods,
    codes: MlxBuffer,
    scales: MlxBuffer,
    biases: MlxBuffer,
}

impl Served {
    pub(super) fn load(
        cfg: &Deepseek4Config,
        weights: &Deepseek4Weights,
        ctx: &mut GpuContext,
        graft: Option<graft::Bank>,
        context: usize,
    ) -> Result<Self> {
        let layers = &cfg.layer_plans;
        let split=layers.iter().rposition(|plan| matches!(plan,LayerPlan::Flash1017 {attention:Some(a),..} if a.kv==Source::Produce)).context("missing final V4.1 KV producer")?;
        ensure!(
            split > 0
                && split + 3 <= layers.len()
                && layers[split..].iter().all(|p| p.ratio() == 1
                    && matches!(
                        p,
                        LayerPlan::Flash1017 {
                            engram_slot: None,
                            ..
                        }
                    )),
            "incompatible V4.1 CED decoder"
        );
        let w = weights.raw_matrix_ref("output.weight")?.buffer;
        let (n, k) = (cfg.vocab_size as usize, cfg.hidden_size as usize);
        ensure!(
            w.dtype() == DType::BF16 && w.shape() == [n, k] && k % 64 == 0,
            "expected a dense BF16 Flash-1017 head"
        );
        let device = ctx.device();
        let codes = alloc_persistent(device, DType::U32, vec![n, k / 4], "Head8 weights")?;
        let scales = alloc_persistent(device, DType::BF16, vec![n, k / 64], "Head8 scales")?;
        let biases = alloc_persistent(device, DType::BF16, vec![n, k / 64], "Head8 offsets")?;
        let invalid = device.alloc_buffer(4, DType::U32, vec![1])?;
        let (executor, registry) = ctx.split();
        let device = executor.device();
        let mut session = executor
            .begin()
            .map(crate::inference::native_observation::session)?;
        let encoded = dispatch_deepseek41_head_quantize(
            session.encoder_mut(),
            registry,
            device,
            w,
            &codes,
            &scales,
            &biases,
            &invalid,
        );
        session.finish()?;
        encoded?;
        ensure!(
            invalid.as_slice::<u32>()?[0] == 0,
            "invalid V4.1 vocabulary weight"
        );
        tracing::info!(
            split,
            rows = n,
            width = k,
            "Flash-1017 CED, served attention and affine Head8 ready"
        );
        Ok(Self {
            split,
            periods: Periods::load(device, cfg)?,
            graft: graft.map(|bank| bank.bind(device, context)).transpose()?,
            codes,
            scales,
            biases,
        })
    }
}

impl Encode<'_, '_> {
    pub(super) fn vocabulary(
        &mut self,
        normalized: &MlxBuffer,
        output: HeadOutput,
    ) -> Result<MlxBuffer> {
        let Some(h) = self.served else {
            return self.linear(normalized, "output.weight", false, false);
        };
        let shape = vec![self.rows, self.cfg.vocab_size as usize];
        let out = match output {
            HeadOutput::Owned => alloc_persistent(self.device, DType::F32, shape, "Head8 logits")?,
            HeadOutput::ProposalScratch { .. } => {
                alloc(self.device, DType::F32, shape, "Head8 logits")?
            }
        };
        self.session.barrier_between(
            &[normalized, &h.codes, &h.scales, &h.biases],
            &[self.invalid, &out],
        );
        dispatch_deepseek41_head(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            normalized,
            &h.codes,
            &h.scales,
            &h.biases,
            self.invalid,
            &out,
        )?;
        Ok(out)
    }
}

// The served rotary kernels consume periods, not precomputed host sin/cos.
// B2 reduces the exponent into [-1/2,1/2] before the single-precision
// exponential. Use libm, not platform libSystem or LLVM-folded expf:
// one ULP in the period can change even a BF16-rotated query.
fn served_power(base: f32, index: usize) -> f32 {
    let exponent = index as f32 / 32.;
    if index == 16 {
        base.sqrt()
    } else if index < 16 {
        libm::expf(exponent * libm::logf(base))
    } else {
        libm::expf((exponent - 1.) * libm::logf(base)) * base
    }
}
fn fill_periods(
    out: &mut [f32],
    base: f32,
    original: u32,
    scale: f32,
    fast: f32,
    slow: f32,
) -> Result<()> {
    let correction = |beta: f32| {
        32.0 * (f64::from(original) / (f64::from(beta) * std::f64::consts::TAU)).ln()
            / f64::from(base).ln()
    };
    let bounds = (original > 0).then(|| {
        (
            correction(fast).floor().max(0.),
            correction(slow).ceil().min(63.),
        )
    });
    for (i, dst) in out.iter_mut().enumerate() {
        let mut freq = 1. / served_power(base, i);
        if let Some((low, high)) = bounds {
            let blend = 1. - ((i as f64 - low) / (high - low).max(0.001)).clamp(0., 1.) as f32;
            freq = freq / scale * (1. - blend) + freq * blend;
        }
        *dst = 1. / freq;
        ensure!(dst.is_finite() && *dst > 0., "invalid served rotary period");
    }
    Ok(())
}

struct Periods {
    plain: MlxBuffer,
    compressed: MlxBuffer,
}
impl Periods {
    fn load(device: &MlxDevice, cfg: &Deepseek4Config) -> Result<Self> {
        use super::super::forward_support::alloc_host_input;
        let table = |base: f32, original: u32| -> Result<MlxBuffer> {
            let mut out = alloc_host_input(device, DType::F32, vec![32], "V4.1 rotary periods")?;
            fill_periods(
                out.as_mut_slice::<f32>()?,
                base,
                original,
                cfg.rope_factor,
                cfg.yarn_beta_fast,
                cfg.yarn_beta_slow,
            )?;
            Ok(out)
        };
        Ok(Self {
            plain: table(cfg.rope_theta, 0)?,
            compressed: table(cfg.compress_rope_theta, cfg.original_context_length)?,
        })
    }
}
impl Rotary {
    pub(super) fn for_forward(
        device: &MlxDevice,
        cfg: &Deepseek4Config,
        start: usize,
        rows: usize,
        served: bool,
    ) -> Result<Self> {
        if !served {
            return Self::new(device, cfg, start, rows);
        }
        let phases = |n| alloc(device, DType::F32, vec![n, 64], "served rotary phases");
        let pairs = (start + rows) / 2 - start / 2;
        Ok(Self {
            base: phases(rows)?,
            compressed: phases(rows)?,
            pairs: (pairs > 0).then(|| phases(pairs)).transpose()?,
        })
    }
}
impl Encode<'_, '_> {
    pub(super) fn prepare_phases(&mut self, rotary: &Rotary, start: usize) -> Result<()> {
        use mlx_native::ops::deepseek41_served_phases::dispatch_deepseek41_served_phases;
        let Some(served) = self.served else {
            return Ok(());
        };
        let mut launch = |periods: &MlxBuffer, out: &MlxBuffer, ratio| -> Result<()> {
            self.session.barrier_between(&[periods], &[out]);
            dispatch_deepseek41_served_phases(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                periods,
                out,
                start.try_into()?,
                ratio,
            )?;
            Ok(())
        };
        launch(&served.periods.plain, &rotary.base, 1)?;
        if matches!(self.weights, GraphWeights::Target(_)) {
            launch(&served.periods.compressed, &rotary.compressed, 1)?;
            if let Some(pairs) = &rotary.pairs {
                launch(&served.periods.compressed, pairs, 2)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn rotary_periods_match_the_served_f32_exponent_order() -> Result<()> {
        // Both complete forward period tables from B2 buildRope, little-endian.
        let mut digest = Sha256::new();
        for (base, original) in [(10_000., 0), (160_000., 65_536)] {
            let mut table = [0.; 32];
            fill_periods(&mut table, base, original, 16., 32., 1.)?;
            for period in table {
                digest.update(period.to_le_bytes());
            }
        }
        assert_eq!(
            hex::encode(digest.finalize()),
            "458be271699cdad0f52ce3d9c19d412c2de8f679f8ce086edb0b332fa7060260"
        );
        Ok(())
    }
}
