//! V4.1 carries just the pre-mix across sublayers. Post and combination
//! coefficients belong to the sublayer that produced them.

use super::*;
pub(super) use mlx_native::ops::deepseek41_served_hc::ServedHcExpand as Expansion;
use mlx_native::ops::deepseek41_engram::dispatch_deepseek41_engram_gate_bf16;
use mlx_native::ops::deepseek41_hc::{
    dispatch_hc_dspark_split_sinkhorn, dispatch_hc_post, dispatch_hc_pre, dispatch_hc_split_sinkhorn,
};
use mlx_native::ops::deepseek41_rms::{dispatch_deepseek41_rms, RmsOperand};
use mlx_native::ops::deepseek41_served_hc::{
    dispatch_served_hc_decode_input, dispatch_served_hc_dot, dispatch_served_hc_ffn_split,
    dispatch_served_hc_post, dispatch_served_hc_pre, dispatch_served_hc_split_sinkhorn,
    dispatch_served_hc_split_tracked,
};
use mlx_native::ops::deepseek41_served_norm::{
    dispatch_deepseek41_served_collapse_norm_into, CollapseNormOutput,
};
use mlx_native::ops::deepseek_hyper_connection::DEEPSEEK_HC_MULT as LANES;

const MIX_WIDTH: usize = (2 + LANES) * LANES;

pub(super) struct DecodeInput<'a> {
    pub(super) residual: &'a MlxBuffer,
    pub(super) weight: &'a MlxBuffer,
    pub(super) previous: &'a MlxBuffer,
    pub(super) norm: &'a MlxBuffer,
    pub(super) mixes: &'a MlxBuffer,
    pub(super) output: &'a MlxBuffer,
    pub(super) ffn: bool,
}

impl Encode<'_, '_> {
    pub(super) fn collapse(
        &mut self,
        residual: &MlxBuffer,
        pre_mix: &MlxBuffer,
    ) -> Result<MlxBuffer> {
        let hidden = self.shape.hidden_dim();
        let collapsed = alloc(
            self.device,
            DType::F32,
            vec![self.rows, hidden],
            "HC collapse",
        )?;
        self.session
            .barrier_between(&[residual, pre_mix], &[&collapsed]);
        let dispatch = if self.served.is_some() {
            dispatch_served_hc_pre
        } else {
            dispatch_hc_pre
        };
        dispatch(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            residual,
            pre_mix,
            &collapsed,
            u32::try_from(self.rows)?,
            hidden as u32,
        )?;
        Ok(collapsed)
    }

    pub(super) fn hc_pre(
        &mut self,
        layer: usize,
        sub: &str,
        residual: &MlxBuffer,
        previous: &MlxBuffer,
        next: &MlxBuffer,
    ) -> Result<(MlxBuffer, MlxBuffer, MlxBuffer)> {
        let wide = (true, false);
        let (x, _, post, comb) =
            self.hc_pre_with(layer, sub, residual, previous, next, wide, Self::decode_input)?;
        Ok((x, post, comb))
    }

    pub(super) fn decode_input(&mut self, input: &DecodeInput<'_>) -> Result<()> {
        self.session.barrier_between(
            &[input.residual, input.weight, input.previous, input.norm],
            &[input.mixes, input.output],
        );
        dispatch_served_hc_decode_input(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            input.residual,
            input.weight,
            input.previous,
            input.norm,
            input.mixes,
            input.output,
            self.cfg.rms_norm_eps,
            input.ffn,
        )?;
        Ok(())
    }

    /// `forms` names the storage that the caller's kernels read: F32, BF16 or
    /// both. The first buffer is F32 if that was asked for; the second is the
    /// BF16 form beside it. Only the compact prompt path can leave out F32.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_pre_with(
        &mut self,
        layer: usize,
        sub: &str,
        residual: &MlxBuffer,
        previous: &MlxBuffer,
        next: &MlxBuffer,
        (wide, packed): (bool, bool),
        prepare: impl FnOnce(&mut Self, &DecodeInput<'_>) -> Result<()>,
    ) -> Result<(MlxBuffer, Option<MlxBuffer>, MlxBuffer, MlxBuffer)> {
        let hidden = self.shape.hidden_dim();
        ensure!(
            residual.shape() == [self.rows, LANES, hidden]
                && (residual.dtype() == DType::F32
                    || (self.served.is_some() && self.rows > 6 && residual.dtype() == DType::BF16))
                && u32::try_from(residual.element_count()).is_ok(),
            "invalid V4.1 HC stream dtype, layout or indexing extent"
        );
        let prefix = format!("blk.{layer}.hc_{sub}");
        let decode = self.served.is_some()
            && matches!(self.shape, DeepSeek41Shape::Main(_))
            && self.rows <= 6
            && self.floor.is_none();
        let norm_name = format!("blk.{layer}.{sub}_norm.weight");
        let mut decoded = None;
        let mixes = if self.served.is_some() {
            let weight = self.weights.raw_matrix(&format!("{prefix}_fn.weight"))?;
            let mixes = alloc(
                self.device,
                DType::F32,
                vec![self.rows, MIX_WIDTH],
                "served HC projections",
            )?;
            if decode {
                // The current input uses the previous pre-mix, independent
                // of all 24 coefficients being projected for the next one.
                let norm = self.weights.f32_state(&norm_name)?;
                let output = alloc(self.device, DType::F32, vec![self.rows, hidden], &norm_name)?;
                prepare(self, &DecodeInput {
                    residual,
                    weight,
                    previous,
                    norm,
                    mixes: &mixes,
                    output: &output,
                    ffn: sub == "ffn",
                })?;
                decoded = Some(output);
            } else {
                self.session.barrier_between(&[residual, weight], &[&mixes]);
                dispatch_served_hc_dot(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    residual,
                    weight,
                    &mixes,
                    self.cfg.rms_norm_eps,
                )?;
            }
            mixes
        } else {
            let flat = residual.with_shape(vec![self.rows, LANES * hidden])?;
            let projection = self.linear(&flat, &format!("{prefix}_fn.weight"), false, false)?;
            scale_projection(
                self.session,
                self.registry,
                self.device,
                &flat,
                &projection,
                self.cfg.rms_norm_eps,
            )?
        };
        let scale = self.weights.f32_state(&format!("{prefix}_scale.weight"))?;
        let base = self.weights.f32_state(&format!("{prefix}_base.weight"))?;
        let post = alloc(self.device, DType::F32, vec![self.rows, LANES], "HC post")?;
        let comb = alloc(
            self.device,
            DType::F32,
            vec![self.rows, LANES, LANES],
            "HC comb",
        )?;
        // The next projection uses the previous pre-mix, not the new split.
        // The first dependent expansion tracks post and comb. Trace blits do not.
        let overlap = decode && (self.rows == 1 || self.device.name() == "Apple M5 Ultra");
        #[cfg(test)]
        let overlap = overlap && !trace::capturing();
        if overlap {
            dispatch_served_hc_split_tracked(
                self.session,
                self.registry,
                self.device,
                &mixes,
                scale,
                base,
                next,
                &post,
                &comb,
                self.rows as u32,
                sub == "ffn",
            )?;
        } else {
            self.session
                .barrier_between(&[&mixes, scale, base], &[next, &post, &comb]);
            let dispatch = if decode && sub == "ffn" {
                dispatch_served_hc_ffn_split
            } else if self.served.is_some() {
                dispatch_served_hc_split_sinkhorn
            } else if matches!(self.shape, DeepSeek41Shape::Dspark) {
                dispatch_hc_dspark_split_sinkhorn
            } else {
                dispatch_hc_split_sinkhorn
            };
            dispatch(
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
        }

        #[cfg(test)]
        {
            for (name, view) in [
                ("mixes", &mixes),
                ("scale", scale),
                ("base", base),
                ("post", &post),
                ("comb", &comb),
            ] {
                trace::hold(&format!("{prefix}.{name}"), view)?;
            }
            trace::snapshot(self, &format!("{prefix}.next"), next)?;
            if sub == "attn" {
                trace::snapshot(self, &format!("{prefix}.previous"), previous)?;
            }
        }
        let mut beside = None;
        let normalized = match decoded {
            Some(output) => output,
            // Only the compact prompt path carries a BF16 residual. Preserve
            // the collapse rounding boundary without materializing it in F32.
            None if residual.dtype() == DType::BF16
                && matches!(self.shape, DeepSeek41Shape::Main(_))
                && (self.rows == 512 || self.rows >= 2048) =>
            {
                let weight = self.weights.f32_state(&norm_name)?;
                let make = |kind| alloc(self.device, kind, vec![self.rows, hidden], &norm_name);
                let out = make(if wide || !packed { DType::F32 } else { DType::BF16 })?;
                if wide && packed {
                    beside = Some(make(DType::BF16)?);
                }
                self.session.barrier_between(
                    &[residual, previous, weight],
                    &[&out, beside.as_ref().unwrap_or(&out)],
                );
                let output = match &beside {
                    Some(narrow) => CollapseNormOutput::Both(&out, narrow),
                    None if out.dtype() == DType::BF16 => CollapseNormOutput::Bf16(&out),
                    None => CollapseNormOutput::F32(&out),
                };
                dispatch_deepseek41_served_collapse_norm_into(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    residual,
                    previous,
                    weight,
                    output,
                    self.cfg.rms_norm_eps,
                )?;
                out
            }
            None => {
                let input = self.collapse(residual, previous)?;
                self.norm(&input, &norm_name)?
            }
        };
        Ok((normalized, beside, post, comb))
    }

    pub(super) fn hc_output(&self, residual: &MlxBuffer) -> Result<MlxBuffer> {
        alloc(
            self.device,
            residual.dtype(),
            vec![self.rows, LANES, self.shape.hidden_dim()],
            "HC expansion",
        )
    }

    pub(super) fn hc_post(
        &mut self,
        residual: &MlxBuffer,
        y: &MlxBuffer,
        post: &MlxBuffer,
        comb: &MlxBuffer,
    ) -> Result<MlxBuffer> {
        let output = self.hc_output(residual)?;
        self.hc_post_into(residual, y, post, comb, &output)?;
        Ok(output)
    }

    pub(super) fn hc_post_into(
        &mut self,
        residual: &MlxBuffer,
        y: &MlxBuffer,
        post: &MlxBuffer,
        comb: &MlxBuffer,
        output: &MlxBuffer,
    ) -> Result<()> {
        self.session
            .barrier_between(&[y, residual, post, comb], &[output]);
        let dispatch = if self.served.is_some() {
            dispatch_served_hc_post
        } else {
            dispatch_hc_post
        };
        dispatch(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            y,
            residual,
            post,
            comb,
            output,
            u32::try_from(self.rows)?,
            self.shape.hidden_dim() as u32,
        )?;
        Ok(())
    }

    pub(super) fn forward_logits(
        &mut self,
        residual: &MlxBuffer,
        pre_mix: &MlxBuffer,
    ) -> Result<MlxBuffer> {
        let input = self.collapse(residual, pre_mix)?;
        let normalized = self.norm(&input, "output_norm.weight")?;
        self.vocabulary(&normalized, HeadOutput::Owned)
    }

    /// Buffers for `rows` rows of what `inject_engram` allocates, so that a
    /// layer which has none yet does not wait for new memory. `scratch` must
    /// be between two layers.
    pub(super) fn engram_room(
        &self,
        scratch: &mut MlxBufferPool,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let hidden = self.shape.hidden_dim();
        let (full, half) = (DType::F32.size_of(), DType::BF16.size_of());
        let (stream, kv) = (LANES * hidden, (LANES + 1) * hidden);
        for bytes in [width * full, kv * full, kv * half, stream * half] {
            // The pool hands out powers of two.
            let bytes = (rows * bytes).next_power_of_two();
            // SAFETY: as for all layer scratch, producers write it first.
            let buffer =
                unsafe { self.device.alloc_buffer_for_overwrite(bytes, DType::U8, vec![bytes]) }?;
            scratch.register_existing(self.device, &buffer)?;
            scratch.release(buffer);
        }
        Ok(())
    }

    pub(super) fn inject_engram(
        &mut self,
        layer: usize,
        residual: &MlxBuffer,
        gathered: &MlxBuffer,
        text_mask: Option<&MlxBuffer>,
    ) -> Result<MlxBuffer> {
        ensure!(
            gathered.dtype() == DType::BF16
                && matches!(gathered.shape(), [rows, _] if *rows == self.rows)
                && residual.shape() == [self.rows, LANES, self.shape.hidden_dim()],
            "invalid V4.1 Engram gather or stream layout"
        );
        let input = self.f32(gathered)?;
        // wkv has an FP8 source. Round the completed projection directly
        // into the gate's BF16 binding, not an intermediate F32 stream.
        let kv = self.linear(
            &input,
            &format!("blk.{layer}.engram_kv.weight"),
            true,
            false,
        )?;
        let projected = self.bf16(&kv)?;
        let packed;
        let stream = if residual.dtype() == DType::BF16 {
            residual
        } else {
            packed = self.bf16(residual)?;
            &packed
        };
        let weight = self
            .weights
            .f32_state(&format!("blk.{layer}.engram_gate.weight"))?;
        let injected = engram_gate(
            self.session,
            self.registry,
            self.device,
            stream,
            &projected,
            weight,
            text_mask,
            self.cfg.rms_norm_eps,
            self.served.is_some(),
        )?;
        if residual.dtype() == DType::BF16 {
            Ok(injected)
        } else {
            self.f32(&injected)
        }
    }
}

/// model.py:953–957 computes a single statistic across *all* lanes, then
/// scales the completed F32 dot products. Normalizing before the dot changes
/// the reduction operands; normalizing each lane changes the statistic.
fn scale_projection(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    flat: &MlxBuffer,
    projection: &MlxBuffer,
    epsilon: f32,
) -> Result<MlxBuffer> {
    let rows = flat.shape()[0];
    let mixes = alloc(device, DType::F32, vec![rows, MIX_WIDTH], "HC mixes")?;
    session.barrier_between(&[flat, projection], &[&mixes]);
    dispatch_deepseek41_rms(
        session.encoder_mut(),
        registry,
        device,
        flat,
        RmsOperand::HcProjection(projection),
        &mixes,
        epsilon,
    )?;
    Ok(mixes)
}

#[allow(clippy::too_many_arguments)]
fn engram_gate(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    stream: &MlxBuffer,
    projected: &MlxBuffer,
    weight: &MlxBuffer,
    text_mask: Option<&MlxBuffer>,
    epsilon: f32,
    served: bool,
) -> Result<MlxBuffer> {
    let rows = stream.shape()[0];
    let hidden = stream.shape()[2];
    let shape = vec![1, rows, LANES, hidden];
    let input = stream.with_shape(shape.clone())?;
    let kv = projected.with_shape(vec![1, rows, (LANES + 1) * hidden])?;
    let output = alloc(device, DType::BF16, shape, "Engram gated stream")?;
    match text_mask {
        Some(mask) => session.barrier_between(&[&input, &kv, weight, mask], &[&output]),
        None => session.barrier_between(&[&input, &kv, weight], &[&output]),
    }
    let dispatch = if served {
        mlx_native::ops::deepseek41_engram::dispatch_deepseek41_engram_served
    } else {
        dispatch_deepseek41_engram_gate_bf16
    };
    dispatch(
        session.encoder_mut(),
        registry,
        device,
        &input,
        &kv,
        weight,
        text_mask,
        &output,
        epsilon,
    )?;
    Ok(output.with_shape(vec![rows, LANES, hidden])?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::gpu::GpuContext;
    use half::bf16;

    const H: usize = DeepSeek41Shape::MAIN.hidden_dim();

    #[test]
    fn real_width_hc_scales_all_24_mixes_by_one_full_stream_statistic_per_row() -> Result<()> {
        let _gpu = crate::inference::hf2q_gpu_test_lock();
        let mut context = GpuContext::new()?;
        let (executor, registry) = context.split();
        let device = executor.device();
        let mut flat = alloc(device, DType::F32, vec![2, LANES * H], "stream")?;
        // With eps = 1/16 these unequal lane energies give exact RMS 1 and 2.
        for (lane, value) in flat
            .as_logical_mut_slice::<f32>()?
            .chunks_exact_mut(H)
            .zip([0.5, 1.5, 1.0, 0.5, 1.5, 1.5, 1.5, 3.0])
        {
            lane.fill(value);
        }
        let mut projection = alloc(device, DType::F32, vec![2, MIX_WIDTH], "projection")?;
        for (i, x) in projection
            .as_logical_mut_slice::<f32>()?
            .iter_mut()
            .enumerate()
        {
            *x = 1.0 + i as f32 / 1024.0;
        }
        let mut session = executor.begin()?;
        let mixes = scale_projection(&mut session, registry, device, &flat, &projection, 0.0625)?;
        session.finish()?;
        for (i, &x) in mixes.as_logical_slice::<f32>()?.iter().enumerate() {
            let rms = if i < MIX_WIDTH { 1.0 } else { 2.0 };
            assert_eq!(x, (1.0 + i as f32 / 1024.0) / rms, "mix {i}");
        }
        Ok(())
    }

    #[test]
    fn real_width_engram_normalizes_lanes_and_preserves_masked_rows() -> Result<()> {
        let _gpu = crate::inference::hf2q_gpu_test_lock();
        let mut context = GpuContext::new()?;
        let (executor, registry) = context.split();
        let device = executor.device();
        let mut stream = alloc(device, DType::BF16, vec![2, LANES, H], "stream")?;
        let mut kv = alloc(device, DType::BF16, vec![2, (LANES + 1) * H], "kv")?;
        let mut weight = alloc(device, DType::F32, vec![LANES, H], "gate")?;
        let mut mask = alloc(device, DType::U8, vec![1, 2], "mask")?;
        mask.as_logical_mut_slice::<u8>()?.copy_from_slice(&[1, 0]);
        // Positive, negative, exactly zero (near-cancelling update), and
        // sign-flipped by the folded q*k weight. Both rows share inputs.
        let streams = [1.0f32, -2.0, 0.5, 0.25];
        let keys = [0.5f32, 0.5, 0.0, -1.0];
        let weights = [1.0f32 / 64.0, 1.0 / 32.0, 0.5, -1.0 / 16.0];
        for (i, lane) in stream
            .as_logical_mut_slice::<bf16>()?
            .chunks_exact_mut(H)
            .enumerate()
        {
            lane.fill(bf16::from_f32(streams[i % LANES]));
        }
        for (i, lane) in kv
            .as_logical_mut_slice::<bf16>()?
            .chunks_exact_mut(H)
            .enumerate()
        {
            let j = i % (LANES + 1);
            lane.fill(bf16::from_f32(if j == LANES { -1.0 } else { keys[j] }));
        }
        for (lane, w) in weight
            .as_logical_mut_slice::<f32>()?
            .chunks_exact_mut(H)
            .zip(weights)
        {
            lane.fill(w);
        }
        let eps = 1e-6f32;
        for text_mask in [Some(&mask), None] {
            let mut session = executor.begin()?;
            let output = engram_gate(
                &mut session,
                registry,
                device,
                &stream,
                &kv,
                &weight,
                text_mask,
                eps,
                false,
            )?;
            session.finish()?;
            for (i, lane) in output
                .as_logical_slice::<bf16>()?
                .chunks_exact(H)
                .enumerate()
            {
                let j = i % LANES;
                let (x, k) = (streams[j], keys[j]);
                let rstd = (x * x + eps).sqrt().recip() * (k * k + eps).sqrt().recip();
                let dot = x * weights[j] * k * H as f32 * rstd * (H as f32).sqrt().recip();
                let root = dot.abs().max(1e-6).sqrt().copysign(dot);
                let expected = if text_mask.is_some() && i >= LANES {
                    x
                } else {
                    x - 1.0 / (1.0 + (-root).exp())
                };
                let bits = bf16::from_f32(expected).to_bits();
                assert!(lane.iter().all(|y| y.to_bits() == bits), "row/lane {i}");
            }
        }
        Ok(())
    }
}
