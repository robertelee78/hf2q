//! Reference dtype boundaries for the Flash-1017 graph. F32 graph storage
//! does not imply F32 precision across a BF16 producer/consumer boundary.

use mlx_native::ops::deepseek41_activation_quant::{
    dispatch_deepseek41_activation_fake_quant_bf16, DeepSeek41ActivationQuantLayout,
};
use mlx_native::ops::deepseek41_projection::{
    dispatch_deepseek41_block32, dispatch_deepseek41_dspark_projection,
    dispatch_deepseek41_projection,
};
use mlx_native::ops::deepseek41_rms::{dispatch_deepseek41_rms, RmsOperand};
use mlx_native::ops::dense_gemv_bf16::{dense_gemv_bf16_f32, dense_gemv_bf16_f32_tiled4};
use mlx_native::ops::dense_mm_bf16::DenseMmBf16F32Params;
use mlx_native::ops::elementwise::{cast, CastDirection};
use mlx_native::GgmlType;

use super::super::forward_support::alloc_persistent;
use super::*;

fn matrix_shape(shape: &[usize], name: &str) -> Result<(usize, usize)> {
    let &[rows, width] = shape else {
        anyhow::bail!("DeepSeek-V4.1 {name}: expected matrix, got {shape:?}");
    };
    Ok((rows, width))
}

impl Encode<'_, '_> {
    // Only the logical prefix is written when the last quantization tile is padded.
    fn cast_into(&mut self, x: &MlxBuffer, out: &MlxBuffer) -> Result<()> {
        let direction = match (x.dtype(), out.dtype()) {
            (DType::F32, DType::BF16) => CastDirection::F32ToBF16,
            (DType::BF16, DType::F32) => CastDirection::BF16ToF32,
            pair => anyhow::bail!("DeepSeek-V4.1 expected F32/BF16 cast, got {pair:?}"),
        };
        let count = x.element_count();
        ensure!(
            count <= u32::MAX as usize
                && x.data_byte_len() >= count * x.dtype().size_of()
                && out.data_byte_len() >= count * out.dtype().size_of()
                && out.is_cpu_writable(),
            "DeepSeek-V4.1 invalid cast extent or destination"
        );
        self.session.barrier_between(&[x], &[out]);
        cast(
            self.session.encoder_mut(),
            self.registry,
            self.device.metal_device(),
            x,
            out,
            count,
            direction,
        )?;
        Ok(())
    }

    pub(super) fn bf16(&mut self, x: &MlxBuffer) -> Result<MlxBuffer> {
        let out = alloc(self.device, DType::BF16, x.shape().to_vec(), "BF16 cast")?;
        self.cast_into(x, &out)?;
        Ok(out)
    }

    pub(super) fn f32(&mut self, x: &MlxBuffer) -> Result<MlxBuffer> {
        let out = alloc(self.device, DType::F32, x.shape().to_vec(), "F32 cast")?;
        self.cast_into(x, &out)?;
        Ok(out)
    }

    pub(super) fn rounded(&mut self, x: &MlxBuffer) -> Result<MlxBuffer> {
        let rounded = self.bf16(x)?;
        self.f32(&rounded)
    }

    // A fresh projection or norm has no other reader of its unrounded values.
    fn round_owned(&mut self, out: MlxBuffer) -> Result<MlxBuffer> {
        let rounded = self.bf16(&out)?;
        self.cast_into(&rounded, &out)?;
        Ok(out)
    }

    fn quantize_tiles(
        &mut self,
        x: &MlxBuffer,
        out: &MlxBuffer,
        layout: DeepSeek41ActivationQuantLayout,
    ) -> Result<()> {
        self.cast_into(x, out)?;
        #[cfg(test)]
        trace::planes(self, out, layout)?;
        self.session
            .barrier_between(&[out, self.invalid], &[out, self.invalid]);
        dispatch_deepseek41_activation_fake_quant_bf16(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            out,
            self.invalid,
            layout,
        )?;
        Ok(())
    }

    /// Write native-width rows directly into a BF16 cache or staging view.
    pub(super) fn quant_bf16_into(
        &mut self,
        x: &MlxBuffer,
        format: DeepSeek41ActivationFormat,
        out: &MlxBuffer,
    ) -> Result<()> {
        let (rows, width) = matrix_shape(x.shape(), "activation")?;
        ensure!(
            out.dtype() == DType::BF16 && out.shape() == x.shape(),
            "DeepSeek-V4.1 expected BF16 activation destination {:?}, got {} {:?}",
            x.shape(),
            out.dtype(),
            out.shape()
        );
        let layout = DeepSeek41ActivationQuantLayout::new(format, rows, width)?;
        self.quantize_tiles(x, out, layout)
    }

    pub(super) fn quant_bf16(
        &mut self,
        x: &MlxBuffer,
        format: DeepSeek41ActivationFormat,
    ) -> Result<MlxBuffer> {
        use DeepSeek41ActivationFormat::*;

        let &width = x.shape().last().context("missing activation width")?;
        ensure!(
            width > 0 && width.is_multiple_of(format.block_size()),
            "DeepSeek-V4.1 {format:?} would span activation rows of width {width}"
        );
        // Each native group is independent. Re-tile whole blocks, not values:
        // this also covers the oracle's 1024-wide hidden and 128-wide Q/Engram
        // inputs, which are not standalone native FP8 dispatch widths.
        let tile = match format {
            Fp8E4m3E8m0Block32 if width < 512 || width.is_multiple_of(512) => 512,
            Fp8E4m3E8m0Block32 => width,
            Mxfp4E2m1E8m0Block32 => 128,
            KvFp4E2m1E4m3Block16 => 512,
        };
        let count = x.element_count();
        let rows = count.div_ceil(tile);
        let layout = DeepSeek41ActivationQuantLayout::new(format, rows, tile)?;
        let padded = !count.is_multiple_of(tile);
        // The native op examines every block, including padding, for nonfinite
        // inputs. Use a zeroed allocation rather than uninitialized pool bytes
        // for an incomplete tile; its extra blocks never enter the result.
        let out = if padded {
            alloc_persistent(
                self.device,
                DType::BF16,
                vec![rows, tile],
                "padded activation",
            )?
        } else {
            alloc(self.device, DType::BF16, vec![rows, tile], "activation")?
        };
        self.quantize_tiles(x, &out, layout)?;
        if padded {
            Ok(out.slice_view(0, count).with_shape(x.shape().to_vec())?)
        } else if out.shape() != x.shape() {
            Ok(out.with_shape(x.shape().to_vec())?)
        } else {
            Ok(out)
        }
    }

    pub(super) fn fake_quant(
        &mut self,
        x: &MlxBuffer,
        format: DeepSeek41ActivationFormat,
    ) -> Result<MlxBuffer> {
        let quantized = self.quant_bf16(x, format)?;
        self.f32(&quantized)
    }

    /// BF16 [n,k] weights, F32 [rows,k] operands and unrounded F32 result.
    /// Unlike the tensor GEMM, the row kernels do not narrow the F32 operand.
    pub(super) fn dense_bf16_into(
        &mut self,
        x: &MlxBuffer,
        weight: &MlxBuffer,
        out: &MlxBuffer,
    ) -> Result<()> {
        let (rows, k) = matrix_shape(x.shape(), "projection input")?;
        let (n, width) = matrix_shape(weight.shape(), "BF16 weight")?;
        ensure!(
            k == width,
            "DeepSeek-V4.1 BF16 projection K: {k} vs {width}"
        );
        ensure!(
            out.shape() == [rows, n] && out.is_cpu_writable(),
            "DeepSeek-V4.1 expected writable projection destination [{rows},{n}]"
        );
        let params = DenseMmBf16F32Params {
            m: rows.try_into()?,
            n: n.try_into()?,
            k: k.try_into()?,
            src0_batch: 1,
            src1_batch: 1,
        };
        self.session.barrier_between(&[x, weight], &[out]);
        let dispatch = if rows == 1 {
            dense_gemv_bf16_f32
        } else {
            dense_gemv_bf16_f32_tiled4
        };
        dispatch(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            weight,
            x,
            out,
            &params,
        )?;
        Ok(())
    }

    /// Input quantization is a property of the source linear, not GGUF storage.
    /// An already quantized shared input need not be quantized a second time.
    pub(super) fn linear(
        &mut self,
        x: &MlxBuffer,
        name: &str,
        fp8_input: bool,
        round_output: bool,
    ) -> Result<MlxBuffer> {
        let weight = self.weights.raw_matrix_ref(name)?;
        let (rows, k) = matrix_shape(x.shape(), "linear input")?;
        let (n, width) = matrix_shape(weight.shape, name)?;
        ensure!(
            x.dtype() == DType::F32 && k == width,
            "DeepSeek-V4.1 {name}: expected F32 [rows,{width}], got {} {:?}",
            x.dtype(),
            x.shape()
        );
        let quantized;
        let input = if fp8_input {
            quantized = self.fake_quant(x, DeepSeek41ActivationFormat::Fp8E4m3E8m0Block32)?;
            #[cfg(test)]
            trace::quant(name, x, &quantized)?;
            &quantized
        } else {
            x
        };
        let out = alloc(self.device, DType::F32, vec![rows, n], name)?;
        // Preserve the reference reduction for control projections and
        // unquantized BF16 inputs. A single BF16 tie before indexer K norm
        // can change the published key even when this append's logits match.
        // DSpark's block is a matrix even for a single committed token.
        // Its F32 controls and decoded FP8 linears use matrix reduction
        // order, but the shared vocabulary head remains a target projection.
        if matches!(self.weights, GraphWeights::Draft(_)) && name != "output.weight" {
            self.session
                .barrier_between(&[input, weight.buffer], &[&out]);
            dispatch_deepseek41_dspark_projection(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                input,
                weight.buffer,
                &out,
            )
            .with_context(|| format!("encode DSpark matrix projection {name}"))?;
        } else if !fp8_input && (!round_output || weight.ggml_type == GgmlType::BF16) {
            self.session
                .barrier_between(&[input, weight.buffer], &[&out]);
            dispatch_deepseek41_projection(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                input,
                weight.buffer,
                &out,
            )
            .with_context(|| format!("encode V4.1 ordered projection {name}"))?;
        } else if weight.ggml_type == GgmlType::BF16 {
            self.dense_bf16_into(input, weight.buffer, &out)
                .with_context(|| format!("encode DeepSeek-V4.1 {name}"))?;
        } else {
            ensure!(
                weight.ggml_type == GgmlType::F32,
                "unsupported Flash projection {name}"
            );
            self.session
                .barrier_between(&[input, weight.buffer], &[&out]);
            dispatch_deepseek41_block32(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                input,
                weight.buffer,
                &out,
            )
            .with_context(|| format!("encode V4.1 block projection {name}"))?;
        }
        let out = if round_output {
            self.round_owned(out)?
        } else {
            out
        };
        #[cfg(test)]
        if fp8_input || name.ends_with("_shexp.weight") {
            trace::hold(&format!("{name}.result"), &out)?;
        }
        Ok(out)
    }

    pub(super) fn norm(&mut self, x: &MlxBuffer, name: &str) -> Result<MlxBuffer> {
        let (rows, width) = matrix_shape(x.shape(), "RMSNorm input")?;
        let weight = self.weights.f32_state(name)?;
        ensure!(
            x.dtype() == DType::F32 && weight.shape() == [width],
            "DeepSeek-V4.1 {name}: incompatible RMSNorm input {} {:?} and scale {:?}",
            x.dtype(),
            x.shape(),
            weight.shape()
        );
        let out = alloc(self.device, DType::F32, vec![rows, width], name)?;
        self.session.barrier_between(&[x, weight], &[&out]);
        dispatch_deepseek41_rms(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            x,
            RmsOperand::Weights(weight),
            &out,
            self.cfg.rms_norm_eps,
        )?;
        let out = self.round_owned(out)?;
        #[cfg(test)]
        {
            trace::hold(&format!("{name}.input"), x)?;
            trace::hold(&format!("{name}.output"), &out)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::*;
    use crate::inference::models::deepseek4::residency_tests::{open_fixture, tiny_config};
    use crate::serve::gpu::GpuContext;

    #[test]
    fn real_width_projection_norm_and_fp8_boundaries() -> Result<()> {
        const K: usize = 5120;
        const N: usize = 32;
        const ROWS: usize = 3;
        let _gpu = crate::inference::hf2q_gpu_test_lock();
        let mut ctx = GpuContext::new()?;
        let device = ctx.device().clone();
        // Reuse the resident unit-scale fixture for output_norm only.
        let mut cfg = tiny_config();
        cfg.hidden_size = K as u32;
        cfg.hidden_size_out = 4 * cfg.hidden_size;
        cfg.rms_norm_eps = 0.25;
        let (_directory, gguf) = open_fixture(&cfg, false, false);
        let weights = Deepseek4Weights::load_from_gguf(&gguf, &cfg, device.clone())?;
        let rotary = Rotary::new(&device, &cfg, 0, ROWS)?;
        let invalid = device.alloc_buffer(4, DType::U32, vec![1])?;
        let mut x = alloc(&device, DType::F32, vec![ROWS, K], "input")?;
        // Just above an E4M3 midpoint. BF16 first makes this an exact tie.
        let values = [1.0 + 33.0 / 512.0, -0.5, 0.25];
        for (row, value) in x.as_mut_slice::<f32>()?.chunks_exact_mut(K).zip(values) {
            row.fill(value);
        }
        let mut w = device.alloc_buffer(N * K * 2, DType::BF16, vec![N, K])?;
        for (i, row) in w.as_mut_slice::<u16>()?.chunks_exact_mut(K).enumerate() {
            row[K - 1 - i] = bf16::from_f32((i + 1) as f32).to_bits();
        }
        let projected = alloc(&device, DType::F32, vec![ROWS, N], "projection")?;
        let serial = alloc(&device, DType::F32, vec![1, N], "serial projection")?;
        let (executor, registry) = ctx.split();
        let mut session = executor.begin()?;
        let mut encode = Encode {
            session: &mut session,
            registry,
            device: &device,
            cfg: &cfg,
            weights: GraphWeights::Target(&weights),
            shape: DeepSeek41Shape::Main,
            start: 0,
            rows: ROWS,
            invalid: &invalid,
            rotary: &rotary,
        };
        encode.dense_bf16_into(&x, &w, &projected)?;
        encode.dense_bf16_into(&x.slice_view(0, K).with_shape(vec![1, K])?, &w, &serial)?;
        let norm = encode.norm(&x, "output_norm.weight")?;
        let format = DeepSeek41ActivationFormat::Fp8E4m3E8m0Block32;
        let fp8 = encode.fake_quant(&x, format)?;
        // Three synthetic Q rows leave a partial native tile. Keep all three
        // logical dimensions, not the dispatch shape or the extra blocks.
        let q = x.slice_view(0, ROWS * 128).with_shape(vec![1, ROWS, 128])?;
        let quantized_q = encode.quant_bf16(&q, format)?;
        session.finish()?;

        assert_eq!(invalid.as_slice::<u32>()?, &[0]);
        assert_eq!(quantized_q.shape(), q.shape());
        assert!(quantized_q
            .as_logical_slice::<u16>()?
            .iter()
            .all(|&bits| bits == bf16::ONE.to_bits()));
        let actual = projected.as_slice::<f32>()?;
        assert_eq!(serial.as_slice::<f32>()?, &actual[..N]);
        for (r, value) in values.into_iter().enumerate() {
            for i in 0..N {
                assert_eq!(actual[r * N + i], value * (i + 1) as f32);
            }
            let scale = (value * value + cfg.rms_norm_eps).sqrt().recip();
            let expected = bf16::from_f32(value * scale).to_f32();
            let span = r * K..(r + 1) * K;
            assert!(norm.as_slice::<f32>()?[span.clone()]
                .iter()
                .all(|&v| v == expected));
            let quantized = [1.0, -0.5, 0.25][r];
            assert!(fp8.as_slice::<f32>()?[span].iter().all(|&v| v == quantized));
        }
        Ok(())
    }
}
