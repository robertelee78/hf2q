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
use mlx_native::ops::dense_mm_bf16::{dense_matmul_bf16_f32_tensor, DenseMmBf16F32Params};
use mlx_native::ops::elementwise::{cast, CastDirection};
use mlx_native::ops::row_exact_matvec::RowExactWeight;
use mlx_native::GgmlType;

use super::super::forward_support::alloc_persistent;
use super::*;
use mlx_native::ops::deepseek41_served_dense::{
    dispatch_deepseek41_served_dense, dispatch_deepseek41_served_dense_slice,
};
use mlx_native::ops::deepseek41_served_linear::dispatch_deepseek41_served_linear;
use mlx_native::ops::deepseek41_served_norm::{dispatch_deepseek41_served_norm, ServedNorm};
use mlx_native::ops::deepseek41_served_qmv::{
    dispatch_deepseek41_served_qmv, dispatch_deepseek41_served_shared_rows,
};

fn matrix_shape(shape: &[usize], name: &str) -> Result<(usize, usize)> {
    let &[rows, width] = shape else {
        anyhow::bail!("DeepSeek-V4.1 {name}: expected matrix, got {shape:?}");
    };
    Ok((rows, width))
}

/// Rows that are rounded to BF16, stored as F32 or as BF16. The other form is
/// made when a kernel first asks for it. Both hold the same values.
pub(super) struct ProjectionInput<'a> {
    source: &'a MlxBuffer,
    other: Option<MlxBuffer>,
}

impl<'a> ProjectionInput<'a> {
    pub(super) fn new(source: &'a MlxBuffer) -> Self {
        Self {
            source,
            other: None,
        }
    }

    pub(super) fn with_other(source: &'a MlxBuffer, other: Option<MlxBuffer>) -> Self {
        Self { source, other }
    }

    pub(super) fn source(&self) -> &'a MlxBuffer {
        self.source
    }

    pub(super) fn view(&mut self, graph: &mut Encode<'_, '_>, compact: bool) -> Result<&MlxBuffer> {
        if compact == (self.source.dtype() == DType::BF16) {
            return Ok(self.source);
        }
        Ok(match &mut self.other {
            Some(buf) => buf,
            slot if compact => slot.insert(graph.bf16(self.source)?),
            slot => slot.insert(graph.f32(self.source)?),
        })
    }
}

impl Encode<'_, '_> {
    // Only the logical prefix is written when the last quantization tile is padded.
    pub(super) fn cast_into(&mut self, x: &MlxBuffer, out: &MlxBuffer) -> Result<()> {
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
    pub(super) fn round_owned(&mut self, out: MlxBuffer) -> Result<MlxBuffer> {
        let rounded = self.bf16(&out)?;
        self.cast_into(&rounded, &out)?;
        Ok(out)
    }

    fn quantize_tiles(
        &mut self,
        out: &MlxBuffer,
        layout: DeepSeek41ActivationQuantLayout,
    ) -> Result<()> {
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

    /// RoPE has already rounded these rows to BF16. Quantize that exact
    /// binding, without a widening pass and a second BF16 destination.
    pub(super) fn quant_bf16_in_place(
        &mut self,
        out: &MlxBuffer,
        format: DeepSeek41ActivationFormat,
    ) -> Result<()> {
        let (rows, width) = matrix_shape(out.shape(), "activation")?;
        let layout = DeepSeek41ActivationQuantLayout::new(format, rows, width)?;
        self.quantize_tiles(out, layout)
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
        self.cast_into(x, &out)?;
        self.quantize_tiles(&out, layout)?;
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
        let dispatch = if self.served.is_some() && rows >= 8 {
            dense_matmul_bf16_f32_tensor
        } else if rows == 1 {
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
        self.linear_alloc(x, name, fp8_input, round_output, alloc)
    }

    pub(super) fn linear_alloc(
        &mut self,
        x: &MlxBuffer,
        name: &str,
        fp8_input: bool,
        round_output: bool,
        allocate: fn(&MlxDevice, DType, Vec<usize>, &str) -> Result<MlxBuffer>,
    ) -> Result<MlxBuffer> {
        self.linear_with_input(
            &mut ProjectionInput::new(x),
            name,
            fp8_input,
            round_output,
            allocate,
            &mut None,
        )
    }

    pub(super) fn linear_with_input(
        &mut self,
        operand: &mut ProjectionInput<'_>,
        name: &str,
        fp8_input: bool,
        round_output: bool,
        allocate: fn(&MlxDevice, DType, Vec<usize>, &str) -> Result<MlxBuffer>,
        expansion: &mut Option<hc::Expansion<'_>>,
    ) -> Result<MlxBuffer> {
        let x = operand.source;
        let (weight, source_type) = self.weights.projection_ref(name)?;
        let (rows, k) = matrix_shape(x.shape(), "linear input")?;
        let (n, width) = matrix_shape(weight.shape, name)?;
        ensure!(
            (x.dtype() == DType::F32 || (x.dtype() == DType::BF16 && self.served.is_some()))
                && k == width,
            "DeepSeek-V4.1 {name}: expected F32 [rows,{width}], got {} {:?}",
            x.dtype(),
            x.shape()
        );
        let quantized;
        let input = if fp8_input && self.served.is_none() {
            quantized = self.fake_quant(x, DeepSeek41ActivationFormat::Fp8E4m3E8m0Block32)?;
            #[cfg(test)]
            trace::quant(name, x, &quantized)?;
            &quantized
        } else {
            x
        };
        let out = allocate(self.device, DType::F32, vec![rows, n], name)?;
        // Preserve the reference reduction for control projections and
        // unquantized BF16 inputs. A single BF16 tie before indexer K norm
        // can change the published key even when this append's logits match.
        // The lossless MTP pack stores decoded MXFP8 as BF16. Dispatch by
        // source operation, not by the expanded matrix's storage width.
        let served = self.served.is_some();
        let decoded = source_type == GgmlType::F32;
        let target = matches!(self.weights, GraphWeights::Target(_));
        let shared = name.ends_with("_shexp.weight");
        let mxfp8 = served && (decoded || !target) && (fp8_input || shared);
        let short = mxfp8
            && target
            && self.floor.is_none()
            && rows <= 6
            // Main and index Q-B share the same striped reduction before
            // BF16 rounding. An index tie can change the selected KV set.
            && matches!(
                (k, n),
                (5120, 1280 | 512) | (1280, 4096 | 32768) | (8192, 5120)
            )
            && fp8_input
            && round_output;
        // Engram follows the quantized source linear even at decode width.
        // The gate consumes BF16, not a scalar block32 approximation.
        let engram = name.ends_with(".engram_kv.weight");
        // Both the exact packed companion and the dense fallback retain
        // the same eight-FMA vector fold across verification widths.
        let packed_engram = mxfp8
            && engram
            && self.floor.is_none()
            && rows <= 6
            && (rows == 1 || self.device.name() == "Apple M5 Ultra");
        let decode = match self.weights {
            GraphWeights::Target(weights) if short || packed_engram => weights.decode_weights(name),
            _ => None,
        };
        // The shared expert of a writing step adds up every row as if it were
        // alone. Files with MXFP4 experts do the same in their fused kernel.
        let writing = mxfp8 && target && shared && self.writing();
        // Unlike the paired target Q-A/KV projection, the standalone
        // DSpark window projection is too narrow for the striped kernel.
        // Retained verification rows 6..=11 still use the vector fold.
        let vector = mxfp8
            && (writing
                || (!target && n == 512 && rows < 12)
                || ((!target || shared) && rows <= 5)
                // Main Engram and retained draft FC need the same reduction
                // as one-row decode through the largest verification block.
                || ((engram || (!target && k == 15360)) && rows <= 6));
        let wide = mxfp8 && rows >= 6 && !short && !vector && n % 32 == 0 && k % 16 == 0;
        // Compressor spans retain their own split-K schedule even inside
        // a longer prefill. Only the gated pair consumes unrounded products.
        let control_weight = served
            && target
            && matches!(self.shape, DeepSeek41Shape::Main)
            && source_type == GgmlType::BF16
            && (name.ends_with(".attn_compressor_kv.weight")
                || name.ends_with(".attn_compressor_gate.weight")
                || name.ends_with(".indexer.proj.weight"));
        let control = control_weight
            && self.floor.is_none()
            && (rows <= 6 || (round_output && rows <= 15));
        let span = control_weight && (rows > 16 || (round_output && rows == 16));
        // The index query is projected per attention span. Its 4096 columns
        // split K through 128 rows; longer tails match the full-span fold.
        // Engram also runs per span but only changes reduction through 16.
        let tail = rows % SPAN;
        let split_tail = wide
            && rows > SPAN
            && tail != 0
            && ((engram && tail <= 16)
                || (tail <= 128 && name.ends_with(".indexer.attn_q_b.weight")));
        // Tap capture uses the decode fold, including a six-token verify.
        // Leave singleton, wider captures and inexact banks on the dense path.
        let tap = (k, n) == (15360, 5120) && (2..=6).contains(&rows);
        let draft_qmv = match self.weights {
            GraphWeights::Draft(draft)
                if vector
                    && round_output
                    && (tap
                        || (rows == 5
                            && matches!(
                                (k, n),
                                (1280, 32768) | (8192 | 2304, 5120) | (5120, 1280 | 2304)
                            ))) =>
            {
                draft.packed_projection(name)
            }
            _ => None,
        };
        // Pack once rather than once per output tile. Include the trained
        // Q-A/KV and shared gate/up slices even when stored separately.
        let suffix = target
            && (32..2048).contains(&rows)
            && matches!(
                (k, n),
                (5120, 512 | 1280 | 2304) | (1280, 32768) | (8192 | 2304, 5120)
            )
            && self.device.name() == "Apple M5 Ultra";
        let prefill = rows >= 2048
            && (n >= 4096 || (target && k == 5120 && matches!(n, 512 | 1280 | 2304)))
            && n % 64 == 0;
        let compact = (short || vector || wide)
            && !split_tail
            && (suffix || prefill)
            && weight.buffer.dtype() == DType::BF16;
        let input = if compact || x.dtype() == DType::BF16 {
            operand.view(self, compact)?
        } else {
            input
        };
        if let Some(codes) = draft_qmv {
            self.session.barrier_between(&[input], &[&out]);
            codes.dispatch(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                input,
                &out,
            )?;
        } else if weight.ggml_type == GgmlType::F16 && self.writing() {
            // A fine-tuned matrix kept as F16. From two rows on, the general
            // route takes tiles that round the input to 16 bits. This kernel
            // gives every row the bits of its one-row product.
            super::super::forward_support::row_exact_matmul(
                self.session,
                self.registry,
                self.device,
                RowExactWeight::F16,
                input,
                &weight,
                &out,
                rows,
                n,
                k,
                name,
            )?;
        } else if !matches!(weight.ggml_type, GgmlType::F32 | GgmlType::BF16) {
            // Another publisher's quantized matrix. The source-exact kernels
            // below reproduce decoded MXFP8 and BF16 reductions only.
            super::super::forward_support::raw_matmul(
                self.session,
                self.registry,
                self.device,
                input,
                &weight,
                &out,
                rows,
                n,
                k,
                name,
            )?;
        } else if control {
            self.session
                .barrier_between(&[input, weight.buffer], &[&out]);
            mlx_native::ops::deepseek41_served_linear::dispatch_deepseek41_served_linear_bf16(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                input,
                weight.buffer,
                &out,
                round_output,
            )
            .with_context(|| format!("served short control {name}"))?;
        } else if span {
            use mlx_native::ops::deepseek41_served_dense::{
                dispatch_deepseek41_served_pool_mm, dispatch_deepseek41_served_span_mm,
            };
            let project = if round_output {
                dispatch_deepseek41_served_span_mm
            } else {
                dispatch_deepseek41_served_pool_mm
            };
            self.session
                .barrier_between(&[input, weight.buffer], &[&out]);
            project(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                input,
                weight.buffer,
                &out,
            )
            .with_context(|| format!("served compressor span {name}"))?;
        } else if split_tail {
            self.project_spans(input, weight.buffer, &out, tail, tail <= 5)?;
        } else if let Some(codes) = decode {
            // Private weights are immutable and fully packed before load returns.
            if let Some(hc) = expansion.take() {
                self.session.barrier_between(
                    &[input, hc.residual, hc.post, hc.comb],
                    &[&out, hc.stream],
                );
                codes.dispatch_expand(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    input,
                    &out,
                    hc,
                )
            } else {
                self.session.barrier_between(&[input], &[&out]);
                codes.dispatch(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    input,
                    &out,
                )
            }
            .with_context(|| format!("served MXFP8 projection {name}"))?;
        } else if short || vector || wide {
            let project = if short {
                dispatch_deepseek41_served_linear
            } else if writing {
                dispatch_deepseek41_served_shared_rows
            } else if vector {
                dispatch_deepseek41_served_qmv
            }
            // Split storage must not change the source split-K order. The trunk
            // fuses Q-A with KV; both the trunk and DSpark pair gate with up.
            else if target
                && (name.ends_with(".attn_q_a.weight") || name.ends_with(".attn_kv.weight"))
            {
                dispatch_deepseek41_served_dense_slice::<{ 1280 + 512 }>
            } else if name.ends_with(".ffn_gate_shexp.weight")
                || name.ends_with(".ffn_up_shexp.weight")
            {
                dispatch_deepseek41_served_dense_slice::<{ 2 * 2304 }>
            } else {
                dispatch_deepseek41_served_dense
            };
            self.session
                .barrier_between(&[input, weight.buffer], &[&out]);
            project(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                input,
                weight.buffer,
                &out,
            )
            .with_context(|| format!("served projection {name}"))?;
        } else if served && source_type == GgmlType::BF16 && round_output {
            self.dense_bf16_into(input, weight.buffer, &out)?;
        } else if served && decoded && rows >= 8 && round_output {
            super::super::forward_support::raw_matmul(
                self.session,
                self.registry,
                self.device,
                input,
                &weight,
                &out,
                rows,
                n,
                k,
                name,
            )?;
        } else if matches!(self.weights, GraphWeights::Draft(_)) && name != "output.weight" {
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
        } else if !fp8_input && (!round_output || source_type == GgmlType::BF16) {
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
        } else if source_type == GgmlType::BF16 {
            self.dense_bf16_into(input, weight.buffer, &out)
                .with_context(|| format!("encode DeepSeek-V4.1 {name}"))?;
        } else {
            ensure!(
                decoded,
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
        let out = if round_output && !control && !span && !short && !vector && !wide {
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
        let out = if self.served.is_some() {
            let decode = self.rows <= 6
                && matches!(self.weights, GraphWeights::Target(_))
                && self.floor.is_none();
            if decode
                && matches!(self.shape, DeepSeek41Shape::Main)
                && name.ends_with(".ffn_norm.weight")
            {
                mlx_native::ops::deepseek41_served_norm::dispatch_deepseek41_served_ffn_norm(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    x,
                    weight,
                    &out,
                    self.cfg.rms_norm_eps,
                )?;
            } else {
                let mode = if decode
                    && (name.ends_with(".attn_norm.weight")
                        || name.ends_with(".attn_q_a_norm.weight"))
                {
                    ServedNorm::Decode
                } else if name.ends_with(".attn_kv_a_norm.weight")
                    || name.ends_with(".attn_norm.weight")
                    || name.ends_with(".ffn_norm.weight")
                {
                    ServedNorm::Strided
                } else {
                    ServedNorm::Matrix
                };
                dispatch_deepseek41_served_norm(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    x,
                    weight,
                    &out,
                    self.cfg.rms_norm_eps,
                    mode,
                )?;
            }
            out
        } else {
            dispatch_deepseek41_rms(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                x,
                RmsOperand::Weights(weight),
                &out,
                self.cfg.rms_norm_eps,
            )?;
            self.round_owned(out)?
        };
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
            split_router: false,
            registry,
            device: &device,
            cfg: &cfg,
            weights: GraphWeights::Target(&weights),
            served: None,
            floor: None,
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
