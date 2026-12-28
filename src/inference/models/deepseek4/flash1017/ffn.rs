//! V4.1 score-routed experts and the shared expert (model.py:794–906).

use mlx_native::ops::deepseek41_moe_activation::{
    dispatch_deepseek41_moe_swiglu, dispatch_deepseek41_moe_weighted_reduce,
};
use mlx_native::ops::deepseek41_moe_routing::{
    dispatch_deepseek41_moe_sanitize_indices, dispatch_deepseek41_moe_score_route,
};

use super::super::forward_support::{alloc_persistent, expert_matmul, ExpertMatmulRoute};
use super::*;
use mlx_native::ops::deepseek41_projection::dispatch_deepseek41_expert_block32;
use mlx_native::ops::deepseek41_served_dense::dispatch_deepseek41_served_router_mm;
use mlx_native::ops::deepseek41_served_route::{
    dispatch_deepseek41_served_gate, dispatch_deepseek41_served_reduce,
    dispatch_deepseek41_served_route, dispatch_deepseek41_served_swiglu,
    dispatch_deepseek41_served_route_with_safe_ids,
    dispatch_deepseek41_served_swiglu_raw,
    dispatch_served_hc_decode_route,
};
use mlx_native::ops::quantized_matmul_id_ggml::served_mxfp4::served_expert_input_dtype;
mod served;
mod sweep;

pub(super) struct QueuedFfn {
    prefix: String,
    packed: MlxBuffer,
    routes: Routes,
}

impl Encode<'_, '_> {
    fn short_gate(&mut self, x: &MlxBuffer, name: &str) -> Result<MlxBuffer> {
        let w = self.weights.raw_matrix_ref(name)?;
        let n = self.shape.experts();
        let out = alloc(self.device, DType::F32, vec![self.rows, n], "served router")?;
        self.session.barrier_between(&[x, w.buffer], &[&out]);
        dispatch_deepseek41_served_gate(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            x,
            w.buffer,
            &out,
            self.shape,
            self.rows,
        )?;
        Ok(out)
    }

    pub(super) fn queue_shared_first(
        &mut self,
        layer: usize,
        input: &hc::DecodeInput<'_>,
    ) -> Result<Option<QueuedFfn>> {
        let GraphWeights::Target(weights) = self.weights else {
            return Ok(None);
        };
        let prefix = format!("blk.{layer}");
        // Companions are installed as a triplet; served_experts validates all three.
        if weights
            .decode_weights(&format!("{prefix}.ffn_gate_shexp.weight"))
            .is_none()
            || !self.packed_experts(&prefix)
        {
            return Ok(None);
        }
        let gate_name = format!("{prefix}.ffn_gate_inp.weight");
        let gate = self.weights.raw_matrix_ref(&gate_name)?;
        let k = self.shape.top_k();
        let Routes {
            indices,
            safe_ids,
            weights,
        } = Routes::allocate(self.device, 1, k)?;
        let bias = self
            .weights
            .f32_state(&format!("{prefix}.exp_probs_b.bias"))?;
        let packed = if gate.buffer.dtype() == DType::BF16 {
            let logits = alloc(
                self.device,
                DType::F32,
                vec![1, self.shape.experts()],
                "served router",
            )?;
            let packed = alloc(
                self.device,
                DType::BF16,
                input.output.shape().to_vec(),
                "packed FFN input",
            )?;
            let counter = alloc(self.device, DType::U32, vec![1], "router arrivals")?;
            // Expansion produced the residual. Fence the entire preceding group here;
            // native fences normalization and the counter reset before routing. Only
            // the gate is outstanding for the following independent HC split.
            self.session.barrier();
            self.session.barrier_between(
                &[input.output, gate.buffer, bias, &counter],
                &[
                    &logits,
                    &indices,
                    &weights,
                    &safe_ids,
                    self.invalid,
                    &counter,
                ],
            );
            dispatch_served_hc_decode_route(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                input.residual,
                input.weight,
                input.previous,
                input.norm,
                gate.buffer,
                bias,
                input.mixes,
                input.output,
                &packed,
                &logits,
                &indices,
                &weights,
                &safe_ids,
                self.invalid,
                &counter,
                self.cfg.rms_norm_eps,
            )?;
            packed
        } else {
            self.decode_input(input)?;
            let logits = self.short_gate(input.output, &gate_name)?;
            let packed = self.bf16(input.output)?;
            self.session.barrier_between(
                &[&logits, bias],
                &[&indices, &weights, &safe_ids, self.invalid],
            );
            dispatch_deepseek41_served_route_with_safe_ids(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                &logits,
                bias,
                &indices,
                &weights,
                &safe_ids,
                self.invalid,
                self.shape,
                1,
            )?;
            packed
        };
        let routes = Routes {
            indices,
            safe_ids,
            weights: weights.with_shape(vec![k])?,
        };
        Ok(Some(QueuedFfn {
            prefix,
            packed,
            routes,
        }))
    }

    pub(super) fn finish_shared_first(
        &mut self,
        x: &MlxBuffer,
        queued: QueuedFfn,
        expansion: &mut Option<hc::Expansion<'_>>,
    ) -> Result<MlxBuffer> {
        let mut operand = linear::ProjectionInput::with_other(x, Some(queued.packed));
        self.served_experts(
            &mut operand,
            &queued.routes,
            &queued.prefix,
            true,
            expansion,
            None,
        )
    }

    /// Whether the router can read the BF16 rows that the experts need anyway.
    fn packed_router(&self, prefix: &str) -> Result<bool> {
        // Products over 1,706 rows do not split K in three; stripes do.
        if self.served.is_none()
            || !matches!(self.shape, DeepSeek41Shape::Main)
            || served_expert_input_dtype(self.rows) != DType::BF16
            || (self.rows > 1706 && !(self.split_router && self.rows >= 2048))
        {
            return Ok(false);
        }
        let gate = self
            .weights
            .raw_matrix_ref(&format!("{prefix}.ffn_gate_inp.weight"))?;
        Ok(gate.buffer.dtype() == DType::BF16 && self.packed_experts(prefix))
    }

    /// The forms of the normalized rows that the router and the experts read.
    pub(super) fn ffn_forms(&self, layer: usize) -> Result<(bool, bool)> {
        if served_expert_input_dtype(self.rows) != DType::BF16 {
            return Ok((true, false));
        }
        let prefix = format!("blk.{layer}");
        let packed = self.packed_experts(&prefix);
        let mut narrow = self.packed_router(&prefix)?
            && (self.rows >= 2048 || self.device.name() == "Apple M5 Ultra");
        for op in ["gate", "up"] {
            let (weight, source) = self
                .weights
                .projection_ref(&format!("{prefix}.ffn_{op}_shexp.weight"))?;
            narrow &= source == mlx_native::GgmlType::F32 && weight.buffer.dtype() == DType::BF16;
        }
        Ok((!narrow, packed))
    }

    fn route_logits(
        &mut self,
        moe: &Moe<'_>,
        prefix: &str,
        operand: &mut linear::ProjectionInput<'_>,
    ) -> Result<MlxBuffer> {
        let compact = self.packed_router(prefix)?;
        let x = operand.view(self, compact)?;
        // Gate.forward casts both operands to float. No FP8 input or BF16
        // output boundary belongs between the norm and sqrt-softplus.
        let name = format!("{prefix}.ffn_gate_inp.weight");
        let logits = if moe.served && self.rows <= 16 {
            self.short_gate(x, &name)?
        } else if moe.served {
            let w = self.weights.raw_matrix_ref(&name)?;
            let n = self.shape.experts();
            let out = alloc(self.device, DType::F32, vec![self.rows, n], "served router")?;
            if matches!(self.shape, DeepSeek41Shape::Main) && w.buffer.dtype() == DType::BF16
            {
                self.session.barrier_between(&[x, w.buffer], &[&out]);
                let mut route = |input: &MlxBuffer, output: &MlxBuffer| {
                    dispatch_deepseek41_served_router_mm(
                        self.session.encoder_mut(),
                        self.registry,
                        self.device,
                        input,
                        w.buffer,
                        output,
                    )
                };
                if self.split_router && self.rows >= 2048 {
                    // At 1707 rows native switches from 2048-wide partial
                    // sums to a single K fold. Keep the 512-row arithmetic
                    // on disjoint views; the routed products stay wide.
                    // They need more than 16 rows, so the last view takes
                    // a shorter rest with it (at most 1040 rows).
                    let mut first = 0;
                    while first < self.rows {
                        let left = self.rows - first;
                        let rows = if left <= 1024 + 16 { left } else { 1024 };
                        let stripe = |buf: &MlxBuffer, cols: usize| {
                            let offset = first * cols * buf.dtype().size_of();
                            buf.slice_view(offset as u64, rows * cols)
                                .with_shape(vec![rows, cols])
                        };
                        let input = stripe(x, self.shape.hidden_dim())?;
                        let output = stripe(&out, n)?;
                        route(&input, &output)?;
                        first += rows;
                    }
                    self.session.barrier();
                } else {
                    route(x, &out)?;
                }
            } else if w.buffer.dtype() == DType::BF16 {
                self.dense_bf16_into(x, w.buffer, &out)?;
            } else {
                super::super::forward_support::raw_matmul(
                    self.session,
                    self.registry,
                    self.device,
                    x,
                    &w,
                    &out,
                    self.rows,
                    n,
                    self.shape.hidden_dim(),
                    &name,
                )?;
            }
            out
        } else {
            self.linear(x, &name, false, false)?
        };
        Ok(logits)
    }

    fn shared_ffn(
        &mut self,
        moe: &Moe<'_>,
        prefix: &str,
        operand: &mut linear::ProjectionInput<'_>,
    ) -> Result<MlxBuffer> {
        let mut shared = |op: &str| {
            self.linear_with_input(
                operand,
                &format!("{prefix}.ffn_{op}_shexp.weight"),
                false,
                true,
                alloc,
                &mut None,
            )
        };
        let gate = shared("gate")?;
        let up = shared("up")?;
        let activated = moe.activate(self.session, self.registry, &gate, &up, None)?;
        let shared = self.linear(
            &activated,
            &format!("{prefix}.ffn_down_shexp.weight"),
            true,
            true,
        )?;
        Ok(shared)
    }

    /// `rows` is the BF16-rounded FFN norm in either storage. The optional mask is
    /// the same host-authored, read-only U8 [1, rows] input used by Engram.
    pub(super) fn ffn(
        &mut self,
        layer: usize,
        mut rows: linear::ProjectionInput<'_>,
        text_mask: Option<&MlxBuffer>,
        expansion: &mut Option<hc::Expansion<'_>>,
        hook: Option<steering::Hook<'_>>,
    ) -> Result<MlxBuffer> {
        let prefix = format!("blk.{layer}");
        let moe = Moe {
            served: self.served.is_some(),
            device: self.device,
            shape: self.shape,
            invalid: self.invalid,
        };
        let logits = self.route_logits(&moe, &prefix, &mut rows)?;
        let text_bias = self
            .weights
            .f32_state(&format!("{prefix}.exp_probs_b.bias"))?;
        let images = match text_mask {
            Some(mask) => Some((
                mask,
                self.weights
                    .f32_state(&format!("{prefix}.exp_probs_b_vl.bias"))?,
            )),
            None => None,
        };
        let routes = moe.route(self.session, self.registry, &logits, text_bias, images)?;
        #[cfg(test)]
        {
            trace::hold(&format!("{prefix}.ids"), &routes.indices)?;
            trace::hold(&format!("{prefix}.weights"), &routes.weights)?;
        }

        // Only the diagnostic graph simulates the FP8 activation quantizer.
        let fp8 = DeepSeek41ActivationFormat::Fp8E4m3E8m0Block32;
        let quantized;
        let mut operand = if self.served.is_some() {
            rows
        } else {
            let x = rows.source();
            quantized = self.fake_quant(x, fp8)?;
            #[cfg(test)]
            trace::quant(&format!("{prefix}.expert_input"), x, &quantized)?;
            linear::ProjectionInput::new(&quantized)
        };
        let k = self.shape.top_k();
        let inter = self.shape.intermediate_dim();
        let hidden = self.shape.hidden_dim();
        // In the lossless trunk, packed MXFP4 consumes BF16 values directly.
        // Staging these through FP16 loses small, weighted SwiGLU outputs.
        let lossless_target = moe.served
            && matches!(self.shape, DeepSeek41Shape::Main)
            && matches!(self.weights, GraphWeights::Target(_))
            && self.packed_experts(&prefix);
        // The fused decode kernel also reads the shared expert, unquantized and
        // all three matrices in one storage.
        let shared_storage = |op: &str| {
            self.weights
                .projection_ref(&format!("{prefix}.ffn_{op}_shexp.weight"))
                .ok()
                .filter(|(_, source)| *source == mlx_native::GgmlType::F32)
                .map(|(weight, _)| weight.ggml_type)
        };
        if lossless_target
            && self.rows <= 6
            && self.floor.is_none()
            && text_mask.is_none()
            && shared_storage("gate").is_some_and(|gate| {
                ["up", "down"].iter().all(|op| shared_storage(op) == Some(gate))
            })
        {
            return self.served_experts(&mut operand, &routes, &prefix, true, expansion, None);
        }
        let routed = if lossless_target
            || (moe.served && matches!(self.shape, DeepSeek41Shape::Dspark) && self.rows <= 16)
        {
            let tap = match hook {
                Some(steering::Hook::Imatrix(tap)) => Some((layer, tap)),
                _ => None,
            };
            self.served_experts(&mut operand, &routes, &prefix, false, &mut None, tap)?
        } else {
            let input = operand.view(self, false)?;
            let gate = self.routed_linear(
                input,
                &routes.safe_ids,
                &format!("{prefix}.ffn_gate_exps.weight"),
                k,
                inter,
            )?;
            let up = self.routed_linear(
                input,
                &routes.safe_ids,
                &format!("{prefix}.ffn_up_exps.weight"),
                k,
                inter,
            )?;
            let activated = moe.activate(
                self.session,
                self.registry,
                &gate,
                &up,
                Some(&routes.weights),
            )?;
            // Weight *before* the BF16 cast and FP8 quantizer in fake_quant.
            // Each (token, slot) now has its own input and uses exactly one ID.
            let quantized;
            let down_input = if moe.served {
                &activated
            } else {
                quantized = self.fake_quant(&activated, fp8)?;
                &quantized
            };
            #[cfg(test)]
            {
                if !moe.served {
                    trace::quant(&format!("{prefix}.expert_down"), &activated, down_input)?;
                }
                trace::hold(&format!("{prefix}.expert_gate"), &gate)?;
                trace::hold(&format!("{prefix}.expert_up"), &up)?;
            }
            self.routed_linear(
                down_input,
                &routes.safe_ids,
                &format!("{prefix}.ffn_down_exps.weight"),
                1,
                hidden,
            )?
        };
        let routed = routed.with_shape(vec![self.rows, k, hidden])?;
        #[cfg(test)]
        trace::hold(&format!("{prefix}.expert_result"), &routed)?;

        let shared = self.shared_ffn(&moe, &prefix, &mut operand)?;
        let sum = moe.reduce(
            self.session,
            self.registry,
            &routes.indices,
            &routed,
            &shared,
        )?;
        if moe.served {
            Ok(sum)
        } else {
            self.rounded(&sum)
        }
    }

    fn routed_linear(
        &mut self,
        input: &MlxBuffer,
        safe_ids: &MlxBuffer,
        name: &str,
        slots: usize,
        width: usize,
    ) -> Result<MlxBuffer> {
        let weight = self.weights.raw_matrix_ref(name)?;
        let output = alloc(
            self.device,
            DType::F32,
            vec![safe_ids.element_count(), width],
            name,
        )?;
        if self.served.is_none() && weight.ggml_type == mlx_native::GgmlType::MXFP4 {
            ensure!(
                weight.shape == [self.shape.experts(), width, input.shape()[1]],
                "invalid diagnostic MXFP4 bank {name}"
            );
            self.session
                .barrier_between(&[input, weight.buffer, safe_ids], &[&output]);
            dispatch_deepseek41_expert_block32(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                input,
                weight.buffer,
                safe_ids,
                &output,
                self.shape,
            )?;
            return self.rounded(&output);
        }
        // The indexed matvec consumes F32 directly, with the same accumulation
        // per row for decode, mixed expert slots and matrix prefill. The
        // automatic route takes rounded matrix tiles above 32 products, which
        // the down projection reaches with six tokens. A writing step never
        // may: its rows must not depend on the guesses or agents beside them.
        expert_matmul(
            self.session,
            self.registry,
            self.device,
            input,
            &weight,
            safe_ids,
            &output,
            input.shape()[0],
            slots,
            self.shape.experts(),
            width,
            input.shape()[1],
            if self.served.is_some() && !self.writing() {
                ExpertMatmulRoute::Auto
            } else {
                ExpertMatmulRoute::ForceMv
            },
            None,
            name,
        )?;
        if self.served.is_some() {
            Ok(output)
        } else {
            self.rounded(&output)
        }
    }
}

struct Routes {
    indices: MlxBuffer,
    safe_ids: MlxBuffer,
    weights: MlxBuffer,
}

impl Routes {
    fn allocate(device: &MlxDevice, rows: usize, k: usize) -> Result<Self> {
        Ok(Self {
            indices: alloc(device, DType::I32, vec![rows, k], "MoE indices")?,
            weights: alloc(device, DType::F32, vec![rows, k], "MoE weights")?,
            safe_ids: alloc(device, DType::U32, vec![rows, k], "MoE safe IDs")?,
        })
    }
}

/// Native operations that do not require the resident expert matrices.
struct Moe<'a> {
    served: bool,
    device: &'a MlxDevice,
    shape: DeepSeek41Shape,
    invalid: &'a MlxBuffer,
}

impl Moe<'_> {
    fn route(
        &self,
        session: &mut GraphSession<'_>,
        registry: &mut KernelRegistry,
        logits: &MlxBuffer,
        text_bias: &MlxBuffer,
        images: Option<(&MlxBuffer, &MlxBuffer)>,
    ) -> Result<Routes> {
        let rows = logits.shape()[0];
        let k = self.shape.top_k();
        let mut routes = Routes::allocate(self.device, rows, k)?;
        self.route_into(session, registry, logits, text_bias, images, &routes)?;
        routes.weights = routes.weights.with_shape(vec![rows * k])?;
        Ok(routes)
    }

    fn route_into(
        &self,
        session: &mut GraphSession<'_>,
        registry: &mut KernelRegistry,
        logits: &MlxBuffer,
        text_bias: &MlxBuffer,
        images: Option<(&MlxBuffer, &MlxBuffer)>,
        routes: &Routes,
    ) -> Result<()> {
        let rows = logits.shape()[0];
        let Routes {
            indices,
            weights,
            safe_ids,
        } = routes;
        let mut score = |x: &MlxBuffer, bias: &MlxBuffer, ids: &MlxBuffer, w: &MlxBuffer| {
            session.barrier_between(&[x, bias], &[ids, w, self.invalid]);
            let route = if self.served {
                dispatch_deepseek41_served_route
            } else {
                dispatch_deepseek41_moe_score_route
            };
            route(
                session.encoder_mut(),
                registry,
                self.device,
                x,
                bias,
                ids,
                w,
                self.invalid,
                self.shape,
                x.shape()[0],
            )
        };
        if let Some((mask, image_bias)) = images {
            ensure!(
                mask.dtype() == DType::U8 && mask.shape() == [1, rows],
                "V4.1 MoE text mask must be U8 [1, {rows}]"
            );
            // Native routing takes one selection bias per dispatch. Split only
            // the views; the learned bias never enters the gathered weights.
            let mask = mask.as_logical_slice::<u8>()?;
            let mut first = 0;
            for run in mask.chunk_by(|a, b| (*a == 0) == (*b == 0)) {
                let span = |buf: &MlxBuffer| {
                    let cols = buf.shape()[1];
                    let offset = first * cols * buf.dtype().size_of();
                    buf.slice_view(offset as u64, run.len() * cols)
                        .with_shape(vec![run.len(), cols])
                };
                let bias = if run[0] == 0 { image_bias } else { text_bias };
                score(&span(logits)?, bias, &span(indices)?, &span(weights)?)?;
                first += run.len();
            }
        } else {
            score(logits, text_bias, indices, weights)?;
        }
        session.barrier_between(&[indices], &[safe_ids, self.invalid]);
        dispatch_deepseek41_moe_sanitize_indices(
            session.encoder_mut(),
            registry,
            self.device,
            indices,
            safe_ids,
            self.invalid,
            self.shape,
            rows,
        )?;
        Ok(())
    }

    fn activate(
        &self,
        session: &mut GraphSession<'_>,
        registry: &mut KernelRegistry,
        gate: &MlxBuffer,
        up: &MlxBuffer,
        weights: Option<&MlxBuffer>,
    ) -> Result<MlxBuffer> {
        let output = alloc(self.device, DType::F32, gate.shape().to_vec(), "MoE SwiGLU")?;
        if let Some(w) = weights {
            session.barrier_between(&[gate, up, w], &[&output, self.invalid]);
        } else {
            session.barrier_between(&[gate, up], &[&output, self.invalid]);
        }
        let activate = if self.served && weights.is_some() {
            dispatch_deepseek41_served_swiglu_raw
        } else if self.served {
            dispatch_deepseek41_served_swiglu
        } else {
            dispatch_deepseek41_moe_swiglu
        };
        activate(
            session.encoder_mut(),
            registry,
            self.device,
            gate,
            up,
            weights,
            &output,
            self.invalid,
            self.shape,
            gate.shape()[0],
        )?;
        Ok(output)
    }

    fn reduce(
        &self,
        session: &mut GraphSession<'_>,
        registry: &mut KernelRegistry,
        indices: &MlxBuffer,
        routed: &MlxBuffer,
        shared: &MlxBuffer,
    ) -> Result<MlxBuffer> {
        if self.served {
            let out = alloc(
                self.device,
                DType::F32,
                shared.shape().to_vec(),
                "served expert sum",
            )?;
            session.barrier_between(&[routed, shared], &[&out, self.invalid]);
            dispatch_deepseek41_served_reduce(
                session.encoder_mut(),
                registry,
                self.device,
                routed,
                shared,
                &out,
                self.invalid,
                self.shape,
                shared.shape()[0],
            )?;
            return Ok(out);
        }
        // The down projections already consumed the weighted activations.
        // Accumulate them in ascending expert order and add shared last.
        // Written by the CPU now, so it must not be a buffer that an earlier
        // layer of this submission still uses.
        let mut ones = alloc_persistent(
            self.device,
            DType::F32,
            indices.shape().to_vec(),
            "MoE units",
        )?;
        ones.as_logical_mut_slice::<f32>()?.fill(1.0);
        let output = alloc(self.device, DType::F32, shared.shape().to_vec(), "MoE sum")?;
        session.barrier_between(&[indices, &ones, routed, shared], &[&output, self.invalid]);
        dispatch_deepseek41_moe_weighted_reduce(
            session.encoder_mut(),
            registry,
            self.device,
            indices,
            &ones,
            routed,
            shared,
            &output,
            self.invalid,
            self.shape,
            shared.shape()[0],
        )?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::gpu::GpuContext;

    #[test]
    fn real_width_mixed_spans_weight_before_down_and_sum_by_expert() -> Result<()> {
        let _gpu = crate::inference::hf2q_gpu_test_lock();
        let mut ctx = GpuContext::new()?;
        let device = ctx.device().clone();
        let shape = DeepSeek41Shape::Main;
        let rows = 4;
        let k = shape.top_k();
        let h = shape.hidden_dim();
        let inter = shape.intermediate_dim();
        let filled = |dims, value| -> Result<MlxBuffer> {
            let mut buf = alloc(&device, DType::F32, dims, "MoE probe")?;
            buf.as_logical_mut_slice::<f32>()?.fill(value);
            Ok(buf)
        };
        let mut mask = alloc(&device, DType::U8, vec![1, rows], "text mask")?;
        mask.as_logical_mut_slice::<u8>()?
            .copy_from_slice(&[1, 0, 0, 2]);
        let mut logits = filled(vec![rows, 384], 64.0)?;
        for row in logits.as_logical_mut_slice::<f32>()?.chunks_exact_mut(384) {
            row[4..6].fill(256.0);
            row[382..].fill(256.0);
        }
        // Each bias selects two different experts scoring 16, then an
        // exact tie at score 8. The unbiased denominator is exactly 64.
        let mut text = filled(vec![384], 0.0)?;
        text.as_logical_mut_slice::<f32>()?[4..6].fill(-16.0);
        text.as_logical_mut_slice::<f32>()?[383] = 8.0;
        let mut image = filled(vec![384], 0.0)?;
        image.as_logical_mut_slice::<f32>()?[382..].fill(-16.0);
        image.as_logical_mut_slice::<f32>()?[5] = 8.0;
        let gate = filled(vec![rows * k, inter], 12.0)?;
        let up = filled(vec![rows * k, inter], -12.0)?;
        let mut routed = filled(vec![rows, k, h], 0.0)?;
        for row in routed
            .as_logical_mut_slice::<f32>()?
            .chunks_exact_mut(k * h)
        {
            // Ascending expert order cancels the two large values before
            // adding 1. Slot order or adding shared first loses a unit.
            row[..h].fill(1.0);
            row[h..2 * h].fill(67_108_864.0);
            row[2 * h..3 * h].fill(-67_108_864.0);
        }
        let shared = filled(vec![rows, h], 1.0)?;
        let mut invalid = alloc(&device, DType::U32, vec![1], "MoE status")?;
        invalid.as_logical_mut_slice::<u32>()?[0] = 0;
        let moe = Moe {
            served: false,
            device: &device,
            shape,
            invalid: &invalid,
        };
        let (executor, registry) = ctx.split();
        let mut session = executor.begin()?;
        let routes = moe.route(
            &mut session,
            registry,
            &logits,
            &text,
            Some((&mask, &image)),
        )?;
        let activated = moe.activate(&mut session, registry, &gate, &up, Some(&routes.weights))?;
        let sum = moe.reduce(&mut session, registry, &routes.indices, &routed, &shared)?;
        session.finish()?;
        assert_eq!(invalid.as_logical_slice::<u32>()?, &[0]);
        let ids = routes.safe_ids.as_logical_slice::<u32>()?;
        let weights = routes.weights.as_logical_slice::<f32>()?;
        let activation = activated.as_logical_slice::<f32>()?;
        for (row, first) in [383, 5, 5, 383].into_iter().enumerate() {
            assert_eq!(
                &ids[row * k..(row + 1) * k],
                &[first, first - 1, 0, 1, 2, 3]
            );
            for slot in 0..k {
                let index = row * k + slot;
                let expected = if slot < 2 { 0.375 } else { 0.1875 };
                assert_eq!(weights[index], expected);
                for &value in &activation[index * inter..(index + 1) * inter] {
                    assert_eq!(half::bf16::from_f32(value).to_f32(), -100.0 * expected);
                }
            }
        }
        assert!(sum.as_logical_slice::<f32>()?.iter().all(|&x| x == 2.0));
        Ok(())
    }
}
