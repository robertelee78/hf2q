//! V4.1 score-routed experts and the shared expert (model.py:794–906).

use mlx_native::ops::deepseek41_moe_activation::{
    dispatch_deepseek41_moe_swiglu, dispatch_deepseek41_moe_weighted_reduce,
};
use mlx_native::ops::deepseek41_moe_routing::{
    dispatch_deepseek41_moe_sanitize_indices, dispatch_deepseek41_moe_score_route,
};

use super::super::forward_support::{alloc_host_input, expert_matmul, ExpertMatmulRoute};
use super::*;

impl Encode<'_, '_> {
    /// `x` is the BF16-rounded FFN norm in F32 storage. The optional mask is
    /// the same host-authored, read-only U8 [1, rows] input used by Engram.
    pub(super) fn ffn(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        text_mask: Option<&MlxBuffer>,
    ) -> Result<MlxBuffer> {
        let prefix = format!("blk.{layer}");
        let moe = Moe {
            device: self.device,
            shape: self.shape,
            invalid: self.invalid,
        };
        // Gate.forward casts both operands to float. No FP8 input or BF16
        // output boundary belongs between the norm and sqrt-softplus.
        let logits = self.linear(x, &format!("{prefix}.ffn_gate_inp.weight"), false, false)?;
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

        // All four gate/up projections quantize the same normalized rows.
        let fp8 = DeepSeek41ActivationFormat::Fp8E4m3E8m0Block32;
        let input = self.fake_quant(x, fp8)?;
        #[cfg(test)]
        trace::quant(&format!("{prefix}.expert_input"), x, &input)?;
        let k = self.shape.top_k();
        let inter = self.shape.intermediate_dim();
        let hidden = self.shape.hidden_dim();
        let gate = self.routed_linear(
            &input,
            &routes.safe_ids,
            &format!("{prefix}.ffn_gate_exps.weight"),
            k,
            inter,
        )?;
        let up = self.routed_linear(
            &input,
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
        let down_input = self.fake_quant(&activated, fp8)?;
        #[cfg(test)]
        {
            trace::quant(&format!("{prefix}.expert_down"), &activated, &down_input)?;
            trace::hold(&format!("{prefix}.expert_gate"), &gate)?;
            trace::hold(&format!("{prefix}.expert_up"), &up)?;
        }
        let routed = self.routed_linear(
            &down_input,
            &routes.safe_ids,
            &format!("{prefix}.ffn_down_exps.weight"),
            1,
            hidden,
        )?;
        let routed = routed.with_shape(vec![self.rows, k, hidden])?;
        #[cfg(test)]
        trace::hold(&format!("{prefix}.expert_result"), &routed)?;

        let gate = self.linear(
            &input,
            &format!("{prefix}.ffn_gate_shexp.weight"),
            false,
            true,
        )?;
        let up = self.linear(
            &input,
            &format!("{prefix}.ffn_up_shexp.weight"),
            false,
            true,
        )?;
        let activated = moe.activate(self.session, self.registry, &gate, &up, None)?;
        let shared = self.linear(
            &activated,
            &format!("{prefix}.ffn_down_shexp.weight"),
            true,
            true,
        )?;
        let sum = moe.reduce(
            self.session,
            self.registry,
            &routes.indices,
            &routed,
            &shared,
        )?;
        self.rounded(&sum)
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
        // The indexed matvec consumes F32 directly, with the same accumulation
        // per row for decode, mixed expert slots and matrix prefill.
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
            ExpertMatmulRoute::ForceMv,
            None,
            name,
        )?;
        self.rounded(&output)
    }
}

struct Routes {
    indices: MlxBuffer,
    safe_ids: MlxBuffer,
    weights: MlxBuffer,
}

/// Native operations that do not require the resident expert matrices.
struct Moe<'a> {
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
        let indices = alloc(self.device, DType::I32, vec![rows, k], "MoE indices")?;
        let weights = alloc(self.device, DType::F32, vec![rows, k], "MoE weights")?;
        let safe_ids = alloc(self.device, DType::U32, vec![rows, k], "MoE safe IDs")?;
        let mut score = |x: &MlxBuffer, bias: &MlxBuffer, ids: &MlxBuffer, w: &MlxBuffer| {
            session.barrier_between(&[x, bias], &[ids, w, self.invalid]);
            dispatch_deepseek41_moe_score_route(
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
                score(&span(logits)?, bias, &span(&indices)?, &span(&weights)?)?;
                first += run.len();
            }
        } else {
            score(logits, text_bias, &indices, &weights)?;
        }
        session.barrier_between(&[&indices], &[&safe_ids, self.invalid]);
        dispatch_deepseek41_moe_sanitize_indices(
            session.encoder_mut(),
            registry,
            self.device,
            &indices,
            &safe_ids,
            self.invalid,
            self.shape,
            rows,
        )?;
        Ok(Routes {
            indices,
            safe_ids,
            weights: weights.with_shape(vec![rows * k])?,
        })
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
        dispatch_deepseek41_moe_swiglu(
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
        // The down projections already consumed the weighted activations.
        // Accumulate them in ascending expert order and add shared last.
        let mut ones = alloc_host_input(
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
