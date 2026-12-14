//! Lossless target-only expert paths. Decode rounds after summing all seven
//! products; prefill materializes the six routed products for a later reduce.
use super::*;
use mlx_native::ops::quantized_matmul_id_ggml::served_mxfp4::{
    dispatch_deepseek41_served_decode_experts, dispatch_deepseek41_served_experts,
    served_expert_input_dtype, SharedWeights,
};
impl Encode<'_, '_> {
    pub(super) fn served_experts(
        &mut self,
        input: &MlxBuffer,
        routes: &Routes,
        prefix: &str,
        decode: bool,
    ) -> Result<MlxBuffer> {
        let hidden = self.shape.hidden_dim();
        let inter = self.shape.intermediate_dim();
        let rows = self.rows * self.shape.top_k();
        let bank = |op: &str, n, k| -> Result<&MlxBuffer> {
            let name = format!("{prefix}.ffn_{op}_exps.weight");
            let w = self.weights.raw_matrix_ref(&name)?;
            ensure!(
                w.ggml_type == mlx_native::GgmlType::MXFP4
                    && w.shape == [self.shape.experts(), n, k],
                "invalid lossless expert bank {name}"
            );
            Ok(w.buffer)
        };
        let gate = bank("gate", inter, hidden)?;
        let up = bank("up", inter, hidden)?;
        let down = bank("down", hidden, inter)?;
        if decode {
            let shared = |op: &str, n, k| -> Result<_> {
                let name = format!("{prefix}.ffn_{op}_shexp.weight");
                let (w, source_type) = self.weights.projection_ref(&name)?;
                ensure!(
                    source_type == mlx_native::GgmlType::F32 && w.shape == [n, k],
                    "invalid lossless shared expert {name}"
                );
                let packed = match self.weights {
                    GraphWeights::Target(weights) => weights.decode_weights(&name),
                    _ => None,
                };
                Ok((w.buffer, packed))
            };
            let (sg, gate_codes) = shared("gate", inter, hidden)?;
            let (su, up_codes) = shared("up", inter, hidden)?;
            let (sd, down_codes) = shared("down", hidden, inter)?;
            let weights = match [gate_codes, up_codes, down_codes] {
                [Some(g), Some(u), Some(d)] => SharedWeights::Packed([g, u, d]),
                [None, None, None] => SharedWeights::Dense([sg, su, sd]),
                _ => anyhow::bail!("partial shared expert pack {prefix}"),
            };
            // Router arithmetic uses F32. Its BF16-rounded input can be
            // narrowed once for all seven experts in a multirow block.
            let compact;
            let input = if self.rows > 1 && matches!(weights, SharedWeights::Packed(_)) {
                compact = self.bf16(input)?;
                &compact
            } else {
                input
            };
            let activated = alloc(
                self.device,
                input.dtype(),
                vec![self.rows, 7, inter],
                "decode experts",
            )?;
            let sum = alloc(
                self.device,
                DType::F32,
                vec![self.rows, hidden],
                "decode update",
            )?;
            self.session.barrier_between(
                &[
                    input,
                    &routes.safe_ids,
                    &routes.weights,
                    gate,
                    up,
                    down,
                    sg,
                    su,
                    sd,
                    self.invalid,
                ],
                &[&activated, &sum, self.invalid],
            );
            dispatch_deepseek41_served_decode_experts(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                input,
                &routes.safe_ids,
                &routes.weights,
                [gate, up, down],
                weights,
                &activated,
                &sum,
                self.invalid,
                self.shape,
            )?;
            return Ok(sum);
        }
        // The router uses the widened hidden state. Pack it once for all
        // selected experts; down consumes the weighted result in place.
        let packed;
        let input = if served_expert_input_dtype(self.rows) == DType::BF16 {
            packed = self.bf16(input)?;
            &packed
        } else {
            input
        };
        let activated = alloc(
            self.device,
            input.dtype(),
            vec![rows, inter],
            "weighted experts",
        )?;
        let routed = alloc(
            self.device,
            DType::F32,
            vec![rows, hidden],
            "routed experts",
        )?;
        self.session.barrier_between(
            &[input, &routes.safe_ids, &routes.weights, gate, up, down],
            &[&activated, &routed],
        );
        dispatch_deepseek41_served_experts(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            input,
            &routes.safe_ids,
            &routes.weights,
            [gate, up, down],
            &activated,
            &routed,
            self.shape,
        )?;
        Ok(routed)
    }
}
