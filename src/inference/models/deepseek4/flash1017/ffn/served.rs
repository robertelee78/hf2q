//! Lossless target-only expert paths. Decode rounds after summing all seven
//! products; prefill materializes the six routed products for a later reduce.
use super::*;
use mlx_native::ops::quantized_matmul_id_ggml::served_mxfp4::{
    dispatch_deepseek41_served_decode_experts, dispatch_deepseek41_served_decode_split,
    dispatch_deepseek41_served_decode_with_hc, dispatch_deepseek41_served_experts,
    dispatch_deepseek41_served_joint_experts, SharedWeights,
};
impl<'a> Encode<'a, '_> {
    /// Whether the fused MXFP4 kernels cover this layer. Other expert formats
    /// take the general indexed product.
    pub(in super::super) fn packed_experts(&self, prefix: &str) -> bool {
        ["gate", "up", "down"].iter().all(|op| {
            self.weights
                .raw_matrix_ref(&format!("{prefix}.ffn_{op}_exps.weight"))
                .is_ok_and(|w| w.ggml_type == mlx_native::GgmlType::MXFP4)
        })
    }

    pub(super) fn expert_banks(&self, prefix: &str) -> Result<[&'a MlxBuffer; 3]> {
        let hidden = self.shape.hidden_dim();
        let inter = self.shape.intermediate_dim();
        let bank = |op: &str, n, k| -> Result<&'a MlxBuffer> {
            let name = format!("{prefix}.ffn_{op}_exps.weight");
            let w = self.weights.raw_matrix_ref(&name)?;
            // A drafter may hold only its first experts and pick no other.
            let held = match self.weights {
                GraphWeights::Target(_) => self.shape.experts(),
                GraphWeights::Draft(_) => w.shape[0].min(self.shape.experts()),
            };
            ensure!(
                w.ggml_type == mlx_native::GgmlType::MXFP4 && w.shape == [held, n, k],
                "invalid lossless expert bank {name}"
            );
            Ok(w.buffer)
        };
        let gate = bank("gate", inter, hidden)?;
        let up = bank("up", inter, hidden)?;
        let down = bank("down", hidden, inter)?;
        Ok([gate, up, down])
    }

    pub(super) fn served_experts(
        &mut self,
        operand: &mut linear::ProjectionInput<'_>,
        routes: &Routes,
        prefix: &str,
        decode: bool,
        expansion: &mut Option<hc::Expansion<'_>>,
        tap: Option<(usize, &imatrix::Tap)>,
    ) -> Result<MlxBuffer> {
        let hidden = self.shape.hidden_dim();
        let inter = self.shape.intermediate_dim();
        let [gate, up, down] = self.expert_banks(prefix)?;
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
            // Keep F32 for routing; all seven experts consume the same
            // BF16-rounded input, including a single target token.
            let input = operand.view(self, matches!(weights, SharedWeights::Packed(_)))?;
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
            if let (SharedWeights::Packed(_), Some(hc), 2..) = (weights, *expansion, self.rows) {
                *expansion = None;
                // Verification rows: the down projection also writes the
                // four streams of every row.
                self.session.barrier_between(
                    &[
                        input,
                        &routes.safe_ids,
                        &routes.weights,
                        self.invalid,
                        hc.residual,
                        hc.post,
                        hc.comb,
                    ],
                    &[&activated, &sum, self.invalid, hc.stream],
                );
                dispatch_deepseek41_served_decode_with_hc(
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
                    Some(hc),
                )?;
                return Ok(sum);
            }
            if let (SharedWeights::Packed(codes), Some(hc)) = (weights, *expansion) {
                *expansion = None;
                // Immutable shared banks need no producer fence. Only the cast and
                // the shared slot are dependencies here: native orders the routed
                // reads (including late IDs), reduction and expansion internally.
                self.session.barrier_between(&[input], &[&activated]);
                dispatch_deepseek41_served_decode_split(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    input,
                    &routes.safe_ids,
                    &routes.weights,
                    [gate, up, down],
                    codes,
                    &activated,
                    &sum,
                    self.invalid,
                    self.shape,
                    hc,
                )?;
                return Ok(sum);
            }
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
            if let (SharedWeights::Packed(codes), true) = (weights, self.rows > WRITING_ROWS) {
                let shape = vec![self.rows, 7, hidden];
                let sums = alloc(self.device, DType::F32, shape, "decode expert sums")?;
                self.session.barrier_between(&[], &[&sums]);
                dispatch_deepseek41_served_joint_experts(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    input,
                    &routes.safe_ids,
                    &routes.weights,
                    [gate, up, down],
                    codes,
                    &activated,
                    &sums,
                    &sum,
                    self.invalid,
                )?;
                return Ok(sum);
            }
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
        let compact = served_expert_input_dtype(self.rows) == DType::BF16;
        let input = operand.view(self, compact)?;
        self.routed_products(input, routes, [gate, up, down], tap)
    }

    pub(super) fn routed_products(
        &mut self,
        input: &MlxBuffer,
        routes: &Routes,
        [gate, up, down]: [&MlxBuffer; 3],
        tap: Option<(usize, &imatrix::Tap)>,
    ) -> Result<MlxBuffer> {
        let hidden = self.shape.hidden_dim();
        let inter = self.shape.intermediate_dim();
        let rows = input.shape()[0] * self.shape.top_k();
        let activated = alloc(
            self.device,
            input.dtype(),
            vec![rows, inter],
            "weighted experts",
        )?;
        // Wide reduction rounds each product before summing. The B3 trace
        // instead observes the raw projection, before that rounding.
        let product = input.dtype();
        let routed = alloc(
            self.device,
            product,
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
        if let Some((layer, tap)) = tap {
            tap.snapshot(self, layer, input, &routes.safe_ids, &activated)?;
        }
        Ok(routed)
    }
}
