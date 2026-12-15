use super::*;

impl<'a> Encode<'a, '_> {
    // Only the packed one-row target has this combination of Q-A and KV
    // norm orders. Keep raw projection and window taps on the traced path.
    pub(super) fn singleton_heads(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        phases: &MlxBuffer,
    ) -> Result<Option<QueryWindow<'a>>> {
        use crate::inference::models::deepseek4::layer_plan::{LayerPlan, Source};
        use mlx_native::ops::deepseek41_served_linear::query;
        if self.rows != 1
            || self.served.is_none()
            || self.floor.is_some()
            || !matches!(self.shape, DeepSeek41Shape::Main)
        {
            return Ok(None);
        }
        #[cfg(test)]
        if trace::capturing() {
            return Ok(None);
        }
        let GraphWeights::Target(target) = &self.weights else {
            return Ok(None);
        };
        let get = |op: &str| target.decode_weights(&format!("blk.{layer}.attn_{op}.weight"));
        let (Some(qa), Some(kv), Some(qb)) = (get("q_a"), get("kv"), get("q_b")) else {
            return Ok(None);
        };
        let qa_norm = self
            .weights
            .f32_state(&format!("blk.{layer}.attn_q_a_norm.weight"))?;
        let kv_norm = self
            .weights
            .f32_state(&format!("blk.{layer}.attn_kv_a_norm.weight"))?;
        let raw = alloc(self.device, DType::F32, vec![1, 1280 + DIM], "Q-A and KV")?;
        let qr = alloc(self.device, DType::F32, vec![1, 1280], "query latent")?;
        let q = alloc(
            self.device,
            DType::BF16,
            vec![1, 1, HEADS, DIM],
            "rotated queries",
        )?;
        let window = alloc(self.device, DType::BF16, vec![1, 1, DIM], "window")?;
        self.session.barrier_between(
            &[x, qa_norm, kv_norm, phases, self.invalid],
            &[&raw, &qr, &q, &window, self.invalid],
        );
        // Only overlap the register selectors in the measured joint
        // publication range. Packed lanes already computed their queries.
        let deferred = (40_961..=73_728).contains(&(self.start + 1))
            && self.device.name() == "Apple M5 Ultra"
            && !self.session.encoder_mut().is_capturing()
            && matches!(
                self.cfg.layer_plans[layer],
                LayerPlan::Flash1017 { attention: Some(plan), .. } if plan.index == Source::Produce
            );
        query::dispatch_ordered(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            x,
            query::QueryWeights {
                qa,
                kv,
                qb,
                qa_norm,
                kv_norm,
            },
            phases,
            self.cfg.rms_norm_eps,
            &raw,
            &qr,
            &q,
            &window,
            self.invalid,
            deferred,
        )?;
        Ok(Some(QueryWindow {
            qr,
            q,
            window,
            pending: deferred.then_some(qb),
        }))
    }
}
