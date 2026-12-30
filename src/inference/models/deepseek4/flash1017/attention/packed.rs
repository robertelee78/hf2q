use super::*;

impl<'a> Encode<'a, '_> {
    // Only short packed target projections use these Q-A and KV norm
    // orders. Keep raw projection and window taps on the traced path.
    pub(super) fn packed_heads(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        phases: &MlxBuffer,
    ) -> Result<Option<QueryWindow<'a>>> {
        use crate::inference::models::deepseek4::layer_plan::{LayerPlan, Source};
        use mlx_native::ops::deepseek41_served_linear::query;
        let verify = (2..=6).contains(&self.rows) && mlx_native::tuned_m5(&self.device.name());
        if (self.rows != 1 && !verify)
            || self.served.is_none()
            || self.floor.is_some()
            || !matches!(self.shape, DeepSeek41Shape::Main)
        {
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
        let raw = alloc(
            self.device,
            DType::F32,
            vec![self.rows, 1280 + DIM],
            "Q-A and KV",
        )?;
        let qr = alloc(
            self.device,
            DType::F32,
            vec![self.rows, 1280],
            "query latent",
        )?;
        let q = alloc(
            self.device,
            DType::BF16,
            vec![1, self.rows, HEADS, DIM],
            "rotated queries",
        )?;
        let window = alloc(self.device, DType::BF16, vec![1, self.rows, DIM], "window")?;
        self.session.barrier_between(
            &[x, qa_norm, kv_norm, phases, self.invalid],
            &[&raw, &qr, &q, &window, self.invalid],
        );
        // Q-B is independent of the selector. Leave its last write open
        // only where project_after_index will publish both together.
        let route = self.cfg.layer_plans[layer];
        let deferred = match route {
            LayerPlan::Flash1017 {
                attention: Some(plan),
                ..
            } if plan.index == Source::Produce => match self.rows {
                1 => {
                    // A short prefix is ranked by one group, or by passes
                    // that begin with a few: Q-B fits beside either.
                    let width = (self.start + 1) / route.ratio() as usize;
                    let short = match plan.candidates {
                        Some(Source::Reuse(_)) => !self.candidate_gather(width),
                        _ => width < 16_384,
                    };
                    (short || (40_961..=73_728).contains(&(self.start + 1)))
                        && mlx_native::tuned_m5(&self.device.name())
                }
                2..=4 if matches!(plan.candidates, Some(Source::Reuse(_))) => {
                    self.candidate_gather((self.start + self.rows) / route.ratio() as usize)
                }
                _ => false,
            },
            _ => false,
        } && !self.session.encoder_mut().is_capturing();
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
