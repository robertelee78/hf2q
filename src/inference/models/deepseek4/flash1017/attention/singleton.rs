use super::*;

impl Encode<'_, '_> {
    // Only the packed one-row target has this combination of Q-A and KV
    // norm orders. Keep raw projection and window taps on the traced path.
    pub(super) fn singleton_heads(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        phases: &MlxBuffer,
    ) -> Result<Option<(MlxBuffer, MlxBuffer, MlxBuffer)>> {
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
        query::dispatch(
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
        )?;
        Ok(Some((qr, q, window)))
    }
}
