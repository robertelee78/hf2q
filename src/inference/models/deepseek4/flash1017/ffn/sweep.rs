//! Keep router, shared projections and reduction lane-local. Only the
//! independent routed products can use a wider map without changing a fold.
use super::*;

pub(super) fn lane(buf: &MlxBuffer, index: usize, rows: usize, width: usize) -> Result<MlxBuffer> {
    let count = rows * width;
    let offset = index * count * buf.dtype().size_of();
    ensure!(
        (index + 1) * count * buf.dtype().size_of() <= buf.data_byte_len(),
        "invalid expert lane extent"
    );
    Ok(buf
        .slice_view(offset as u64, count)
        .with_shape(vec![rows, width])?)
}

impl Encode<'_, '_> {
    pub(in super::super) fn sweep_ffn(
        &mut self,
        layer: usize,
        xs: [&MlxBuffer; 4],
        mut finish: impl FnMut(&mut Self, usize, &MlxBuffer) -> Result<()>,
    ) -> Result<()> {
        let moe = Moe {
            served: true,
            device: self.device,
            shape: self.shape,
            invalid: self.invalid,
        };
        let rows = self.rows;
        let total = rows * xs.len();
        let k = self.shape.top_k();
        let hidden = self.shape.hidden_dim();
        let prefix = format!("blk.{layer}");
        let bias = self
            .weights
            .f32_state(&format!("{prefix}.exp_probs_b.bias"))?;
        let input = alloc(
            self.device,
            DType::BF16,
            vec![total, hidden],
            "joint expert input",
        )?;
        let mut routes = Routes::allocate(self.device, total, k)?;
        let mut shared = [const { None }; 4];
        for (i, x) in xs.into_iter().enumerate() {
            #[cfg(test)]
            let mut broken;
            #[cfg(test)]
            let x = if i == 3 && layer == 0 && super::super::joint::POISON_SWEEP.get() {
                broken = alloc_persistent(
                    self.device,
                    DType::F32,
                    vec![rows, hidden],
                    "poisoned FFN input",
                )?;
                let values = broken.as_mut_slice::<f32>()?;
                values.fill(0.0);
                values[0] = f32::NAN;
                &broken
            } else {
                x
            };
            let packed = lane(&input, i, rows, hidden)?;
            self.cast_into(x, &packed)?;
            let mut operand = linear::ProjectionInput::with_other(x, Some(packed));
            let logits = self.route_logits(&moe, &prefix, &mut operand)?;
            moe.route_into(
                self.session,
                self.registry,
                &logits,
                bias,
                None,
                &Routes {
                    indices: lane(&routes.indices, i, rows, k)?,
                    safe_ids: lane(&routes.safe_ids, i, rows, k)?,
                    weights: lane(&routes.weights, i, rows, k)?,
                },
            )?;
            shared[i] = Some(self.shared_ffn(&moe, &prefix, &mut operand)?);
        }
        // Consumers of the full roots must observe all disjoint view writes.
        self.session.barrier();
        routes.weights = routes.weights.with_shape(vec![total * k])?;
        let banks = self.expert_banks(&prefix)?;
        let products = self.routed_products(&input, &routes, banks, None)?;
        self.session.barrier();
        for (i, shared) in shared.iter().enumerate() {
            let routed = lane(&products, i, rows * k, hidden)?.with_shape(vec![rows, k, hidden])?;
            let sum = moe.reduce(
                self.session,
                self.registry,
                &lane(&routes.indices, i, rows, k)?,
                &routed,
                shared.as_ref().expect("shared expert"),
            )?;
            finish(self, i, &sum)?;
        }
        Ok(())
    }
}
