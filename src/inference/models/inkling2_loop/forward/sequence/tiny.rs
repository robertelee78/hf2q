//! Reduced B2 geometry only. N3 accepts exactly 24/8 heads of dimension 128.
use super::*;

fn clip(x: &mut [f32], threshold: f32, tau: f32) {
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    let gain = (threshold / (norm + 1e-6)).min(1.0);
    for v in x {
        *v = bf(bf(*v * gain) * tau);
    }
}

fn queries(
    projected: &MlxBuffer,
    scales: &MlxBuffer,
    result: &mut MlxBuffer,
    threshold: f32,
    tau: f32,
) -> Result<()> {
    ensure!(
        scales.dtype() == DType::BF16 && scales.shape() == &projected.shape()[1..],
        "invalid query scales"
    );
    let mut x = floats(projected)?;
    for (value, scale) in x.iter_mut().zip(scales.as_logical_slice::<bf16>()?) {
        *value *= scale.to_f32();
    }
    for head in x.chunks_exact_mut(scales.shape()[1]) {
        clip(head, threshold, tau);
    }
    store(result, &x)
}

fn store(dst: &mut MlxBuffer, values: &[f32]) -> Result<()> {
    for (dst, &x) in dst.as_logical_mut_slice::<bf16>()?.iter_mut().zip(values) {
        *dst = bf16::from_f32(x);
    }
    Ok(())
}

impl Slot {
    pub(super) fn tiny_conv(
        &self,
        index: usize,
        taps: &MlxBuffer,
        dynamic: Option<&MlxBuffer>,
    ) -> Result<Vec<f32>> {
        let raw = self.row.raw[index].as_logical_slice::<f32>()?;
        let history = self.history[index].as_logical_slice::<bf16>()?;
        let width = raw.len();
        ensure!(
            taps.dtype() == DType::BF16 && taps.shape() == [4, width],
            "invalid convolution taps"
        );
        let taps = taps.as_logical_slice::<bf16>()?;
        let coefficients = dynamic.map(|d| d.as_logical_slice::<f32>()).transpose()?;
        let divisor = if coefficients.is_some() {
            3.0
        } else {
            5.0f32.sqrt()
        };
        let count = (self.cursor + 1).min(4);
        let mut output = Vec::with_capacity(width);
        for (c, &x) in raw.iter().enumerate() {
            let mut sum = 0.0;
            for j in 0..count {
                // Conv1d is oldest-first with current at tap 3. In the dynamic
                // kernel both tap planes count backwards from the current row.
                let (lag, tap) = if let Some(coeff) = coefficients {
                    (
                        j,
                        taps[j * width + c].to_f32() + coeff[c / self.shape.dim * 4 + j],
                    )
                } else {
                    (count - 1 - j, taps[(4 - count + j) * width + c].to_f32())
                };
                let sample = if lag == 0 {
                    x
                } else {
                    history[(self.cursor - lag) % 4 * width + c].to_f32()
                };
                sum += tap * sample;
            }
            output.push(bf((sum + x) / divisor));
        }
        Ok(output)
    }

    pub(super) fn tiny_attention(&mut self, w: &Weights, trace: &mut Trace) -> Result<()> {
        let tau = match self.mode {
            state::Attention::Local => 1.0,
            state::Attention::Global { .. } => {
                1.0 + 0.1 * ((self.cursor + 1) as f32 / 8192.0).max(1.0).ln()
            }
        };
        let limit = 512.0f32.sqrt();
        let row = &mut self.row;
        queries(
            &row.q,
            w.get("attn_q_clip.scale")?,
            &mut row.query,
            limit,
            tau,
        )?;
        queries(
            &row.rel,
            w.get("attn_rel_clip.scale")?,
            &mut row.relative,
            8.0,
            tau,
        )?;
        let Shape { heads, kv, dim, .. } = self.shape;
        let [kt, vt] = self.kv_taps(w)?;
        let coeff = self.row.dynamic.as_ref();
        let mut k = self.tiny_conv(0, kt, coeff.map(|c| &c[0]))?;
        let mut v = self.tiny_conv(1, vt, coeff.map(|c| &c[1]))?;
        for head in k.chunks_exact_mut(dim) {
            clip(head, limit, 1.0);
        }
        for head in v.chunks_exact_mut(dim) {
            let normalized = rms(head);
            head.copy_from_slice(&normalized);
        }
        store(&mut self.row.key, &k)?;
        store(&mut self.row.value, &v)?;
        let probability = self.probabilities(w, trace)?;
        let capacity = self.capacity();
        let n = probability.len() / heads;
        let prior = self.values.as_logical_slice::<bf16>()?;
        let incoming = self.row.value.as_logical_slice::<bf16>()?;
        let gate = self.row.gate.as_logical_slice::<f32>()?;
        let gated = self.row.gated.as_logical_mut_slice::<f32>()?;
        for (h, weights) in probability.chunks_exact(n).enumerate() {
            let group = h / (heads / kv);
            for i in 0..dim {
                let mut pv = 0.0;
                for (j, &weight) in weights.iter().enumerate() {
                    let pos = self.cursor + 1 - n + j;
                    let values = if pos == self.cursor {
                        incoming
                    } else {
                        &prior[pos % capacity * kv * dim..]
                    };
                    pv += weight * values[group * dim + i].to_f32();
                }
                let at = h * dim + i;
                gated[at] = bf(bf(pv) * sigmoid(gate[at]));
            }
        }
        Ok(())
    }

    pub(super) fn tiny_commit(&mut self) -> Result<()> {
        let offset = self.cursor % self.capacity() * self.shape.kv * self.shape.dim;
        for (plane, row) in [
            (&mut self.keys, &self.row.key),
            (&mut self.values, &self.row.value),
        ] {
            let values = row.as_logical_slice::<bf16>()?;
            plane.as_logical_mut_slice::<bf16>()?[offset..offset + values.len()]
                .copy_from_slice(values);
        }
        for (history, raw) in self.history.iter_mut().zip(&self.row.raw) {
            let values = raw.as_logical_slice::<f32>()?;
            let start = self.cursor % 4 * values.len();
            let target = &mut history.as_logical_mut_slice::<bf16>()?[start..start + values.len()];
            for (dst, &x) in target.iter_mut().zip(values) {
                *dst = bf16::from_f32(x);
            }
        }
        Ok(())
    }
}
