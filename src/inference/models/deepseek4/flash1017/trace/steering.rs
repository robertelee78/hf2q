//! F1 local oracle for make_canary_glp.py --flash1017. The independent
//! one-hot probes must delete exactly one component of each targeted row.
use super::*;

const H: usize = 5120;

impl Flash1017 {
    pub(crate) fn capture_steering(&mut self, ids: &[u32]) -> Result<MlxBuffer> {
        ensure!(ACTIVE.replace(Some(Capture::new())).is_none(), "nested F1 capture");
        let result = self.forward_with_taps(ids);
        let views = ACTIVE.take().context("missing F1 capture")?;
        let (logits, taps) = result?;
        let values = |name: &str| -> Result<&[f32]> {
            Ok(views.get(name).with_context(|| format!("missing {name}"))?.as_logical_slice()?)
        };
        for layer in [13, 36] {
            let next = layer + 1;
            let carried = values(&format!("blk.{layer}.hc_ffn.next"))?;
            ensure!(carried == values(&format!("blk.{next}.hc_attn.previous"))?, "stale HC pre-mix");
            let out = values(&format!("blk.{layer}.residual_out"))?;
            let input = values(&format!("blk.{next}.residual_in"))?;
            ensure!((out == input) == (layer == 36), "wrong Engram boundary at {next}");
            if let Some(BoundPolicy::Native(glp)) = &self.glp {
                let before = values(&format!("blk.{layer}.glp_input"))?;
                let (after, streams) = match glp.vector.hook_point {
                    GlpHookPoint::FfnOutPreResidual => (values(&format!("blk.{layer}.ffn"))?, 1),
                    GlpHookPoint::ResidualStreamPostLayer => (out, 4),
                    _ => anyhow::bail!("unexpected probe site"),
                };
                ensure!(before.len() == ids.len() * streams * H && before.len() == after.len());
                let mut changed = [false; 4];
                for (i, (&a, &b)) in before.iter().zip(after).enumerate() {
                    let stream = i / H % streams;
                    if glp.alpha == 1.0 && i % H == layer + stream {
                        ensure!(b == 0.0, "component survived at {layer}:{i}");
                        changed[stream] |= a != 0.0;
                    } else {
                        ensure!(a.to_bits() == b.to_bits(), "unexpected shift at {layer}:{i}");
                    }
                }
                ensure!(changed[..streams].iter().all(|&v| v == (glp.alpha == 1.0)));
            }
        }
        // The draft receives rounded, lane-ordered means of the true layer
        // input, not a second collapse using the carried HC coefficients.
        let captured = taps.captured_values()?;
        ensure!(captured.len() == ids.len() * 3 * H);
        for stage in 0..3 {
            let input = values(&format!("blk.{}.residual_in", 37 + stage))?;
            for row in 0..ids.len() {
                for col in 0..H {
                    let sum = (0..4).fold(0.0_f32, |v, lane| {
                        input[(row * 4 + lane) * H + col].mul_add(0.25, v)
                    });
                    let actual = captured[(row * 3 + stage) * H + col];
                    ensure!(half::bf16::from_f32(sum).to_f32() == actual,
                        "wrong DSpark mean at {stage}:{row}:{col}");
                }
            }
        }
        Ok(logits)
    }
}
