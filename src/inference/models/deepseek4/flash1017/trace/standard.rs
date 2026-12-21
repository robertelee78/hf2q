//! Test-only independent scalar oracle over actual trained-model activations.
use super::*;
use crate::inference::glp::standard::{Clamp, Coordinate, StandardGlp};

impl Flash1017 {
    pub(crate) fn capture_standard_steering(
        &mut self,
        ids: &[u32],
        policy: &StandardGlp,
        alpha: f32,
    ) -> Result<MlxBuffer> {
        ensure!(
            ACTIVE.replace(Some(Capture::new())).is_none(),
            "nested F7 capture"
        );
        let result = self.forward_with_taps(ids);
        let views = ACTIVE.take().context("missing F7 capture")?;
        let (logits, _) = result?;
        let width = policy.width;
        let rank = policy.rank as usize;
        let mut changed = 0usize;
        let mut distinct_copies = false;
        for bank in policy.directions.chunks_exact(rank) {
            let layer = bank[0].coordinate.layer;
            let scale = policy.layer_scales.get(&layer).copied().unwrap_or(1.0);
            let strength: Vec<_> = policy
                .dir_scales
                .iter()
                .map(|value| alpha * *value * scale)
                .collect();
            for (site, streams) in [("writer", 1usize), ("fold", 4)] {
                let label = format!("blk.{layer}.glp_standard.{site}");
                let values = |suffix: &str| -> Result<&[f32]> {
                    views
                        .get(&format!("{label}.{suffix}"))
                        .with_context(|| format!("missing {label}.{suffix}"))?
                        .as_logical_slice()
                        .map_err(Into::into)
                };
                let count = ids.len() * streams * width;
                let before = values("before")?.get(..count).context("short F7 input")?;
                let after = values("after")?.get(..count).context("short F7 output")?;
                ensure!(
                    before.iter().chain(after).all(|value| value.is_finite()),
                    "nonfinite F7 activation"
                );
                if strength.iter().all(|value| *value == 0.0) {
                    ensure!(
                        before
                            .iter()
                            .zip(after)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "zero dose changed {label}"
                    );
                    continue;
                }
                for row in 0..ids.len() {
                    let row_input = &before[row * streams * width..(row + 1) * streams * width];
                    if streams == 4 {
                        distinct_copies |= row_input[..width]
                            .iter()
                            .zip(&row_input[width..2 * width])
                            .any(|(a, b)| a.to_bits() != b.to_bits());
                    }
                    // F64 scalar mean/dot is deliberately independent of the
                    // GPU reduction tree and never normalizes either bank.
                    let mean: Vec<_> = (0..width)
                        .map(|col| {
                            (0..streams)
                                .map(|stream| f64::from(row_input[stream * width + col]))
                                .sum::<f64>()
                                / streams as f64
                        })
                        .collect();
                    let coefficients: Vec<_> = bank
                        .iter()
                        .zip(&strength)
                        .map(|(direction, strength)| {
                            if *strength == 0.0 {
                                return 0.0;
                            }
                            let probe = policy
                                .probes
                                .iter()
                                .find(|probe| probe.coordinate == direction.coordinate)
                                .unwrap_or(direction);
                            let dot = mean
                                .iter()
                                .zip(&probe.values)
                                .map(|(a, b)| a * f64::from(*b))
                                .sum::<f64>();
                            let bias = policy
                                .layer_biases
                                .get(&Coordinate {
                                    layer,
                                    direction: direction.coordinate.direction,
                                })
                                .copied()
                                .unwrap_or(0.0);
                            let z = dot - f64::from(bias);
                            f64::from(*strength)
                                * if policy.clamp == Clamp::Relu {
                                    z.max(0.0)
                                } else {
                                    z
                                }
                        })
                        .collect();
                    for col in 0..width {
                        let update = bank
                            .iter()
                            .zip(&coefficients)
                            .map(|(direction, coefficient)| {
                                coefficient * f64::from(direction.values[col])
                            })
                            .sum::<f64>();
                        for stream in 0..streams {
                            let index = (row * streams + stream) * width + col;
                            let expected = f64::from(before[index]) - update;
                            let tolerance =
                                2e-4 * (1.0 + f64::from(before[index]).abs() + update.abs());
                            ensure!(
                                (f64::from(after[index]) - expected).abs() <= tolerance,
                                "F7 oracle differs at {label}:{row}:{stream}:{col}"
                            );
                            changed +=
                                usize::from(before[index].to_bits() != after[index].to_bits());
                        }
                    }
                }
            }
        }
        if alpha != 0.0 {
            ensure!(
                changed > 0 && distinct_copies,
                "F7 must move real activations with nonidentical copies"
            );
        }
        println!(
            "F7 oracle layers={} rows={} changed={changed} nonidentical_copies={distinct_copies}",
            policy.directions.len() / rank,
            ids.len()
        );
        Ok(logits)
    }
}
