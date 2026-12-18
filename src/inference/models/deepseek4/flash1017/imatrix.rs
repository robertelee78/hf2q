//! ADR-066 C7b. Capture the actual operands used by the served target, not
//! the diagnostic graph's FP8 simulation or the post-reduction output.
use super::*;
use crate::quantize::imatrix::{Accumulator, AccumulatorRegistry};
use half::bf16;
use rayon::prelude::*;
use std::cell::{Cell, RefCell};

const LAYERS: usize = 40;
const EXPERTS: usize = 384;
const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const K: usize = 6;

struct Snapshot {
    input: MlxBuffer,
    ids: MlxBuffer,
    down: MlxBuffer,
}

#[derive(Default)]
pub(crate) struct Tap {
    next: Cell<usize>,
    buffers: RefCell<Vec<Snapshot>>,
}

impl Tap {
    pub(super) fn snapshot(
        &self,
        graph: &mut Encode<'_, '_>,
        layer: usize,
        input: &MlxBuffer,
        ids: &MlxBuffer,
        down: &MlxBuffer,
    ) -> Result<()> {
        let rows = graph.rows;
        ensure!(
            layer == self.next.get() && layer < LAYERS && graph.floor.is_none() && rows > K,
            "expected one whole Flash-1214 prefill at layer {layer}"
        );
        ensure!(
            input.shape() == [rows, HIDDEN]
                && input.dtype() == DType::BF16
                && ids.shape() == [rows, K]
                && ids.dtype() == DType::U32
                && down.shape() == [rows * K, INTER]
                && down.dtype() == input.dtype(),
            "unexpected Flash-1214 expert geometry"
        );
        // LayerScratch recycles all three operands. Keep dedicated storage
        // across chunks of the same width.
        let mut buffers = self.buffers.borrow_mut();
        if layer == 0
            && buffers.first().is_some_and(|b| {
                b.input.shape() != input.shape() || b.input.dtype() != input.dtype()
            })
        {
            buffers.clear();
        }
        if layer == buffers.len() {
            let reserve = |x: &MlxBuffer| {
                alloc_persistent(
                    graph.device,
                    x.dtype(),
                    x.shape().to_vec(),
                    "imatrix operand",
                )
            };
            buffers.push(Snapshot {
                input: reserve(input)?,
                ids: reserve(ids)?,
                down: reserve(down)?,
            });
        }
        let dst = &buffers[layer];
        graph.session.barrier();
        for (src, out) in [(input, &dst.input), (ids, &dst.ids), (down, &dst.down)] {
            graph.session.encoder_mut().blit_copy_bytes(
                src,
                0,
                out,
                0,
                src.data_byte_len() as u64,
            )?;
        }
        graph.session.barrier();
        self.next.set(layer + 1);
        Ok(())
    }

    /// Call only after the cold forward completed and its sticky routing
    /// error check passed. A partial capture cannot reuse stale layers.
    pub(crate) fn reduce(&mut self, sums: &mut Sums, rows: usize) -> Result<()> {
        ensure!(self.next.get() == LAYERS, "incomplete imatrix capture");
        let buffers = self.buffers.get_mut();
        sums.0
            .par_iter_mut()
            .zip_eq(buffers.par_iter())
            .try_for_each(|(bank, b)| -> Result<()> {
                ensure!(b.input.shape()[0] == rows, "imatrix prompt split changed");
                bank.add(
                    b.ids.as_logical_slice::<u32>()?,
                    b.input.as_logical_slice::<bf16>()?,
                    b.down.as_logical_slice::<bf16>()?,
                )
            })?;
        self.next.set(0);
        Ok(())
    }
}

struct Bank {
    gate: Accumulator,
    down: Accumulator,
}

impl Bank {
    fn add(&mut self, ids: &[u32], input: &[bf16], down: &[bf16]) -> Result<()> {
        let mut x = [0.0; HIDDEN];
        let mut y = [0.0; INTER];
        let gate = &mut x[..self.gate.n_per_row];
        let value = &mut y[..self.down.n_per_row];
        for (row, routes) in ids.chunks_exact(K).enumerate() {
            input[row * gate.len()..(row + 1) * gate.len()].convert_to_f32_slice(gate);
            for (slot, &id) in routes.iter().enumerate() {
                ensure!(!routes[..slot].contains(&id), "duplicate Flash-1214 expert");
                self.gate.absorb_moe(id as usize, gate)?;
                // Weighted SwiGLU is already in the original token/slot
                // order. Applying the route weight here again is incorrect.
                let i = row * K + slot;
                down[i * value.len()..(i + 1) * value.len()].convert_to_f32_slice(value);
                self.down.absorb_moe(id as usize, value)?;
            }
        }
        Ok(())
    }
}

pub(crate) struct Sums(Vec<Bank>);

impl Sums {
    pub(crate) fn new() -> Self {
        Self(
            (0..LAYERS)
                .map(|layer| Bank {
                    gate: Accumulator::new(
                        format!("blk.{layer}.ffn_gate_exps.weight"),
                        HIDDEN,
                        EXPERTS,
                    ),
                    down: Accumulator::new(
                        format!("blk.{layer}.ffn_down_exps.weight"),
                        INTER,
                        EXPERTS,
                    ),
                })
                .collect(),
        )
    }

    pub(crate) fn finish(self, rows: usize) -> Result<AccumulatorRegistry> {
        ensure!(
            (1..1 << 24).contains(&rows),
            "imatrix counts must be exact in F32"
        );
        let mut registry = AccumulatorRegistry::new();
        for (layer, Bank { gate, down }) in self.0.into_iter().enumerate() {
            ensure!(
                gate.counts == down.counts && gate.counts.iter().sum::<i64>() == (rows * K) as i64,
                "imatrix route conservation failed at layer {layer}"
            );
            // Both projections consume the very same row. Duplicate only
            // for serialization, not for each lookup and accumulation.
            let up =
                registry.register(&format!("blk.{layer}.ffn_up_exps.weight"), HIDDEN, EXPERTS)?;
            up.values.copy_from_slice(&gate.values);
            up.counts.copy_from_slice(&gate.counts);
            for bank in [gate, down] {
                ensure!(
                    bank.values.iter().all(|v| v.is_finite() && *v >= 0.0)
                        && bank.values.iter().any(|&v| v > 0.0),
                    "invalid statistics for {}",
                    bank.name
                );
                registry.insert_completed(bank)?;
            }
        }
        Ok(registry)
    }
}

#[cfg(test)]
mod compact;

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Bank {
        Bank {
            gate: Accumulator::new("gate".into(), 2, 8),
            down: Accumulator::new("down".into(), 1, 8),
        }
    }

    #[test]
    fn imatrix_uses_routed_rows_and_weighted_slot_values_once() -> Result<()> {
        let ids = [0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 0];
        let x = [2.0, -3.0, 1.0, 4.0];
        let y = [0.5, -2., 3., 4., 5., 6., 7., 8., 9., 10., 11., -1.5];
        let mut bank = tiny();
        bank.add(&ids, &x.map(bf16::from_f32), &y.map(bf16::from_f32))?;
        assert_eq!(bank.gate.counts, [2, 1, 2, 2, 2, 2, 1, 0]);
        assert_eq!(bank.down.counts, bank.gate.counts);
        assert_eq!(&bank.gate.values[..4], &[5., 25., 4., 9.]);
        assert_eq!(&bank.gate.values[12..], &[1., 16., 0., 0.]);
        assert_eq!(bank.down.values, [2.5, 4., 130., 116., 106., 100., 49., 0.]);
        Ok(())
    }

    #[test]
    fn imatrix_rejects_duplicate_or_invalid_experts() {
        for bad in [0, 8] {
            assert!(tiny()
                .add(&[0, 1, 2, 3, 4, bad], &[bf16::ONE; 2], &[bf16::ONE; K])
                .is_err());
        }
    }
}
