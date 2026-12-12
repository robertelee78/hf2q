//! Bounded flash-attention replay for the pinned CPU arithmetic contract.
//! Only the scalar inter-tile factors and zero to three score remainders
//! use host expf. Metal precise::exp and correctly rounded exp both differ
//! from Darwin expf on trained rows. No score matrix or Q/K/V readback.
use super::{as_bytes, run, DType, GpuContext, KernelArg, MlxBuffer, MlxDevice, Result, WIDTH};

pub(super) const TILES: &str = "deepseek41_vision_attention_ordered";
pub(super) const FOLD: &str = "deepseek41_vision_attention_fold";
const HEADS: usize = 16;
const KEYS: usize = 512;
const QUERIES: usize = 512;

pub(super) struct Scratch {
    partial: MlxBuffer,
    mass: MlxBuffer,
    scalar: MlxBuffer,
    scalars_per_row: usize,
    rows: usize,
}

impl Scratch {
    pub(super) fn new(device: &MlxDevice, rows: usize) -> Result<Self> {
        let tiles = rows.div_ceil(KEYS);
        let tail = rows % 4;
        let batch = rows.min(QUERIES);
        let alloc = |stride: usize| {
            device.alloc_buffer(batch * stride * 4, DType::F32, vec![batch, stride])
        };
        let scalars_per_row = HEADS * (tiles - 1 + tail);
        Ok(Self {
            partial: alloc(WIDTH * (tiles + if tail == 0 { 0 } else { 3 }))?,
            mass: alloc(HEADS * tiles)?,
            scalar: alloc(scalars_per_row.max(1))?,
            scalars_per_row,
            rows,
        })
    }

    pub(super) fn apply(
        &mut self,
        ctx: &mut GpuContext,
        (q, k, v): (MlxBuffer, MlxBuffer, MlxBuffer),
    ) -> Result<MlxBuffer> {
        let out =
            ctx.device()
                .alloc_buffer(self.rows * WIDTH * 4, DType::F32, vec![self.rows, WIDTH])?;
        for first in (0..self.rows).step_by(QUERIES) {
            let batch = QUERIES.min(self.rows - first);
            let p = [self.rows as u32, first as u32];
            run(ctx, false, batch, |g| {
                g.dispatch(
                    TILES,
                    &[
                        (0, KernelArg::Bytes(as_bytes(&p))),
                        (1, KernelArg::Buffer(&q)),
                        (2, KernelArg::Buffer(&k)),
                        (3, KernelArg::Buffer(&v)),
                        (4, KernelArg::Buffer(&self.partial)),
                        (5, KernelArg::Buffer(&self.mass)),
                        (6, KernelArg::Buffer(&self.scalar)),
                    ],
                    batch,
                    HEADS,
                    256,
                )
            })?;
            for x in &mut self.scalar.as_logical_mut_slice::<f32>()?[..batch * self.scalars_per_row]
            {
                *x = if *x == 0.0 { 1.0 } else { x.exp() };
            }
            run(ctx, false, batch, |g| {
                g.dispatch(
                    FOLD,
                    &[
                        (0, KernelArg::Bytes(as_bytes(&p))),
                        (1, KernelArg::Buffer(&v)),
                        (2, KernelArg::Buffer(&self.partial)),
                        (3, KernelArg::Buffer(&self.mass)),
                        (4, KernelArg::Buffer(&self.scalar)),
                        (5, KernelArg::Buffer(&out)),
                    ],
                    batch,
                    HEADS,
                    64,
                )
            })?;
        }
        Ok(out)
    }
}
