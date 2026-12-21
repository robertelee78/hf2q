//! ADR-069 V1. Dedicated paired Qwen4 encoder; no dispatch from a CLIP
//! architecture alias. F32 is the widened control, not an implicit fallback
//! for a missing BF16 operation. Both modes use the same source BF16 values.

mod attention;
mod dense;
mod moments;
mod processor;
#[cfg(test)]
mod proof;
mod resize;
#[cfg(test)]
mod tests;
pub(crate) mod video;

use anyhow::{ensure, Result};
use half::bf16;
use mlx_native::MlxBuffer;

use crate::models::vit::qwen4::{Dimensions, Pair};
use attention::{attend, Positions};
use dense::{vector, Compute, LayerNorm, Linear, PatchEmbed};
pub(crate) use processor::ImagePlan;
use processor::PATCH_WIDTH;
pub use processor::{prepare_image, FrameIdentity, Grid, Prepared, VideoPlan};

#[derive(Debug, thiserror::Error)]
#[error("cancelled Qwen4 vision operation")]
pub(crate) struct Cancelled;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Arithmetic {
    Bf16,
    F32,
}

impl Arithmetic {
    #[inline]
    fn cast(self, x: f32) -> f32 {
        match self {
            Self::Bf16 => bf16::from_f32(x).to_f32(),
            Self::F32 => x,
        }
    }
}

struct Block {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    norm2: LayerNorm,
    up: Linear,
    down: Linear,
}

pub struct Tower {
    ctx: Compute,
    dims: Dimensions,
    stem: PatchEmbed,
    positions: Vec<f32>,
    blocks: Vec<Block>,
    post: LayerNorm,
    merger: [Linear; 2],
}

fn residual(state: &mut MlxBuffer, update: MlxBuffer, mode: Arithmetic) -> Result<()> {
    for (x, y) in state
        .as_mut_slice::<f32>()?
        .iter_mut()
        .zip(update.as_slice::<f32>()?)
    {
        *x = mode.cast(*x + y);
    }
    Ok(())
}

impl Block {
    fn apply(
        &self,
        ctx: &mut Compute,
        state: &mut MlxBuffer,
        positions: &Positions,
        heads: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        {
            let norm = self.norm1.apply(ctx, state)?;
            let qkv = self.qkv.apply(ctx, &norm, cancelled)?;
            drop(norm);
            let weighted = attend(ctx, &qkv, positions, heads, cancelled)?;
            drop(qkv);
            residual(state, self.proj.apply(ctx, &weighted, cancelled)?, ctx.mode)?;
        }
        let norm = self.norm2.apply(ctx, state)?;
        let mut up = self.up.apply(ctx, &norm, cancelled)?;
        drop(norm);
        let data = up.as_mut_slice::<f32>()?;
        match ctx.mode {
            Arithmetic::F32 => super::vit::gelu_pytorch_tanh_in_place(data),
            Arithmetic::Bf16 => {
                // The live vector tanh saturates at |x| > 12.5 ln(2).
                // In the negative tail, one ulp here survives cancellation.
                for value in data {
                    let x = *value;
                    let z = 0.797_884_6 * (x + 0.044_715 * x * x * x);
                    let tanh = if z.abs() > 12.5 * std::f32::consts::LN_2 {
                        z.signum()
                    } else {
                        z.tanh()
                    };
                    *value = ctx.mode.cast((0.5 * x) * (1.0 + tanh));
                }
            }
        }
        residual(state, self.down.apply(ctx, &up, cancelled)?, ctx.mode)
    }
}

fn taps(index: usize, count: usize, side: usize) -> [(usize, f32); 2] {
    let pos = (index * (side - 1)) as f32 / (count - 1) as f32;
    let floor = pos as usize;
    let frac = pos - floor as f32;
    [
        (floor, 1. - frac),
        ((floor + 1).min(side - 1), 1. - (frac - 1.).abs()),
    ]
}

fn add_positions(
    mode: Arithmetic,
    grid: Grid,
    width: usize,
    side: usize,
    table: &[f32],
    dst: &mut [f32],
) {
    for (i, row) in dst.chunks_exact_mut(width).enumerate() {
        let [y, x] = grid.coords(i);
        let ys = taps(y, grid.height, side);
        let xs = taps(x, grid.width, side);
        let source =
            |(y, wy): (usize, f32), (x, wx): (usize, f32)| ((y * side + x) * width, wy * wx);
        let points = [
            source(ys[0], xs[0]),
            source(ys[0], xs[1]),
            source(ys[1], xs[0]),
            source(ys[1], xs[1]),
        ];
        for (c, value) in row.iter_mut().enumerate() {
            let mut sum = 0.;
            for (offset, coefficient) in points {
                sum += table[offset + c] * coefficient;
            }
            *value = mode.cast(*value + mode.cast(sum));
        }
    }
}

impl Tower {
    /// The graph is built only from a content-checked, typed pair. Allocate
    /// widened weights once; no large text tensor is loaded by the encoder.
    pub fn load(pair: &Pair, mode: Arithmetic) -> Result<Self> {
        let ctx = Compute::new(mode)?;
        let dims = pair.profile.dimensions();
        let file = pair.projector();
        let h = dims.hidden;
        let mut blocks = Vec::with_capacity(dims.depth);
        for i in 0..dims.depth {
            let key = |suffix: &str| format!("v.blk.{i}.{suffix}");
            blocks.push(Block {
                norm1: LayerNorm::load(file, &key("ln1"))?,
                qkv: Linear::load(&ctx, file, &key("attn_qkv"), h, h * 3)?,
                proj: Linear::load(&ctx, file, &key("attn_out"), h, h)?,
                norm2: LayerNorm::load(file, &key("ln2"))?,
                up: Linear::load(&ctx, file, &key("ffn_up"), h, dims.intermediate)?,
                down: Linear::load(&ctx, file, &key("ffn_down"), dims.intermediate, h)?,
            });
        }
        Ok(Self {
            stem: PatchEmbed::load(&ctx, file, h)?,
            positions: vector(file, "v.position_embd.weight")?,
            blocks,
            post: LayerNorm::load(file, "v.post_ln")?,
            merger: [
                Linear::load(&ctx, file, "mm.0", h * 4, h * 4)?,
                Linear::load(&ctx, file, "mm.2", h * 4, dims.projected)?,
            ],
            ctx,
            dims,
        })
    }

    /// Temporal pair, then block-row, block-column, then text features. The
    /// companion's trained merger is the only source of text embeddings.
    pub fn forward(&mut self, input: &Prepared) -> Result<Vec<f32>> {
        let mut features = Vec::new();
        self.append(input, &mut features, &|| false)?;
        Ok(features)
    }

    pub(crate) fn append(
        &mut self,
        input: &Prepared,
        features: &mut Vec<f32>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        self.run(input.grid(), input.patches(), features, None, cancelled)
    }

    fn run(
        &mut self,
        grid: Grid,
        patches: &[f32],
        features: &mut Vec<f32>,
        mut trace: Option<&mut dyn std::io::Write>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        ensure!(!cancelled(), Cancelled);
        let rows = grid.rows()?;
        ensure!(
            patches.len() == rows * PATCH_WIDTH && patches.iter().all(|x| (-1.0..=1.0).contains(x)),
            "malformed Qwen4 normalized patch data"
        );
        let d = self.dims;
        let ctx = &mut self.ctx;
        let positions = Positions::new(grid, d.hidden / d.heads);
        let frame = grid.width * grid.height;
        features.try_reserve_exact(rows / 4 * d.projected)?;
        for pair in patches.chunks_exact(frame * PATCH_WIDTH) {
            ensure!(!cancelled(), Cancelled);
            let mut state = self.stem.apply(ctx, pair, cancelled)?;
            add_positions(
                ctx.mode,
                grid,
                d.hidden,
                d.side,
                &self.positions,
                state.as_mut_slice()?,
            );
            if let Some(out) = trace.as_mut() {
                out.write_all(bytemuck::cast_slice(state.as_slice::<f32>()?))?;
            }
            for block in &self.blocks {
                ensure!(!cancelled(), Cancelled);
                block.apply(ctx, &mut state, &positions, d.heads, cancelled)?;
                if let Some(out) = trace.as_mut() {
                    out.write_all(bytemuck::cast_slice(state.as_slice::<f32>()?))?;
                }
            }
            // Normalize individual patches *before* grouping four adjacent
            // rows. They are already block-major, so the reshape is free.
            let normalized = self.post.apply(ctx, &state)?;
            drop(state);
            let merged = self.merger[0].apply(ctx, &normalized, cancelled)?;
            let activated = ctx.merger_gelu(merged)?;
            let projected = self.merger[1].apply(ctx, &activated, cancelled)?;
            let values = projected.as_slice::<f32>()?;
            ensure!(
                values.len() == frame / 4 * d.projected && values.iter().all(|v| v.is_finite()),
                "invalid Qwen4 projected embeddings"
            );
            ensure!(!cancelled(), Cancelled);
            features.extend_from_slice(values);
        }
        Ok(())
    }
}
