//! The DSpark draft block of the file: its weights and its arithmetic. Nothing
//! runs it yet. #1081 puts it on the writing graph; until then a file that has
//! the block writes without it.
#![allow(dead_code)]
use super::*;
use crate::arch::entries::inkling2_loop::TAPS;
use sha2::{Digest, Sha256};

mod decoder;
mod markov;
mod weights;

const BLOCK: usize = 8;
const STEPS: usize = BLOCK - 1;
const RANK: usize = 256;
const PADDED: usize = 201024;
const DIM: usize = 128;
const QUERY: usize = 24 * DIM;
const KV: usize = 8 * DIM;
const HEAD_TILE: usize = 4096;

pub(super) struct Model {
    binding: weights::Binding,
    alpha: [f32; 16],
    mask: Vec<f32>,
    layers: [decoder::Layer; 3],
    norm: Vec<f32>,
    markov: markov::Head,
}

impl Model {
    fn mix(&self, taps: &[Vec<f32>; 4], index: usize, gain: &[f32]) -> Vec<f32> {
        let mut x = vec![0.; WIDTH];
        for (i, tap) in taps.iter().enumerate() {
            let a = self.alpha[4 * index + i];
            for (y, &v) in x.iter_mut().zip(tap) {
                *y += a * v;
            }
        }
        normalize(&mut x, gain);
        x
    }
}

fn normalize(x: &mut [f32], gain: &[f32]) {
    for row in x.chunks_exact_mut(gain.len()) {
        let unit = rms(row);
        for ((v, u), &g) in row.iter_mut().zip(unit).zip(gain) {
            *v = bf(u * g);
        }
    }
}

// B2 uses the CPU matrix reduction (increasing K), not target GEMV or
// block-of-32 quantized accumulation. Only the F32 operand selects that
// order in the published primitive. BF16 weights widen exactly at placement.
fn matrix(o: &Ops<'_>, weight: &MlxBuffer, x: &[f32], rounded: bool) -> Result<Vec<f32>> {
    use mlx_native::ops::deepseek41_projection::dispatch_deepseek41_dspark_projection;
    let &[n, k] = weight.shape() else {
        anyhow::bail!("expected DSpark matrix")
    };
    ensure!(weight.dtype() == DType::F32, "wrong DSpark reduction class");
    let rows = x.len() / k;
    let input = upload(o.device, DType::F32, &[rows, k], x)?;
    let dst = alloc(o.device, DType::F32, &[rows, n])?;
    let mut cmd = o.device.command_encoder()?;
    dispatch_deepseek41_dspark_projection(
        &mut cmd,
        &mut o.registry.borrow_mut(),
        o.device,
        &input,
        weight,
        &dst,
    )?;
    cmd.commit_and_wait()?;
    let mut output = floats(&dst)?;
    if rounded {
        for v in &mut output {
            *v = bf(*v);
        }
    }
    Ok(output)
}

/// The matrix product of the recurrence, which reads its BF16 weights.
fn linear(o: &Ops<'_>, weight: &MlxBuffer, x: &[f32]) -> Result<Vec<f32>> {
    let &[n, k] = weight.shape() else {
        anyhow::bail!("expected DSpark matrix")
    };
    ensure!(k == x.len(), "wrong DSpark matrix input");
    let input = upload(o.device, DType::F32, &[1, k], x)?;
    let dst = alloc(o.device, DType::F32, &[1, n])?;
    let mut cmd = o.device.command_encoder()?;
    let r = &mut o.registry.borrow_mut();
    state::dispatch_ordered_projection(&mut cmd, r, o.device, &input, weight, &dst)?;
    cmd.commit_and_wait()?;
    floats(&dst)
}
