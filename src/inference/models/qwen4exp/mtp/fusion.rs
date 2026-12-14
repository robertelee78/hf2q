use super::{CaptureSite, Fingerprint, NativeMtp, Refusal, Target, Weight};
use anyhow::{ensure, Context, Result};
use half::bf16;
use mlx_native::ops::dense_mm_bf16::{dense_matmul_bf16_f32_tensor, DenseMmBf16F32Params};
use mlx_native::{DType, KernelRegistry, MlxBuffer};

/// One settled target writer row, in original stream-major BF16 order.
/// Borrowed until consumed or copied by G1 into Component::PreMixer.
pub struct PreMixer<'a> {
    model_set: Fingerprint,
    row: &'a [u16],
}

impl<'a> PreMixer<'a> {
    pub fn bits(&self) -> &'a [u16] {
        self.row
    }
}

impl Target {
    pub fn capture<'a>(&self, site: CaptureSite, row: &'a [u16]) -> Result<PreMixer<'a>> {
        ensure!(
            site == self.descriptor.capture && row.len() == self.descriptor.capture_width,
            Refusal::Capture
        );
        Ok(PreMixer {
            model_set: self.descriptor.model_set,
            row,
        })
    }
}

/// Embedding of the *next* input. Media carries its substituted soft row,
/// never a lookup of the original placeholder ID used by PLE.
pub enum Successor<'a> {
    Token(u32),
    Soft(&'a [u16]),
}

/// Reusable one-position workspace. The five input rows are [embedding,0]
/// and four [0,stream] rows. This uses the mapped C2 [fc_embedding|fc_hidden]
/// columns directly while keeping the two BF16 projection rounding points.
/// A single [embedding,stream] product would round only *after* the sum.
pub struct Fusion<'a, 'd> {
    draft: &'a NativeMtp<'d>,
    inputs: MlxBuffer,
    products: MlxBuffer,
    fused: MlxBuffer,
}

const STREAMS: usize = 4;
const ROWS: usize = STREAMS + 1;

impl<'d> NativeMtp<'d> {
    pub fn fusion(&self) -> Result<Fusion<'_, 'd>> {
        let h = self.target.descriptor.hidden;
        let mut inputs =
            self.device
                .alloc_buffer(ROWS * 2 * h * 4, DType::F32, vec![ROWS, 2 * h])?;
        inputs.as_mut_slice::<f32>()?.fill(0.0);
        let products = self
            .device
            .alloc_buffer(ROWS * h * 4, DType::F32, vec![ROWS, h])?;
        let fused = self
            .device
            .alloc_buffer(STREAMS * h * 2, DType::BF16, vec![1, STREAMS * h])?;
        Ok(Fusion {
            draft: self,
            inputs,
            products,
            fused,
        })
    }
}

fn widen(bits: u16) -> f32 {
    bf16::from_bits(bits).to_f32()
}
fn round(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

// Avoid losing small squares to an increasingly large F32 accumulator.
// One rounded normalization difference fans out over every projected channel.
fn sum_squares(input: &[u16]) -> f32 {
    if input.len() > 32 {
        let (left, right) = input.split_at(input.len() / 2);
        return sum_squares(left) + sum_squares(right);
    }
    input
        .iter()
        .map(|&bits| {
            let x = widen(bits);
            x * x
        })
        .sum()
}

// T:75–95. One global denominator even when writing multiple strided rows.
// The zero-centered learned scale is applied in F32 before the BF16 cast.
fn normalize(input: &[u16], scale: &[u16], output: &mut [f32], h: usize) {
    let sum = sum_squares(input);
    let inv = (sum / input.len() as f32 + 1e-6).sqrt().recip();
    for ((src, weights), dst) in input
        .chunks_exact(h)
        .zip(scale.chunks_exact(h))
        .zip(output.chunks_mut(2 * h))
    {
        for ((x, &v), &w) in dst.iter_mut().zip(src).zip(weights) {
            *x = round(widen(v) * inv * (1.0 + widen(w)));
        }
    }
}

impl Fusion<'_, '_> {
    pub fn scratch_bytes(&self) -> usize {
        self.inputs.byte_len() + self.products.byte_len() + self.fused.byte_len()
    }

    /// Returns a settled [1,4*H] BF16 row ready for the native draft block.
    /// Caller owns scheduling; this boundary never mutates a live cache.
    pub fn project(
        &mut self,
        capture: &PreMixer<'_>,
        next: Successor<'_>,
        registry: &mut KernelRegistry,
    ) -> Result<&MlxBuffer> {
        let draft = self.draft;
        let target = draft.target();
        let h = target.descriptor.hidden;
        ensure!(
            capture.model_set == target.descriptor.model_set,
            Refusal::Target
        );
        let token = match next {
            Successor::Token(id) => target.embedding_row(id)?,
            Successor::Soft(row) => row,
        };
        ensure!(token.len() == h, Refusal::Embedding);
        let input = self.inputs.as_mut_slice::<f32>()?;
        normalize(
            token,
            draft.weight(Weight::EmbeddingNorm).as_slice()?,
            &mut input[..h],
            h,
        );
        normalize(
            capture.row,
            draft.weight(Weight::HiddenNorm).as_slice()?,
            &mut input[3 * h..],
            h,
        );

        let mut encoder = draft.device.command_encoder()?;
        dense_matmul_bf16_f32_tensor(
            &mut encoder,
            registry,
            draft.device,
            draft.weight(Weight::Projection),
            &self.inputs,
            &mut self.products,
            &DenseMmBf16F32Params {
                m: ROWS as u32,
                n: h as u32,
                k: (2 * h) as u32,
                src0_batch: 1,
                src1_batch: 1,
            },
        )
        .context("Qwen4 MTP fc_embedding / fc_hidden")?;
        encoder.commit_and_wait_labeled("qwen4exp.mtp.fusion")?;
        let (embedding, streams) = self.products.as_slice::<f32>()?.split_at(h);
        let output = self.fused.as_mut_slice::<u16>()?;
        for (i, &e) in embedding.iter().enumerate() {
            let projected = round(e);
            for j in 0..STREAMS {
                let k = j * h + i;
                output[k] = bf16::from_f32(round(streams[k]) + projected).to_bits();
            }
        }
        Ok(&self.fused)
    }
}
