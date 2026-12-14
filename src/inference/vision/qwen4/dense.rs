//! Dense projections and both attention products use the published F32
//! primitive. A settled submission is a hard boundary before any host view.
//! Tiny B2 inner dimensions are zero-extended to the native K >= 32 tile.

use anyhow::{ensure, Result};
use mlx_native::gguf::GgufFile;
use mlx_native::ops::dense_mm_f32_f32::{dense_matmul_f32_f32_tensor, DenseMmF32F32Params};
use mlx_native::{DType, GraphExecutor, KernelRegistry, MlxBuffer, MlxDevice};

use super::processor::{PATCH, PATCH_WIDTH};
use super::Arithmetic;

pub(super) struct Compute {
    executor: GraphExecutor,
    registry: KernelRegistry,
    pub mode: Arithmetic,
}

impl Compute {
    pub fn new(mode: Arithmetic) -> Result<Self> {
        let mut registry = KernelRegistry::new();
        super::super::vit_gpu::register_vit_custom_shaders(&mut registry);
        Ok(Self {
            executor: GraphExecutor::new(MlxDevice::new()?),
            registry,
            mode,
        })
    }

    pub fn alloc(&self, rows: usize, width: usize) -> Result<MlxBuffer> {
        Ok(self
            .executor
            .device()
            .alloc_buffer(rows * width * 4, DType::F32, vec![rows, width])?)
    }

    pub fn merger_gelu(&mut self, x: &MlxBuffer) -> Result<MlxBuffer> {
        let mut session = self.executor.begin()?;
        let mut out = super::super::vit_gpu::vit_gelu_erf_f32_gpu(
            session.encoder_mut(),
            &mut self.registry,
            self.executor.device(),
            x,
        )?;
        session.finish()?;
        self.mode.round(out.as_mut_slice()?);
        Ok(out)
    }

    pub fn product(
        &mut self,
        left: &MlxBuffer,
        right_t: &MlxBuffer,
        batches: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<MlxBuffer> {
        let params = DenseMmF32F32Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            src0_batch: batches as u32,
            src1_batch: batches as u32,
        };
        let out = self.alloc(batches * m, n)?;
        let mut session = self.executor.begin()?;
        dense_matmul_f32_f32_tensor(
            session.encoder_mut(),
            &mut self.registry,
            self.executor.device(),
            right_t,
            left,
            &out,
            &params,
        )?;
        session.finish()?;
        Ok(out)
    }
}

pub(super) struct Linear {
    weights: MlxBuffer,
    bias: Vec<f32>,
    input: usize,
}

impl Linear {
    pub fn load(
        ctx: &Compute,
        file: &GgufFile,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        let key = format!("{name}.weight");
        let weights = if input >= 32 {
            file.load_tensor_f32(&key, ctx.executor.device())?
        } else {
            let mut padded = ctx.alloc(output, 32)?;
            let source = file.read_tensor_f32_host(&key)?;
            for (row, values) in padded
                .as_mut_slice::<f32>()?
                .chunks_exact_mut(32)
                .zip(source.chunks_exact(input))
            {
                row[..input].copy_from_slice(values);
                row[input..].fill(0.);
            }
            padded
        };
        ensure!(
            weights.as_slice::<f32>()?.iter().all(|x| x.is_finite()),
            "nonfinite Qwen4 {key}"
        );
        Ok(Self {
            weights,
            bias: vector(file, &format!("{name}.bias"))?,
            input,
        })
    }

    /// Undo C1's split at axis 2, not a concatenation of two RGB kernels.
    pub fn stem(ctx: &Compute, file: &GgufFile, hidden: usize) -> Result<Self> {
        let mut weights = ctx.alloc(hidden, PATCH_WIDTH)?;
        let plane = PATCH * PATCH;
        for (index, key) in ["v.patch_embd.weight", "v.patch_embd.weight.1"]
            .into_iter()
            .enumerate()
        {
            let source = vector(file, key)?;
            for (pair, values) in weights
                .as_mut_slice::<f32>()?
                .chunks_exact_mut(2 * plane)
                .zip(source.chunks_exact(plane))
            {
                pair[index * plane..(index + 1) * plane].copy_from_slice(values);
            }
        }
        Ok(Self {
            weights,
            bias: vector(file, "v.patch_embd.bias")?,
            input: PATCH_WIDTH,
        })
    }

    pub fn apply(&self, ctx: &mut Compute, x: &MlxBuffer) -> Result<MlxBuffer> {
        let n = self.bias.len();
        let rows = x.as_slice::<f32>()?.len() / self.input;
        let padded;
        let x = if self.input < 32 {
            padded = {
                let mut pad = ctx.alloc(rows, 32)?;
                for (row, values) in pad
                    .as_mut_slice::<f32>()?
                    .chunks_exact_mut(32)
                    .zip(x.as_slice::<f32>()?.chunks_exact(self.input))
                {
                    row[..self.input].copy_from_slice(values);
                    row[self.input..].fill(0.);
                }
                pad
            };
            &padded
        } else {
            x
        };
        let mut out = ctx.product(x, &self.weights, 1, rows, n, self.input.max(32))?;
        for row in out.as_mut_slice::<f32>()?.chunks_exact_mut(n) {
            for (v, bias) in row.iter_mut().zip(&self.bias) {
                *v = ctx.mode.cast(*v + bias);
            }
        }
        Ok(out)
    }
}

pub(super) fn vector(file: &GgufFile, key: &str) -> Result<Vec<f32>> {
    let values = file.read_tensor_f32_host(key)?;
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "nonfinite Qwen4 {key}"
    );
    Ok(values)
}

pub(super) struct LayerNorm {
    scale: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    pub fn load(file: &GgufFile, name: &str) -> Result<Self> {
        Ok(Self {
            scale: vector(file, &format!("{name}.weight"))?,
            bias: vector(file, &format!("{name}.bias"))?,
        })
    }

    pub fn apply(&self, ctx: &Compute, input: &MlxBuffer) -> Result<MlxBuffer> {
        let width = self.scale.len();
        let values = input.as_slice::<f32>()?;
        let mut out = ctx.alloc(values.len() / width, width)?;
        for (x, y) in values
            .chunks_exact(width)
            .zip(out.as_mut_slice::<f32>()?.chunks_exact_mut(width))
        {
            let mean = x.iter().sum::<f32>() / width as f32;
            let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
            let inv = (var + 1e-6).sqrt().recip();
            for i in 0..width {
                y[i] = ctx
                    .mode
                    .cast((x[i] - mean) * inv * self.scale[i] + self.bias[i]);
            }
        }
        Ok(out)
    }
}
