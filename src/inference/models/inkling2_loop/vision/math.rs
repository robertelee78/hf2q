//! The published F32 projection primitives expose a serial FMA chain and a
//! 64-lane vector tree. Use only these products, not the other family's
//! geometry, BF16-weight dispatch (which has a different order) or graph.
use anyhow::{ensure, Context, Result};
use half::bf16;
use mlx_native::ops::deepseek41_projection::{
    dispatch_deepseek41_dspark_projection, dispatch_deepseek41_projection,
};
use mlx_native::ops::ordered_math::gelu_erf_bf16;
use mlx_native::{DType, GgmlType, GgufFile, KernelRegistry, MlxBuffer, MlxDevice};

use super::image::{CHANNELS, STRIDE};

type Sink<'a> = dyn FnMut(&str, &[usize], &str, &[u8]) -> Result<()> + 'a;
pub(super) struct Trace<'a>(pub Option<&'a mut Sink<'a>>);

impl Trace<'_> {
    pub fn enabled(&self) -> bool {
        self.0.is_some()
    }
    pub fn f32(&mut self, name: &str, shape: &[usize], x: &[f32]) -> Result<()> {
        if let Some(write) = &mut self.0 {
            write(name, shape, "<f4", bytemuck::cast_slice(x))?;
        }
        Ok(())
    }
    pub fn i64(&mut self, name: &str, shape: &[usize], x: &[i64]) -> Result<()> {
        if let Some(write) = &mut self.0 {
            write(name, shape, "<i8", bytemuck::cast_slice(x))?;
        }
        Ok(())
    }
    pub fn layer(&mut self, i: usize, site: &str, shape: &[usize], x: &MlxBuffer) -> Result<()> {
        if self.enabled() {
            self.f32(&format!("layer{i}/{site}"), shape, x.as_slice()?)?;
        }
        Ok(())
    }
}

#[inline]
pub(super) fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

pub(super) fn gelu(x: &mut MlxBuffer) -> Result<()> {
    use rayon::prelude::*;
    const GRAIN: usize = 16 * 1024;
    let values = x.as_mut_slice::<f32>()?;
    let activate = |block: &mut [f32]| {
        for v in block {
            *v = gelu_erf_bf16(bf16::from_f32(*v)).to_f32();
        }
    };
    if values.len() <= GRAIN {
        activate(values);
    } else {
        values.par_chunks_mut(GRAIN).for_each(activate);
    }
    Ok(())
}

pub(super) struct Compute {
    pub device: MlxDevice,
    pub registry: KernelRegistry,
}

impl Compute {
    pub fn new() -> Result<Self> {
        Ok(Self {
            device: MlxDevice::new()?,
            registry: KernelRegistry::new(),
        })
    }

    pub fn alloc(&self, rows: usize, width: usize) -> Result<MlxBuffer> {
        Ok(self
            .device
            .alloc_buffer(rows * width * 4, DType::F32, vec![rows, width])?)
    }

    /// Each head is a separate contiguous view. Keep the views and owning
    /// buffers alive through completion, before any CPU slice is acquired.
    pub fn product(
        &mut self,
        a: &MlxBuffer,
        bt: &MlxBuffer,
        batches: usize,
        vector: bool,
    ) -> Result<MlxBuffer> {
        let m = a.shape()[0] / batches;
        let n = bt.shape()[0] / batches;
        let k = a.shape()[1];
        let out = self.alloc(batches * m, n)?;
        let mut enc = self.device.command_encoder()?;
        let product = if vector {
            dispatch_deepseek41_projection
        } else {
            dispatch_deepseek41_dspark_projection
        };
        if batches == 1 {
            product(&mut enc, &mut self.registry, &self.device, a, bt, &out)?;
        } else {
            let mut views = Vec::with_capacity(batches);
            for i in 0..batches {
                let view = |x: &MlxBuffer, r: usize, c: usize| {
                    x.slice_view((i * r * c * 4) as u64, r * c)
                        .with_shape(vec![r, c])
                };
                let pair = (view(a, m, k)?, view(bt, n, k)?, view(&out, m, n)?);
                product(
                    &mut enc,
                    &mut self.registry,
                    &self.device,
                    &pair.0,
                    &pair.1,
                    &pair.2,
                )?;
                views.push(pair);
            }
            enc.commit_and_wait()?;
            return Ok(out);
        }
        enc.commit_and_wait()?;
        Ok(out)
    }
}

fn tensor(file: &GgufFile, key: &str, shape: &[usize]) -> Result<()> {
    let info = file
        .tensor_info(key)
        .with_context(|| format!("missing {key}"))?;
    ensure!(
        info.shape == shape && info.ggml_type == GgmlType::BF16,
        "wrong Inkling vision geometry/precision: {key}"
    );
    Ok(())
}

pub(super) fn vector(file: &GgufFile, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
    tensor(file, key, shape)?;
    Ok(file.read_tensor_f32_host(key)?)
}

enum Weight {
    Source(MlxBuffer),
    Public(super::storage::StoredMatrix),
}

pub(super) struct Linear {
    weight: Weight,
    bias: Option<Vec<f32>>,
}

impl Linear {
    pub fn load(
        ctx: &Compute,
        file: &GgufFile,
        key: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Self> {
        let name = format!("{key}.weight");
        tensor(file, &name, &[output, input])?;
        let weight = if input == CHANNELS {
            let mut x = ctx.alloc(output, STRIDE)?;
            let source = file.read_tensor_f32_host(&name)?;
            for (dst, src) in x
                .as_mut_slice::<f32>()?
                .chunks_exact_mut(STRIDE)
                .zip(source.chunks_exact(input))
            {
                dst[..input].copy_from_slice(src);
            }
            x
        } else {
            file.load_tensor_f32(&name, &ctx.device)?
        };
        let bias = bias
            .then(|| vector(file, &format!("{key}.bias"), &[output]))
            .transpose()?;
        Ok(Self {
            weight: Weight::Source(weight),
            bias,
        })
    }

    pub fn public(
        ctx: &Compute,
        file: &GgufFile,
        key: &str,
        input: usize,
        output: usize,
        rounded: &mut usize,
    ) -> Result<Self> {
        let weight = Weight::Public(super::storage::StoredMatrix::load(
            &ctx.device,
            file,
            &format!("{key}.weight"),
            output,
            input,
        )?);
        let bias_key = format!("{key}.bias");
        let bias = file
            .tensor_info(&bias_key)
            .map(|_| super::storage::decoded(file, &bias_key, &[output], rounded))
            .transpose()?;
        Ok(Self { weight, bias })
    }

    pub fn patch(ctx: &Compute, values: &[f32], output: usize) -> Result<Self> {
        let mut weight = ctx.alloc(output, STRIDE)?;
        let dst = weight.as_mut_slice::<f32>()?;
        dst.fill(0.);
        for (dst, src) in dst
            .chunks_exact_mut(STRIDE)
            .zip(values.chunks_exact(CHANNELS))
        {
            dst[..CHANNELS].copy_from_slice(src);
        }
        Ok(Self {
            weight: Weight::Source(weight),
            bias: None,
        })
    }

    pub fn apply(&self, ctx: &mut Compute, input: &MlxBuffer) -> Result<MlxBuffer> {
        // One soft token uses the source GEMV reduction. Never partition
        // encoder rows to decide which arithmetic an individual row sees.
        let mut out = match &self.weight {
            Weight::Source(weight) => ctx.product(input, weight, 1, input.shape()[0] == 1)?,
            Weight::Public(weight) => {
                let out = ctx.alloc(input.shape()[0], weight.buffer().shape()[0])?;
                let mut encoder = ctx.device.command_encoder()?;
                weight.dispatch(&mut encoder, &mut ctx.registry, &ctx.device, input, &out)?;
                encoder.commit_and_wait()?;
                out
            }
        };
        let values = out.as_mut_slice::<f32>()?;
        if let Some(b) = &self.bias {
            for row in values.chunks_exact_mut(b.len()) {
                for (v, bias) in row.iter_mut().zip(b) {
                    *v = bf(*v + bias);
                }
            }
        } else {
            for v in values {
                *v = bf(*v);
            }
        }
        Ok(out)
    }
}

pub(super) struct Norm {
    gain: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    pub fn public(file: &GgufFile, key: &str, width: usize, rounded: &mut usize) -> Result<Self> {
        Ok(Self {
            gain: super::storage::decoded(file, &format!("{key}.weight"), &[width], rounded)?,
            bias: super::storage::decoded(file, &format!("{key}.bias"), &[width], rounded)?,
        })
    }

    pub fn load(file: &GgufFile, key: &str, width: usize) -> Result<Self> {
        Ok(Self {
            gain: vector(file, &format!("{key}.weight"), &[width])?,
            bias: vector(file, &format!("{key}.bias"), &[width])?,
        })
    }

    pub fn apply(&self, ctx: &Compute, input: &MlxBuffer) -> Result<MlxBuffer> {
        let w = self.gain.len();
        let mut out = ctx.alloc(input.shape()[0], w)?;
        for (x, y) in input
            .as_slice::<f32>()?
            .chunks_exact(w)
            .zip(out.as_mut_slice::<f32>()?.chunks_exact_mut(w))
        {
            let (mean, var) = moments(x);
            let inv = (var + 1e-5).sqrt().recip();
            for i in 0..w {
                y[i] = bf((x[i] - mean) * inv * self.gain[i] + self.bias[i]);
            }
        }
        Ok(out)
    }
}

// B2 normalizes widened F32 inputs. Four parallel Welford chains per
// 16-vector chunk; merge neighboring chunks, then collapse lanes in order.
// Both admitted widths have a power-of-two number of chunks (1 or 16).
fn moments(row: &[f32]) -> (f32, f32) {
    debug_assert!(matches!(row.len(), 32 | 1024));
    let mut stack = [([0f32; 4], [0f32; 4]); 5];
    for (i, chunk) in row.chunks(64).enumerate() {
        let (mut mean, mut m2) = ([0f32; 4], [0f32; 4]);
        for (j, values) in chunk.chunks_exact(4).enumerate() {
            let inv = ((j + 1) as f32).recip();
            for lane in 0..4 {
                let d = values[lane] - mean[lane];
                mean[lane] = d.mul_add(inv, mean[lane]);
                m2[lane] = d.mul_add(values[lane] - mean[lane], m2[lane]);
            }
        }
        let level = (i + 1).trailing_zeros() as usize;
        for (j, (left, prev)) in stack[..level].iter().enumerate() {
            for lane in 0..4 {
                let d = mean[lane] - left[lane];
                mean[lane] = left[lane] + 0.5 * d;
                m2[lane] = (d * (16 << j) as f32).mul_add(0.5 * d, prev[lane] + m2[lane]);
            }
        }
        stack[level] = (mean, m2);
    }
    let (means, sums) = stack[row.len().div_ceil(64).ilog2() as usize];
    let (mut mean, mut m2) = (0., 0.);
    for i in 0..4 {
        let delta = means[i] - mean;
        let fraction = ((i + 1) as f32).recip();
        mean = delta.mul_add(fraction, mean);
        m2 += (delta * delta * fraction).mul_add((i * (row.len() / 4)) as f32, sums[i]);
    }
    (mean, m2 / row.len() as f32)
}
