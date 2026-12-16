//! Synchronous C2 control. Each native product settles before the host uses
//! its result. No per-expert expansion of the original BF16 planes.
use super::*;
use mlx_native::ops::{
    dense_mm_bf16::{dense_matmul_bf16_f32_tensor, DenseMmBf16F32Params},
    dense_mm_f32_f32::{dense_matmul_f32_f32_tensor, DenseMmF32F32Params},
};
use std::cell::RefCell;

pub(super) fn round(d: DType, x: f32) -> f32 {
    if d == DType::BF16 {
        bf16::from_f32(x).to_f32()
    } else {
        x
    }
}

pub(super) fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

pub(super) fn empty(device: &MlxDevice, d: DType, shape: &[usize]) -> Result<MlxBuffer> {
    Ok(device.alloc_buffer(
        shape.iter().product::<usize>() * d.size_of(),
        d,
        shape.to_vec(),
    )?)
}

pub(super) fn bytes(buffer: &MlxBuffer) -> Result<&[u8]> {
    Ok(match buffer.dtype() {
        DType::BF16 => bytemuck::cast_slice(buffer.as_logical_slice::<u16>()?),
        DType::F32 => bytemuck::cast_slice(buffer.as_logical_slice::<f32>()?),
        d => anyhow::bail!("unexpected Qwen4 plane {d:?}"),
    })
}

pub(super) fn decode(d: DType, src: &[u8]) -> Result<Vec<f32>> {
    Ok(match d {
        DType::BF16 => bytemuck::try_cast_slice::<u8, u16>(src)
            .ok()
            .context("unaligned Qwen4 BF16 state")?
            .iter()
            .map(|&b| bf16::from_bits(b).to_f32())
            .collect(),
        DType::F32 => bytemuck::try_cast_slice::<u8, f32>(src)
            .ok()
            .context("unaligned Qwen4 F32 state")?
            .to_vec(),
        _ => anyhow::bail!("unexpected Qwen4 activation {d:?}"),
    })
}

pub(super) fn floats(buffer: &MlxBuffer) -> Result<Vec<f32>> {
    decode(buffer.dtype(), bytes(buffer)?)
}

pub(super) fn upload_bytes(
    device: &MlxDevice,
    d: DType,
    shape: &[usize],
    src: &[u8],
) -> Result<MlxBuffer> {
    let mut buffer = empty(device, d, shape)?;
    let dst: &mut [u8] = match d {
        DType::BF16 => bytemuck::cast_slice_mut(buffer.as_logical_mut_slice::<u16>()?),
        DType::F32 => bytemuck::cast_slice_mut(buffer.as_logical_mut_slice::<f32>()?),
        _ => anyhow::bail!("unexpected Qwen4 upload {d:?}"),
    };
    if src.is_empty() {
        dst.fill(0);
    } else {
        ensure!(
            src.len() == dst.len(),
            "invalid Qwen4 state size for {shape:?}"
        );
        dst.copy_from_slice(src);
    }
    Ok(buffer)
}

pub(super) fn upload(
    device: &MlxDevice,
    d: DType,
    shape: &[usize],
    x: &[f32],
) -> Result<MlxBuffer> {
    ensure!(
        x.len() == shape.iter().product::<usize>(),
        "invalid Qwen4 activation size for {shape:?}"
    );
    if d == DType::F32 {
        return upload_bytes(device, d, shape, bytemuck::cast_slice(x));
    }
    ensure!(d == DType::BF16, "unexpected Qwen4 dtype");
    let mut out = empty(device, d, shape)?;
    for (dst, &v) in out.as_logical_mut_slice::<u16>()?.iter_mut().zip(x) {
        *dst = bf16::from_f32(v).to_bits();
    }
    Ok(out)
}

// The native F32 reduction has a minimum K of 32. Only the reduced B2
// widening diagnostic needs this exact zero extension.
fn padded(device: &MlxDevice, input: &[f32], width: usize) -> Result<MlxBuffer> {
    let mut buf = empty(device, DType::F32, &[input.len() / width, 32])?;
    for (dst, row) in buf
        .as_logical_mut_slice::<f32>()?
        .chunks_exact_mut(32)
        .zip(input.chunks_exact(width))
    {
        dst[..width].copy_from_slice(row);
        dst[width..].fill(0.);
    }
    Ok(buf)
}

pub(super) struct Dense<'d> {
    pub device: &'d MlxDevice,
    pipelines: RefCell<KernelRegistry>,
    pub(super) single: RefCell<Vec<single::Single>>,
    pub(super) recurrent: RefCell<Vec<(usize, MlxBuffer)>>,
}

impl<'d> Dense<'d> {
    pub fn new(device: &'d MlxDevice) -> Self {
        Self {
            device,
            pipelines: RefCell::new(KernelRegistry::new()),
            single: RefCell::new(Vec::new()),
            recurrent: RefCell::new(Vec::new()),
        }
    }

    fn narrow_product(
        &self,
        n: usize,
        k: usize,
        x: &[f32],
        project: impl FnOnce(&mut mlx_native::CommandEncoder, &MlxBuffer, &MlxBuffer) -> Result<()>,
    ) -> Result<Vec<f32>> {
        ensure!(!x.is_empty() && x.len() % k == 0, Refusal::History);
        let m = x.len() / k;
        let begin = super::measure::now();
        let input = upload(self.device, DType::BF16, &[m, k], x)?;
        let out = empty(self.device, DType::BF16, &[m, n])?;
        let encode = super::measure::now();
        let mut enc = self.device.command_encoder()?;
        project(&mut enc, &input, &out)?;
        enc.commit_and_wait()?;
        let ready = super::measure::now();
        let values = floats(&out)?;
        super::measure::narrow_io();
        super::measure::projection(m as u32, n as u32, k as u32, true, begin, encode, ready);
        Ok(values)
    }

    pub fn product(&self, w: &MlxBuffer, x: &[f32]) -> Result<Vec<f32>> {
        let layout = match w.shape() {
            &[tiles, strips, 16, 64] => Some((tiles * 16, strips * 64)),
            &[248320, 2048]
                if w.dtype() == DType::BF16 && super::measure::enabled(super::measure::DIRECT) =>
            {
                Some((248320, 2048))
            }
            _ => None,
        };
        if let Some((n, k)) = layout {
            use mlx_native::ops::grouped_delta::single::Kernels;
            return self.narrow_product(n, k, x, |enc, input, out| {
                let mut reg = self.pipelines.borrow_mut();
                let ops = Kernels::new(self.device, &mut reg)?;
                ops.project(enc, self.device, w, input, out)?;
                Ok(())
            });
        }
        let (n, k) = match w.shape() {
            &[n, k] => (n, k),
            &[k] => (1, k),
            shape => anyhow::bail!("invalid Qwen4 projection {shape:?}"),
        };
        ensure!(
            !x.is_empty() && x.len() % k == 0,
            "invalid Qwen4 projection input"
        );
        let m = x.len() / k;
        let device = self.device;
        let begin = super::measure::now();
        let out = empty(device, DType::F32, &[m, n])?;
        let pad = w.dtype() == DType::F32 && k < 32;
        let wide;
        let (input, w, k) = if pad {
            wide = padded(device, w.as_logical_slice::<f32>()?, k)?;
            (padded(device, x, k)?, &wide, 32)
        } else {
            (upload(device, DType::F32, &[m, k], x)?, w, k)
        };
        let encode = super::measure::now();
        let mut enc = device.command_encoder()?;
        let mut registry = self.pipelines.borrow_mut();
        let (m, n, k) = (m as u32, n as u32, k as u32);
        match w.dtype() {
            DType::BF16 => dense_matmul_bf16_f32_tensor(
                &mut enc,
                &mut registry,
                device,
                w,
                &input,
                &out,
                &DenseMmBf16F32Params {
                    m,
                    n,
                    k,
                    src0_batch: 1,
                    src1_batch: 1,
                },
            )?,
            DType::F32 => dense_matmul_f32_f32_tensor(
                &mut enc,
                &mut registry,
                device,
                w,
                &input,
                &out,
                &DenseMmF32F32Params {
                    m,
                    n,
                    k,
                    src0_batch: 1,
                    src1_batch: 1,
                },
            )?,
            _ => anyhow::bail!("unsupported Qwen4 projection weight"),
        }
        enc.commit_and_wait()?;
        let ready = super::measure::now();
        let values = out
            .as_logical_slice::<f32>()?
            .iter()
            .map(|&v| round(w.dtype(), v))
            .collect();
        super::measure::projection(m, n, k, w.dtype() == DType::BF16, begin, encode, ready);
        Ok(values)
    }
}

impl<S> Block<'_, S> {
    pub(super) fn weight(&self, suffix: &str) -> Result<&MlxBuffer> {
        self.weights.get(suffix)
    }
    pub(super) fn linear(&self, suffix: &str, x: &[f32]) -> Result<Vec<f32>> {
        let result = if let Some(packed) = self.weights.exact(suffix) {
            self.dense
                .narrow_product(packed.outputs(), 2048, x, |enc, input, out| {
                    packed.project(enc, self.device, input, out)?;
                    Ok(())
                })
        } else {
            self.dense.product(self.weight(suffix)?, x)
        };
        result.with_context(|| format!("Qwen4 block {} {suffix}", self.layer))
    }
    pub(super) fn expert(&self, suffix: &str, expert: usize, x: &[f32]) -> Result<Vec<f32>> {
        if suffix == "ffn_gate_up_exps.weight" {
            if let mlx_native::ops::grouped_delta::single::GateUp::Exact(bank) =
                self.weights.gate_up()?
            {
                let projection = bank.select(expert)?;
                return self.dense.narrow_product(1024, 2048, x, |enc, input, out| {
                    projection.project(enc, self.device, input, out)?;
                    Ok(())
                });
            }
        }
        let weight = self.weight(suffix)?;
        let shape = weight.shape();
        let count = match shape {
            &[count, _, _] | &[count, _, _, 16, 64] => count,
            _ => anyhow::bail!("bad Qwen4 expert rank"),
        };
        ensure!(expert < count, "Qwen4 expert out of range");
        let elements = shape[1..].iter().product::<usize>();
        let offset = (expert * elements * self.dtype.size_of()) as u64;
        let view = weight
            .slice_view(offset, elements)
            .with_shape(shape[1..].to_vec())?;
        self.dense.product(&view, x)
    }
}
