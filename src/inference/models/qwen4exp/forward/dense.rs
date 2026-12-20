//! Synchronous C2/C3 products. Packed planes stay file backed; selected
//! experts use logical byte ranges, never expanded roots or padded strides.
use super::*;
use mlx_native::ops::{
    dense_mm_bf16::{dense_matmul_bf16_f32_tensor, DenseMmBf16F32Params},
    dense_mm_f32_f32::{dense_matmul_f32_f32_tensor, DenseMmF32F32Params},
    quantized_matmul_ggml::{
        quantized_matmul_ggml_with_policy, GgmlQuantizedMatmulParams, GgmlType,
    },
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
        let input = upload(self.device, DType::BF16, &[m, k], x)?;
        let out = empty(self.device, DType::BF16, &[m, n])?;
        let mut enc = self.device.command_encoder()?;
        project(&mut enc, &input, &out)?;
        enc.commit_and_wait()?;
        floats(&out)
    }

    fn packed(
        &self,
        w: &MlxBuffer,
        codec: GgmlType,
        n: usize,
        k: usize,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        ensure!(!x.is_empty() && x.len() % k == 0, "bad Qwen4 packed input");
        let m = x.len() / k;
        let input = upload(self.device, DType::F32, &[m, k], x)?;
        let out = empty(self.device, DType::F32, &[m, n])?;
        let mut enc = self.device.command_encoder()?;
        quantized_matmul_ggml_with_policy(
            &mut enc,
            &mut self.pipelines.borrow_mut(),
            self.device,
            &input,
            w,
            &out,
            &GgmlQuantizedMatmulParams {
                m: m.try_into()?,
                n: n.try_into()?,
                k: k.try_into()?,
                ggml_type: codec,
            },
            &mlx_native::GgmlRoutingPolicy::default(),
        )?;
        enc.commit_and_wait()?;
        Ok(out
            .as_logical_slice::<f32>()?
            .iter()
            .map(|&v| round(DType::BF16, v))
            .collect())
    }

    pub fn product(&self, w: &MlxBuffer, x: &[f32]) -> Result<Vec<f32>> {
        if let &[tiles, strips, 16, 64] = w.shape() {
            let (n, k) = (tiles * 16, strips * 64);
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
        let out = empty(device, DType::F32, &[m, n])?;
        let pad = w.dtype() == DType::F32 && k < 32;
        let wide;
        let (input, w, k) = if pad {
            wide = padded(device, w.as_logical_slice::<f32>()?, k)?;
            (padded(device, x, k)?, &wide, 32)
        } else {
            (upload(device, DType::F32, &[m, k], x)?, w, k)
        };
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
        let values = out
            .as_logical_slice::<f32>()?
            .iter()
            .map(|&v| round(w.dtype(), v))
            .collect();
        Ok(values)
    }
}

fn expert_bytes(codec: GgmlType, n: usize, k: usize) -> usize {
    n * (k / codec.block_values() as usize) * codec.block_bytes() as usize
}

fn packed_expert(
    weight: &MlxBuffer,
    codec: GgmlType,
    [count, n, k]: [usize; 3],
    expert: usize,
) -> Result<MlxBuffer> {
    let stride = expert_bytes(codec, n, k);
    ensure!(
        expert < count && weight.data_byte_len() == count * stride,
        Refusal::Artifact
    );
    Ok(weight.slice_view((expert * stride) as u64, stride))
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
            let (weight, codec) = self.weights.plane(suffix)?;
            if weight.dtype() == DType::U8 {
                let &[n, k] = weight.shape() else {
                    anyhow::bail!("bad Qwen4 packed projection rank")
                };
                self.dense.packed(weight, *codec, n, k, x)
            } else {
                self.dense.product(weight, x)
            }
        };
        result.with_context(|| format!("Qwen4 block {} {suffix}", self.layer))
    }
    pub(super) fn expert(&self, suffix: &str, expert: usize, x: &[f32]) -> Result<Vec<f32>> {
        if suffix == "ffn_gate_up_exps.weight" {
            if let Some(bank) = self.weights.experts() {
                let projection = bank.select(expert)?;
                return self.dense.narrow_product(1024, 2048, x, |enc, input, out| {
                    projection.project(enc, self.device, input, out)?;
                    Ok(())
                });
            }
        }
        let (weight, codec) = self.weights.plane(suffix)?;
        let shape = weight.shape();
        let count = match shape {
            &[count, n, k] if weight.dtype() == DType::U8 => {
                let view = packed_expert(weight, *codec, [count, n, k], expert)?;
                return self.dense.packed(&view, *codec, n, k, x);
            }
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

#[test]
fn packed_expert_stride_includes_scales_and_high_bits() {
    for (codec, gate, down) in [
        (GgmlType::Q8_0, 2_228_224, 1_114_112),
        (GgmlType::Q4_K, 1_179_648, 589_824),
        (GgmlType::Q6_K, 1_720_320, 860_160),
    ] {
        assert_eq!(expert_bytes(codec, 1024, 2048), gate);
        assert_eq!(expert_bytes(codec, 2048, 512), down);
    }
}

#[test]
#[ignore = "C3 fixed-input packed expert offset products on reserved Metal device"]
fn c3_native_expert_slices() -> Result<()> {
    use crate::quantize::ggml_quants::{q4_k, q6_k, q8_0};
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let dense = Dense::new(&device);
    let (count, n, k) = (3, 32, 512);
    // Constant magnitudes within each plane, opposite signs in adjacent
    // rows, distinct powers of two across experts. One-hot products make
    // offset mistakes visible without conflating them with reduction error.
    let data: Vec<f32> = (0..count * n * k)
        .map(|i| {
            let sign = if (i / k) % 2 == 0 { 1. } else { -1. };
            sign * (1 << (i / (n * k))) as f32
        })
        .collect();
    let mut x = vec![0.; k];
    x[k - 1] = 1.;
    for (codec, bytes) in [
        (GgmlType::Q8_0, q8_0::quantize(&data, k, None)?),
        (GgmlType::Q4_K, q4_k::quantize(&data, k, None)),
        (GgmlType::Q6_K, q6_k::quantize(&data, k, None)),
    ] {
        let mut weight = empty(&device, DType::U8, &[bytes.len()])?;
        weight.as_logical_mut_slice::<u8>()?.copy_from_slice(&bytes);
        let mut oracle = vec![0.; data.len()];
        mlx_native::gguf::test_only_dequantize(&bytes, codec, &mut oracle)
            .map_err(|e| anyhow::anyhow!("decoding {codec:?}: {e}"))?;
        for expert in [2, 0, 1] {
            let view = packed_expert(&weight, codec, [count, n, k], expert)?;
            let out = dense.packed(&view, codec, n, k, &x)?;
            for (row, &value) in out.iter().enumerate() {
                let expected = oracle[(expert * n + row + 1) * k - 1];
                assert_ne!(expected, 0.);
                assert_eq!(
                    value,
                    round(DType::BF16, expected),
                    "{codec:?} {expert}:{row}"
                );
            }
        }
        assert!(packed_expert(&weight, codec, [count, n, k], count).is_err());
    }
    Ok(())
}
