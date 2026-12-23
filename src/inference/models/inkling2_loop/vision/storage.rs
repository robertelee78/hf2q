//! Public companion matrices retain their declared scalar or GGML storage.
use anyhow::{ensure, Context, Result};
use mlx_native::ops::dense_mm_bf16::{dense_matmul_bf16_f32_tensor, DenseMmBf16F32Params};
use mlx_native::ops::dense_mm_f16::{dense_matmul_f16_f32_tensor, DenseMmF16F32Params};
use mlx_native::ops::dense_mm_f32_f32::{dense_matmul_f32_f32_tensor, DenseMmF32F32Params};
use mlx_native::ops::quantized_matmul_ggml::{quantized_matmul_ggml, GgmlQuantizedMatmulParams};
use mlx_native::{CommandEncoder, DType, GgmlType, GgufFile, KernelRegistry, MlxBuffer, MlxDevice};

/// Byte counts exclude allocator/driver overhead and the caller-owned file map.
#[derive(Clone, Copy, Debug, Default)]
pub struct PublicResources {
    pub resident_bytes: usize,
    pub scratch_bytes: usize,
    pub largest_buffer: usize,
}

pub struct StoredMatrix {
    buffer: MlxBuffer,
    kind: GgmlType,
}

impl StoredMatrix {
    pub fn inspect(file: &GgufFile, key: &str, rows: usize, columns: usize) -> Result<usize> {
        let info = file
            .tensor_info(key)
            .with_context(|| format!("missing {key}"))?;
        ensure!(
            info.shape == [rows, columns],
            "{key}: expected [{rows}, {columns}], got {:?}",
            info.shape
        );
        ensure!(
            rows > 0 && columns > 0 && rows <= i32::MAX as usize && columns <= i32::MAX as usize,
            "{key}: matrix extent exceeds native dimensions"
        );
        match info.ggml_type {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {}
            GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::IQ4_NL
            | GgmlType::IQ4_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ1_S
            | GgmlType::IQ1_M
            | GgmlType::IQ3_S => {
                ensure!(
                    columns % info.ggml_type.block_values() as usize == 0,
                    "{key}: width {columns} is not aligned to {:?} blocks",
                    info.ggml_type
                );
            }
            other => anyhow::bail!("{key}: no public companion projection kernel for {other:?}"),
        }
        Ok(info.byte_len)
    }

    pub fn load(
        device: &MlxDevice,
        file: &GgufFile,
        key: &str,
        rows: usize,
        columns: usize,
    ) -> Result<Self> {
        Self::inspect(file, key, rows, columns)?;
        Ok(Self {
            buffer: file.load_tensor_mapped(key, device)?,
            kind: file
                .tensor_info(key)
                .context("missing inspected matrix")?
                .ggml_type,
        })
    }

    pub fn buffer(&self) -> &MlxBuffer {
        &self.buffer
    }
    pub fn storage_type(&self) -> GgmlType {
        self.kind
    }

    /// Encode F32 rows times the actual stored weight transpose. No shadow bank.
    pub fn dispatch(
        &self,
        encoder: &mut CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        input: &MlxBuffer,
        output: &MlxBuffer,
    ) -> Result<()> {
        let [n, k]: [usize; 2] = self
            .buffer
            .shape()
            .try_into()
            .context("public matrix rank")?;
        let &[m, input_k] = input.shape() else {
            anyhow::bail!("public projection input rank")
        };
        ensure!(
            input.dtype() == DType::F32
                && output.dtype() == DType::F32
                && input_k == k
                && output.shape() == [m, n]
                && m > 0
                && m <= i32::MAX as usize,
            "public projection input/output geometry or dtype mismatch"
        );
        let (m, n, k) = (m as u32, n as u32, k as u32);
        match self.kind {
            GgmlType::F32 => dense_matmul_f32_f32_tensor(
                encoder,
                registry,
                device,
                &self.buffer,
                input,
                output,
                &DenseMmF32F32Params {
                    m,
                    n,
                    k,
                    src0_batch: 1,
                    src1_batch: 1,
                },
            )?,
            GgmlType::F16 => dense_matmul_f16_f32_tensor(
                encoder,
                registry,
                device,
                &self.buffer,
                input,
                output,
                &DenseMmF16F32Params {
                    m,
                    n,
                    k,
                    src0_batch: 1,
                    src1_batch: 1,
                },
            )?,
            GgmlType::BF16 => dense_matmul_bf16_f32_tensor(
                encoder,
                registry,
                device,
                &self.buffer,
                input,
                output,
                &DenseMmBf16F32Params {
                    m,
                    n,
                    k,
                    src0_batch: 1,
                    src1_batch: 1,
                },
            )?,
            kind => quantized_matmul_ggml(
                encoder,
                registry,
                device,
                input,
                &self.buffer,
                output,
                &GgmlQuantizedMatmulParams {
                    m,
                    n,
                    k,
                    ggml_type: kind,
                },
            )?,
        }
        Ok(())
    }
}

pub(crate) fn decoded(
    file: &GgufFile,
    name: &str,
    shape: &[usize],
    rounded: &mut usize,
) -> Result<Vec<f32>> {
    let mut values = exact(file, name, shape)?;
    let mut changed = false;
    for value in &mut values {
        let next = super::math::bf(*value);
        changed |= next.to_bits() != value.to_bits();
        *value = next;
    }
    *rounded += usize::from(changed);
    Ok(values)
}

pub(crate) fn exact(file: &GgufFile, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let info = file
        .tensor_info(name)
        .with_context(|| format!("missing {name}"))?;
    ensure!(
        info.shape == shape,
        "{name}: expected {shape:?}, got {:?}",
        info.shape
    );
    let values = file
        .read_tensor_f32_host(name)
        .with_context(|| format!("decoding {name} ({:?})", info.ggml_type))?;
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "{name}: nonfinite companion weight"
    );
    Ok(values)
}
