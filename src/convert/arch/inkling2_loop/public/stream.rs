use super::plan::{Entry, Source, Transform};
use super::*;
use crate::convert::arch::inkling2_loop::catalog::Dtype;
use crate::quantize::ggml_quants::{q4_k, q8_0};
use mlx_native::gguf::inkling::ExpertCodec;
use std::os::unix::fs::FileExt;

const BATCH: usize = 32;

struct Reader<'a> {
    file: &'a File,
    offsets: &'a std::collections::BTreeMap<String, u64>,
}

impl Reader<'_> {
    fn start(&self, name: &str) -> Result<u64> {
        self.offsets
            .get(name)
            .copied()
            .with_context(|| format!("missing source {name}"))
    }

    fn values(
        &self,
        name: &str,
        dtype: Dtype,
        first: usize,
        raw: &mut [u8],
        values: &mut [f32],
    ) -> Result<()> {
        match dtype {
            Dtype::F32 => {
                self.file.read_exact_at(
                    bytemuck::cast_slice_mut(values),
                    self.start(name)? + (first * 4) as u64,
                )?;
            }
            Dtype::BF16 => {
                let raw = &mut raw[..2 * values.len()];
                self.file
                    .read_exact_at(raw, self.start(name)? + (first * 2) as u64)?;
                for (bytes, value) in raw.chunks_exact(2).zip(values.iter_mut()) {
                    *value = half::bf16::from_le_bytes(bytes.try_into()?).to_f32();
                }
            }
            _ => anyhow::bail!("non-dense {name}"),
        }
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "nonfinite source {name}"
        );
        Ok(())
    }

    fn factors(&self, name: &str, experts: usize) -> Result<Vec<ExpertCodec>> {
        let mut raw = vec![0; experts * 4];
        self.file
            .read_exact_at(&mut raw, self.start(&format!("{name}_amax"))?)?;
        let mut divisor = [0; 4];
        self.file.read_exact_at(
            &mut divisor,
            self.start(&format!("{name}_outer_scale_denominator"))?,
        )?;
        let divisor = f32::from_le_bytes(divisor);
        raw.chunks_exact(4)
            .map(|v| {
                Ok(ExpertCodec::nvfp4(
                    f32::from_le_bytes(v.try_into()?),
                    divisor,
                )?)
            })
            .collect()
    }
}

fn emit_values(
    writer: &mut GgufWriter<File>,
    index: usize,
    kind: GgmlType,
    width: usize,
    values: &[f32],
) -> Result<()> {
    match kind {
        // Typed host F32 is little endian on all supported Apple Silicon targets.
        GgmlType::F32 => {
            writer.write_tensor_payload_chunk(index, bytemuck::cast_slice(values))?
        }
        // Only for BF16 sources, whose values come back exactly.
        GgmlType::BF16 => {
            let bytes = values
                .iter()
                .flat_map(|&value| half::bf16::from_f32(value).to_le_bytes())
                .collect::<Vec<_>>();
            writer.write_tensor_payload_chunk(index, &bytes)?
        }
        _ => writer.write_tensor_payload_chunk(index, &quantize(kind, values, width)?)?,
    }
    Ok(())
}

fn quantize(kind: GgmlType, values: &[f32], width: usize) -> Result<Vec<u8>> {
    Ok(match kind {
        GgmlType::Q4_K => q4_k::quantize(values, width, None),
        GgmlType::Q8_0 => q8_0::quantize(values, width, None)?,
        _ => anyhow::bail!("Inkling conversion does not write {kind:?} matrices"),
    })
}

pub(super) fn stream(
    entries: &[Entry<'_>],
    shard: &crate::convert::source_reader::inkling2_loop::Shard,
    writer: &mut GgufWriter<File>,
) -> Result<()> {
    let file = shard.file.try_clone()?;
    let reader = Reader {
        file: &file,
        offsets: &shard.offsets,
    };
    for (index, entry) in entries.iter().enumerate() {
        eprintln!("hf2q convert: {} {:?}", entry.name, entry.kind);
        writer.begin_tensor_payload(index)?;
        match entry.source {
            Source::Dense {
                name,
                dtype,
                transform,
            } => dense(&reader, writer, index, entry, name, dtype, transform)?,
            Source::Queries { q, kv, first } => {
                let mut values = vec![0.; 4 * 2304];
                let mut raw = [];
                for (row, (name, offset)) in
                    [(q, first), (kv, first), (kv, first + 1), (q, first + 1)]
                        .into_iter()
                        .enumerate()
                {
                    reader.values(
                        name,
                        Dtype::F32,
                        offset * 2304,
                        &mut raw,
                        &mut values[row * 2304..][..2304],
                    )?;
                }
                emit_values(writer, index, GgmlType::F32, 2304, &values)?;
            }
            Source::Outer { name } => {
                let factors = reader.factors(name, entry.dims[0] as usize)?;
                let values = factors
                    .iter()
                    .map(|codec| codec.outer().expect("NVFP4 codec"))
                    .collect::<Vec<_>>();
                emit_values(writer, index, GgmlType::F32, values.len(), &values)?;
            }
            Source::Expert { name, nv, split } => {
                expert(&reader, writer, index, entry, name, nv, split)?
            }
        }
        writer.finish_tensor_payload(index)?;
    }
    Ok(())
}

fn dense(
    reader: &Reader<'_>,
    writer: &mut GgufWriter<File>,
    index: usize,
    entry: &Entry<'_>,
    name: &str,
    dtype: Dtype,
    transform: Transform,
) -> Result<()> {
    let width = entry.dims[0] as usize;
    let rows = entry.dims[1..].iter().product::<u64>() as usize;
    if let Transform::Patches = transform {
        let mut values = vec![0.; width * rows];
        let mut raw = vec![0; if dtype == Dtype::BF16 { values.len() * 2 } else { 0 }];
        reader.values(name, dtype, 0, &mut raw, &mut values)?;
        let pixels = width * entry.dims[1] as usize;
        let mut output = vec![0.; values.len()];
        for (planes, patch) in output.chunks_exact_mut(3 * pixels).zip(values.chunks_exact(3 * pixels)) {
            for (at, value) in planes.iter_mut().enumerate() {
                *value = patch[3 * (at % pixels) + at / pixels];
            }
        }
        return emit_values(writer, index, entry.kind, width, &output);
    }
    if let Transform::Transpose {
        rows: source_rows,
        cols,
        reverse_rows,
    } = transform
    {
        let mut values = vec![0.; source_rows * cols];
        let mut raw = vec![
            0;
            if dtype == Dtype::BF16 {
                values.len() * 2
            } else {
                0
            }
        ];
        reader.values(name, dtype, 0, &mut raw, &mut values)?;
        let mut output = vec![0.; values.len()];
        for row in 0..cols {
            for col in 0..source_rows {
                let source_row = if reverse_rows {
                    source_rows - 1 - col
                } else {
                    col
                };
                output[row * source_rows + col] = values[source_row * cols + row];
            }
        }
        return emit_values(writer, index, entry.kind, width, &output);
    }
    let mut values = vec![0.; BATCH * width];
    let mut raw = vec![
        0;
        if dtype == Dtype::BF16 {
            values.len() * 2
        } else {
            0
        }
    ];
    for first in (0..rows).step_by(BATCH) {
        let count = BATCH.min(rows - first) * width;
        reader.values(name, dtype, first * width, &mut raw, &mut values[..count])?;
        emit_values(writer, index, entry.kind, width, &values[..count])?;
    }
    Ok(())
}

fn expert(
    reader: &Reader<'_>,
    writer: &mut GgufWriter<File>,
    index: usize,
    entry: &Entry<'_>,
    name: &str,
    nv: bool,
    split: bool,
) -> Result<()> {
    let width = entry.dims[0] as usize;
    let rows = entry.dims[1] as usize;
    let experts = entry.dims[2] as usize;
    let step = if split { 2 } else { 1 };
    let plane = rows / step;
    let code_bytes = if nv { width / 2 } else { width };
    let scale_bytes = if nv { width / 16 } else { width / 32 };
    let source_kind = if nv { GgmlType::NVFP4 } else { GgmlType::MXFP8 };
    let source_stride = source_kind.row_size(width);
    let output_stride = entry.kind.row_size(width);
    let mut codes = vec![0; BATCH * step * code_bytes];
    let mut scales = vec![0; BATCH * step * scale_bytes];
    let mut packed = vec![0; BATCH * step * source_stride];
    let reencode = entry.kind != GgmlType::NVFP4;
    let mut values = if reencode {
        vec![0.; BATCH * step * width]
    } else {
        Vec::new()
    };
    let mut up = vec![0; if split { plane * output_stride } else { 0 }];
    let factors = if nv {
        reader.factors(name, experts)?
    } else {
        vec![ExpertCodec::MXFP8; experts]
    };
    let code_start = reader.start(name)?;
    let scale_start = reader.start(&format!("{name}_scale"))?;
    for (expert, codec) in factors.into_iter().enumerate() {
        for first in (0..plane).step_by(BATCH) {
            let n = BATCH.min(plane - first);
            let physical_rows = n * step;
            let source_row = expert * rows + first * step;
            reader.file.read_exact_at(
                &mut codes[..physical_rows * code_bytes],
                code_start + (source_row * code_bytes) as u64,
            )?;
            reader.file.read_exact_at(
                &mut scales[..physical_rows * scale_bytes],
                scale_start + (source_row * scale_bytes) as u64,
            )?;
            // Both operands follow the same physical W13 interleave. The public
            // bank is [all gate rows | all up rows] within each expert.
            for row in 0..physical_rows {
                let target = if split { (row % 2) * n + row / 2 } else { row };
                let wire = &mut packed[target * source_stride..][..source_stride];
                codec.pack_row(
                    &codes[row * code_bytes..][..code_bytes],
                    &scales[row * scale_bytes..][..scale_bytes],
                    wire,
                )?;
                if reencode {
                    codec.decode_row(wire, &mut values[target * width..][..width])?;
                }
            }
            let quantized;
            let output = if reencode {
                quantized = quantize(entry.kind, &values[..physical_rows * width], width)?;
                quantized.as_slice()
            } else {
                &packed[..physical_rows * source_stride]
            };
            writer.write_tensor_payload_chunk(index, &output[..n * output_stride])?;
            if split {
                up[first * output_stride..][..n * output_stride]
                    .copy_from_slice(&output[n * output_stride..]);
            }
        }
        if split {
            writer.write_tensor_payload_chunk(index, &up)?;
        }
    }
    Ok(())
}
