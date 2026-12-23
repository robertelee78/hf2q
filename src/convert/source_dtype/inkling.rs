//! Inkling-2 Mini expert storage. Conversion never chooses the inference arithmetic.
//!
//! The source-preserving profile is single-file and requires the native encoding
//! marker: wire 40 keeps the direct `.scale` used by the reference converter plus
//! the exact `.amax` and `.outer_scale_denominator` operands. Wire 43 here is
//! blocked MXFP8, not interchangeable with an unmarked E4M3 tensor. Readers
//! without this profile require explicit F32 expansion of *both* formats. That
//! preserves decoded values, not the original packing, and implies no graph support.

use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::quantize::ggml_quants::GgmlType;
use anyhow::{ensure, Context, Result};
use mlx_native::gguf::inkling::{ExpertCodec, ENCODING, ENCODING_KEY};
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};
use std::io::{Seek, Write};

const REVISION: &str = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9";
const CONFIG_SHA: &str = "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143";
const HEADER_SHA: &str = "4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    SourcePreserved,
    PortableF32,
}

impl Storage {
    /// Metadata in addition to the caller's `general.architecture=inkling2_loop`.
    pub fn encoding(self) -> Option<(&'static str, MetaValue)> {
        (self == Self::SourcePreserved).then(|| (ENCODING_KEY, MetaValue::String(ENCODING.into())))
    }
}

/// Pinned header geometry, not a substitute for the model's payload receipt.
/// Only this exact revision, configuration and physical header authorize the
/// stored one-row MXFP8 scales despite the declared 32-row grouping.
pub struct Experts<'a>(SafeTensors<'a>);

impl<'a> Experts<'a> {
    pub fn bind(revision: &str, config: &[u8], checkpoint: &'a [u8]) -> Result<Self> {
        ensure!(
            revision == REVISION && hex::encode(Sha256::digest(config)) == CONFIG_SHA,
            "unsupported Inkling revision or quantization configuration"
        );
        let header = checkpoint
            .get(8..8 + 148_408)
            .context("truncated Inkling header")?;
        ensure!(
            checkpoint[..8] == (header.len() as u64).to_le_bytes()
                && hex::encode(Sha256::digest(header)) == HEADER_SHA,
            "unsupported Inkling header or scale geometry"
        );
        Ok(Self(SafeTensors::deserialize(checkpoint)?))
    }

    pub fn matrix(&self, layer: usize, projection: Projection) -> Result<Matrix<'a>> {
        ensure!(layer < 24, "expected a physical Inkling layer in 0..24");
        let width = match projection {
            Projection::GateUp => 2304,
            Projection::Down => 1152,
        };
        Matrix::read(&self.0, layer, projection, [128, 2304, width])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    GateUp,
    Down,
}

struct Outer<'a> {
    amax: &'a [u8],
    denominator: &'a [u8],
    codecs: Vec<ExpertCodec>,
}

pub struct Matrix<'a> {
    base: String,
    projection: Projection,
    shape: [usize; 3],
    codes: &'a [u8],
    scales: &'a [u8],
    outer: Option<Outer<'a>>,
}

/// Carries the exact validated source through the header/payload boundary.
pub struct Reserved<'a> {
    matrix: Matrix<'a>,
    storage: Storage,
    weight: usize,
    companions: Option<[usize; 3]>,
}

impl<'a> Matrix<'a> {
    fn read(
        source: &SafeTensors<'a>,
        layer: usize,
        projection: Projection,
        shape: [usize; 3],
    ) -> Result<Self> {
        let [experts, rows, width] = shape;
        let (src, dst) = match projection {
            Projection::GateUp => ("w13", "ffn_gate_up_exps"),
            Projection::Down => ("w2", "ffn_down_exps"),
        };
        let name = format!("model.llm.layers.{layer}.mlp.experts.{src}_weight");
        let get = |suffix: &str, dtype: Dtype, dims: &[usize]| -> Result<&'a [u8]> {
            let tensor = source.tensor(&format!("{name}{suffix}"))?;
            ensure!(
                tensor.dtype() == dtype && tensor.shape() == dims,
                "{name}{suffix}: expected {dtype:?} {dims:?}, got {:?} {:?}",
                tensor.dtype(),
                tensor.shape()
            );
            Ok(tensor.data())
        };
        let (codes, scales, outer) = if layer < 20 {
            let amax = get("_amax", Dtype::F32, &[experts])?;
            let denominator = get("_outer_scale_denominator", Dtype::F32, &[1])?;
            let divisor = f32::from_le_bytes(denominator.try_into()?);
            let mut codecs = Vec::with_capacity(experts);
            for word in amax.chunks_exact(4) {
                codecs.push(ExpertCodec::nvfp4(
                    f32::from_le_bytes(word.try_into()?),
                    divisor,
                )?);
            }
            (
                get("", Dtype::U8, &[experts, rows, width / 2])?,
                get("_scale", Dtype::F8_E4M3, &[experts, rows, width / 16])?,
                Some(Outer {
                    amax,
                    denominator,
                    codecs,
                }),
            )
        } else {
            for suffix in ["_amax", "_outer_scale_denominator"] {
                ensure!(
                    source.tensor(&format!("{name}{suffix}")).is_err(),
                    "unexpected MXFP8 {name}{suffix}"
                );
            }
            (
                get("", Dtype::F8_E4M3, &[experts, rows, width])?,
                get("_scale", Dtype::U8, &[experts, rows, width / 32])?,
                None,
            )
        };
        Ok(Self {
            base: format!("blk.{layer}.{dst}"),
            projection,
            shape,
            codes,
            scales,
            outer,
        })
    }

    fn kind(&self) -> GgmlType {
        if self.outer.is_some() {
            GgmlType::NVFP4
        } else {
            GgmlType::MXFP8
        }
    }

    pub fn tensor_count(&self, storage: Storage) -> u64 {
        if self.outer.is_some() && storage == Storage::SourcePreserved {
            4
        } else {
            1
        }
    }

    pub fn reserve<W: Write + Seek>(
        self,
        writer: &mut GgufWriter<W>,
        storage: Storage,
    ) -> Result<Reserved<'a>> {
        let [experts, rows, width] = self.shape.map(|n| n as u64);
        let kind = if storage == Storage::PortableF32 {
            GgmlType::F32
        } else {
            self.kind()
        };
        let weight = writer.reserve_tensor_info(
            &format!("{}.weight", self.base),
            &[width, rows, experts],
            kind,
        )?;
        let companions = if self.tensor_count(storage) == 4 {
            let mut reserve = |suffix: &str, count| {
                writer.reserve_tensor_info(
                    &format!("{}.{suffix}", self.base),
                    &[count],
                    GgmlType::F32,
                )
            };
            Some([
                reserve("amax", experts)?,
                reserve("outer_scale_denominator", 1)?,
                reserve("scale", experts)?,
            ])
        } else {
            None
        };
        Ok(Reserved {
            matrix: self,
            storage,
            weight,
            companions,
        })
    }

    fn pack(&self, expert: usize, row: usize, wire: &mut [u8]) -> Result<ExpertCodec> {
        let [_, rows, width] = self.shape;
        // Plane order in GGUF, alternating rows in H. Apply exactly one index
        // to both arrays; moving only the nibbles changes the decoded weights.
        let physical = match self.projection {
            Projection::GateUp => 2 * (row % (rows / 2)) + row / (rows / 2),
            Projection::Down => row,
        };
        let index = expert * rows + physical;
        let (codec, data_stride, scale_stride) = match &self.outer {
            Some(outer) => (outer.codecs[expert], width / 2, width / 16),
            None => (ExpertCodec::MXFP8, width, width / 32),
        };
        codec
            .pack_row(
                &self.codes[index * data_stride..(index + 1) * data_stride],
                &self.scales[index * scale_stride..(index + 1) * scale_stride],
                wire,
            )
            .with_context(|| format!("{} expert {expert} physical row {physical}", self.base))?;
        Ok(codec)
    }
}

impl Reserved<'_> {
    /// Bounded output staging. Discard the unfinished artifact on any error.
    pub fn stream<W: Write + Seek>(self, writer: &mut GgufWriter<W>) -> Result<()> {
        let matrix = self.matrix;
        let [experts, rows, width] = matrix.shape;
        let packed = matrix.kind().row_size(width);
        let portable = self.storage == Storage::PortableF32;
        let stride = if portable { width * 4 } else { packed };
        let batch = (256 * 1024 / stride).clamp(1, rows);
        let mut bytes = vec![0; batch * stride];
        let mut wire = if portable {
            vec![0; packed]
        } else {
            Vec::new()
        };
        let mut decoded = if portable {
            vec![0.; width]
        } else {
            Vec::new()
        };
        writer.begin_tensor_payload(self.weight)?;
        for expert in 0..experts {
            for start in (0..rows).step_by(batch) {
                let chunk = &mut bytes[..(rows - start).min(batch) * stride];
                for (r, dst) in chunk.chunks_exact_mut(stride).enumerate() {
                    if portable {
                        matrix
                            .pack(expert, start + r, &mut wire)?
                            .decode_row(&wire, &mut decoded)?;
                        for (word, &value) in dst.chunks_exact_mut(4).zip(&decoded) {
                            word.copy_from_slice(&value.to_le_bytes());
                        }
                    } else {
                        matrix.pack(expert, start + r, dst)?;
                    }
                }
                writer.write_tensor_payload_chunk(self.weight, chunk)?;
            }
        }
        writer.finish_tensor_payload(self.weight)?;
        if let (Some([amax, denominator, scale]), Some(outer)) = (self.companions, matrix.outer) {
            writer.stream_tensor_payload(amax, outer.amax)?;
            writer.stream_tensor_payload(denominator, outer.denominator)?;
            let mut factors = Vec::with_capacity(4 * experts);
            for codec in outer.codecs {
                let factor = codec.outer().context("missing NVFP4 outer multiplier")?;
                factors.extend_from_slice(&factor.to_le_bytes());
            }
            writer.stream_tensor_payload(scale, &factors)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
