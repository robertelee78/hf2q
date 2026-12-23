//! One sequential pass over codes and block scales. Deinterleave W13 while
//! packing, retaining only the second plane of the current physical expert.
use std::borrow::Cow;
use std::os::unix::fs::FileExt;

use anyhow::{bail, ensure, Context, Result};
use mlx_native::gguf::inkling::ExpertCodec;

use super::{Catalog, Destination, Dtype, Entry, GgmlType, Group, Sink, Source, Storage, Tensor};

impl<'a> Entry<'a> {
    pub(super) fn expert(
        catalog: &'a Catalog,
        name: &'a str,
        tensor: &'a Tensor,
        wire: u32,
        [width, rows, experts]: [u32; 3],
        split_gate_up: bool,
    ) -> Result<Self> {
        let companion = |suffix: &str| -> Result<(&'a str, &'a Tensor)> {
            let (key, spec) = catalog
                .get_key_value(&format!("{name}{suffix}"))
                .with_context(|| format!("missing {name}{suffix}"))?;
            ensure!(
                spec.component == tensor.component && spec.group == Group::Companion,
                "{key}: mismatched expert companion"
            );
            Ok((key, spec))
        };
        let (kind, code_dtype, scale_dtype, codes, scales) = match tensor.group {
            Group::Nvfp4 => (
                GgmlType::NVFP4,
                Dtype::U8,
                Dtype::E4m3,
                width / 2,
                width / 16,
            ),
            Group::Mxfp8 => (GgmlType::MXFP8, Dtype::E4m3, Dtype::U8, width, width / 32),
            _ => bail!("{name}: unknown expert type"),
        };
        let (scale_name, scale) = companion("_scale")?;
        ensure!(
            kind as u32 == wire
                && width != 0
                && width as usize % kind.block_size() == 0
                && experts != 0
                && rows != 0
                && (!split_gate_up || rows % 2 == 0)
                && tensor.dtype == code_dtype
                && tensor.shape == [experts, rows, codes]
                && scale.dtype == scale_dtype
                && scale.shape == [experts, rows, scales]
                && scale.destination == tensor.destination
                && matches!(scale.storage, Storage::EmbeddedScale { split_gate_up: split } if split == split_gate_up),
            "{name}: inconsistent expert wire or scale geometry"
        );
        let outer = if kind == GgmlType::NVFP4 {
            let vector = |suffix, len| -> Result<_> {
                let (key, spec) = companion(suffix)?;
                ensure!(
                    matches!(spec.storage, Storage::Dense)
                        && spec.shape == [len]
                        && spec.dtype == Dtype::F32,
                    "{key}: invalid NVFP4 operand"
                );
                Destination::dense(key, spec)
            };
            let amax = vector("_amax", experts)?;
            let denominator = vector("_outer_scale_denominator", 1)?;
            let base = tensor
                .destination
                .strip_suffix(".weight")
                .context("NVFP4 weight name")?;
            let direct = Destination {
                name: Cow::Owned(format!("{base}.scale")),
                source: amax.source,
                second: Some(denominator.source),
                kind: GgmlType::F32,
                dims: amax.dims,
                rank: 1,
            };
            Some(Box::new([amax, denominator, direct]))
        } else {
            None
        };
        Ok(Self {
            main: Destination {
                name: Cow::Borrowed(&tensor.destination),
                source: name,
                second: Some(scale_name),
                kind,
                dims: [width.into(), rows.into(), experts.into(), 1],
                rank: 3,
            },
            split_gate_up,
            outer,
        })
    }

    pub(super) fn pack(
        &self,
        source: &Source<'_>,
        scales: &str,
        staging: &mut [u8],
        sink: &mut Sink<'_>,
    ) -> Result<()> {
        let [width, rows, experts, _] = self.main.dims.map(|n| n as usize);
        let stride = self.main.kind.row_size(width);
        let code_len = if self.outer.is_some() {
            width / 2
        } else {
            width
        };
        let scale_len = stride - code_len;
        let mut code_offset = source.start(self.main.source, (experts * rows * code_len) as u64)?;
        let mut scale_offset = source.start(scales, (experts * rows * scale_len) as u64)?;

        let vector_bytes = if self.outer.is_some() {
            8 * experts + 4
        } else {
            0
        };
        let step = if self.split_gate_up { 2 } else { 1 };
        let plane = rows / step;
        let deferred = (rows - plane) * stride;
        let batch = staging.len().saturating_sub(vector_bytes + deferred) / ((step + 1) * stride);
        ensure!(batch > 0, "expert stripe exceeds payload staging");
        let (vectors, scratch) = staging.split_at_mut(vector_bytes);
        let (up, stripe) = scratch.split_at_mut(deferred);
        let mut factors = if let Some([amax, denominator, _]) = self.outer.as_deref() {
            let (raw, rest) = vectors.split_at_mut(experts * 4);
            let (divisor, direct) = rest.split_at_mut(4);
            for (dest, bytes) in [(amax, &mut *raw), (denominator, &mut *divisor)] {
                source
                    .file
                    .read_exact_at(bytes, source.start(dest.source, dest.bytes())?)?;
            }
            Some((raw, f32::from_le_bytes(divisor[..].try_into()?), direct))
        } else {
            None
        };

        sink.tensor(&self.main, |emit| {
            for expert in 0..experts {
                let codec = if let Some((raw, divisor, direct)) = &mut factors {
                    let pos = 4 * expert;
                    let amax = f32::from_le_bytes(raw[pos..pos + 4].try_into()?);
                    let codec = ExpertCodec::nvfp4(amax, *divisor)
                        .with_context(|| format!("expert {expert} outer operands"))?;
                    let factor = codec.outer().context("missing NVFP4 outer multiplier")?;
                    direct[pos..pos + 4].copy_from_slice(&factor.to_le_bytes());
                    codec
                } else {
                    ExpertCodec::MXFP8
                };
                for first in (0..plane).step_by(batch) {
                    let n = batch.min(plane - first);
                    let (codes, rest) = stripe.split_at_mut(n * step * code_len);
                    let (blocks, rest) = rest.split_at_mut(n * step * scale_len);
                    let packed = &mut rest[..n * stride];
                    source.file.read_exact_at(codes, code_offset)?;
                    source.file.read_exact_at(blocks, scale_offset)?;
                    code_offset += codes.len() as u64;
                    scale_offset += blocks.len() as u64;
                    for (i, (code, scale)) in codes
                        .chunks_exact(code_len)
                        .zip(blocks.chunks_exact(scale_len))
                        .enumerate()
                    {
                        let row = i / step;
                        let out = if self.split_gate_up && i % 2 == 1 {
                            &mut up[(first + row) * stride..][..stride]
                        } else {
                            &mut packed[row * stride..][..stride]
                        };
                        codec.pack_row(code, scale, out).with_context(|| {
                            format!("expert {expert} physical row {}", first * step + i)
                        })?;
                    }
                    emit(packed)?;
                }
                if self.split_gate_up {
                    emit(up)?;
                }
            }
            Ok(())
        })?;
        if let Some(outer) = self.outer.as_deref() {
            let mut rest = &vectors[..];
            for dest in outer {
                let (data, next) = rest.split_at(dest.bytes() as usize);
                sink.tensor(dest, |emit| emit(data))?;
                rest = next;
            }
        }
        Ok(())
    }
}
