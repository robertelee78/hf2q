//! Source partition → destination order. C2 planes never pass through float
//! arithmetic. C3 encodes whole rows only for the selected target experts.
//! The finalized inode must match the expected header, payloads and padding.
use std::fs::File;
use std::os::unix::fs::FileExt;

use anyhow::{ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::backends::gguf::types::{MetaValue as M, ALIGNMENT};
use crate::convert::cli_driver::split_transaction::{GenerationWorkspace, SealedBundleMember};
use crate::quantize::ggml_quants::GgmlType;

use super::catalog::{Mapping, Tensor};
use super::hf::Source;
use super::layout::{Destination, Fields, Member};

pub(super) const CHUNK: usize = 1024 * 1024;

/// HF axes are outermost first. Each outer index selects one contiguous
/// stripe per part. Covers both Q/K and squeezed temporal splits, and both
/// numeric PLE concatenation and row-interleaved MTP column joins.
fn stripes(
    dest: Destination<'_>,
    mut emit: impl FnMut(&Tensor, usize, usize) -> Result<()>,
) -> Result<()> {
    match dest.mapping {
        Mapping::One { source, .. } => emit(source, 0, source.bytes())?,
        Mapping::Join {
            sources,
            axis,
            output,
        } => {
            let outer = output.shape[..*axis].iter().product::<usize>();
            for row in 0..outer {
                for source in sources {
                    let width = source.bytes() / outer;
                    emit(source, row * width, width)?;
                }
            }
        }
        Mapping::Split {
            source,
            axis,
            outputs,
        } => {
            let outer = source.shape[..*axis].iter().product::<usize>();
            let stride = source.bytes() / outer;
            let start = outputs[..dest.index]
                .iter()
                .map(Tensor::bytes)
                .sum::<usize>()
                / outer;
            let width = dest.tensor().bytes() / outer;
            for row in 0..outer {
                emit(source, row * stride + start, width)?;
            }
        }
        Mapping::Control { .. } => anyhow::bail!("integer PLE controls are not BF16 tensors"),
    }
    Ok(())
}

fn chunks(
    file: &File,
    mut offset: u64,
    mut len: usize,
    scratch: &mut [u8],
    mut emit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    while len != 0 {
        let count = scratch.len().min(len);
        let chunk = &mut scratch[..count];
        file.read_exact_at(chunk, offset)?;
        emit(chunk)?;
        offset += count as u64;
        len -= count;
    }
    Ok(())
}

impl Source {
    fn region(&self, tensor: &Tensor) -> Result<(&File, u64)> {
        let &(index, offset) = self
            .tensors
            .get(&tensor.name)
            .with_context(|| format!("missing source region {}", tensor.name))?;
        Ok((&self.files[index], offset))
    }

    /// Read the actual signed integers and require the independently frozen
    /// hash parameters. Never reconstruct controls in lieu of source data.
    pub fn controls(&self, fields: &mut Fields) -> Result<()> {
        for mapping in &self.catalog.text {
            let Mapping::Control { source, control } = mapping else {
                continue;
            };
            let (file, offset) = self.region(source)?;
            let mut bytes = [0; 16 * 8];
            let input = &mut bytes[..source.shape[0] * 8];
            file.read_exact_at(input, offset)?;
            let values = input
                .chunks_exact(8)
                .map(|b| u64::try_from(i64::from_le_bytes(b.try_into().unwrap())))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let (_, expected) = fields
                .iter_mut()
                .find(|(key, _)| key == control.key())
                .context("missing PLE control destination")?;
            let actual = M::ArrayU64(values);
            ensure!(
                actual == *expected,
                "{}: wrong Qwen4 PLE control",
                source.name
            );
            *expected = actual;
        }
        Ok(())
    }
}

#[derive(Serialize)]
pub(super) struct StoredTensor {
    member: String,
    name: String,
    sources: Vec<String>,
    absolute_offset: u64,
    bytes: usize,
    sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    codec: Option<&'static str>,
}

impl StoredTensor {
    pub(super) fn into_digest(self) -> (String, String) {
        (self.name, self.sha256)
    }

    fn new(member: &Member<'_>, dest: Destination<'_>, absolute_offset: u64, hash: Sha256) -> Self {
        Self {
            member: member.name.clone(),
            name: dest.tensor().name.clone(),
            sources: dest
                .mapping
                .sources()
                .iter()
                .map(|t| t.name.clone())
                .collect(),
            absolute_offset,
            bytes: dest.bytes(),
            codec: (dest.codec != GgmlType::BF16).then(|| dest.codec.name()),
            sha256: hex::encode(hash.finalize()),
        }
    }
}

/// Hash exactly the same byte ranges on both sides of the conversion. The
/// reader walks physical GGUF members, never reopens the HF checkpoint.
pub(super) struct Stream {
    scratch: Vec<u8>,
    wide: Vec<f32>,
    pub tensors: Vec<StoredTensor>,
}

impl Stream {
    pub fn new() -> Self {
        Self {
            scratch: vec![0; CHUNK],
            wide: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn write(
        &mut self,
        workspace: &GenerationWorkspace,
        member: &Member<'_>,
        source: &Source,
    ) -> Result<SealedBundleMember> {
        let header = member.header()?;
        let bytes = member.bytes(&header)?;
        let mut offset = header.len() as u64;
        let mut hash = Sha256::new();
        hash.update(&header);
        drop(header);
        let file = workspace.create_stream(&member.name, bytes)?;
        let mut writer = member.writer(file)?;
        for (index, &dest) in member.outputs.iter().enumerate() {
            writer.begin_tensor_payload(index)?;
            let mut tensor = Sha256::new();
            stripes(dest, |input, start, len| {
                let (file, base) = source.region(input)?;
                chunks(file, base + start as u64, len, &mut self.scratch, |chunk| {
                    let packed;
                    let chunk = if dest.codec == GgmlType::BF16 {
                        chunk
                    } else {
                        let k = *input.shape.last().context("missing expert width")?;
                        packed = super::quant::encode(dest.codec, k, chunk, &mut self.wide)?;
                        &packed[..]
                    };
                    writer.write_tensor_payload_chunk(index, chunk)?;
                    hash.update(chunk);
                    tensor.update(chunk);
                    Ok(())
                })
                .with_context(|| format!("streaming {}", input.name))
            })?;
            writer.finish_tensor_payload(index)?;
            self.tensors
                .push(StoredTensor::new(member, dest, offset, tensor));
            let end = offset + dest.bytes() as u64;
            offset = end.next_multiple_of(ALIGNMENT);
            hash.update(&[0; 32][..(offset - end) as usize]);
        }
        writer.finalize()?;
        drop(writer);
        let seal = workspace.seal_member(&member.name)?;
        ensure!(
            seal.record().bytes == bytes && seal.record().sha256 == hex::encode(hash.finalize()),
            "{}: finalized bytes differ from expected source stream",
            member.name
        );
        Ok(seal)
    }

    pub fn verify(&mut self, member: &Member<'_>, file: &File, digest: &str) -> Result<()> {
        let header = member.header()?;
        ensure!(
            file.metadata()?.len() == member.bytes(&header)?,
            "wrong {} extent",
            member.name
        );
        let mut offset = 0u64;
        let mut hash = Sha256::new();
        for part in header.chunks(CHUNK) {
            file.read_exact_at(&mut self.scratch[..part.len()], offset)?;
            ensure!(
                &self.scratch[..part.len()] == part,
                "{}: noncanonical GGUF header",
                member.name
            );
            hash.update(part);
            offset += part.len() as u64;
        }
        for &dest in &member.outputs {
            let mut tensor = Sha256::new();
            let size = dest.bytes();
            chunks(file, offset, size, &mut self.scratch, |chunk| {
                hash.update(chunk);
                tensor.update(chunk);
                Ok(())
            })?;
            self.tensors
                .push(StoredTensor::new(member, dest, offset, tensor));
            let end = offset + size as u64;
            offset = end.next_multiple_of(ALIGNMENT);
            let pad = &mut self.scratch[..(offset - end) as usize];
            if !pad.is_empty() {
                file.read_exact_at(pad, end)?;
                ensure!(pad.iter().all(|&b| b == 0), "nonzero GGUF padding");
                hash.update(pad);
            }
        }
        ensure!(
            hex::encode(hash.finalize()) == digest,
            "{}: split SHA-256 mismatch",
            member.name
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
