//! Source partition → destination order. BF16 tensors are copied bit for bit;
//! the small F32 ones are converted value by value and read back; quantized
//! ones are encoded in whole rows. The SHA-256 of the expected header + source stream + alignment
//! must match the seal of the finalized, independently read output inode.
use std::fs::File;
use std::os::unix::fs::FileExt;

use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::backends::gguf::types::{MetaValue as M, ALIGNMENT};
use crate::convert::cli_driver::split_transaction::{GenerationWorkspace, SealedBundleMember};

use crate::quantize::ggml_quants::{quantizer_for, GgmlType, Quantizer};

use super::catalog::{Mapping, Order, Store, Tensor};
use super::hf::Source;
use super::layout::{Destination, Fields, Member};

pub(super) const CHUNK: usize = 1024 * 1024;
/// Source bytes that wait for a quantized write.
const BATCH: usize = 64 * CHUNK;

/// HF axes are outermost first. Each outer index selects one contiguous
/// stripe per part. Covers both Q/K and squeezed temporal splits, and both
/// numeric PLE concatenation and row-interleaved MTP column joins.
fn stripes(
    dest: Destination<'_>,
    mut emit: impl FnMut(&Tensor, usize, usize) -> Result<()>,
) -> Result<()> {
    // Every source tensor here is BF16; an output can be wider.
    let bytes = |tensor: &Tensor| tensor.elements() * 2;
    match dest.mapping {
        Mapping::One { source, .. } => emit(source, 0, bytes(source))?,
        Mapping::Join {
            sources,
            axis,
            output,
        } => {
            let outer = output.shape[..*axis].iter().product::<usize>();
            for row in 0..outer {
                for source in sources {
                    let width = bytes(source) / outer;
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
            let stride = bytes(source) / outer;
            let start = outputs[..dest.index]
                .iter()
                .map(bytes)
                .sum::<usize>()
                / outer;
            let width = bytes(dest.tensor()) / outer;
            for row in 0..outer {
                emit(source, row * stride + start, width)?;
            }
        }
        Mapping::Heads { sources, orders, .. } => {
            for (source, order) in sources.iter().zip(orders) {
                // Source head behind head `i` of the shared layout.
                let grouped = |i: usize, heads: usize| i % (heads / 2) * 2 + i / (heads / 2);
                let rows = source.shape[0];
                let row = bytes(source) / rows;
                match *order {
                    Order::Same => emit(source, 0, bytes(source))?,
                    Order::Rows { from, head } => {
                        if from != 0 {
                            emit(source, 0, from * row)?;
                        }
                        let heads = (rows - from) / head;
                        for i in 0..heads {
                            emit(source, (from + grouped(i, heads) * head) * row, head * row)?;
                        }
                    }
                    Order::Columns { head } => {
                        let heads = row / 2 / head;
                        for r in 0..rows {
                            for i in 0..heads {
                                emit(source, r * row + grouped(i, heads) * head * 2, head * 2)?;
                            }
                        }
                    }
                }
            }
        }
        Mapping::Control { .. } => anyhow::bail!("integer PLE controls are not BF16 tensors"),
    }
    Ok(())
}

/// Write one chunk of BF16 source values the way `store` holds them. Returns
/// how many of them the reader will not get back exactly.
fn convert(store: Store, source: &[u8], out: &mut Vec<u8>) -> usize {
    out.clear();
    if store == Store::Bf16 {
        out.extend_from_slice(source);
        return 0;
    }
    let mut lost = 0;
    for bytes in source.chunks_exact(2) {
        let value = half::bf16::from_le_bytes([bytes[0], bytes[1]]);
        let x = value.to_f32();
        let (stored, read) = match store {
            Store::OnePlus => (1.0 + x, (1.0 + x) - 1.0),
            Store::MinusExp => (-x.exp(), x.exp().ln()),
            _ => (x, x),
        };
        lost += usize::from(half::bf16::from_f32(read) != value);
        out.extend_from_slice(&stored.to_le_bytes());
    }
    lost
}

/// Quantize the whole rows at the front of `pending` and keep the rest.
fn encode(ty: GgmlType, width: usize, pending: &mut Vec<u8>, out: &mut Vec<u8>) -> Result<()> {
    // Rows encode independently, so the split does not change the result.
    let rows = pending.len() / (2 * width);
    let part = rows.div_ceil(rayon::current_num_threads() * 4).max(1) * width;
    let quantizer = quantizer_for(ty)?;
    let encoded = pending[..rows * 2 * width]
        .par_chunks(part * 2)
        .map(|bytes| {
            let values: Vec<f32> = bytes
                .chunks_exact(2)
                .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect();
            ensure!(values.iter().all(|x| x.is_finite()), "a source value is not finite");
            Ok(quantizer.quantize(&values, width, None)?)
        })
        .collect::<Result<Vec<_>>>()?;
    out.clear();
    encoded.iter().for_each(|part| out.extend_from_slice(part));
    pending.drain(..rows * 2 * width);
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
    #[serde(rename = "type")]
    ggml_type: &'static str,
    sha256: String,
    /// Source values that the shared layout rounds (1 + w, -exp(A_log)).
    pub rounded: usize,
}

impl StoredTensor {
    pub fn name(&self) -> &str {
        &self.name
    }

    fn new(member: &Member<'_>, dest: Destination<'_>, absolute_offset: u64, hash: Sha256, rounded: usize) -> Self {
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
            bytes: dest.tensor().bytes(),
            ggml_type: dest.tensor().ggml_type().name(),
            sha256: hex::encode(hash.finalize()),
            rounded,
        }
    }
}

pub(super) struct Stream {
    scratch: Vec<u8>,
    stored: Vec<u8>,
    pending: Vec<u8>,
    pub tensors: Vec<StoredTensor>,
}

impl Stream {
    pub fn new() -> Self {
        Self {
            scratch: vec![0; CHUNK],
            stored: Vec::new(),
            pending: Vec::new(),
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
            let mut rounded = 0;
            let store = dest.tensor().store;
            let width = *dest.tensor().shape.last().context("scalar Qwen4 tensor")?;
            let mut left = dest.tensor().elements() * 2;
            stripes(dest, |input, start, len| {
                let (file, base) = source.region(input)?;
                chunks(file, base + start as u64, len, &mut self.scratch, |chunk| {
                    if let Store::Blocks(ty) = store {
                        left -= chunk.len();
                        self.pending.extend_from_slice(chunk);
                        if left != 0 && self.pending.len() < BATCH {
                            return Ok(());
                        }
                        encode(ty, width, &mut self.pending, &mut self.stored)?;
                    } else {
                        rounded += convert(store, chunk, &mut self.stored);
                    }
                    writer.write_tensor_payload_chunk(index, &self.stored)?;
                    hash.update(&self.stored);
                    tensor.update(&self.stored);
                    Ok(())
                })
                .with_context(|| format!("streaming {}", input.name))
            })?;
            writer.finish_tensor_payload(index)?;
            self.tensors
                .push(StoredTensor::new(member, dest, offset, tensor, rounded));
            let end = offset + dest.tensor().bytes() as u64;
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
}

#[cfg(test)]
mod tests;
