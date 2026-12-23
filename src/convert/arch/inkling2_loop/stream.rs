//! C2 member layout and replay. Only the directory is materialized. On replay
//! the same payload producer hashes the source without opening any destination.
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Cursor, Seek, Write};
use std::os::unix::fs::FileExt;

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::catalog::{Catalog, Component, Dtype, Group, Storage, Tensor};
use super::Metadata;
use crate::backends::gguf::{types::ALIGNMENT, writer::GgufWriter};
use crate::quantize::ggml_quants::GgmlType;

mod expert;
#[cfg(test)]
mod tests;

/// All payload staging, including the deferred W13 up plane (at most
/// 1152 * 2376 bytes), source stripes, packed rows and outer operands.
pub(super) const STAGING_BYTES: usize = 4 * 1024 * 1024;

#[derive(Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredTensor {
    pub member: String,
    pub name: String,
    pub sources: Vec<String>,
    pub absolute_offset: u64,
    pub bytes: u64,
    pub sha256: String,
}

struct Destination<'a> {
    name: Cow<'a, str>,
    source: &'a str,
    second: Option<&'a str>,
    kind: GgmlType,
    dims: [u64; 4],
    rank: usize,
}

impl<'a> Destination<'a> {
    fn dense(source: &'a str, tensor: &'a Tensor) -> Result<Self> {
        let kind = match tensor.dtype {
            Dtype::F32 => GgmlType::F32,
            Dtype::BF16 => GgmlType::BF16,
            _ => bail!("{source}: not a dense source type"),
        };
        let mut dims = [1; 4];
        let rank = tensor.shape.len();
        ensure!((1..=dims.len()).contains(&rank), "{source}: invalid rank");
        for (slot, &n) in dims.iter_mut().zip(tensor.shape.iter().rev()) {
            *slot = u64::from(n);
        }
        Ok(Self {
            name: Cow::Borrowed(&tensor.destination),
            source,
            second: None,
            kind,
            dims,
            rank,
        })
    }

    fn bytes(&self) -> u64 {
        self.kind.row_size(self.dims[0] as usize) as u64 * self.dims[1..].iter().product::<u64>()
    }
}

/// Group an expert with the three vectors emitted from its two raw operands.
/// Dense outputs and MXFP8 weights have no separate companions.
struct Entry<'a> {
    main: Destination<'a>,
    split_gate_up: bool,
    outer: Option<Box<[Destination<'a>; 3]>>,
}

pub(super) struct Plan<'a> {
    entries: Vec<Entry<'a>>,
    count: usize,
}

impl<'a> Plan<'a> {
    pub(super) fn new(catalog: &'a Catalog, component: Component) -> Result<Self> {
        let mut entries = Vec::new();
        let mut count = 0;
        for (name, tensor) in catalog {
            if tensor.component != component || tensor.group == Group::Companion {
                continue;
            }
            let entry = match tensor.storage {
                Storage::Dense => Entry {
                    main: Destination::dense(name, tensor)?,
                    split_gate_up: false,
                    outer: None,
                },
                Storage::Expert {
                    wire,
                    gguf_shape,
                    split_gate_up,
                } => Entry::expert(catalog, name, tensor, wire, gguf_shape, split_gate_up)?,
                Storage::EmbeddedScale { .. } => bail!("{name}: unbound scale"),
            };
            count += if entry.outer.is_some() { 4 } else { 1 };
            entries.push(entry);
        }
        Ok(Self { entries, count })
    }

    fn destinations(&self) -> impl Iterator<Item = &Destination<'a>> {
        self.entries.iter().flat_map(|entry| {
            std::iter::once(&entry.main).chain(entry.outer.iter().flat_map(|outer| outer.iter()))
        })
    }

    pub(super) fn check_directory(
        &self,
        gguf: &mlx_native::gguf::GgufFile,
        stored: &[StoredTensor],
    ) -> Result<()> {
        use mlx_native::GgmlType as Native;
        ensure!(
            stored.len() == self.count && gguf.tensor_count() == self.count,
            "wrong Inkling tensor count"
        );
        let base = gguf
            .shard_info(0)
            .context("missing GGUF member")?
            .tensor_data_offset;
        for (dest, tensor) in self.destinations().zip(stored) {
            let info = gguf
                .tensor_info(&dest.name)
                .with_context(|| format!("missing {}", dest.name))?;
            let kind = match dest.kind {
                GgmlType::F32 => Native::F32,
                GgmlType::BF16 => Native::BF16,
                GgmlType::NVFP4 => Native::NVFP4,
                GgmlType::MXFP8 => Native::MXFP8,
                _ => bail!("unknown Inkling wire type"),
            };
            ensure!(
                tensor.name == dest.name
                    && tensor
                        .sources
                        .iter()
                        .map(String::as_str)
                        .eq(std::iter::once(dest.source).chain(dest.second))
                    && info.ggml_type == kind
                    && info
                        .shape
                        .iter()
                        .rev()
                        .map(|&n| n as u64)
                        .eq(dest.dims[..dest.rank].iter().copied())
                    && info.offset.checked_add(base) == Some(tensor.absolute_offset)
                    && info.byte_len as u64 == tensor.bytes,
                "wrong Inkling directory or receipt for {}",
                dest.name
            );
        }
        Ok(())
    }

    fn writer<W: Write + Seek>(&self, sink: W, kv: &Metadata) -> Result<GgufWriter<W>> {
        let mut writer = GgufWriter::new(sink);
        writer.write_header(self.count as u64, kv.len() as u64)?;
        for (key, value) in kv {
            writer.write_metadata_kv(key, value)?;
        }
        for dest in self.destinations() {
            writer.reserve_tensor_info(&dest.name, &dest.dims[..dest.rank], dest.kind)?;
        }
        writer.pad_to_alignment()?;
        Ok(writer)
    }

    fn header(&self, kv: &Metadata) -> Result<Vec<u8>> {
        Ok(self.writer(Cursor::new(Vec::new()), kv)?.planned_header()?)
    }

    pub(super) fn bytes(&self, kv: &Metadata) -> Result<u64> {
        Ok(self.header(kv)?.len() as u64
            + self
                .destinations()
                .map(|dest| dest.bytes().next_multiple_of(ALIGNMENT))
                .sum::<u64>())
    }

    pub(super) fn stream(
        &self,
        member: &str,
        kv: &Metadata,
        source: &File,
        offsets: &BTreeMap<String, u64>,
        output: Option<File>,
    ) -> Result<(String, Vec<StoredTensor>)> {
        let source = Source {
            file: source,
            offsets,
            end: source.metadata()?.len(),
        };
        let header = self.header(kv)?;
        let offset = header.len() as u64;
        let hash = Sha256::new_with_prefix(header);
        let mut sink = Sink {
            member,
            writer: output.map(|f| self.writer(f, kv)).transpose()?,
            offset,
            hash,
            tensors: Vec::with_capacity(self.count),
        };
        let mut staging = vec![0; STAGING_BYTES];
        for entry in &self.entries {
            let dest = &entry.main;
            if let Some(scales) = dest.second {
                entry
                    .pack(&source, scales, &mut staging, &mut sink)
                    .with_context(|| format!("packing {}", dest.name))?;
            } else {
                let mut start = source.start(dest.source, dest.bytes())?;
                let end = start + dest.bytes();
                sink.tensor(dest, |emit| {
                    while start < end {
                        let n = (end - start).min(staging.len() as u64) as usize;
                        source.file.read_exact_at(&mut staging[..n], start)?;
                        emit(&staging[..n])?;
                        start += n as u64;
                    }
                    Ok(())
                })?;
            }
        }
        if let Some(writer) = &mut sink.writer {
            writer.finalize()?;
        }
        Ok((hex::encode(sink.hash.finalize()), sink.tensors))
    }
}

struct Source<'a> {
    file: &'a File,
    offsets: &'a BTreeMap<String, u64>,
    end: u64,
}

impl Source<'_> {
    fn start(&self, name: &str, bytes: u64) -> Result<u64> {
        let &offset = self
            .offsets
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            offset.checked_add(bytes).is_some_and(|n| n <= self.end),
            "{name}: invalid source extent"
        );
        Ok(offset)
    }
}

struct Sink<'a> {
    member: &'a str,
    writer: Option<GgufWriter<File>>,
    offset: u64,
    hash: Sha256,
    tensors: Vec<StoredTensor>,
}

impl Sink<'_> {
    fn tensor(
        &mut self,
        dest: &Destination<'_>,
        produce: impl FnOnce(&mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()>,
    ) -> Result<()> {
        let index = self.tensors.len();
        if let Some(writer) = &mut self.writer {
            writer.begin_tensor_payload(index)?;
        }
        let mut tensor = Sha256::new();
        let mut bytes = 0u64;
        produce(&mut |chunk| {
            if let Some(writer) = &mut self.writer {
                writer.write_tensor_payload_chunk(index, chunk)?;
            }
            self.hash.update(chunk);
            tensor.update(chunk);
            bytes += chunk.len() as u64;
            Ok(())
        })?;
        ensure!(bytes == dest.bytes(), "{}: wrong payload extent", dest.name);
        if let Some(writer) = &mut self.writer {
            writer.finish_tensor_payload(index)?;
        }
        self.tensors.push(StoredTensor {
            member: self.member.into(),
            name: dest.name.to_string(),
            sources: std::iter::once(dest.source)
                .chain(dest.second)
                .map(str::to_owned)
                .collect(),
            absolute_offset: self.offset,
            bytes,
            sha256: hex::encode(tensor.finalize()),
        });
        let end = self.offset + bytes;
        self.offset = end.next_multiple_of(ALIGNMENT);
        self.hash
            .update(&[0; ALIGNMENT as usize][..(self.offset - end) as usize]);
        Ok(())
    }
}
