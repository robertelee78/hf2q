//! Canonical Qwen4 split layout. All shapes here are from the catalog,
//! never dimensions or counts supplied by a GGUF reader.
use std::io::{Cursor, Seek, Write};

use anyhow::{ensure, Context, Result};

use crate::backends::gguf::split_writer::{split_metadata, MAX_NON_ENGRAM_BYTES};
use crate::backends::gguf::types::{MetaValue as M, ALIGNMENT};
use crate::backends::gguf::writer::GgufWriter;
use crate::core::paired_artifact::{
    KEY_PAIR_GENERATION, KEY_PAIR_SCHEMA_VERSION, PAIR_METADATA_SCHEMA_VERSION,
};
use crate::core::provenance::{KEY_MMPROJ_SHA256, KEY_PRODUCER_VERSION};
use crate::quantize::ggml_quants::GgmlType;

use super::catalog::{Catalog, Mapping, Quant, Store, Tensor};
use super::gguf;

pub(super) const PROJECTOR: &str = "mmproj.gguf";
pub(super) const TABLE: &str = "per_layer_token_embd.weight";
pub(super) const PROFILE: &str = "hf2q.qwen4.profile";
pub(super) type Fields = Vec<(String, M)>;

impl Tensor {
    pub fn bytes(&self) -> usize {
        let width = *self.shape.last().unwrap_or(&1);
        self.elements() / width * self.ggml_type().row_size(width)
    }

    pub fn ggml_type(&self) -> GgmlType {
        match self.store {
            Store::Bf16 => GgmlType::BF16,
            Store::Blocks(ty) => ty,
            _ => GgmlType::F32,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Destination<'a> {
    pub mapping: &'a Mapping,
    pub index: usize,
}

impl<'a> Destination<'a> {
    pub fn tensor(self) -> &'a Tensor {
        &self.mapping.outputs()[self.index]
    }
}

pub(super) struct Member<'a> {
    pub name: String,
    pub fields: Fields,
    pub outputs: Vec<Destination<'a>>,
}

impl Member<'_> {
    pub fn writer<W: Write + Seek>(&self, sink: W) -> Result<GgufWriter<W>> {
        let mut writer = GgufWriter::new(sink);
        writer.write_header(self.outputs.len() as u64, self.fields.len() as u64)?;
        for (key, value) in &self.fields {
            writer.write_metadata_kv(key, value)?;
        }
        for destination in &self.outputs {
            let tensor = destination.tensor();
            let mut dims = [0; 4];
            for (slot, &dim) in dims.iter_mut().zip(tensor.shape.iter().rev()) {
                *slot = dim as u64;
            }
            writer.reserve_tensor_info(
                &tensor.name,
                &dims[..tensor.shape.len()],
                tensor.ggml_type(),
            )?;
        }
        writer.pad_to_alignment()?;
        Ok(writer)
    }

    pub fn header(&self) -> Result<Vec<u8>> {
        Ok(self.writer(Cursor::new(Vec::new()))?.planned_header()?)
    }

    pub fn bytes(&self, header: &[u8]) -> Result<u64> {
        let total = self
            .outputs
            .iter()
            .fold(header.len() as u64, |bytes, dest| {
                bytes + (dest.tensor().bytes() as u64).next_multiple_of(ALIGNMENT)
            });
        ensure!(
            total <= MAX_NON_ENGRAM_BYTES,
            "{} exceeds split member cap",
            self.name
        );
        Ok(total)
    }
}

pub(super) struct Layout<'a> {
    pub text: Vec<Member<'a>>,
    pub vision: Option<Member<'a>>,
}

fn fields(catalog: &Catalog, name: &str, quant: Quant, generation: &str, producer: &str, vision: bool) -> Fields {
    let mut fields = gguf::metadata(catalog, name, vision);
    fields.extend([
        (PROFILE, M::String(format!("{}-{}", catalog.profile.name(), quant.name()))),
        (KEY_PRODUCER_VERSION, M::String(producer.into())),
        (
            KEY_PAIR_SCHEMA_VERSION,
            M::String(PAIR_METADATA_SCHEMA_VERSION.into()),
        ),
        (KEY_PAIR_GENERATION, M::String(generation.into())),
        ("general.file_type", M::U32(quant.file_type() as u32)),
    ]);
    fields
        .into_iter()
        .map(|(key, value)| (key.into(), value))
        .collect()
}

fn outputs(mappings: &[Mapping]) -> impl Iterator<Item = Destination<'_>> {
    mappings.iter().flat_map(|mapping| {
        (0..mapping.outputs().len()).map(move |index| Destination { mapping, index })
    })
}

impl<'a> Layout<'a> {
    pub fn new(
        catalog: &'a Catalog,
        name: &str,
        quant: Quant,
        generation: &str,
        producer: &str,
        tokenizer: Fields,
        projector: bool,
    ) -> Result<Self> {
        let vision = projector.then(|| Member {
            name: PROJECTOR.into(),
            fields: fields(catalog, name, Quant::Bf16, generation, producer, true),
            outputs: outputs(&catalog.vision).collect(),
        });
        let mut metadata = fields(catalog, name, quant, generation, producer, false);
        if projector {
            metadata.push((KEY_MMPROJ_SHA256.into(), M::String(gguf::UNKNOWN.into())));
        }
        metadata.extend(tokenizer);
        // Keep the PLE table alone in the final member. The fixed B1/B2
        // catalogs need < 128 KiB of tensor headers and the vocabulary
        // about 11 MiB. Reserve 16 MiB here and check the actual serialized
        // length before any file creation.
        let mut groups = vec![Vec::new()];
        let mut current = Vec::new();
        let mut bytes = 0;
        let mut table = None;
        let mut count = 0;
        for dest in outputs(&catalog.text) {
            count += 1;
            let tensor = dest.tensor();
            if tensor.name == TABLE {
                ensure!(table.replace(dest).is_none(), "duplicate PLE table");
                continue;
            }
            let size = (tensor.bytes() as u64).next_multiple_of(ALIGNMENT);
            if bytes + size > MAX_NON_ENGRAM_BYTES - (16 << 20) {
                groups.push(std::mem::take(&mut current));
                bytes = 0;
            }
            current.push(dest);
            bytes += size;
        }
        groups.push(current);
        groups.push(vec![table.context("missing PLE table")?]);
        let n = groups.len();
        let text = groups
            .into_iter()
            .enumerate()
            .map(|(index, outputs)| {
                let mut fields = std::mem::take(&mut metadata);
                fields.extend(split_metadata(index, n, count));
                Member {
                    name: format!("model-{:05}-of-{n:05}.gguf", index + 1),
                    fields,
                    outputs,
                }
            })
            .collect();
        Ok(Self { text, vision })
    }

    pub fn members(&self) -> impl Iterator<Item = &Member<'a>> {
        self.text.iter().chain(&self.vision)
    }

    /// Fill in a digest wherever its key is.
    pub fn bind(&mut self, key: &str, value: &str) -> Result<()> {
        let mut found = false;
        for (_, field) in self.text.iter_mut().chain(&mut self.vision)
            .flat_map(|member| &mut member.fields).filter(|(k, _)| k == key)
        {
            ensure!(
                matches!(field, M::String(s) if s.len() == value.len()),
                "binding width mismatch for {key}"
            );
            *field = M::String(value.into());
            found = true;
        }
        ensure!(found, "missing Qwen4 binding {key}");
        Ok(())
    }
}
