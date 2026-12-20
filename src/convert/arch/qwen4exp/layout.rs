//! Canonical Qwen4 split layout. All shapes here are from the locked catalog,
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
use crate::core::qwen4_encoding::EOS;
use crate::quantize::ggml_quants::{GgmlType, GgufFtype};

use super::catalog::{Catalog, Mapping, Profile, Tensor};
use super::gguf;

pub(super) const PROJECTOR: &str = "mmproj.gguf";
pub(super) const TABLE: &str = "per_layer_token_embd.weight";
pub(super) const PROFILE: &str = "hf2q.qwen4.profile";
pub(super) type Fields = Vec<(String, M)>;

impl Tensor {
    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<usize>() * 2
    }
}

#[derive(Clone, Copy)]
pub(super) struct Destination<'a> {
    pub mapping: &'a Mapping,
    pub index: usize,
    pub codec: GgmlType,
}

impl<'a> Destination<'a> {
    pub fn tensor(self) -> &'a Tensor {
        &self.mapping.outputs()[self.index]
    }

    pub fn bytes(self) -> usize {
        self.codec.row_size(self.tensor().shape.iter().product())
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
                destination.codec,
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
                bytes + (dest.bytes() as u64).next_multiple_of(ALIGNMENT)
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

fn fields(catalog: &Catalog, generation: &str, producer: &str, vision: bool) -> Fields {
    let mut fields = gguf::metadata(catalog, vision);
    let profile = catalog.profile;
    let file_type = if vision {
        GgufFtype::BF16
    } else {
        profile.file_type()
    };
    fields.extend([
        (PROFILE, M::String(catalog.profile.name().into())),
        (KEY_PRODUCER_VERSION, M::String(producer.into())),
        (
            KEY_PAIR_SCHEMA_VERSION,
            M::String(PAIR_METADATA_SCHEMA_VERSION.into()),
        ),
        (KEY_PAIR_GENERATION, M::String(generation.into())),
        ("general.file_type", M::U32(file_type as u32)),
    ]);
    if vision {
        fields.extend([
            ("hf2q.qwen4.temporal_patch_size", M::U32(2)),
            (
                "hf2q.qwen4.activation",
                M::String("gelu_pytorch_tanh".into()),
            ),
            ("hf2q.qwen4.projector_precision", M::String("BF16".into())),
        ]);
    } else {
        fields.extend([
            ("tokenizer.ggml.model", M::String("qwen4".into())),
            ("tokenizer.ggml.add_bos_token", M::Bool(false)),
            (
                "tokenizer.qwen4.eos_token_ids",
                M::ArrayI32(EOS.map(|n| n as i32).into()),
            ),
            (
                "hf2q.qwen4.body_precision",
                M::String(profile.precision().into()),
            ),
            (
                "hf2q.qwen4.table_precision",
                M::String(if profile.packed() { "Q8_0" } else { "BF16" }.into()),
            ),
            ("hf2q.qwen4.mtp_precision", M::String("BF16".into())),
        ]);
        if profile.packed() {
            fields.extend([
                ("general.quantization_version", M::U32(2)),
                (
                    "hf2q.qwen4.quant_policy",
                    M::String("target_experts_ple_q8_0_v1".into()),
                ),
                ("hf2q.qwen4.imatrix", M::Bool(false)),
                ("hf2q.qwen4.protected_precision", M::String("BF16".into())),
            ]);
        }
    }
    fields
        .into_iter()
        .map(|(key, value)| (key.into(), value))
        .collect()
}

fn outputs(mappings: &[Mapping], profile: Profile) -> impl Iterator<Item = Destination<'_>> {
    mappings.iter().flat_map(move |mapping| {
        mapping
            .outputs()
            .iter()
            .enumerate()
            .map(move |(index, tensor)| Destination {
                mapping,
                index,
                codec: profile.storage(tensor),
            })
    })
}

impl<'a> Layout<'a> {
    pub fn new(
        catalog: &'a Catalog,
        generation: &str,
        producer: &str,
        tokenizer: Vec<(&'static str, String)>,
        projector: Option<&str>,
    ) -> Result<Self> {
        let vision = projector.map(|_| Member {
            name: PROJECTOR.into(),
            fields: fields(catalog, generation, producer, true),
            outputs: outputs(&catalog.vision, Profile::B1).collect(),
        });
        let mut metadata = fields(catalog, generation, producer, false);
        if let Some(digest) = projector {
            metadata.push((KEY_MMPROJ_SHA256.into(), M::String(digest.into())));
        }
        metadata.extend(
            tokenizer
                .into_iter()
                .map(|(key, value)| (key.into(), M::String(value))),
        );
        // Keep the PLE table alone in the final member. The fixed B1/B2
        // catalogs need < 128 KiB of tensor headers. Reserve 1 MiB here and
        // check the actual serialized length before any file creation.
        let mut groups = vec![Vec::new()];
        let mut current = Vec::new();
        let mut bytes = 0;
        let mut table = None;
        let mut count = 0;
        for dest in outputs(&catalog.text, catalog.profile) {
            count += 1;
            let tensor = dest.tensor();
            if tensor.name == TABLE {
                ensure!(table.replace(dest).is_none(), "duplicate PLE table");
                continue;
            }
            let width = *tensor.shape.last().context("missing Qwen4 row dimension")?;
            ensure!(
                width % dest.codec.block_size() == 0,
                "partial Qwen4 block in {}",
                tensor.name
            );
            let size = (dest.bytes() as u64).next_multiple_of(ALIGNMENT);
            if bytes + size > MAX_NON_ENGRAM_BYTES - (1 << 20) {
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

    pub fn bind(&mut self, key: &str, value: &str) -> Result<()> {
        let (_, field) = self.text[0]
            .fields
            .iter_mut()
            .find(|(k, _)| k == key)
            .with_context(|| format!("missing Qwen4 binding {key}"))?;
        ensure!(
            matches!(field, M::String(s) if s.len() == value.len()),
            "binding width mismatch for {key}"
        );
        *field = M::String(value.into());
        Ok(())
    }
}
