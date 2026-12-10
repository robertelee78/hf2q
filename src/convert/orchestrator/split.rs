//! Metadata-only split preparation and the private single/split storage adapter.
use super::*;
pub use crate::backends::gguf::split_writer::SplitMemberPlan;
use crate::backends::gguf::split_writer::{split_metadata, SplitGgufWriter, MAX_NON_ENGRAM_BYTES};
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SplitPlanError {
    InvalidStem,
    InvalidLimit {
        requested: u64,
    },
    SizeOverflow,
    InvalidTensor {
        name: String,
    },
    InvalidMetadata {
        key: String,
    },
    MetadataTooLarge {
        bytes: u64,
        limit: u64,
    },
    TensorTooLarge {
        name: String,
        bytes: u64,
        limit: u64,
    },
    TooManyMembers,
    TooManyTensors,
}
impl std::fmt::Display for SplitPlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidStem => write!(f, "split stem must be a bounded ASCII filename stem"),
            Self::InvalidLimit { requested } => write!(
                f,
                "split cap {requested} must be in 1..={MAX_NON_ENGRAM_BYTES}"
            ),
            Self::SizeOverflow => write!(f, "split GGUF size arithmetic overflow"),
            Self::InvalidTensor { name } => {
                write!(f, "invalid split tensor shape or duplicate name `{name}`")
            }
            Self::InvalidMetadata { key } => {
                write!(f, "conflicting or unsupported split metadata `{key}`")
            }
            Self::MetadataTooLarge { bytes, limit } => write!(
                f,
                "metadata-only member needs {bytes} bytes, exceeding cap {limit}"
            ),
            Self::TensorTooLarge { name, bytes, limit } => write!(
                f,
                "whole tensor `{name}` needs a {bytes}-byte member, exceeding cap {limit}"
            ),
            Self::TooManyMembers => write!(f, "split GGUF exceeds 65535 members"),
            Self::TooManyTensors => write!(f, "split GGUF exceeds native 100000 tensor limit"),
        }
    }
}
impl std::error::Error for SplitPlanError {}
impl From<SplitPlanError> for OrchestratorError {
    fn from(error: SplitPlanError) -> Self {
        Self::SplitPlan(error)
    }
}

fn add(a: u64, b: u64) -> Result<u64, SplitPlanError> {
    a.checked_add(b).ok_or(SplitPlanError::SizeOverflow)
}
fn aligned(bytes: u64) -> Result<u64, SplitPlanError> {
    Ok(add(bytes, 31)? & !31)
}

/// Owns both the frozen post-policy catalog and its exact physical layout.
/// There is deliberately no constructor accepting an independently mutable plan.
pub struct PreparedSplitWrite {
    orchestrator: ConvertOrchestrator,
    members: Vec<SplitMemberPlan>,
    total_output_bytes: u64,
}
impl PreparedSplitWrite {
    pub fn members(&self) -> &[SplitMemberPlan] {
        &self.members
    }
    pub fn total_output_bytes(&self) -> u64 {
        self.total_output_bytes
    }
    pub fn begin_write(self, directory: &Path) -> Result<StreamingWriter<File>, OrchestratorError> {
        let ConvertOrchestrator {
            metadata,
            planned,
            imatrix,
            imatrix_segments,
            ..
        } = self.orchestrator;
        let writer = SplitGgufWriter::new(directory, self.members, &metadata, planned.len())?;
        Ok(StreamingWriter {
            writer: Storage::Split(writer),
            planned,
            imatrix,
            imatrix_segments,
            next_idx: 0,
            active_chunks: None,
            // Single-container D2b evidence must never carry member-local offsets.
            completed_tensor_evidence: None,
            coverage_quantized: 0,
            coverage_with_imatrix: 0,
            coverage_missing: Vec::new(),
        })
    }
}

impl ConvertOrchestrator {
    /// Freeze policy decisions and greedily pack whole tensors. No filesystem or
    /// source payload is touched, including on every planning refusal.
    pub fn prepare_split_write(
        self,
        stem: &str,
        max_non_engram_bytes: u64,
    ) -> Result<PreparedSplitWrite, OrchestratorError> {
        if stem.is_empty()
            || stem.len() > 200
            || !stem
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
            || stem == "."
            || stem == ".."
        {
            return Err(SplitPlanError::InvalidStem.into());
        }
        if max_non_engram_bytes == 0 || max_non_engram_bytes > MAX_NON_ENGRAM_BYTES {
            return Err(SplitPlanError::InvalidLimit {
                requested: max_non_engram_bytes,
            }
            .into());
        }
        if self.planned.len() > 100_000 {
            return Err(SplitPlanError::TooManyTensors.into());
        }
        let mut keys = std::collections::HashSet::new();
        for (key, value) in &self.metadata {
            if !keys.insert(key.as_str())
                || key.starts_with("split.")
                || (key == "general.alignment" && value != &MetaValue::U32(32))
            {
                return Err(SplitPlanError::InvalidMetadata { key: key.clone() }.into());
            }
        }
        // Native type 43 interpretation is inherited from shard0, never repeated
        // on payload members. Validate that the sole authoritative marker agrees.
        if let Some(table) = self
            .planned
            .iter()
            .find(|tensor| tensor.name == "per_layer_token_embd.weight")
        {
            let expected = match table.ggml_type {
                GgmlType::MXFP8 => Some("mxfp8_e4m3_e8m0_32"),
                GgmlType::Q8_0 | GgmlType::Q6_K | GgmlType::Q5_K => Some(table.ggml_type.name()),
                _ => None,
            };
            let actual = self
                .metadata
                .iter()
                .find(|(key, _)| key == "deepseek41.engram.encoding")
                .map(|(_, value)| value);
            if actual
                != expected
                    .map(|value| MetaValue::String(value.into()))
                    .as_ref()
            {
                return Err(SplitPlanError::InvalidMetadata {
                    key: "deepseek41.engram.encoding".into(),
                }
                .into());
            }
        }
        let mut metadata_size = SizingSink::default();
        // Values have fixed wire widths; the final ordinals/count replace these
        // placeholders without changing any byte lengths.
        let split_keys = split_metadata(0, 1, self.planned.len() as u64);
        for (key, value) in &split_keys {
            crate::backends::gguf::types::write_metadata_kv(&mut metadata_size, key, value)
                .map_err(WriterError::from)?;
        }
        let payload_header = add(24, metadata_size.position)?;
        for (key, value) in &self.metadata {
            crate::backends::gguf::types::write_metadata_kv(&mut metadata_size, key, value)
                .map_err(WriterError::from)?;
        }
        let first_bytes = aligned(add(24, metadata_size.position)?)?;
        if first_bytes > max_non_engram_bytes {
            return Err(SplitPlanError::MetadataTooLarge {
                bytes: first_bytes,
                limit: max_non_engram_bytes,
            }
            .into());
        }
        let mut members = vec![SplitMemberPlan {
            name: String::new(),
            ordinal: 0,
            expected_bytes: first_bytes,
            tensor_indices: Vec::new(),
            is_engram: false,
        }];
        let mut names = std::collections::HashSet::new();
        let mut current: Option<(usize, u64, u64)> = None; // ordinal, unaligned header, aligned payload
        let mut engram = None;
        for (index, tensor) in self.planned.iter().enumerate() {
            if !names.insert(tensor.name.as_str())
                || tensor.dims_gguf.is_empty()
                || tensor.dims_gguf.len() > 4
                || tensor.dims_gguf.contains(&0)
            {
                return Err(SplitPlanError::InvalidTensor {
                    name: tensor.name.clone(),
                }
                .into());
            }
            let elements = tensor
                .dims_gguf
                .iter()
                .try_fold(1u64, |a, &b| a.checked_mul(b))
                .ok_or(SplitPlanError::SizeOverflow)?;
            let row = tensor.dims_gguf[0];
            let block = tensor.ggml_type.block_size() as u64;
            if row % block != 0 || elements != tensor.expected_numel as u64 {
                return Err(SplitPlanError::InvalidTensor {
                    name: tensor.name.clone(),
                }
                .into());
            }
            let bytes = (elements / block)
                .checked_mul(tensor.ggml_type.type_size() as u64)
                .ok_or(SplitPlanError::SizeOverflow)?;
            // The underlying writer uses usize extents as well as u64 offsets.
            usize::try_from(bytes).map_err(|_| SplitPlanError::SizeOverflow)?;
            let mut info = GgufWriter::new(SizingSink::default());
            info.reserve_tensor_info(&tensor.name, &tensor.dims_gguf, tensor.ggml_type)?;
            let info_bytes = info.into_inner().position;
            let payload = aligned(bytes)?;
            let alone = add(aligned(add(payload_header, info_bytes)?)?, payload)?;
            if tensor.name == "per_layer_token_embd.weight" {
                engram = Some((index, alone));
                continue;
            }
            if alone > max_non_engram_bytes {
                return Err(SplitPlanError::TensorTooLarge {
                    name: tensor.name.clone(),
                    bytes: alone,
                    limit: max_non_engram_bytes,
                }
                .into());
            }
            let candidate = current
                .map(|(_, header, data)| -> Result<_, SplitPlanError> {
                    let header = add(header, info_bytes)?;
                    let data = add(data, payload)?;
                    Ok((header, data, add(aligned(header)?, data)?))
                })
                .transpose()?;
            match (current, candidate) {
                (Some((ordinal, _, _)), Some((header, data, total)))
                    if total <= max_non_engram_bytes =>
                {
                    members[ordinal].tensor_indices.push(index);
                    members[ordinal].expected_bytes = total;
                    current = Some((ordinal, header, data));
                }
                _ => {
                    let ordinal = members.len();
                    members.push(SplitMemberPlan {
                        name: String::new(),
                        ordinal,
                        expected_bytes: alone,
                        tensor_indices: vec![index],
                        is_engram: false,
                    });
                    current = Some((ordinal, add(payload_header, info_bytes)?, payload));
                }
            }
        }
        if let Some((index, bytes)) = engram {
            members.push(SplitMemberPlan {
                name: String::new(),
                ordinal: members.len(),
                expected_bytes: bytes,
                tensor_indices: vec![index],
                is_engram: true,
            });
        }
        if members.len() > u16::MAX as usize {
            return Err(SplitPlanError::TooManyMembers.into());
        }
        let count = members.len();
        let mut total_output_bytes = 0;
        for member in &mut members {
            member.name = format!("{stem}-{:05}-of-{count:05}.gguf", member.ordinal + 1);
            total_output_bytes = add(total_output_bytes, member.expected_bytes)?;
        }
        Ok(PreparedSplitWrite {
            orchestrator: self,
            members,
            total_output_bytes,
        })
    }
}

pub(super) enum Storage<W: Write + Seek> {
    Single(GgufWriter<W>),
    Split(SplitGgufWriter),
}
impl<W: Write + Seek> Storage<W> {
    pub(super) fn begin_tensor_payload(
        &mut self,
        index: usize,
        planned: &[PlannedTensor],
    ) -> Result<(), WriterError> {
        match self {
            Self::Single(writer) => writer.begin_tensor_payload(index),
            Self::Split(writer) => writer.begin_tensor_payload(index, |index| {
                let tensor = &planned[index];
                (&tensor.name, &tensor.dims_gguf, tensor.ggml_type)
            }),
        }
    }
    pub(super) fn write_tensor_payload_chunk(
        &mut self,
        index: usize,
        bytes: &[u8],
    ) -> Result<(), WriterError> {
        match self {
            Self::Single(writer) => writer.write_tensor_payload_chunk(index, bytes),
            Self::Split(writer) => writer.write_tensor_payload_chunk(index, bytes),
        }
    }
    pub(super) fn finish_tensor_payload(&mut self, index: usize) -> Result<(), WriterError> {
        match self {
            Self::Single(writer) => writer.finish_tensor_payload(index),
            Self::Split(writer) => writer.finish_tensor_payload(index),
        }
    }
    pub(super) fn tensor_payload_offset(&self, index: usize) -> Option<u64> {
        match self {
            Self::Single(writer) => writer.tensor_payload_offset(index),
            Self::Split(writer) => writer.tensor_payload_offset(index),
        }
    }
    pub(super) fn finalize(&mut self) -> Result<(), WriterError> {
        match self {
            Self::Single(writer) => writer.finalize(),
            Self::Split(writer) => writer.finalize(),
        }
    }
}

#[cfg(test)]
mod tests;
