//! Original-source MXFP4 conversion at the production writer seam.
use super::*;
use crate::convert::source_dtype::mxfp4::{self, Mxfp4Error};
use crate::convert::source_reader::{RawSourceTensorEvidence, RawSourceTensorView, SourceError};

/// Fixed read/repack bound, independent of tensor, row and expert counts.
pub(crate) const BLOCKS_PER_CHUNK: usize = 4096;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub(crate) struct RawMxfp4ExpertEvidence {
    pub(crate) tensor_name: String,
    pub(crate) source_tensor_name: String,
    pub(crate) logical_shape: Vec<usize>,
    pub(crate) expert_index: usize,
    pub(crate) element_offset: usize,
    pub(crate) wire_type: u32,
    pub(crate) source_payload: RawSourceTensorEvidence,
    pub(crate) source_scales: RawSourceTensorEvidence,
    pub(crate) output_payload_bytes: usize,
    pub(crate) output_payload_sha256: String,
}

impl<W: Write + Seek> StreamingWriter<W> {
    pub(crate) fn begin_mxfp4_chunks(
        &mut self,
        tensor_idx: usize,
    ) -> Result<(), OrchestratorError> {
        self.begin_chunks(tensor_idx, true)
    }

    /// Consume exactly one original expert. Source byte hashes cover the
    /// original packed payload and original E8M0 sidecar independently.
    pub(crate) fn stream_mxfp4_expert(
        &mut self,
        tensor_idx: usize,
        source_name: &str,
        source: RawSourceTensorView<'_>,
    ) -> Result<RawMxfp4ExpertEvidence, OrchestratorError> {
        let fail = |error| SourceError::Mxfp4Source {
            tensor: source_name.into(),
            error,
        };
        let active = self.active_chunks.as_ref().ok_or_else(|| {
            OrchestratorError::StreamProtocol("raw MXFP4 tensor was not begun".into())
        })?;
        if active.tensor_idx != tensor_idx || !active.raw_mxfp4 {
            return Err(
                OrchestratorError::StreamProtocol("raw MXFP4 chunk lane mismatch".into()).into(),
            );
        }
        let planned = &self.planned[tensor_idx];
        let scales = source.scales.ok_or_else(|| {
            SourceError::InvalidDeepseek41(format!("{source_name}: missing original MXFP4 scales"))
        })?;
        let elements = mxfp4::validate_layout(
            source.logical_shape,
            source.bytes.len(),
            scales.shape,
            scales.bytes.len(),
        )
        .map_err(fail)?;
        if source.source_dtype != SourceDtype::Mxfp4E2M1
            || source.scale_block != Some((1, 32))
            || planned.dims_gguf.len() != 3
            || source.logical_shape != [planned.dims_gguf[1] as usize, planned.n_per_row]
            || active.total_elements % elements != 0
            || elements > planned.expected_numel - active.total_elements
        {
            return Err(OrchestratorError::StreamProtocol(format!(
                "{source_name}: original expert geometry/dtype does not match MXFP4 plan"
            ))
            .into());
        }
        let element_offset = active.total_elements;
        let expert_index = element_offset / elements;
        let tensor_name = planned.name.clone();
        let block_size = GgmlType::MXFP4.block_size();
        let block_bytes = GgmlType::MXFP4.type_size();
        let blocks = elements / block_size;
        let capacity = blocks.min(BLOCKS_PER_CHUNK);
        let mut packed = vec![0u8; capacity * (block_size / 2)];
        let mut exponents = vec![0u8; capacity];
        let mut payload = vec![0u8; capacity * block_bytes];
        let working_bytes = packed.len() + exponents.len() + payload.len();
        let mut packed_hash = Sha256::new();
        let mut scales_hash = Sha256::new();
        let mut output_hash = Sha256::new();
        for first in (0..blocks).step_by(capacity) {
            let count = capacity.min(blocks - first);
            let codes = &mut packed[..count * (block_size / 2)];
            let scale = &mut exponents[..count];
            let out = &mut payload[..count * block_bytes];
            source.bytes.read_into(first * (block_size / 2), codes)?;
            scales.bytes.read_into(first, scale)?;
            mxfp4::repack_blocks(codes, scale, out).map_err(|error| {
                fail(match error {
                    Mxfp4Error::NonFiniteScale { block_index } => Mxfp4Error::NonFiniteScale {
                        block_index: first + block_index,
                    },
                    other => other,
                })
            })?;
            self.writer
                .write_tensor_payload_chunk(tensor_idx, out)
                .map_err(OrchestratorError::from)?;
            packed_hash.update(codes);
            scales_hash.update(scale);
            output_hash.update(&*out);
            let active = self.active_chunks.as_mut().expect("raw lane validated");
            active.total_elements += count * block_size;
            active.payload_bytes += out.len();
            active.chunk_count += 1;
            active.max_chunk_elements = active.max_chunk_elements.max(count * block_size);
            active.max_quantized_payload_bytes = active.max_quantized_payload_bytes.max(out.len());
            active.max_working_vec_bytes = active.max_working_vec_bytes.max(working_bytes);
        }
        Ok(RawMxfp4ExpertEvidence {
            tensor_name,
            source_tensor_name: source_name.into(),
            logical_shape: source.logical_shape.to_vec(),
            expert_index,
            element_offset,
            wire_type: GgmlType::MXFP4 as u32,
            source_payload: source.bytes.evidence(hex::encode(packed_hash.finalize())),
            source_scales: scales.bytes.evidence(hex::encode(scales_hash.finalize())),
            output_payload_bytes: blocks * block_bytes,
            output_payload_sha256: hex::encode(output_hash.finalize()),
        })
    }
}
