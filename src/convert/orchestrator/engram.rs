//! Bounded original-source Engram conversion at the existing writer seam.
use super::*;
use crate::convert::source_dtype::{fp8, mxfp4};
use crate::convert::source_reader::{RawSourceTensorEvidence, RawSourceTensorView, SourceError};

const CHUNK_VALUES: usize = 4096 * 32;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct EngramTableEvidence {
    pub(crate) source_tensor_name: String,
    pub(crate) logical_shape: Vec<usize>,
    pub(crate) row_offset: usize,
    pub(crate) encoding: String,
    pub(crate) wire_type: u32,
    pub(crate) source_payload: RawSourceTensorEvidence,
    pub(crate) source_scales: Option<RawSourceTensorEvidence>,
    pub(crate) output_payload_bytes: usize,
    pub(crate) output_payload_sha256: String,
}

impl<W: Write + Seek> StreamingWriter<W> {
    pub(crate) fn records_engram(&self, tensor_idx: usize) -> bool {
        matches!(
            self.planned[tensor_idx].ggml_type,
            GgmlType::MXFP8 | GgmlType::Q8_0 | GgmlType::Q6_K | GgmlType::Q5_K
        )
    }

    pub(crate) fn begin_engram_chunks(
        &mut self,
        tensor_idx: usize,
    ) -> Result<(), OrchestratorError> {
        self.validate_next_tensor(tensor_idx, "begin_engram_chunks")?;
        if self.completed_tensor_evidence.is_some() {
            return Err(OrchestratorError::StreamProtocol(
                "Engram source-byte lineage cannot enter dense-Qwen evidence".into(),
            ));
        }
        self.begin_chunks(
            tensor_idx,
            self.planned[tensor_idx].ggml_type == GgmlType::MXFP8,
        )
    }

    /// One configured layer table, with fixed-size reads. MXFP8 only interleaves
    /// original bytes. Reduced encodings use the existing F32/ggml encoder path.
    pub(crate) fn stream_engram_table(
        &mut self,
        tensor_idx: usize,
        source_name: &str,
        source: RawSourceTensorView<'_>,
    ) -> Result<EngramTableEvidence, OrchestratorError> {
        self.validate_next_tensor(tensor_idx, "stream_engram_table")?;
        let invalid =
            |detail: &str| SourceError::InvalidDeepseek41(format!("{source_name}: {detail}"));
        let active = self.active_chunks.as_ref().ok_or_else(|| {
            OrchestratorError::StreamProtocol("Engram tensor was not begun".into())
        })?;
        let planned = &self.planned[tensor_idx];
        let width = planned.n_per_row;
        if active.tensor_idx != tensor_idx
            || planned.name != "per_layer_token_embd.weight"
            || planned.dims_gguf.len() != 2
            || source.logical_shape.len() != 2
            || source.logical_shape[0] == 0
            || source.logical_shape[1] != width
            || width == 0
            || width > CHUNK_VALUES
            || width % 32 != 0
            || !self.records_engram(tensor_idx)
        {
            return Err(invalid("Engram geometry/stream lane differs from plan").into());
        }
        let elements = source.logical_shape[0]
            .checked_mul(width)
            .ok_or_else(|| invalid("Engram source size overflow"))?;
        if elements > planned.expected_numel - active.total_elements {
            return Err(invalid("Engram source exceeds planned rows").into());
        }
        let raw = planned.ggml_type == GgmlType::MXFP8;
        let bytes_per_value = match source.source_dtype {
            SourceDtype::Fp8E4M3 => 1,
            SourceDtype::F32 if !raw => 4,
            SourceDtype::F16 | SourceDtype::BF16 if !raw => 2,
            _ => return Err(invalid("encoding does not admit this Engram source dtype").into()),
        };
        if source.bytes.len()
            != elements
                .checked_mul(bytes_per_value)
                .ok_or_else(|| invalid("Engram source byte size overflow"))?
        {
            return Err(invalid("Engram source payload length mismatch").into());
        }
        if source.source_dtype == SourceDtype::Fp8E4M3 {
            let scales = source
                .scales
                .ok_or_else(|| invalid("missing Engram E8M0 scales"))?;
            if source.scale_block != Some((1, 32))
                || scales.shape != [source.logical_shape[0], width / 32]
                || scales.bytes.len() != elements / 32
            {
                return Err(invalid("expected one E8M0 scale per 32 values per row").into());
            }
        } else if source.scales.is_some() {
            return Err(invalid("unexpected scales on floating Engram table").into());
        }
        let row_offset = active.total_elements / width;
        let ty = planned.ggml_type;
        let encoding = if raw { "mxfp8_e4m3_e8m0_32" } else { ty.name() }.to_owned();
        let chunk_elements = (CHUNK_VALUES / width) * width;
        let capacity = chunk_elements.min(elements);
        let mut codes = vec![0u8; capacity * bytes_per_value];
        let mut scales = vec![
            0u8;
            if source.scales.is_some() {
                capacity / 32
            } else {
                0
            }
        ];
        let mut values = Vec::with_capacity(if raw { 0 } else { capacity });
        let mut interleaved = vec![0u8; if raw { capacity / 32 * 33 } else { 0 }];
        let mut source_hash = Sha256::new();
        let mut scale_hash = Sha256::new();
        let mut output_hash = Sha256::new();
        let mut output_bytes = 0;
        for first in (0..elements).step_by(chunk_elements) {
            let count = capacity.min(elements - first);
            let input = &mut codes[..count * bytes_per_value];
            source.bytes.read_into(first * bytes_per_value, input)?;
            source_hash.update(&*input);
            let scale = &mut scales[..if source.scales.is_some() {
                count / 32
            } else {
                0
            }];
            if let Some(original) = source.scales {
                original.bytes.read_into(first / 32, scale)?;
                if scale.contains(&255) {
                    return Err(invalid("reserved/nonfinite E8M0 scale 255").into());
                }
                if input.iter().any(|code| code & 0x7f == 0x7f) {
                    return Err(invalid("nonfinite E4M3 Engram code").into());
                }
                scale_hash.update(&*scale);
            }
            let payload = if raw {
                let out = &mut interleaved[..count / 32 * 33];
                for ((block, &exponent), target) in input
                    .chunks_exact(32)
                    .zip(scale.iter())
                    .zip(out.chunks_exact_mut(33))
                {
                    target[0] = exponent;
                    target[1..].copy_from_slice(block);
                }
                &*out
            } else {
                values.clear();
                for (index, bytes) in input.chunks_exact(bytes_per_value).enumerate() {
                    let value = match source.source_dtype {
                        SourceDtype::Fp8E4M3 => {
                            fp8::decode_e4m3fn(bytes[0]) * mxfp4::decode_e8m0(scale[index / 32])
                        }
                        SourceDtype::F32 => {
                            f32::from_le_bytes(bytes.try_into().expect("F32 width"))
                        }
                        SourceDtype::F16 => {
                            f16::from_le_bytes(bytes.try_into().expect("F16 width")).to_f32()
                        }
                        SourceDtype::BF16 => {
                            bf16::from_le_bytes(bytes.try_into().expect("BF16 width")).to_f32()
                        }
                        _ => unreachable!("source dtype validated"),
                    };
                    if !value.is_finite() {
                        return Err(
                            invalid("Engram value is not representable as finite F32").into()
                        );
                    }
                    values.push(value);
                }
                let planned = &self.planned[tensor_idx];
                // Release the preceding payload before encoding the next chunk.
                drop(std::mem::take(&mut interleaved));
                let (encoded, roundtrip) = encode_planned_tensor_payload(
                    planned,
                    &values,
                    first + row_offset * width,
                    None,
                )?;
                debug_assert!(roundtrip.is_none());
                interleaved = encoded;
                &interleaved
            };
            self.writer
                .write_tensor_payload_chunk(tensor_idx, payload)?;
            output_hash.update(payload);
            output_bytes += payload.len();
            let active = self
                .active_chunks
                .as_mut()
                .expect("Engram stream validated");
            active.total_elements += count;
            active.payload_bytes += payload.len();
            active.chunk_count += 1;
            active.max_chunk_elements = active.max_chunk_elements.max(count);
            active.max_input_f32_bytes = active.max_input_f32_bytes.max(values.len() * 4);
            active.max_quantized_payload_bytes =
                active.max_quantized_payload_bytes.max(payload.len());
            active.max_working_vec_bytes = active
                .max_working_vec_bytes
                .max(codes.len() + scales.len() + values.capacity() * 4 + interleaved.len());
        }
        Ok(EngramTableEvidence {
            source_tensor_name: source_name.into(),
            logical_shape: source.logical_shape.to_vec(),
            row_offset,
            encoding,
            wire_type: ty as u32,
            source_payload: source.bytes.evidence(hex::encode(source_hash.finalize())),
            source_scales: source
                .scales
                .map(|scale| scale.bytes.evidence(hex::encode(scale_hash.finalize()))),
            output_payload_bytes: output_bytes,
            output_payload_sha256: hex::encode(output_hash.finalize()),
        })
    }
}
