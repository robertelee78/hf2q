//! Bind authenticated calibration to the actual output plan, including tables.
use super::*;
use crate::quantize::imatrix::third_party::{
    validate_targets, ImatrixBindingReceipt, ImatrixInputReceipt, ImatrixTarget,
};

pub(crate) struct ImatrixRowSegment {
    pub source_tensor: String,
    pub target_tensor: String,
    pub first_row: usize,
    pub rows: usize,
}

pub(super) struct BoundImatrixSegment {
    pub(super) tensor_idx: usize,
    first_element: usize,
    end_element: usize,
    weights: Vec<f32>,
}

impl ConvertOrchestrator {
    pub(crate) fn bind_verified_imatrix(
        &mut self,
        segments: &[ImatrixRowSegment],
        receipt: &mut ImatrixInputReceipt,
    ) -> Result<(), OrchestratorError> {
        let data = self.imatrix.as_ref().ok_or_else(|| {
            OrchestratorError::StreamProtocol("verified imatrix is not attached".into())
        })?;
        let mut targets: Vec<_> = self
            .planned
            .iter()
            .map(|p| ImatrixTarget {
                name: p.name.clone(),
                n_per_row: p.n_per_row,
                n_mat: p.dims_gguf.get(2).copied().unwrap_or(1) as usize,
            })
            .collect();
        for segment in segments {
            let p = self
                .planned
                .iter()
                .find(|p| p.name == segment.target_tensor)
                .ok_or_else(|| {
                    OrchestratorError::StreamProtocol(
                        "imatrix segment target is absent from output plan".into(),
                    )
                })?;
            if segment.rows == 0
                || p.dims_gguf.len() != 2
                || segment
                    .first_row
                    .checked_add(segment.rows)
                    .is_none_or(|end| end > p.dims_gguf[1] as usize)
            {
                return Err(OrchestratorError::StreamProtocol(
                    "imatrix table span differs from output plan".into(),
                ));
            }
            targets.push(ImatrixTarget {
                name: segment.source_tensor.clone(),
                n_per_row: p.n_per_row,
                n_mat: 1,
            });
        }
        validate_targets(data, &targets)?;
        if self
            .deepseek41_profile
            .is_some_and(Deepseek41Profile::requires_imatrix)
        {
            for p in &self.planned {
                if p.name.ends_with("_exps.weight") && data.loaded.registry.get(&p.name).is_none() {
                    return Err(crate::quantize::imatrix::ImatrixError::Parse {
                        detail: format!("missing expert calibration for {}", p.name),
                    }
                    .into());
                }
            }
        }
        if let Some(s) = segments.iter().find(|s| {
            data.loaded.registry.get(&s.target_tensor).is_some()
                && data.loaded.registry.get(&s.source_tensor).is_some()
        }) {
            return Err(crate::quantize::imatrix::ImatrixError::Parse {
                detail: format!(
                    "the imatrix has weights for {} and also for its part {}",
                    s.target_tensor, s.source_tensor
                ),
            }
            .into());
        }
        receipt.bindings.clear();
        for (name, acc) in data.loaded.registry.iter() {
            let (tensor_idx, first_row, rows, member) =
                if let Some(segment) = segments.iter().find(|s| s.source_tensor == name) {
                    let idx = self
                        .planned
                        .iter()
                        .position(|p| p.name == segment.target_tensor)
                        .expect("segment target checked");
                    (idx, segment.first_row, segment.rows, true)
                } else {
                    let idx = self
                        .planned
                        .iter()
                        .position(|p| p.name == name)
                        .expect("all imported names validated");
                    (
                        idx,
                        0,
                        self.planned[idx].expected_numel / self.planned[idx].n_per_row,
                        false,
                    )
                };
            let p = &self.planned[tensor_idx];
            let applied = p.ggml_type.consumes_importance();
            // The Engram writer reads its weights from these spans only, so
            // weights for the whole table become one span as well.
            let table = segments.iter().any(|s| s.target_tensor == p.name);
            if table && applied {
                // These are separate dense inputs. Retain C6's dense raw-sum
                // semantics; neither average members nor normalize as experts.
                self.imatrix_segments.push(BoundImatrixSegment {
                    tensor_idx,
                    first_element: first_row * p.n_per_row,
                    end_element: (first_row + rows) * p.n_per_row,
                    weights: acc.values.clone(),
                });
            }
            receipt.bindings.push(ImatrixBindingReceipt {
                source_tensor: name.into(),
                target_tensor: p.name.clone(),
                start_row: first_row,
                rows,
                n_per_row: acc.n_per_row,
                n_mat: acc.n_mat,
                counts: acc.counts.clone(),
                codec: p.ggml_type.name().into(),
                disposition: if applied {
                    if member {
                        "applied_independent_dense_member_sums"
                    } else {
                        "applied_tensor"
                    }
                } else {
                    "not_applied_codec_does_not_consume_importance"
                }
                .into(),
            });
        }
        self.imatrix_segments
            .sort_by_key(|s| (s.tensor_idx, s.first_element));
        for pair in self.imatrix_segments.windows(2) {
            if pair[0].tensor_idx == pair[1].tensor_idx
                && pair[0].end_element > pair[1].first_element
            {
                return Err(OrchestratorError::StreamProtocol(
                    "overlapping calibrated table spans".into(),
                ));
            }
        }
        if receipt.interim {
            self.add_metadata("hf2q.quantization.interim".into(), MetaValue::Bool(true));
        }
        for (key, value) in [
            (
                "hf2q.imatrix.sha256",
                MetaValue::String(receipt.sha256.clone()),
            ),
            (
                "hf2q.imatrix.origin_url",
                MetaValue::String(receipt.origin_url.clone()),
            ),
            (
                "hf2q.imatrix.datasets",
                MetaValue::ArrayString(receipt.datasets.clone()),
            ),
            (
                "hf2q.imatrix.reference_lock_sha256",
                MetaValue::String(receipt.reference_lock_sha256.clone()),
            ),
            (
                "hf2q.imatrix.bindings",
                MetaValue::String(
                    serde_json::to_string(&receipt.bindings)
                        .map_err(|e| OrchestratorError::StreamProtocol(e.to_string()))?,
                ),
            ),
        ] {
            // A foreign file has no origin or lock of ours.
            if !matches!(&value, MetaValue::String(text) if text.is_empty()) {
                self.add_metadata(key.into(), value);
            }
        }
        Ok(())
    }
}

impl<W: Write + Seek> StreamingWriter<W> {
    pub(super) fn encode_imatrix_chunk(
        &self,
        tensor_idx: usize,
        values: &[f32],
        element_offset: usize,
        ordinary_weights: Option<&[f32]>,
    ) -> Result<(Vec<u8>, Option<Vec<f32>>), OrchestratorError> {
        let p = &self.planned[tensor_idx];
        if !self
            .imatrix_segments
            .iter()
            .any(|s| s.tensor_idx == tensor_idx)
        {
            return encode_planned_tensor_payload(p, values, element_offset, ordinary_weights);
        }
        if !p.f32_intermediate {
            return Err(OrchestratorError::StreamProtocol(
                "calibrated table members require the V4.1 F32 stream".into(),
            ));
        }
        let end = element_offset
            .checked_add(values.len())
            .ok_or_else(|| OrchestratorError::StreamProtocol("calibrated chunk overflow".into()))?;
        let segment_at = |position| {
            self.imatrix_segments.iter().find(|s| {
                s.tensor_idx == tensor_idx
                    && s.first_element <= position
                    && position < s.end_element
            })
        };
        if let Some(segment) = segment_at(element_offset) {
            if end <= segment.end_element {
                return encode_planned_tensor_payload(
                    p,
                    values,
                    element_offset,
                    Some(&segment.weights),
                );
            }
        }
        let mut output =
            Vec::with_capacity(p.ggml_type.row_size(p.n_per_row) * (values.len() / p.n_per_row));
        let mut position = element_offset;
        while position < end {
            // A table without weights of its own is encoded without any.
            let segment = segment_at(position);
            let until = segment.map_or_else(
                || {
                    let next = self.imatrix_segments.iter().find(|s| {
                        s.tensor_idx == tensor_idx && s.first_element > position
                    });
                    next.map_or(end, |s| s.first_element)
                },
                |s| s.end_element,
            );
            let count = until.min(end) - position;
            let offset = position - element_offset;
            let (payload, roundtrip) = encode_planned_tensor_payload(
                p,
                &values[offset..offset + count],
                position,
                segment.map(|s| s.weights.as_slice()),
            )?;
            debug_assert!(roundtrip.is_none());
            output.extend_from_slice(&payload);
            position += count;
        }
        Ok((output, None))
    }
}
