//! One source-to-writer stream for ordinary and split containers.
use std::io::{Seek, Write};

use super::*;
use crate::convert::orchestrator::{EngramTableEvidence, RawMxfp4ExpertEvidence, StreamingWriter};

pub(super) struct StreamedTensors {
    pub peak_chunk_bound: PeakChunkBoundReceipt,
    pub materialized_evidence: Vec<MaterializedDirectTensorRecord>,
    pub raw_mxfp4_evidence: Vec<RawMxfp4ExpertEvidence>,
    pub engram_evidence: Vec<EngramTableEvidence>,
}

pub(super) fn stream_plan<W: Write + Seek>(
    sw: &mut StreamingWriter<W>,
    src: &HfModelSource,
    plan: &ConvertPlan,
    synthesized: &[HfTensor],
    evidence_source: Option<&VerifiedEvidenceSource>,
    evidence_request: Option<&StoredEvidenceRequest>,
) -> Result<StreamedTensors, ConvertError> {
    let mut peak_chunk_bound = PeakChunkBoundReceipt::default();

    // 5c. Stream every tensor's data in plan order. A fused MoE tensor
    // is emitted one expert at a time: decode → F16 roundtrip → quantize
    // → exact payload chunk. The expert Vec drops before the next source
    // tensor is opened, so 256-expert models never allocate the 3-D F32
    // stack.
    let mut materialized_evidence = Vec::new();
    let mut raw_mxfp4_evidence = Vec::new();
    let mut engram_evidence = Vec::new();
    for (idx, step) in plan.steps.iter().enumerate() {
        if let (Some(source), Some(request)) = (evidence_source.as_ref(), evidence_request.as_ref())
        {
            let materialized = step.materialize_with_evidence(idx, source, &request.context)?;
            let MaterializedDirectTensorEvidence { data, record } = materialized;
            let stats = sw.stream_tensor(idx, &data)?;
            peak_chunk_bound.observe(stats);
            drop(data);
            materialized_evidence.push(record);
            continue;
        }
        match step {
            PlanStep::Concatenated {
                member_hf_names, ..
            } => {
                if sw.records_engram(idx) {
                    sw.begin_engram_chunks(idx)?;
                    for name in member_hf_names {
                        engram_evidence.push(sw.stream_engram_table(
                            idx,
                            name,
                            src.raw_source_tensor(name)?,
                        )?);
                    }
                    peak_chunk_bound.observe(sw.finish_tensor_chunks(idx)?);
                    continue;
                }
                sw.begin_tensor_chunks(idx)?;
                for name in member_hf_names {
                    let raw = src.raw_source_tensor(name)?;
                    let rows = raw.logical_shape[0];
                    let width = raw.logical_shape[1];
                    // Bound F32 source materialization independently of the
                    // number of Engram layers and table rows.
                    let rows_per_chunk = (4 * 1024 * 1024 / (width * 4)).max(1);
                    for start in (0..rows).step_by(rows_per_chunk) {
                        let data = src.materialize_tensor_rows(
                            name,
                            start..rows.min(start + rows_per_chunk),
                        )?;
                        sw.stream_tensor_chunk(idx, &data)?;
                    }
                }
                peak_chunk_bound.observe(sw.finish_tensor_chunks(idx)?);
            }
            PlanStep::Fused {
                gguf_name,
                member_hf_names,
                per_expert_py_shape,
                ..
            } => {
                if sw.uses_raw_mxfp4(idx) {
                    sw.begin_mxfp4_chunks(idx)?;
                    for name in member_hf_names {
                        let raw = src.raw_source_tensor(name)?;
                        if raw.logical_shape != per_expert_py_shape {
                            return Err(ConvertError::Source(SourceError::Safetensors(format!(
                                "{name}: raw expert shape differs from conversion plan"
                            ))));
                        }
                        raw_mxfp4_evidence.push(sw.stream_mxfp4_expert(idx, name, raw)?);
                    }
                    peak_chunk_bound.observe(sw.finish_tensor_chunks(idx)?);
                    continue;
                }
                let per_expert_elems = per_expert_py_shape.iter().try_fold(
                    1usize,
                    |n, &d| n.checked_mul(d),
                ).ok_or_else(|| {
                    ConvertError::Source(SourceError::Safetensors(format!(
                        "fused expert tensor `{gguf_name}` shape product overflow: {per_expert_py_shape:?}"
                    )))
                })?;
                sw.begin_tensor_chunks(idx)?;
                for name in member_hf_names {
                    let ht = src.materialize_tensor(name)?;
                    if ht.shape != *per_expert_py_shape || ht.data.len() != per_expert_elems {
                        return Err(ConvertError::Source(SourceError::Safetensors(format!(
                            "fused expert slice `{name}`: shape {:?} / data len {} != expected {:?} / {}",
                            ht.shape,
                            ht.data.len(),
                            per_expert_py_shape,
                            per_expert_elems
                        ))));
                    }
                    sw.stream_tensor_chunk(idx, &ht.data)?;
                }
                let stats = sw.finish_tensor_chunks(idx)?;
                peak_chunk_bound.observe(stats);
                debug_assert_eq!(stats.chunk_count, member_hf_names.len());
                debug_assert_eq!(stats.max_chunk_elements, per_expert_elems);
                tracing::debug!(
                    target: "convert",
                    tensor = gguf_name,
                    experts = stats.chunk_count,
                    max_live_f32_elements = stats.max_chunk_elements,
                    "streamed fused expert tensor with bounded input chunks"
                );
            }
            _ => {
                let data: Vec<f32> = step.materialize(&src, &synthesized)?;
                let stats = sw.stream_tensor(idx, &data)?;
                peak_chunk_bound.observe(stats);
            }
        }
    }
    Ok(StreamedTensors {
        peak_chunk_bound,
        materialized_evidence,
        raw_mxfp4_evidence,
        engram_evidence,
    })
}
