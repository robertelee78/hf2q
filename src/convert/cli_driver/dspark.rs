//! Owned mtp.* → standalone lossless native drafter, inside C5 only.
use super::*;
use crate::convert::arch::deepseek41::dspark as arch;
use crate::convert::orchestrator::{PlanEntry, RawMxfp4ExpertEvidence};
use crate::convert::source_reader::{RawSourceBytes, RawSourceTensorEvidence};
use crate::quantize::ggml_quants::GgmlType;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::File;
use std::os::unix::fs::FileExt;

pub(super) const DRAFTER: &str = "dspark.gguf";
pub(super) const LINEAGE: &str = "dspark.source-receipt.json";
pub(super) const RAW_RECEIPT: &str = "dspark.gguf.tensor-conversion.json";
const CHUNK_ELEMENTS: usize = 64 * 1024;

fn invalid(detail: impl std::fmt::Display) -> ConvertError {
    ConvertError::Source(SourceError::InvalidDeepseek41(format!("DSpark: {detail}")))
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct DenseLineage {
    pub tensor_name: String,
    pub source_name: String,
    pub shape: Vec<usize>,
    pub wire_type: u32,
    pub source_payload: RawSourceTensorEvidence,
    pub source_scales: Option<RawSourceTensorEvidence>,
    pub source_dtype: String,
    pub source_scale_shape: Option<Vec<usize>>,
    pub source_scale_block: Option<(usize, usize)>,
    pub decoded_f32_sha256: String,
    pub stored_payload_sha256: String,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BiasDisposition {
    pub source_name: String,
    pub text_source_name: String,
    pub disposition: String,
    pub source_payload: RawSourceTensorEvidence,
    pub source_dtype: String,
    pub decoded_f32_sha256: String,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Lineage {
    pub schema_version: u32,
    pub scope: String,
    pub source_identity: serde_json::Value,
    pub profile: String,
    pub target_text_identity_sha256: String,
    pub drafter_sha256: String,
    pub drafter_bytes: u64,
    pub expert_receipt_sha256: String,
    pub tensors: Vec<DenseLineage>,
    pub text_only_biases: Vec<BiasDisposition>,
    pub peak_chunk_bound: PeakChunkBoundReceipt,
}

pub(super) struct DrafterPlan {
    pub config: crate::inference::models::deepseek4::dspark::DsparkConfig,
    tensors: Vec<arch::Tensor>,
    source_dtypes: Vec<SourceDtype>,
    metadata: Vec<(String, MetaValue)>,
}

impl DrafterPlan {
    pub(super) fn new(source: &HfModelSource, args: &ConvertArgs) -> Result<Self, ConvertError> {
        let config = arch::config(&source.config).map_err(invalid)?;
        let expected = config
            .experts
            .checked_mul(9)
            .and_then(|n| n.checked_add(72))
            .ok_or_else(|| invalid("source tensor count overflow"))?;
        if source.tensor_count() != expected {
            return Err(invalid("partial or extra mtp source tensor catalogue"));
        }
        let tensors = arch::tensors(&config);
        let metas: HashMap<_, _> = source
            .tensor_metas()
            .map(|m| (m.name.as_str(), m))
            .collect();
        let mut consumed = BTreeSet::new();
        let mut source_dtypes = Vec::with_capacity(tensors.len());
        for tensor in &tensors {
            let shape = if tensor.dtype == GgmlType::MXFP4 {
                &tensor.shape[1..]
            } else {
                &tensor.shape[..]
            };
            let mut first_dtype = None;
            for name in &tensor.sources {
                let meta = metas
                    .get(name.as_str())
                    .ok_or_else(|| invalid(format!("missing {name}")))?;
                if meta.shape != shape || !consumed.insert(name.as_str()) {
                    return Err(invalid(format!(
                        "{name}: duplicate source or shape differs from {shape:?}"
                    )));
                }
                if tensor.dtype == GgmlType::MXFP4 {
                    if meta.source_dtype != SourceDtype::Mxfp4E2M1 {
                        return Err(invalid(format!("{name}: original packed FP4 required")));
                    }
                } else if !matches!(
                    meta.source_dtype,
                    SourceDtype::F32 | SourceDtype::BF16 | SourceDtype::F16 | SourceDtype::Fp8E4M3
                ) {
                    return Err(invalid(format!("{name}: unsupported dense source")));
                }
                source.raw_source_tensor(name)?;
                if first_dtype
                    .replace(meta.source_dtype)
                    .is_some_and(|dtype| dtype != meta.source_dtype)
                {
                    return Err(invalid("expert source dtypes differ"));
                }
            }
            source_dtypes.push(first_dtype.ok_or_else(|| invalid("empty drafter tensor"))?);
        }
        for layer in 0..3 {
            let name = format!("mtp.{layer}.ffn.gate.bias_vl");
            let meta = metas
                .get(name.as_str())
                .ok_or_else(|| invalid(format!("missing {name}")))?;
            if meta.shape != [config.experts]
                || !matches!(meta.source_dtype, SourceDtype::F32 | SourceDtype::BF16)
            {
                return Err(invalid(format!("{name}: invalid text-only VL bias")));
            }
        }
        if let Some(name) = metas.keys().find(|name| {
            !consumed.contains(**name)
                && !(0..3).any(|layer| **name == format!("mtp.{layer}.ffn.gate.bias_vl"))
        }) {
            return Err(invalid(format!("unconsumed source key {name}")));
        }
        let mut metadata = arch::metadata(&config);
        for (key, value) in build_tokenizer_metadata(&args.hf_dir, ArchName::Deepseek41)? {
            if key != "tokenizer.ggml.mask_token_id" && key != "tokenizer.ggml.pre" {
                metadata.push((key, value));
            }
        }
        metadata.push((
            "tokenizer.ggml.pre".into(),
            MetaValue::String("joyai-llm".into()),
        ));
        if let Some(remote) = &args.remote_source {
            metadata.push((
                crate::core::provenance::KEY_SOURCE_SHA256.into(),
                MetaValue::String(remote.source_sha256().into()),
            ));
        }
        Ok(Self {
            config,
            tensors,
            source_dtypes,
            metadata,
        })
    }

    fn orchestrator(&self, generation: &str) -> Result<ConvertOrchestrator, ConvertError> {
        let mut orch = ConvertOrchestrator::new(
            GgufFtype::MostlyMXFP4_MOE,
            ArchName::Deepseek41,
            HParams {
                n_layer: 3,
                n_head: self.config.attention_heads as u32,
                n_head_kv: 1,
                n_expert: self.config.experts as u32,
                n_mtp_layers: 0,
            },
        );
        for (key, value) in &self.metadata {
            orch.add_metadata(key.clone(), value.clone());
        }
        orch.add_metadata(
            KEY_PAIR_GENERATION.into(),
            MetaValue::String(generation.into()),
        );
        orch.plan_dspark_tensors(
            self.tensors
                .iter()
                .zip(&self.source_dtypes)
                .map(|(t, &source_dtype)| {
                    (
                        PlanEntry {
                            name: t.name.clone(),
                            shape: t.shape.iter().rev().copied().collect(),
                            source_dtype,
                            layer_index: None,
                        },
                        t.dtype,
                    )
                })
                .collect(),
        )?;
        Ok(orch)
    }

    pub(super) fn planned_bytes(&self, generation: &str) -> Result<u64, ConvertError> {
        Ok(self.orchestrator(generation)?.planned_output_bytes()?)
    }

    pub(super) fn write(
        &self,
        source: &HfModelSource,
        path: &Path,
        generation: &str,
        args: &ConvertArgs,
    ) -> Result<
        (
            Lineage,
            crate::convert::tensor_lineage::PreparedTensorConversionReceipt,
        ),
        ConvertError,
    > {
        let biases = text_only_biases(source)?;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)?;
        let mut writer = self
            .orchestrator(generation)?
            .begin_write(file.try_clone()?)?;
        let mut peak = PeakChunkBoundReceipt::default();
        let mut raw: Vec<RawMxfp4ExpertEvidence> = Vec::new();
        let mut dense = Vec::new();
        for (idx, tensor) in self.tensors.iter().enumerate() {
            if tensor.dtype == GgmlType::MXFP4 {
                writer.begin_mxfp4_chunks(idx)?;
                for name in &tensor.sources {
                    raw.push(writer.stream_mxfp4_expert(
                        idx,
                        name,
                        source.raw_source_tensor(name)?,
                    )?);
                }
            } else {
                let name = &tensor.sources[0];
                let view = source.raw_source_tensor(name)?;
                let source_payload = span_evidence(view.bytes)?;
                let source_scales = view
                    .scales
                    .map(|scale| span_evidence(scale.bytes))
                    .transpose()?;
                let mut decoded = Sha256::new();
                writer.begin_tensor_chunks(idx)?;
                let height = if tensor.shape.len() == 1 {
                    1
                } else {
                    tensor.shape[0]
                };
                let width = *tensor.shape.last().unwrap();
                let rows = (CHUNK_ELEMENTS / width).max(1);
                for start in (0..height).step_by(rows) {
                    let data = source.decode_dspark_rows(name, start..height.min(start + rows))?;
                    if tensor.dtype == GgmlType::BF16
                        && data
                            .iter()
                            .any(|&v| half::bf16::from_f32(v).to_f32().to_bits() != v.to_bits())
                    {
                        return Err(invalid(format!(
                            "{name}: decoded source is not exactly BF16 representable"
                        )));
                    }
                    for v in &data {
                        decoded.update(v.to_le_bytes());
                    }
                    writer.stream_tensor_chunk(idx, &data)?;
                }
                if span_evidence(view.bytes)? != source_payload
                    || view
                        .scales
                        .map(|scale| span_evidence(scale.bytes))
                        .transpose()?
                        != source_scales
                {
                    return Err(invalid(format!("{name}: source changed during decode")));
                }
                dense.push(DenseLineage {
                    tensor_name: tensor.name.clone(),
                    source_name: name.clone(),
                    shape: tensor.shape.clone(),
                    wire_type: tensor.dtype as u32,
                    source_payload,
                    source_scales,
                    source_dtype: format!("{:?}", view.source_dtype),
                    source_scale_shape: view.scales.map(|scale| scale.shape.to_vec()),
                    source_scale_block: view.scale_block,
                    decoded_f32_sha256: hex::encode(decoded.finalize()),
                    stored_payload_sha256: String::new(),
                });
            }
            peak.observe(writer.finish_tensor_chunks(idx)?);
        }
        for bias in &biases {
            let text = dense
                .iter()
                .find(|record| record.source_name == bias.text_source_name)
                .ok_or_else(|| invalid("text bias lineage missing"))?;
            let raw = source.raw_source_tensor(&bias.source_name)?;
            if text.decoded_f32_sha256 != bias.decoded_f32_sha256
                || span_evidence(raw.bytes)? != bias.source_payload
                || hash_f32(&source.decode_dspark_rows(&bias.source_name, 0..1)?)
                    != bias.decoded_f32_sha256
            {
                return Err(invalid("text/VL bias changed during conversion"));
            }
        }
        writer.finalize()?;
        file.sync_all()?;
        let gguf = mlx_native::gguf::GgufFile::from_file(file.try_clone()?).map_err(invalid)?;
        if gguf.tensor_count() != 78 {
            return Err(invalid("stored drafter is not exact 78-tensor catalog"));
        }
        for tensor in &self.tensors {
            let info = gguf
                .tensor_info(&tensor.name)
                .ok_or_else(|| invalid("stored tensor missing"))?;
            if info.shape != tensor.shape
                || format!("{:?}", info.ggml_type).to_ascii_lowercase() != tensor.dtype.name()
            {
                return Err(invalid(format!(
                    "stored {} shape/storage differs",
                    tensor.name
                )));
            }
        }
        for record in &mut dense {
            let info = gguf.tensor_info(&record.tensor_name).unwrap();
            let start = gguf
                .tensor_data_offset()
                .checked_add(info.offset)
                .ok_or_else(|| invalid("stored offset overflow"))?;
            let (payload, decoded) =
                stored_dense_hashes(&file, start, info.byte_len, record.wire_type)?;
            if decoded != record.decoded_f32_sha256 {
                return Err(invalid(format!(
                    "{}: stored payload/source decode continuity failed",
                    record.tensor_name
                )));
            }
            record.stored_payload_sha256 = payload;
        }
        let (raw_receipt, sealed) = crate::convert::tensor_lineage::prepare_raw_mxfp4_receipt(
            path,
            &file,
            &raw,
            &[],
            "dspark-bf16-mxfp4-lossless",
            args.remote_source.as_ref(),
        )
        .map_err(invalid)?;
        let source_identity = args.remote_source.as_ref().map_or_else(|| serde_json::json!({"kind":"unverified_local"}),|s|
            serde_json::json!({"kind":"declared_remote","repository":s.reference().repo_id(),"revision":s.reference().revision(),"bundle_sha256":s.source_sha256()}));
        Ok((
            Lineage {
                schema_version: 1,
                scope: "mtp_all_decoded_values_and_raw_fp4_v1".into(),
                source_identity,
                profile: "dspark-bf16-mxfp4-lossless".into(),
                target_text_identity_sha256: String::new(),
                drafter_sha256: sealed.sha256().into(),
                drafter_bytes: file.metadata()?.len(),
                expert_receipt_sha256: String::new(),
                tensors: dense,
                text_only_biases: biases,
                peak_chunk_bound: peak,
            },
            raw_receipt,
        ))
    }
}

/// Whether a write failed on these weights, so the model can do without its
/// drafter. A full disk or a failed read is not that.
pub(super) fn unusable(error: &ConvertError) -> bool {
    matches!(
        error,
        ConvertError::Source(source) | ConvertError::Orchestrator(OrchestratorError::Source(source))
            if !matches!(source, SourceError::Io(_))
    )
}

/// Official DSparkBlock.forward is text-only. Equality is validated, not
/// inferred from that graph: a differing VL vector must never disappear.
pub(super) fn text_only_biases(source: &HfModelSource) -> Result<Vec<BiasDisposition>, ConvertError> {
    let mut biases = Vec::new();
    for layer in 0..3 {
        let text = format!("mtp.{layer}.ffn.gate.bias");
        let vl = format!("mtp.{layer}.ffn.gate.bias_vl");
        let a = source.decode_dspark_rows(&text, 0..1)?;
        let b = source.decode_dspark_rows(&vl, 0..1)?;
        if !a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()) {
            return Err(invalid(format!(
                "{vl}: differs from text bias; cannot omit losslessly"
            )));
        }
        biases.push(BiasDisposition {
            source_name: vl.clone(),
            text_source_name: text,
            disposition: "validated_equal_text_only_branch".into(),
            source_payload: span_evidence(source.raw_source_tensor(&vl)?.bytes)?,
            source_dtype: format!("{:?}", source.raw_source_tensor(&vl)?.source_dtype),
            decoded_f32_sha256: hash_f32(&b),
        });
    }
    Ok(biases)
}

fn span_evidence(span: RawSourceBytes<'_>) -> Result<RawSourceTensorEvidence, ConvertError> {
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    for start in (0..span.len()).step_by(buffer.len()) {
        let n = buffer.len().min(span.len() - start);
        span.read_into(start, &mut buffer[..n])?;
        hash.update(&buffer[..n]);
    }
    Ok(span.evidence(hex::encode(hash.finalize())))
}

fn hash_f32(values: &[f32]) -> String {
    let mut hash = Sha256::new();
    for v in values {
        hash.update(v.to_le_bytes());
    }
    hex::encode(hash.finalize())
}

fn stored_dense_hashes(
    file: &File,
    start: u64,
    len: usize,
    wire: u32,
) -> Result<(String, String), ConvertError> {
    let mut payload = Sha256::new();
    let mut decoded = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let size = if wire == GgmlType::F32 as u32 { 4 } else { 2 };
    for offset in (0..len).step_by(buffer.len()) {
        let n = buffer.len().min(len - offset);
        file.read_exact_at(&mut buffer[..n], start + offset as u64)?;
        payload.update(&buffer[..n]);
        for value in buffer[..n].chunks_exact(size) {
            let v = if size == 4 {
                f32::from_le_bytes(value.try_into().unwrap())
            } else {
                half::bf16::from_bits(u16::from_le_bytes(value.try_into().unwrap())).to_f32()
            };
            decoded.update(v.to_le_bytes());
        }
    }
    Ok((
        hex::encode(payload.finalize()),
        hex::encode(decoded.finalize()),
    ))
}

#[cfg(test)]
mod tests;
