//! Official V4.1 projector conversion, without a forward/serving admission.
//! Names/transforms: peer 74bca3950054eed1795f525cb9cf06bfe796492d,
//! conversion/{deepseek41,deepseek}.py. The V1a catalog is the output authority.
use super::*;
use crate::backends::gguf::types::align_up;
use crate::backends::gguf::writer::GgufWriter;
use crate::inference::vision::deepseek41::{self as catalog, TensorSpec, ValidatedProjector};
use crate::quantize::ggml_quants::GgmlType;
use mlx_native::GgmlType as NativeType;
use std::collections::BTreeSet;
use std::io::{Cursor, Seek, Write};

const CHUNK_BYTES: usize = 64 * 1024;

fn invalid(detail: impl Into<String>) -> ConvertError {
    ConvertError::Source(SourceError::InvalidDeepseek41(format!(
        "deepseek41v: {}",
        detail.into()
    )))
}

fn writer_error(error: crate::backends::gguf::writer::WriterError) -> ConvertError {
    ConvertError::Orchestrator(error.into())
}

fn validate_config(config: &serde_json::Value) -> Result<(), ConvertError> {
    if config["model_type"].as_str() != Some("deepseek_v41")
        || config["text_config"]["model_type"].as_str() != Some("deepseek_v41_text")
        || config["text_config"]["hidden_size"].as_u64() != Some(5120)
        || config.get("architectures").is_some_and(|value| {
            value.as_array().is_none_or(|values| {
                values.len() != 1 || values[0].as_str() != Some("DeepseekV41ForCausalLM")
            })
        })
    {
        return Err(invalid(
            "requires exact deepseek_v41/text family and text hidden_size 5120",
        ));
    }
    let vision = &config["vision_config"];
    if vision["model_type"].as_str() != Some("deepseek_v41_vision") {
        return Err(invalid("requires deepseek_v41_vision vision_config"));
    }
    for (key, expected) in [
        ("num_hidden_layers", 32),
        ("hidden_size", 1024),
        ("num_attention_heads", 16),
        ("intermediate_size", 2816),
        ("patch_size", 14),
        ("downsample_ratio", 3),
        ("max_image_tokens", 1024),
        ("min_pixels", 295936),
    ] {
        if vision[key].as_u64() != Some(expected) {
            return Err(invalid(format!("vision_config.{key} must be {expected}")));
        }
    }
    for (key, expected) in [
        ("rope_theta", 10000.0),
        ("layer_norm_eps", 1e-6),
        ("image_size", 672.0),
    ] {
        if vision
            .get(key)
            .is_some_and(|value| value.as_f64() != Some(expected))
        {
            return Err(invalid(format!("unsupported vision_config.{key}")));
        }
    }
    if vision
        .get("max_wh_ratio")
        .is_some_and(|value| !value.is_null())
    {
        return Err(invalid("max_wh_ratio must be null"));
    }
    Ok(())
}

struct OutputTensor {
    spec: TensorSpec,
    source_name: String,
    source_offset: usize,
    source_len: usize,
    source_dtype: SourceDtype,
    output_type: GgmlType,
}

pub(super) struct ProjectorPlan {
    tensors: Vec<OutputTensor>,
    dense_type: NativeType,
}

/// Return the official source name, original shape and contiguous element
/// offset. The stem is a reshape only; SwiGLU is split along its outer axis.
fn source_for(spec: &TensorSpec) -> Result<(String, Vec<usize>, usize), ConvertError> {
    let mut shape = spec.shape.clone();
    let mut offset = 0;
    let source = match spec.name.as_str() {
        "mm.1.weight" => "aligner.w1.weight".into(),
        "mm.1.bias" => "aligner.w1.bias".into(),
        "mm.2.weight" => "aligner.w2.weight".into(),
        "mm.2.bias" => "aligner.w2.bias".into(),
        "v.patch_embd.weight" => {
            shape = vec![1024, 3 * 14 * 14];
            "vision.patch_embed.proj.weight".into()
        }
        "v.patch_embd.bias" => "vision.patch_embed.proj.bias".into(),
        "v.post_ln.weight" => "vision.norm.weight".into(),
        "v.token_embd.img_start" => "image_start".into(),
        "v.token_embd.img_end" => "image_end".into(),
        "v.image_newline" => "image_newline".into(),
        name => {
            let (layer, suffix) = name
                .strip_prefix("v.blk.")
                .and_then(|name| name.split_once('.'))
                .ok_or_else(|| invalid(format!("unmapped catalog entry {name}")))?;
            let source_suffix = match suffix {
                "attn_qkv.weight" => "attn.wqkv.weight",
                "attn_qkv.bias" => "attn.wqkv.bias",
                "attn_out.weight" => "attn.wo.weight",
                "attn_out.bias" => "attn.wo.bias",
                "ffn_gate.weight" | "ffn_up.weight" => {
                    if suffix == "ffn_up.weight" {
                        offset = shape.iter().product();
                    }
                    shape[0] *= 2;
                    "mlp.w1.weight"
                }
                "ffn_down.weight" => "mlp.w2.weight",
                "ln1.weight" => "norm1.weight",
                "ln2.weight" => "norm2.weight",
                _ => return Err(invalid(format!("unmapped catalog entry {name}"))),
            };
            format!("vision.blocks.{layer}.{source_suffix}")
        }
    };
    Ok((source, shape, offset))
}

impl ProjectorPlan {
    pub(super) fn new(source: &HfModelSource) -> Result<Self, ConvertError> {
        validate_config(&source.config)?;
        let metas: HashMap<_, _> = source
            .tensor_metas()
            .map(|meta| (meta.name.as_str(), meta))
            .collect();
        let dense_type = match metas.get("aligner.w1.weight").map(|meta| meta.source_dtype) {
            Some(SourceDtype::BF16) => NativeType::BF16,
            Some(SourceDtype::F16) => NativeType::F16,
            _ => return Err(invalid("aligner.w1.weight must be native BF16 or F16")),
        };
        let specs =
            catalog::tensor_catalog(dense_type).map_err(|error| invalid(error.to_string()))?;
        let mut consumed = BTreeSet::new();
        let mut tensors = Vec::with_capacity(specs.len());
        for spec in specs {
            let (source_name, source_shape, element_offset) = source_for(&spec)?;
            let meta = metas
                .get(source_name.as_str())
                .ok_or_else(|| invalid(format!("missing {source_name}")))?;
            if meta.shape != source_shape {
                return Err(invalid(format!(
                    "{source_name}: expected {source_shape:?}, got {:?}",
                    meta.shape
                )));
            }
            let output_type = match spec.dtype {
                NativeType::BF16 if meta.source_dtype == SourceDtype::BF16 => GgmlType::BF16,
                NativeType::F16 if meta.source_dtype == SourceDtype::F16 => GgmlType::F16,
                NativeType::F32
                    if matches!(
                        meta.source_dtype,
                        SourceDtype::F32 | SourceDtype::BF16 | SourceDtype::F16
                    ) =>
                {
                    GgmlType::F32
                }
                _ => {
                    return Err(invalid(format!(
                        "{source_name}: {:?} cannot preserve the {:?} catalog dtype",
                        meta.source_dtype, spec.dtype
                    )))
                }
            };
            let width = if meta.source_dtype == SourceDtype::F32 {
                4
            } else {
                2
            };
            let raw = source.raw_source_tensor(&source_name)?;
            if raw.bytes.len() != source_shape.iter().product::<usize>() * width
                || raw.scales.is_some()
                || raw.scale_block.is_some()
            {
                return Err(invalid(format!(
                    "{source_name}: unexpected dense source extent/scales"
                )));
            }
            let source_offset = element_offset * width;
            let source_len = spec.shape.iter().product::<usize>() * width;
            consumed.insert(source_name.clone());
            tensors.push(OutputTensor {
                spec,
                source_name,
                source_offset,
                source_len,
                source_dtype: meta.source_dtype,
                output_type,
            });
        }
        if consumed.len() != metas.len() {
            let extras: Vec<_> = metas
                .keys()
                .filter(|name| !consumed.contains(**name))
                .copied()
                .collect();
            return Err(invalid(format!("unexpected projector tensors: {extras:?}")));
        }
        Ok(Self {
            tensors,
            dense_type,
        })
    }

    pub(super) fn receipt_name(&self) -> &'static str {
        if self.dense_type == NativeType::BF16 {
            "bf16-mmproj"
        } else {
            "f16-mmproj"
        }
    }

    fn metadata(
        &self,
        source_sha256: Option<&str>,
        generation: Option<&str>,
    ) -> Vec<(String, MetaValue)> {
        let mut values = vec![
            (
                "general.architecture".into(),
                MetaValue::String("clip".into()),
            ),
            ("general.type".into(), MetaValue::String("mmproj".into())),
            (
                "general.name".into(),
                MetaValue::String("DeepSeek V4.1 vision projector".into()),
            ),
            (
                "general.file_type".into(),
                MetaValue::U32(if self.dense_type == NativeType::BF16 {
                    32
                } else {
                    1
                }),
            ),
            ("general.quantization_version".into(), MetaValue::U32(2)),
            (
                "clip.projector_type".into(),
                MetaValue::String(catalog::PROJECTOR.into()),
            ),
            ("clip.has_vision_encoder".into(), MetaValue::Bool(true)),
            ("clip.use_silu".into(), MetaValue::Bool(true)),
            (
                "clip.vision.image_mean".into(),
                MetaValue::ArrayF32(vec![0.5; 3]),
            ),
            (
                "clip.vision.image_std".into(),
                MetaValue::ArrayF32(vec![0.5; 3]),
            ),
            (
                "clip.vision.attention.layer_norm_epsilon".into(),
                MetaValue::F32(1e-6),
            ),
        ];
        for (key, value) in [
            ("projection_dim", 5120),
            ("image_size", 672),
            ("patch_size", 14),
            ("embedding_length", 1024),
            ("feed_forward_length", 2816),
            ("block_count", 32),
            ("attention.head_count", 16),
            ("projector.scale_factor", 3),
            ("image_min_pixels", 295936),
        ] {
            values.push((format!("clip.vision.{key}"), MetaValue::U32(value)));
        }
        if let Some(sha256) = source_sha256 {
            values.push((KEY_SOURCE_SHA256.into(), MetaValue::String(sha256.into())));
            values.push((
                KEY_PRODUCER_VERSION.into(),
                MetaValue::String(format!("hf2q {}", env!("CARGO_PKG_VERSION"))),
            ));
        }
        if let Some(generation) = generation {
            values.push((
                KEY_PAIR_SCHEMA_VERSION.into(),
                MetaValue::String(PAIR_METADATA_SCHEMA_VERSION.into()),
            ));
            values.push((
                KEY_PAIR_GENERATION.into(),
                MetaValue::String(generation.into()),
            ));
        }
        values
    }

    fn header<W: Write + Seek>(
        &self,
        sink: W,
        source_sha256: Option<&str>,
        generation: Option<&str>,
    ) -> Result<GgufWriter<W>, ConvertError> {
        let mut writer = GgufWriter::new(sink);
        let metadata = self.metadata(source_sha256, generation);
        writer
            .write_header(self.tensors.len() as u64, metadata.len() as u64)
            .map_err(writer_error)?;
        for (key, value) in metadata {
            writer
                .write_metadata_kv(&key, &value)
                .map_err(writer_error)?;
        }
        for tensor in &self.tensors {
            let shape: Vec<_> = tensor
                .spec
                .shape
                .iter()
                .rev()
                .map(|&dim| dim as u64)
                .collect();
            writer
                .reserve_tensor_info(&tensor.spec.name, &shape, tensor.output_type)
                .map_err(writer_error)?;
        }
        writer.pad_to_alignment().map_err(writer_error)?;
        Ok(writer)
    }

    pub(super) fn planned_output_bytes(
        &self,
        source_sha256: Option<&str>,
        generation: Option<&str>,
    ) -> Result<u64, ConvertError> {
        // Only the small real header is materialized; payload sizes use the
        // same catalog/type decisions as the actual writer below.
        let mut header = Cursor::new(Vec::new());
        drop(self.header(&mut header, source_sha256, generation)?);
        Ok(header.position()
            + self
                .tensors
                .iter()
                .map(|tensor| {
                    let width = if tensor.output_type == GgmlType::F32 {
                        4
                    } else {
                        2
                    };
                    align_up(
                        (tensor.spec.shape.iter().product::<usize>() * width) as u64,
                        32,
                    )
                })
                .sum::<u64>())
    }

    pub(super) fn write<W: Write + Seek>(
        &self,
        source: &HfModelSource,
        sink: W,
        source_sha256: Option<&str>,
        generation: Option<&str>,
    ) -> Result<PeakChunkBoundReceipt, ConvertError> {
        let mut writer = self.header(sink, source_sha256, generation)?;
        let mut input = vec![0; CHUNK_BYTES];
        let mut widened = vec![0; CHUNK_BYTES * 2];
        let mut peak = PeakChunkBoundReceipt {
            strategy: "bounded_native_projector_source_spans".into(),
            scope: "multimodal_projector_tensors".into(),
            max_working_vec_bytes: input.len() + widened.len(),
            ..PeakChunkBoundReceipt::default()
        };
        for (index, tensor) in self.tensors.iter().enumerate() {
            let raw = source.raw_source_tensor(&tensor.source_name)?;
            writer.begin_tensor_payload(index).map_err(writer_error)?;
            let widen =
                tensor.output_type == GgmlType::F32 && tensor.source_dtype != SourceDtype::F32;
            for offset in (0..tensor.source_len).step_by(CHUNK_BYTES) {
                let len = CHUNK_BYTES.min(tensor.source_len - offset);
                raw.bytes
                    .read_into(tensor.source_offset + offset, &mut input[..len])?;
                let payload = if widen {
                    for (src, dst) in input[..len]
                        .chunks_exact(2)
                        .zip(widened[..len * 2].chunks_exact_mut(4))
                    {
                        let bits = u16::from_le_bytes([src[0], src[1]]);
                        let bits = if tensor.source_dtype == SourceDtype::BF16 {
                            (bits as u32) << 16
                        } else {
                            half::f16::from_bits(bits).to_f32().to_bits()
                        };
                        dst.copy_from_slice(&bits.to_le_bytes());
                    }
                    &widened[..len * 2]
                } else {
                    &input[..len]
                };
                writer
                    .write_tensor_payload_chunk(index, payload)
                    .map_err(writer_error)?;
                peak.max_chunk_elements = peak.max_chunk_elements.max(
                    len / if tensor.source_dtype == SourceDtype::F32 {
                        4
                    } else {
                        2
                    },
                );
                peak.max_quantized_payload_bytes =
                    peak.max_quantized_payload_bytes.max(payload.len());
            }
            writer.finish_tensor_payload(index).map_err(writer_error)?;
        }
        writer.finalize().map_err(writer_error)?;
        Ok(peak)
    }
}

pub(super) fn run(
    source: &HfModelSource,
    args: &ConvertArgs,
    binding: PairBinding<'_>,
    emit_summary: bool,
) -> Result<ConvertRunOutcome, ConvertError> {
    let plan = ProjectorPlan::new(source)?;
    let source_sha = args
        .remote_source
        .as_ref()
        .map(RemoteConversionSource::source_sha256);
    let planned_output_bytes = plan.planned_output_bytes(source_sha, binding.generation)?;
    if args.dry_run {
        if emit_summary {
            eprintln!(
                "hf2q convert dry-run: {} tensors={} output={} bytes",
                plan.receipt_name(),
                plan.tensors.len(),
                planned_output_bytes
            );
        }
        return Ok(ConvertRunOutcome {
            verified_conversion: None,
            planned_output_bytes,
        });
    }
    if args.no_clobber {
        ensure_conversion_destinations_absent(&args.output)?;
    }
    ensure_output_parent(&args.output)?;
    crate::input::hf_download::check_conversion_output_preflight(
        "DeepSeek-V4.1 projector",
        &args.output,
        planned_output_bytes,
    )
    .map_err(ConvertError::HfDownload)?;
    let temporary = create_temporary_output(&args.output)?;
    let peak = plan.write(
        source,
        temporary.as_file().try_clone()?,
        source_sha,
        binding.generation,
    )?;
    temporary.as_file().sync_all()?;
    let gguf = mlx_native::gguf::GgufFile::from_file(temporary.as_file().try_clone()?)
        .map_err(|error| invalid(error.to_string()))?;
    ValidatedProjector::new(&gguf).map_err(|error| invalid(error.to_string()))?;
    if temporary.as_file().metadata()?.len() != planned_output_bytes {
        return Err(invalid("written size differs from exact projector plan"));
    }
    let receipt = args
        .remote_source
        .as_ref()
        .map(|remote| {
            prepare_success_receipt(
                temporary.path(),
                &args.output,
                remote,
                &require_converter_git_commit()?,
                plan.receipt_name(),
                source.excluded_mtp_tensor_count(),
                0,
                peak,
                None,
            )
        })
        .transpose()?;
    publish_conversion_transaction(temporary, &args.output, receipt, None, args.no_clobber)?;
    Ok(ConvertRunOutcome {
        verified_conversion: None,
        planned_output_bytes,
    })
}

#[cfg(test)]
#[path = "deepseek41_projector_tests.rs"]
mod tests;
