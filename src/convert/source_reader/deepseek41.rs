//! V4.1-specific source transforms and bounded file-backed source access.
use super::*;
use crate::convert::arch::deepseek41 as arch;

/// Original UE8M0 scale bytes and their source (not expanded) dimensions.
#[derive(Debug, Clone, Copy)]
pub struct RawScaleView<'a> {
    pub shape: &'a [usize],
    pub bytes: RawSourceBytes<'a>,
}

/// Metadata and file-backed original source spans, without mapped payloads.
/// `logical_shape` describes decoded values; packed FP4 stores half as many
/// columns. Consumers explicitly read bounded ranges from each span.
#[derive(Debug, Clone, Copy)]
pub struct RawSourceTensorView<'a> {
    pub logical_shape: &'a [usize],
    pub source_dtype: SourceDtype,
    pub bytes: RawSourceBytes<'a>,
    pub scales: Option<RawScaleView<'a>>,
    pub scale_block: Option<(usize, usize)>,
}

pub(super) fn validate_fp8_exponents(scales: &[u8], name: &str) -> Result<(), SourceError> {
    if scales
        .iter()
        .any(|&exponent| !(3..=246).contains(&exponent))
    {
        return Err(SourceError::InvalidDeepseek41(format!(
            "{name}: UE8M0 exponent outside [3,246]; exact decoded range is not supported"
        )));
    }
    Ok(())
}

impl HfModelSource {
    /// Decode a bounded contiguous row range of a V4.1 Engram table to F32.
    pub fn materialize_tensor_rows(
        &self,
        name: &str,
        rows: std::ops::Range<usize>,
    ) -> Result<Vec<f32>, SourceError> {
        let raw = self.raw_source_tensor(name)?;
        if !self.deepseek_v41
            || !arch::is_engram_table(name)
            || raw.logical_shape.len() != 2
            || rows.start >= rows.end
            || rows.end > raw.logical_shape[0]
        {
            return Err(SourceError::InvalidDeepseek41(format!(
                "{name}: invalid Engram row slice {rows:?}"
            )));
        }
        let width = raw.logical_shape[1];
        let start = rows
            .start
            .checked_mul(width)
            .ok_or_else(|| SourceError::InvalidDeepseek41("Engram row offset overflow".into()))?;
        let end = rows
            .end
            .checked_mul(width)
            .ok_or_else(|| SourceError::InvalidDeepseek41("Engram row offset overflow".into()))?;
        match raw.source_dtype {
            SourceDtype::F32 | SourceDtype::BF16 | SourceDtype::F16 => {
                let (dtype, bytes_per_value) = match raw.source_dtype {
                    SourceDtype::F32 => (Dtype::F32, 4),
                    SourceDtype::BF16 => (Dtype::BF16, 2),
                    _ => (Dtype::F16, 2),
                };
                let byte_start = start.checked_mul(bytes_per_value)
                    .ok_or_else(|| SourceError::InvalidDeepseek41("Engram byte offset overflow".into()))?;
                let byte_end = end.checked_mul(bytes_per_value)
                    .ok_or_else(|| SourceError::InvalidDeepseek41("Engram byte offset overflow".into()))?;
                let bytes = raw.bytes.read_range(byte_start..byte_end)?;
                read_floats_to_f32(&bytes, dtype)
                    .map_err(|error| SourceError::Safetensors(format!("{name} rows: {error}")))
            }
            SourceDtype::Fp8E4M3 => {
                let scale = raw.scales.ok_or_else(|| {
                    SourceError::InvalidDeepseek41(format!("{name}: missing Engram scales"))
                })?;
                if width % 32 != 0 || scale.shape != [raw.logical_shape[0], width / 32] {
                    return Err(SourceError::InvalidDeepseek41(format!(
                        "{name}: expected one UE8M0 scale per 32 table values"
                    )));
                }
                let scale_bytes = scale.bytes.read_range(start / 32..end / 32)?;
                validate_fp8_exponents(&scale_bytes, name)?;
                let scales: Vec<f32> = scale_bytes
                    .iter()
                    .copied()
                    .map(mxfp4::decode_e8m0)
                    .collect();
                let bytes = raw.bytes.read_range(start..end)?;
                fp8::dequantize_fp8_block(
                    &bytes,
                    &scales,
                    &[rows.end - rows.start, width],
                    (1, 32),
                )
                .map_err(|error| SourceError::Fp8Dequant {
                    tensor: name.into(),
                    error,
                })
            }
            _ => Err(SourceError::InvalidDeepseek41(format!(
                "{name}: unsupported Engram source dtype"
            ))),
        }
    }

    pub fn raw_source_tensor(&self, name: &str) -> Result<RawSourceTensorView<'_>, SourceError> {
        let meta = self
            .by_name
            .get(name)
            .map(|&i| &self.metas[i])
            .ok_or_else(|| SourceError::Safetensors(format!("source tensor `{name}` not found")))?;
        let bytes = self.shards[meta.shard_idx].tensor_span(meta.data_off_start, meta.data_off_end);
        let scaled = matches!(
            meta.source_dtype,
            SourceDtype::Fp8E4M3 | SourceDtype::Mxfp4E2M1
        );
        let (scales, scale_block) = if self.deepseek_v4 && scaled {
            let scale_name = format!(
                "{}.scale",
                name.strip_suffix(".weight")
                    .ok_or_else(|| SourceError::InvalidFp8Config(format!(
                        "scaled tensor `{name}` must end in .weight"
                    )))?
            );
            let scale = self
                .by_name
                .get(&scale_name)
                .map(|&i| &self.metas[i])
                .ok_or_else(|| SourceError::MissingFp8Scales {
                    tensor: name.into(),
                    scale: scale_name.clone(),
                })?;
            if scale.source_dtype != SourceDtype::E8M0Scale {
                return Err(SourceError::InvalidFp8Config(format!(
                    "{scale_name} must be UE8M0"
                )));
            }
            if meta.source_dtype == SourceDtype::Mxfp4E2M1 {
                mxfp4::validate_layout(&meta.shape, bytes.len(), &scale.shape,
                    scale.data_off_end - scale.data_off_start)
                    .map_err(|error| SourceError::Mxfp4Source { tensor: name.into(), error })?;
            }
            let block =
                if meta.source_dtype == SourceDtype::Mxfp4E2M1 || arch::is_engram_table(name) {
                    (1, 32)
                } else {
                    self.fp8_cfg
                        .as_ref()
                        .ok_or_else(|| {
                            SourceError::InvalidFp8Config("FP8 requires quantization_config".into())
                        })?
                        .block_size
                };
            if meta.shape.len() != 2
                || meta.shape.iter().any(|&dimension| dimension == 0)
                || scale.shape
                    != [
                        meta.shape[0].div_ceil(block.0),
                        meta.shape[1].div_ceil(block.1),
                    ]
            {
                return Err(SourceError::InvalidDeepseek41(format!(
                    "{name}: scale shape does not match {block:?} source blocks"
                )));
            }
            (
                Some(RawScaleView {
                    shape: &scale.shape,
                    bytes: self.shards[scale.shard_idx]
                        .tensor_span(scale.data_off_start, scale.data_off_end),
                }),
                Some(block),
            )
        } else {
            (None, None)
        };
        Ok(RawSourceTensorView {
            logical_shape: &meta.shape,
            source_dtype: meta.source_dtype,
            bytes,
            scales,
            scale_block,
        })
    }

    pub(super) fn validate_deepseek41_source(&self) -> Result<(), SourceError> {
        for meta in &self.metas {
            if matches!(
                meta.source_dtype,
                SourceDtype::Fp8E4M3 | SourceDtype::Mxfp4E2M1
            ) {
                self.raw_source_tensor(&meta.name)?;
            }
            if let Some(base) = meta.name.strip_suffix(".scale") {
                let weight = format!("{base}.weight");
                let source = self.by_name.get(&weight).map(|&index| &self.metas[index]);
                if source.is_none_or(|weight| {
                    !matches!(
                        weight.source_dtype,
                        SourceDtype::Fp8E4M3 | SourceDtype::Mxfp4E2M1
                    )
                }) || meta.source_dtype != SourceDtype::E8M0Scale
                    || (!self.dspark_only && arch::map_tensor_name(&weight).is_none())
                {
                    return Err(SourceError::InvalidDeepseek41(format!(
                        "unmapped or orphan scale `{}`",
                        meta.name
                    )));
                }
                continue;
            }
            if let Some(base) = meta.name.strip_suffix(".engram.k_weight") {
                let query = format!("{base}.engram.q_weight");
                if !self.by_name.contains_key(&query) {
                    return Err(SourceError::InvalidDeepseek41(format!(
                        "orphan Engram key `{}`",
                        meta.name
                    )));
                }
                continue;
            }
            if !self.dspark_only && arch::map_tensor_name(&meta.name).is_none() {
                return Err(SourceError::InvalidDeepseek41(format!(
                    "unmapped tensor `{}`",
                    meta.name
                )));
            }
            if meta.name.ends_with(".engram.q_weight") {
                let key = format!("{}k_weight", meta.name.strip_suffix("q_weight").unwrap());
                let key_meta =
                    self.by_name
                        .get(&key)
                        .map(|&i| &self.metas[i])
                        .ok_or_else(|| {
                            SourceError::InvalidDeepseek41(format!(
                                "missing Engram gate factor `{key}`"
                            ))
                        })?;
                let float = |m: &TensorMeta| {
                    matches!(m.source_dtype, SourceDtype::F32 | SourceDtype::BF16 | SourceDtype::F16)
                };
                if key_meta.shape != meta.shape || !float(key_meta) || !float(meta)
                {
                    return Err(SourceError::InvalidDeepseek41(format!(
                        "Engram q/k factors must have the same shape and be F32, BF16 or F16: {}",
                        meta.name
                    )));
                }
            }
        }
        Ok(())
    }

    pub(super) fn materialize_with_engram_gate(
        &self,
        meta: &TensorMeta,
    ) -> Result<HfTensor, SourceError> {
        let mut query = materialize_tensor(self, meta)?;
        if !self.deepseek_v41 || !meta.name.ends_with(".engram.q_weight") {
            return Ok(query);
        }
        // Pinned converter modify_tensors: float(q_weight) * float(k_weight),
        // elementwise with the SAME shape. No matrix product or BF16 intermediate.
        let key_name = format!("{}k_weight", meta.name.strip_suffix("q_weight").unwrap());
        let key = materialize_tensor(self, &self.metas[self.by_name[&key_name]])?;
        for (q, k) in query.data.iter_mut().zip(key.data) {
            let product = *q * k;
            if !product.is_finite() || (*q != 0.0 && k != 0.0 && product == 0.0) {
                return Err(SourceError::InvalidDeepseek41(format!(
                    "{} gate product loses F32 range",
                    meta.name
                )));
            }
            *q = product;
        }
        query.source_dtype = SourceDtype::F32;
        Ok(query)
    }
}
