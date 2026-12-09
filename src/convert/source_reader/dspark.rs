//! Bounded DSpark dense source decoding; scale pairs may reside in other shards.
use super::*;

impl HfModelSource {
    pub(crate) fn decode_dspark_rows(
        &self,
        name: &str,
        rows: std::ops::Range<usize>,
    ) -> Result<Vec<f32>, SourceError> {
        let raw = self.raw_source_tensor(name)?;
        let shape = raw.logical_shape;
        let (height, width) = match shape {
            &[width] => (1, width),
            &[height, width] => (height, width),
            _ => {
                return Err(SourceError::InvalidDeepseek41(format!(
                    "{name}: invalid dense drafter rank"
                )))
            }
        };
        if !self.dspark_only || rows.start >= rows.end || rows.end > height {
            return Err(SourceError::InvalidDeepseek41(format!(
                "{name}: invalid drafter rows"
            )));
        }
        let start = rows
            .start
            .checked_mul(width)
            .ok_or_else(|| SourceError::InvalidDeepseek41("drafter offset overflow".into()))?;
        let end = rows
            .end
            .checked_mul(width)
            .ok_or_else(|| SourceError::InvalidDeepseek41("drafter offset overflow".into()))?;
        let data = match raw.source_dtype {
            SourceDtype::F32 | SourceDtype::BF16 | SourceDtype::F16 => {
                let (dtype, size) = match raw.source_dtype {
                    SourceDtype::F32 => (Dtype::F32, 4),
                    SourceDtype::BF16 => (Dtype::BF16, 2),
                    _ => (Dtype::F16, 2),
                };
                let bytes = raw.bytes.read_range(start * size..end * size)?;
                read_floats_to_f32(&bytes, dtype)
                    .map_err(|e| SourceError::Safetensors(e.to_string()))?
            }
            SourceDtype::Fp8E4M3 => {
                if self
                    .fp8_cfg
                    .as_ref()
                    .is_some_and(|config| config.is_not_converted(name))
                {
                    return Err(SourceError::InvalidFp8Config(format!(
                        "{name}: configured unconverted module is stored as FP8"
                    )));
                }
                let (block_rows, block_cols) = raw.scale_block.ok_or_else(|| {
                    SourceError::InvalidDeepseek41("missing drafter FP8 scale block".into())
                })?;
                let scale = raw.scales.ok_or_else(|| {
                    SourceError::InvalidDeepseek41("missing drafter FP8 scale".into())
                })?;
                let cols = width.div_ceil(block_cols);
                let first_scale_row = rows.start / block_rows;
                let scales = scale
                    .bytes
                    .read_range(first_scale_row * cols..rows.end.div_ceil(block_rows) * cols)?;
                super::deepseek41::validate_fp8_exponents(&scales, name)?;
                let bytes = raw.bytes.read_range(start..end)?;
                let mut decoded = Vec::with_capacity(end - start);
                for (row, payload) in bytes.chunks_exact(width).enumerate() {
                    let scale_base = ((rows.start + row) / block_rows - first_scale_row) * cols;
                    for (column_block, payload) in payload.chunks(block_cols).enumerate() {
                        let scale = mxfp4::decode_e8m0(scales[scale_base + column_block]);
                        decoded
                            .extend(payload.iter().map(|&byte| fp8::decode_e4m3fn(byte) * scale));
                    }
                }
                decoded
            }
            _ => {
                return Err(SourceError::InvalidDeepseek41(format!(
                    "{name}: unsupported dense drafter dtype"
                )))
            }
        };
        if data.iter().any(|v| !v.is_finite()) {
            return Err(SourceError::InvalidDeepseek41(format!(
                "{name}: nonfinite drafter source"
            )));
        }
        Ok(data)
    }
}
