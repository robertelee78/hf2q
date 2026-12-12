//! Header-only counterpart of Deepseek4Weights::resident_bytes. Registered
//! pages, tensor alignment and the original encoded norm bytes are not logical
//! resident weights: elementwise operands are replaced by their F32 allocation.

use anyhow::{bail, Context, Result};
use mlx_native::gguf::GgufFile;
use mlx_native::DType;

use super::super::weights::{validate_tensor_catalog, TensorRole};
use super::super::Deepseek4Config;
use super::{add, is_v41_elementwise, product};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ResidentWeightPlan {
    pub logical_resident_bytes: u64,
    pub expanded_norm_bytes: u64,
}

impl ResidentWeightPlan {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let mut plan = Self::default();
        match gguf.metadata_string("general.architecture") {
            Some("deepseek4") => {
                let config = Deepseek4Config::from_gguf(gguf)?;
                // The actual loader uses this same catalog and these roles.
                for spec in validate_tensor_catalog(gguf, &config)? {
                    let info = gguf
                        .tensor_info(&spec.name)
                        .context("0731 tensor disappeared after catalog validation")?;
                    plan.add_tensor(u64::try_from(info.byte_len)?, &info.shape, spec.role)?;
                }
            }
            Some("deepseek41") => {
                for name in gguf.tensor_names() {
                    if name == super::super::engram::reader::ENGRAM_TABLE_NAME {
                        continue;
                    }
                    let info = gguf
                        .tensor_info(name)
                        .context("V4.1 tensor disappeared from directory")?;
                    let role = if is_v41_elementwise(name) {
                        TensorRole::ElementwiseF32
                    } else {
                        TensorRole::RawMatrix
                    };
                    plan.add_tensor(u64::try_from(info.byte_len)?, &info.shape, role)?;
                }
            }
            other => bail!("DeepSeek logical weight plan does not support architecture {other:?}"),
        }
        Ok(plan)
    }

    fn add_tensor(&mut self, encoded_bytes: u64, shape: &[usize], role: TensorRole) -> Result<()> {
        let resident = match role {
            TensorRole::ElementwiseF32 => {
                let elements = shape.iter().try_fold(1_u64, |total, &dimension| {
                    product(
                        &[total, u64::try_from(dimension)?],
                        "expanded elementwise shape",
                    )
                })?;
                let bytes = product(
                    &[elements, DType::F32.size_of() as u64],
                    "expanded elementwise bytes",
                )?;
                self.expanded_norm_bytes = add(
                    self.expanded_norm_bytes,
                    bytes,
                    "expanded elementwise total",
                )?;
                bytes
            }
            TensorRole::RawMatrix | TensorRole::IntegerLookupI32 => encoded_bytes,
        };
        self.logical_resident_bytes = add(
            self.logical_resident_bytes,
            resident,
            "logical resident weight total",
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::verifier_forward::prefill_windows_for_resident_bytes;
    use super::*;

    #[test]
    fn prefill_threshold_uses_replaced_f32_weights_not_pages_or_encoded_norms() {
        // Arithmetic-only header summaries: no large/sparse file, payload,
        // mapping, allocation or model run is needed to straddle the boundary.
        let threshold = 100_000_000_000;
        let mut below = ResidentWeightPlan::default();
        below
            .add_tensor(threshold - 17, &[1], TensorRole::RawMatrix)
            .unwrap();
        below
            .add_tensor(8, &[4], TensorRole::ElementwiseF32)
            .unwrap();
        assert_eq!(below.logical_resident_bytes, threshold - 1);
        assert_eq!(below.expanded_norm_bytes, 16);
        let logical_windows = prefill_windows_for_resident_bytes(below.logical_resident_bytes);
        let padded_windows = prefill_windows_for_resident_bytes(threshold + 16_384);
        assert_ne!(
            logical_windows, padded_windows,
            "page padding must not select the smaller logical-weight prefill envelope"
        );

        let mut expanded_over = ResidentWeightPlan::default();
        expanded_over
            .add_tensor(threshold - 16, &[1], TensorRole::RawMatrix)
            .unwrap();
        expanded_over
            .add_tensor(8, &[4], TensorRole::ElementwiseF32)
            .unwrap();
        assert_eq!(expanded_over.logical_resident_bytes, threshold);
        assert_eq!(
            prefill_windows_for_resident_bytes(expanded_over.logical_resident_bytes),
            padded_windows
        );
        assert_eq!(
            prefill_windows_for_resident_bytes(threshold - 8),
            logical_windows,
            "summing the original BF16 norm bytes would choose the wrong envelope"
        );
    }

    #[test]
    fn logical_resident_and_expansion_totals_fail_on_overflow() {
        let mut plan = ResidentWeightPlan::default();
        plan.add_tensor(u64::MAX, &[1], TensorRole::RawMatrix)
            .unwrap();
        assert!(plan
            .add_tensor(4, &[1], TensorRole::IntegerLookupI32)
            .is_err());
        let mut plan = ResidentWeightPlan::default();
        assert!(plan
            .add_tensor(0, &[usize::MAX, 2], TensorRole::ElementwiseF32)
            .is_err());
    }
}
