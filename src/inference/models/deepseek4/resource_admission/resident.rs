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
