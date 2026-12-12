//! ADR-066 C8a. Never delegate a whole-model profile to a size-based fallback.
use super::{
    Deepseek41Profile, GgmlType, OrchestratorError, PlanEntry, QuantizeError, SourceDtype,
};
use crate::convert::source_reader::SourceError;

impl Deepseek41Profile {
    pub(super) fn storage(
        self,
        entry: &PlanEntry,
        n_per_row: usize,
    ) -> Result<GgmlType, OrchestratorError> {
        let invalid = |detail: &str| {
            SourceError::InvalidDeepseek41(format!("{}: {}: {detail}", self.name(), entry.name))
        };
        let rank = entry.shape.len();
        let ty = if entry.name.ends_with("_exps.weight") {
            if rank != 3 || entry.source_dtype != SourceDtype::Mxfp4E2M1 {
                return Err(invalid("expected original packed E2M1/E8M0 experts").into());
            }
            GgmlType::MXFP4
        } else if entry.name == "per_layer_token_embd.weight" {
            if rank != 2 || entry.source_dtype != SourceDtype::Fp8E4M3 {
                return Err(invalid("expected original FP8 E4M3/E8M0 Engram tables").into());
            }
            match self {
                Self::Lossless => GgmlType::MXFP8,
                Self::Reduced => GgmlType::Q8_0,
            }
        } else {
            if !matches!(
                entry.source_dtype,
                SourceDtype::BF16 | SourceDtype::F32 | SourceDtype::F16 | SourceDtype::Fp8E4M3
            ) || rank > 2
            {
                return Err(invalid("unsupported dense tensor").into());
            }
            // The folded Engram q*k gate is elementwise state, even at rank 2.
            if rank == 1 || entry.name.ends_with(".engram_gate.weight") {
                GgmlType::F32
            } else {
                match self {
                    Self::Reduced => GgmlType::Q8_0,
                    Self::Lossless if entry.source_dtype == SourceDtype::BF16 => GgmlType::BF16,
                    // Neither F16 mantissas nor all scaled FP8 subnormals fit BF16.
                    Self::Lossless => GgmlType::F32,
                }
            }
        };
        if n_per_row % ty.block_size() != 0 {
            return Err(QuantizeError::NotBlockAligned {
                ggml_type: ty,
                n_per_row,
                block_size: ty.block_size(),
            }
            .into());
        }
        Ok(ty)
    }
}
