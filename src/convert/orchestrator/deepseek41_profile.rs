//! ADR-066 C8. Never delegate a whole-model profile to a size-based fallback.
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
            self.expert_type(&entry.name)
        } else if entry.name == "per_layer_token_embd.weight" {
            if rank != 2 || entry.source_dtype != SourceDtype::Fp8E4M3 {
                return Err(invalid("expected original FP8 E4M3/E8M0 Engram tables").into());
            }
            self.engram().ggml_type()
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
                // The hyper-connection and router matrices steer every layer
                // and cost an IQ file only 0.2 GB more, so those keep them exact.
                let steering = [
                    ".hc_attn_fn.weight",
                    ".hc_ffn_fn.weight",
                    ".ffn_gate_inp.weight",
                ]
                .iter()
                .any(|name| entry.name.ends_with(name));
                match self {
                    Self::Reduced => GgmlType::Q8_0,
                    Self::Iq3 | Self::Iq2 if !steering => GgmlType::Q8_0,
                    _ if entry.source_dtype == SourceDtype::BF16 => GgmlType::BF16,
                    // Neither F16 mantissas nor all scaled FP8 subnormals fit BF16.
                    _ => GgmlType::F32,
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
