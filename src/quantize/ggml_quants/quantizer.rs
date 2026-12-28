//! `Quantizer` trait + `GgmlQuantizer` dispatch struct + factory.
//!
//! All converter encoders share one shape-checked, no-fallback dispatch
//! surface. IQ2_XXS and IQ2_XS additionally require an importance matrix.

use super::error::QuantizeError;
use super::ggml_type::GgmlType;

/// Unified quantizer surface over the native ggml encoder ports.
/// Per ADR Decision §"Quantizer trait": every byte the pipeline emits
/// flows through `quantize`; the type-system enforces no-fallback at
/// the return type (`Result<Vec<u8>, QuantizeError>`).
pub trait Quantizer: Send + Sync {
    fn ggml_type(&self) -> GgmlType;
    fn quantize(
        &self,
        src: &[f32],
        n_per_row: usize,
        imatrix: Option<&[f32]>,
    ) -> Result<Vec<u8>, QuantizeError>;
}

/// Concrete dispatch struct: holds the target type, dispatches at
/// runtime via a single `match` on `self.ty`. Cheaper than a per-type
/// `Box<dyn Quantizer>` for stable, type-known call sites; the factory
/// returns this struct directly.
#[derive(Debug, Clone, Copy)]
pub struct GgmlQuantizer {
    pub ty: GgmlType,
}

impl GgmlQuantizer {
    pub const fn new(ty: GgmlType) -> Self {
        Self { ty }
    }
}

impl Quantizer for GgmlQuantizer {
    fn ggml_type(&self) -> GgmlType {
        self.ty
    }

    fn quantize(
        &self,
        src: &[f32],
        n_per_row: usize,
        imatrix: Option<&[f32]>,
    ) -> Result<Vec<u8>, QuantizeError> {
        let bs = self.ty.block_size();
        if n_per_row % bs != 0 {
            return Err(QuantizeError::NotBlockAligned {
                ggml_type: self.ty,
                n_per_row,
                block_size: bs,
            });
        }
        if src.len() % n_per_row != 0 {
            return Err(QuantizeError::NotRowAligned {
                src_len: src.len(),
                n_per_row,
            });
        }
        if let Some(im) = imatrix {
            if im.len() != n_per_row {
                return Err(QuantizeError::ImatrixLenMismatch {
                    n_per_row,
                    im_len: im.len(),
                });
            }
        }
        if self.ty.requires_imatrix() && imatrix.is_none() {
            return Err(QuantizeError::ImatrixRequired(self.ty));
        }

        Ok(match self.ty {
            GgmlType::Q4_0 => super::q4_0::quantize(src, n_per_row, imatrix),
            GgmlType::Q4_1 => super::q4_1::quantize(src, n_per_row, imatrix),
            GgmlType::Q5_0 => super::q5_0::quantize(src, n_per_row, imatrix),
            GgmlType::Q5_1 => super::q5_1::quantize(src, n_per_row, imatrix),
            GgmlType::Q8_0 => super::q8_0::quantize(src, n_per_row, imatrix)?,
            GgmlType::IQ4_NL => super::iq4_nl::quantize(src, n_per_row, imatrix),
            GgmlType::IQ4_XS => super::iq4_xs::quantize(src, n_per_row, imatrix),
            GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S => super::iq::quantize(self.ty, src, n_per_row, imatrix),
            GgmlType::Q2_K => super::q2_k::quantize(src, n_per_row, imatrix),
            GgmlType::Q3_K => super::q3_k::quantize(src, n_per_row, imatrix),
            GgmlType::Q4_K => super::q4_k::quantize(src, n_per_row, imatrix),
            GgmlType::Q5_K => super::q5_k::quantize(src, n_per_row, imatrix),
            GgmlType::Q6_K => super::q6_k::quantize(src, n_per_row, imatrix),
            // F32/F16/BF16/Q8_1/Q8_K — no Quantizer here. Pass-through
            // types are handled at the dispatcher layer (vision/audio
            // F16, explicit --quant f16/bf16, etc.) per ADR Decision
            // §"Vision / audio tensor patterns".
            other => return Err(QuantizeError::NoQuantizerForType(other)),
        })
    }
}

/// Factory: return a `GgmlQuantizer` for `ty`, or `NoQuantizerForType`
/// if the type has no kernel in this build.
pub fn quantizer_for(ty: GgmlType) -> Result<GgmlQuantizer, QuantizeError> {
    match ty {
        GgmlType::Q4_0
        | GgmlType::Q4_1
        | GgmlType::Q5_0
        | GgmlType::Q5_1
        | GgmlType::Q8_0
        | GgmlType::IQ4_NL
        | GgmlType::IQ4_XS
        | GgmlType::IQ2_XXS
        | GgmlType::IQ2_XS
        | GgmlType::IQ2_S
        | GgmlType::IQ3_XXS
        | GgmlType::IQ3_S
        | GgmlType::Q2_K
        | GgmlType::Q3_K
        | GgmlType::Q4_K
        | GgmlType::Q5_K
        | GgmlType::Q6_K => Ok(GgmlQuantizer::new(ty)),
        other => Err(QuantizeError::NoQuantizerForType(other)),
    }
}
