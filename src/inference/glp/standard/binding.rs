//! Static evaluation of the existing binder, not a standard-to-native adapter.
use crate::inference::glp::envelope::{Envelope, Target};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BindingVerdict {
    NotEvaluated,
    Supported,
    Refused,
}

impl BindingVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotEvaluated => "not_evaluated",
            Self::Supported => "supported",
            Self::Refused => "refused",
        }
    }
}

#[derive(Debug, Serialize)]
pub struct BindingReport {
    pub verdict: BindingVerdict,
    /// Inspection never creates a serving engine or grants execution authority.
    pub execution_admitted: bool,
    pub reason: String,
}

impl BindingReport {
    pub fn not_evaluated() -> Self {
        Self {
            verdict: BindingVerdict::NotEvaluated,
            execution_admitted: false,
            reason:
                "no model supplied; format inspection does not bind a target or enable a runtime"
                    .into(),
        }
    }

    pub fn refused(reason: impl Into<String>) -> Self {
        Self {
            verdict: BindingVerdict::Refused,
            execution_admitted: false,
            reason: reason.into(),
        }
    }

    /// Pass the original vector bytes to the unchanged static envelope/family
    /// binder. No directions, operation or coordinates are reconstructed, no
    /// format fallback is attempted, and no device or weights are allocated.
    /// The target must come from the selected model's actual metadata/config,
    /// never from declarations in the vector. A supported verdict is only the
    /// existing GLP binding contract, not whole-model serving qualification.
    pub fn evaluate(bytes: &[u8], target: &Target<'_>) -> Self {
        match Envelope::read(bytes, target, None) {
            Ok(_) => Self {
                verdict: BindingVerdict::Supported,
                execution_admitted: false,
                reason: "existing static GLP checkpoint, family, site, dimensions and dose rules passed; model readiness and execution are not evaluated".into(),
            },
            Err(error) => Self::refused(format!("{error:#}")),
        }
    }
}
