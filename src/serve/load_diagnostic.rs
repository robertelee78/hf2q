//! Public diagnostics for model-load failures.
//!
//! Loader errors may contain operator paths, credentials embedded in URLs, or
//! other internal context. HTTP responses therefore expose only typed,
//! allow-listed details while the complete causal chain remains in server
//! logs.

use std::fmt;

use crate::inference::glp::GlpLoadError;
use crate::serve::multi_model::HotSwapError;

const MAX_PUBLIC_TENSOR_NAME_BYTES: usize = 160;

/// Typed cause emitted when the native loader requires a tensor that the
/// selected GGUF does not contain.
#[derive(Debug)]
pub(crate) struct MissingGgufTensor {
    tensor: String,
}

impl MissingGgufTensor {
    pub(crate) fn new(tensor: impl Into<String>) -> Self {
        Self {
            tensor: tensor.into(),
        }
    }

    fn public_tensor(&self) -> Option<&str> {
        let tensor = self.tensor.as_str();
        (!tensor.is_empty()
            && tensor.len() <= MAX_PUBLIC_TENSOR_NAME_BYTES
            && tensor
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')))
        .then_some(tensor)
    }
}

impl fmt::Display for MissingGgufTensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "required tensor '{}' is missing from GGUF",
            self.tensor
        )
    }
}

impl std::error::Error for MissingGgufTensor {}

/// A detail that is safe to reflect across the authenticated HTTP boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PublicLoadDiagnostic {
    MissingRequiredTensor(String),
    /// ADR-053: the server's `--glp` vector cannot be used with this model.
    GlpUnsupportedArchitecture(String),
    GlpUnusable(Option<String>),
    LoaderRejected,
    FileMetadataUnavailable,
}

impl fmt::Display for PublicLoadDiagnostic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingRequiredTensor(tensor) => write!(
                formatter,
                "selected GGUF is missing required tensor '{tensor}'"
            ),
            Self::GlpUnsupportedArchitecture(architecture) => write!(
                formatter,
                "this server applies a GLP steering vector (--glp), and `{architecture}` models \
                 do not support GLP; serve this model from a server started without --glp"
            ),
            Self::GlpUnusable(Some(reason)) => {
                write!(formatter, "this server steers with --glp: {reason}")
            }
            Self::GlpUnusable(None) => write!(
                formatter,
                "this server steers with --glp, and its GLP file cannot be used with the \
                 selected model; the server log has the reason"
            ),
            Self::LoaderRejected => write!(
                formatter,
                "model loader rejected selected GGUF; inspect server diagnostics"
            ),
            Self::FileMetadataUnavailable => write!(
                formatter,
                "cannot inspect selected GGUF file metadata; inspect server diagnostics"
            ),
        }
    }
}

pub(crate) fn public_hotswap_diagnostic(error: &HotSwapError) -> PublicLoadDiagnostic {
    match error {
        HotSwapError::LoaderFailed(error) => error
            .chain()
            .find_map(|cause| cause.downcast_ref::<GlpLoadError>())
            .map(public_glp_diagnostic)
            .or_else(|| {
                error
                    .chain()
                    .find_map(|cause| cause.downcast_ref::<MissingGgufTensor>())
                    .and_then(MissingGgufTensor::public_tensor)
                    .map(|tensor| PublicLoadDiagnostic::MissingRequiredTensor(tensor.to_owned()))
            })
            .unwrap_or(PublicLoadDiagnostic::LoaderRejected),
        HotSwapError::FileSize { .. } => PublicLoadDiagnostic::FileMetadataUnavailable,
        HotSwapError::PoolRefused(_) => PublicLoadDiagnostic::LoaderRejected,
    }
}

fn public_glp_diagnostic(error: &GlpLoadError) -> PublicLoadDiagnostic {
    match error {
        GlpLoadError::UnsupportedArchitecture { architecture, .. }
            if !architecture.is_empty()
                && architecture.len() <= 64
                && architecture
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')) =>
        {
            PublicLoadDiagnostic::GlpUnsupportedArchitecture(architecture.clone())
        }
        _ => PublicLoadDiagnostic::GlpUnusable(error.public_reason().map(str::to_owned)),
    }
}

/// Full diagnostic for local server logs only.
pub(crate) fn private_hotswap_diagnostic(error: &HotSwapError) -> String {
    match error {
        HotSwapError::LoaderFailed(error) => format!("{error:#}"),
        HotSwapError::FileSize { path, source } => {
            format!("cannot read GGUF size at {}: {source}", path.display())
        }
        HotSwapError::PoolRefused(error) => error.to_string(),
    }
}
