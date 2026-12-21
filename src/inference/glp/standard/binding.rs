//! Static evaluation of the existing binder, not a standard-to-native adapter.
use super::{Clamp, Mode, StandardGlp, Stream};
use crate::inference::glp::envelope::{Envelope, Target};
use crate::inference::glp::GlpMode;
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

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
    /// Kept distinct: the native reader may accept a file while guessing a
    /// dose that the standard does not declare. No runtime rule is changed.
    pub native_verdict: BindingVerdict,
    /// Inspection never creates a serving engine or grants execution authority.
    pub execution_admitted: bool,
    pub reason: String,
    pub resolved_stream_convention: Option<Stream>,
    /// Static native fields and cross-checked stream policy, included only
    /// after semantic/raw equality; this is not device execution evidence.
    pub identity: Option<serde_json::Value>,
}

impl BindingReport {
    pub fn not_evaluated() -> Self {
        Self {
            verdict: BindingVerdict::NotEvaluated,
            native_verdict: BindingVerdict::NotEvaluated,
            execution_admitted: false,
            reason:
                "no model supplied; format inspection does not bind a target or enable a runtime"
                    .into(),
            resolved_stream_convention: None,
            identity: None,
        }
    }

    pub fn refused(reason: impl Into<String>) -> Self {
        Self {
            verdict: BindingVerdict::Refused,
            native_verdict: BindingVerdict::NotEvaluated,
            execution_admitted: false,
            reason: reason.into(),
            resolved_stream_convention: None,
            identity: None,
        }
    }

    /// Pass original bytes to the unchanged static envelope/family binder,
    /// then compare its actual bound representation to the standard decode.
    /// A native success alone is not evidence of preserved standard semantics.
    /// No conversion, device allocation or family admission widening occurs.
    pub fn evaluate(bytes: &[u8], target: &Target<'_>, standard: &StandardGlp) -> Self {
        let envelope = match Envelope::read(bytes, target, None) {
            Ok(envelope) => envelope,
            Err(error) => {
                let mut report = Self::refused(format!("{error:#}"));
                report.native_verdict = BindingVerdict::Refused;
                return report;
            }
        };
        match checked_identity(&envelope, target, standard) {
            Ok((stream, identity)) => Self {
                verdict: BindingVerdict::Supported,
                native_verdict: BindingVerdict::Supported,
                execution_admitted: false,
                reason: "existing static GLP rules passed and bound operation, site, dose, coordinates and raw tensor bytes match the standard decode; model readiness and execution are not evaluated".into(),
                resolved_stream_convention: Some(stream),
                identity: Some(identity),
            },
            Err(error) => {
                let mut report = Self::refused(format!("standard/native semantic mismatch: {error:#}"));
                report.native_verdict = BindingVerdict::Supported;
                report
            }
        }
    }
}

fn checked_identity(
    envelope: &Envelope,
    target: &Target<'_>,
    standard: &StandardGlp,
) -> Result<(Stream, serde_json::Value)> {
    let native = envelope.vector();
    let mode = match native.mode {
        GlpMode::Add => Mode::Add,
        GlpMode::Project => Mode::Project,
    };
    ensure!(mode == standard.mode, "operation differs");
    ensure!(
        native.hook_point.as_str() == standard.hook.as_str(),
        "apply hook differs"
    );
    ensure!(
        native.derived_at == standard.derived_at,
        "capture site differs"
    );
    ensure!(
        native.rank == standard.rank && native.width == standard.width,
        "rank/width differs"
    );
    let alpha = standard.alpha_default.context(
        "glp.alpha_default is not declared; refusing the native reader's invented project dose",
    )?;
    ensure!(
        native.alpha_default.to_bits() == alpha.to_bits()
            && envelope.alpha().to_bits() == alpha.to_bits(),
        "dose differs"
    );
    ensure!(
        envelope.coordinates().is_none(),
        "standard layer coordinates became native envelope coordinates"
    );
    ensure!(
        standard.rank == 1
            && standard.clamp == Clamp::None
            && standard.probes.is_empty()
            && standard.layer_biases.is_empty()
            && standard.dir_scales.iter().all(|&scale| scale == 1.0)
            && standard.layer_scales.values().all(|&scale| scale == 1.0),
        "native binder does not preserve extended standard policy"
    );
    // Reader-conformance item 12 defaults a legacy H-wide multi-copy
    // residual to mean. The unchanged native mHC binder implements a
    // per-stream projection (bind.rs::BoundGlp::preflight); sharing a
    // direction does not make those interventions equivalent.
    ensure!(
        standard.width == target.hidden as usize,
        "non-H-wide standard directions require an explicit supported stream convention"
    );
    let streams = if standard.hook == super::Hook::ResidualStreamPostLayer {
        target.residual_streams
    } else {
        1
    };
    let stream = if streams > 1 {
        Stream::PerStream
    } else {
        Stream::Single
    };
    let declared_stream = standard.stream_convention.unwrap_or(if streams > 1 {
        Stream::Mean
    } else {
        Stream::Single
    });
    ensure!(
        declared_stream == stream,
        "standard {declared_stream:?} stream convention differs from native {stream:?}; legacy mean and per_stream projections are different interventions"
    );
    ensure!(
        native.layers.len() == standard.directions.len(),
        "direction inventory differs"
    );
    let mut rows = Vec::with_capacity(native.layers.len());
    for ((&layer, values), row) in native.layers.iter().zip(&standard.directions) {
        ensure!(
            row.coordinate.layer == layer && row.coordinate.direction == 0,
            "direction coordinate differs at native layer {layer}"
        );
        ensure!(
            values.len() == row.values.len()
                && values
                    .iter()
                    .zip(&row.values)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "raw direction bytes differ at layer {layer}"
        );
        for index in 0..streams {
            let resolved = envelope
                .direction(layer, index)
                .context("bound layer/stream coordinate is missing")?;
            ensure!(
                resolved.len() == values.len()
                    && resolved
                        .iter()
                        .zip(values)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "bound direction mapping differs at layer {layer}, stream {index}"
            );
        }
        let mut hash = Sha256::new();
        for value in values {
            hash.update(value.to_le_bytes());
        }
        let digest = hex::encode(hash.finalize());
        ensure!(
            digest == row.sha256,
            "raw tensor digest differs at layer {layer}"
        );
        rows.push(serde_json::json!({"layer": layer, "direction": 0, "sha256": digest}));
    }
    Ok((
        stream,
        serde_json::json!({
            "mode": mode, "hook": native.hook_point.as_str(), "derived_at": native.derived_at,
            "rank": native.rank, "width": native.width, "alpha_default": native.alpha_default,
            "alpha": envelope.alpha(), "coverage": native.layers.keys().collect::<Vec<_>>(),
            "stream_convention": stream, "directions": rows,
        }),
    ))
}
