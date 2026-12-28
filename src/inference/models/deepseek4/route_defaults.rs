//! DeepSeek-V4 default routes (v0.1.30).
//!
//! The three routes of the DeepSeek-V4 release gate (ADR-063 Q4-DS4-RACE,
//! campaign `q4-deepseek4-ds4file-release-gate-v4`) are the defaults:
//! row-exact few-row products, rows steps over token-wise prompt work and
//! batched joint attention cores. Each is bitwise equal to the route it
//! replaces, so the defaults change dispatch counts and never an output
//! bit. Each switch keeps `0` as its kill switch and `1` as the explicit
//! selection; any other value fails the model load, as before.
//!
//! None of the three can refuse an artifact. A product, layer or step the
//! route does not admit keeps its previous route:
//! - row-exact products: `forward_support::row_exact_storage` (storage type
//!   and the stock Q8_0 route of the model's routing policy);
//! - rows steps: `rows_step::token_wise_step_rows` (one-token steps while
//!   joint decode is unavailable for this artifact or process);
//! - batched cores: `joint_decode_rows::batched_cores_admit` (per layer and
//!   step).

use std::ffi::OsStr;

use anyhow::Result;

use crate::inference::models::route_default::{audit_text, Resolved, RouteAudit, AUDIT_TARGET};

use super::joint_decode_rows::AttnCores;
use super::residency::MatvecKernels;
use super::rows_step::{token_wise_step_rows, TailRowsStep};

/// `0` selects `off`, `1` or unset `on`; anything else is an error.
pub(super) fn resolve_zero_one<T>(
    env: &str,
    value: Option<&OsStr>,
    off: T,
    on: T,
) -> Result<Resolved<T>> {
    match value.map(|value| value.to_str()) {
        None => Ok(Resolved::default_value(on)),
        Some(Some("0")) => Ok(Resolved::environment(off)),
        Some(Some("1")) => Ok(Resolved::environment(on)),
        Some(_) => anyhow::bail!("{env} must be 0 or 1 (got {value:?})"),
    }
}

/// The three resolved routes of one model load.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct DefaultRoutes {
    pub(super) matvec: Resolved<MatvecKernels>,
    pub(super) tail_rows_step: Resolved<TailRowsStep>,
    pub(super) attn_cores: Resolved<AttnCores>,
}

impl DefaultRoutes {
    /// Reads the three switches; an invalid value is an error.
    pub(super) fn from_env() -> Result<Self> {
        Ok(Self {
            matvec: MatvecKernels::from_env()?,
            tail_rows_step: TailRowsStep::from_env()?,
            attn_cores: AttnCores::from_env()?,
        })
    }

    /// The three routes as the load banner, the audit line and
    /// `/hf2q/v1/runtime` report them.
    pub(super) fn audit(&self) -> Vec<RouteAudit> {
        vec![
            RouteAudit::new(
                "deepseek_row_exact_matvec",
                format!("{:?}", self.matvec.value),
                self.matvec.source.as_str(),
            ),
            RouteAudit::new(
                "deepseek_tail_rows_step",
                format!("{:?}", self.tail_rows_step.value),
                self.tail_rows_step.source.as_str(),
            ),
            RouteAudit::new(
                "deepseek_batched_attn_cores",
                format!("{:?}", self.attn_cores.value),
                self.attn_cores.source.as_str(),
            ),
        ]
    }

    /// One audit line per model load, visible on a default `hf2q serve`:
    /// each resolved route, whether it is the default or an operator
    /// setting, and what the artifact and process admit.
    /// `joint_unavailable` is the model's `joint_decode_unavailable_reason`:
    /// while it is set, token-wise prompt work runs one-token steps and no
    /// joint step runs, whatever the switches say.
    pub(super) fn log(&self, joint_unavailable: Option<&str>) {
        tracing::info!(
            target: AUDIT_TARGET,
            routes = %audit_text(&self.audit()),
            token_wise_step_rows =
                token_wise_step_rows(self.tail_rows_step.value, joint_unavailable),
            joint_routes = joint_unavailable.unwrap_or("available"),
            "DeepSeek-V4 default routes resolved"
        );
        if let Some(reason) = joint_unavailable {
            if self.tail_rows_step.value == TailRowsStep::On {
                tracing::warn!(
                    reason,
                    "DeepSeek-V4 rows steps are unavailable; token-wise prompt work runs \
                     one-token steps"
                );
            }
        }
    }
}
