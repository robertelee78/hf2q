//! Resolve once per load. Header eligibility is not an admission decision.
use std::ffi::OsStr;

use anyhow::{bail, ensure, Result};

use super::{g6, Execution};
use crate::inference::models::route_default::{Resolved, RouteAudit, RouteSource};

#[derive(Clone, Copy)]
pub(super) struct Routes {
    pub execution: Resolved<Execution>,
    pub speculation: Resolved<bool>,
    reason: &'static str,
    /// Set when only the publisher's own dense matrices fit.
    pub stored_dense: bool,
    /// Set when only the experts that the drafter picks most fit.
    pub busiest_draft: bool,
}

impl Routes {
    pub fn resolve(layers: u32, draft: Option<&str>, gpu: g6::Gpu) -> Result<Self> {
        // The fast graph depends on geometry and GPU features, never on who
        // made the file. Drafting needs a drafter for this checkpoint.
        let fast = layers == 40 && gpu.served;
        Self::select(
            layers,
            fast,
            gpu.needs_macos,
            draft,
            std::env::var_os("HF2Q_DEEPSEEK41_EXECUTION").as_deref(),
            std::env::var_os("HF2Q_DEEPSEEK41_SPECULATION").as_deref(),
        )
    }

    fn select(
        layers: u32,
        qualified: bool,
        needs_macos: bool,
        draft: Option<&str>,
        execution: Option<&OsStr>,
        spec: Option<&OsStr>,
    ) -> Result<Self> {
        let diagnostic = Execution::Diagnostic { flash: true };
        let execution = match execution {
            None if qualified => Resolved::default_value(Execution::Served),
            None => Resolved::fallback(diagnostic),
            Some(v) if v == "diagnostic" => Resolved::environment(diagnostic),
            Some(v) if v == "served" => {
                ensure!(
                    layers == 40,
                    "served CED requires the full Flash-1017 geometry"
                );
                Resolved::environment(Execution::Served)
            }
            _ => bail!("HF2Q_DEEPSEEK41_EXECUTION must be diagnostic or served"),
        };
        let missing = match (needs_macos, qualified) {
            (true, _) => Some("macos-lacks-fast-kernels"),
            (_, false) => Some("gpu-lacks-fast-kernels"),
            _ => None,
        };
        let (speculation, reason) = match (spec, missing) {
            // On the plain graph, say why it is slow rather than why it does not draft.
            (Some(v), Some(missing)) if v == "off" && execution.value != Execution::Served => {
                (Resolved::environment(false), missing)
            }
            (Some(v), _) if v == "off" => (Resolved::environment(false), "explicit-off"),
            (Some(v), _) if v == "dspark" => {
                ensure!(
                    draft.is_some(),
                    "HF2Q_DEEPSEEK41_SPECULATION=dspark needs a DSpark drafter that fits this model"
                );
                (Resolved::environment(true), "explicit-dspark")
            }
            (Some(_), _) => bail!("HF2Q_DEEPSEEK41_SPECULATION must be off or dspark"),
            (None, Some(missing)) => (Resolved::fallback(false), missing),
            (None, None) if execution.value != Execution::Served => {
                (Resolved::fallback(false), "diagnostic-target")
            }
            (None, None) if draft.is_none() => (Resolved::fallback(false), "no-drafter"),
            (None, None) => (Resolved::default_value(true), "dspark"),
        };
        Ok(Self {
            execution,
            speculation,
            reason,
            stored_dense: false,
            busiest_draft: false,
        })
    }

    pub fn automatic_draft(self) -> bool {
        self.speculation.source == RouteSource::Default && self.speculation.value
    }

    pub fn exclusion(self, graft: bool) -> Option<&'static str> {
        if !self.automatic_draft() {
            return None;
        }
        if graft {
            return Some("graft-not-qualified");
        }
        if !g6::retained() {
            return Some("needs-retained-references");
        }
        None
    }

    pub fn fallback(&mut self, reason: &'static str) {
        self.speculation = Resolved::fallback(false);
        self.reason = reason;
    }

    pub fn audit(self) -> Vec<RouteAudit> {
        let target = if self.execution.value == Execution::Served {
            "served"
        } else {
            "diagnostic"
        };
        let draft = if self.speculation.value {
            "dspark"
        } else {
            "off"
        };
        let source = self.speculation.source.as_str();
        let mut routes = vec![
            RouteAudit::new(
                "deepseek41_execution",
                target,
                self.execution.source.as_str(),
            ),
            RouteAudit::new("deepseek41_speculation", draft, source),
            RouteAudit::new("deepseek41_speculation_reason", self.reason, source),
        ];
        if self.stored_dense {
            routes.push(RouteAudit::new("deepseek41_dense", "stored", "fallback"));
        }
        if self.speculation.value && self.busiest_draft {
            routes.push(RouteAudit::new("deepseek41_draft_experts", "busiest", "fallback"));
        }
        routes
    }
}
