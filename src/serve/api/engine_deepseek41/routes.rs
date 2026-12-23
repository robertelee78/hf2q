//! Resolve once per load. Header eligibility is not an admission decision.
use std::ffi::OsStr;

use anyhow::{bail, ensure, Result};

use super::{g6, Execution};
use crate::inference::{
    models::{
        deepseek4::resource_admission::ScratchEnvelope,
        route_default::{Resolved, RouteAudit, RouteSource},
    },
};

#[derive(Clone, Copy)]
pub(super) struct Routes {
    pub execution: Resolved<Execution>,
    pub speculation: Resolved<bool>,
    reason: &'static str,
}

impl Routes {
    pub fn resolve(layers: u32, draft: Option<&str>, serving: bool) -> Result<Self> {
        // The fast graph depends on geometry and host, never on who made the
        // file. Drafting needs a drafter for this checkpoint, from anyone.
        let fast = serving && layers == 40 && g6::host_matches();
        Self::select(
            layers,
            fast,
            draft,
            std::env::var_os("HF2Q_DEEPSEEK41_EXECUTION").as_deref(),
            std::env::var_os("HF2Q_DEEPSEEK41_SPECULATION").as_deref(),
        )
    }

    fn select(
        layers: u32,
        qualified: bool,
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
        let (speculation, reason) = match spec {
            Some(v) if v == "off" => (Resolved::environment(false), "explicit-off"),
            Some(v) if v == "dspark" => {
                ensure!(
                    draft.is_some(),
                    "DSpark requires a bound lossless companion"
                );
                (Resolved::environment(true), "explicit-dspark")
            }
            Some(_) => bail!("HF2Q_DEEPSEEK41_SPECULATION must be off or dspark"),
            None if !qualified => (Resolved::fallback(false), "requires-1214-c9a-ultra-512g"),
            None if execution.value != Execution::Served => {
                (Resolved::fallback(false), "diagnostic-target")
            }
            None if draft.is_none() => (Resolved::fallback(false), "no-drafter"),
            None => (Resolved::default_value(true), "dspark"),
        };
        Ok(Self {
            execution,
            speculation,
            reason,
        })
    }

    pub fn automatic_draft(self) -> bool {
        self.speculation.source == RouteSource::Default && self.speculation.value
    }

    pub fn exclusion(
        self,
        e: ScratchEnvelope,
        graft: bool,
        persistent: bool,
    ) -> Option<&'static str> {
        if !self.automatic_draft() {
            return None;
        }
        if graft || persistent {
            return Some("modifiers-or-persistence-not-qualified");
        }
        // Verification needs six rows of its own; the worker takes four slots.
        if !(1..=4).contains(&e.slots) || e.prefill_rows < 64 || !g6::retained() {
            return Some("needs-one-to-four-slots-and-retained-references");
        }
        None
    }

    pub fn fallback(&mut self, reason: &'static str) {
        debug_assert!(self.automatic_draft());
        self.speculation = Resolved::fallback(false);
        self.reason = reason;
    }

    /// Why a drafter that would have run by default was left out.
    pub fn dropped_draft(self) -> Option<&'static str> {
        (self.speculation == Resolved::fallback(false)).then_some(self.reason)
    }

    pub fn validate_device(self, device: &str) -> Result<()> {
        ensure!(
            (self.execution.source != RouteSource::Default && !self.automatic_draft())
                || device == g6::CHIP,
            "Flash-1214 automatic serving profile does not cover device {device}"
        );
        Ok(())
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
        vec![
            RouteAudit::new(
                "deepseek41_execution",
                target,
                self.execution.source.as_str(),
            ),
            RouteAudit::new("deepseek41_speculation", draft, source),
            RouteAudit::new("deepseek41_speculation_reason", self.reason, source),
        ]
    }
}
