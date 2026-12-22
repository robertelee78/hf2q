//! Resolve once per load. Header eligibility is not an admission decision.
use std::ffi::OsStr;

use anyhow::{bail, ensure, Result};

use super::{g6, Execution};
use crate::inference::{
    glp::flash1017::AUDITED_TEXT,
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
    pub fn resolve(layers: u32, text: &str, draft: Option<&str>, serving: bool) -> Result<Self> {
        // The fast graph depends on geometry and host, never on who made the
        // file. Only automatic drafting is tied to one measured drafter.
        let fast = serving && layers == 40 && g6::host_matches();
        Self::select(
            layers,
            fast,
            draft.filter(|_| text == AUDITED_TEXT),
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
            None if draft != Some(g6::DSPARK) => (Resolved::fallback(false), "unqualified-drafter"),
            None => (Resolved::default_value(true), "qualified-1214-dspark"),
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
        vision: bool,
        glp_qualified: Option<bool>,
        graft: bool,
        persistent: bool,
    ) -> Option<&'static str> {
        if !self.automatic_draft() {
            return None;
        }
        if vision {
            return Some("vision-not-qualified");
        }
        if graft || persistent || glp_qualified == Some(false) {
            return Some("modifiers-or-persistence-not-qualified");
        }
        if e.prefill_rows != 2048 || !g6::retained() {
            return Some("requires-2048-rows-and-retained-references");
        }
        match (e.slots, e.context_tokens) {
            (1, 8192 | 81_920 | 262_144) | (4, 8192 | 262_144 | 524_288 | 1_048_576) => None,
            _ => Some("slots-or-context-not-qualified"),
        }
    }

    pub fn fallback(&mut self, reason: &'static str) {
        debug_assert!(self.automatic_draft());
        self.speculation = Resolved::fallback(false);
        self.reason = reason;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_glp_requires_its_exact_composition() {
        let automatic = Routes::select(40, true, Some(g6::DSPARK), None, None).unwrap();
        let e = ScratchEnvelope {
            slots: 4,
            context_tokens: 1_048_576,
            prefill_rows: 2048,
        };
        assert_eq!(
            automatic.exclusion(e, false, Some(true), false, false),
            None
        );
        for (vision, glp, graft, persistent) in [
            (true, Some(true), false, false),
            (false, Some(false), false, false),
            (false, Some(true), true, false),
            (false, Some(true), false, true),
        ] {
            assert!(automatic
                .exclusion(e, vision, glp, graft, persistent)
                .is_some());
        }
        // Wrong GLP geometry/artifacts are rejected by the shared scratch
        // authority even if they are otherwise qualified for plain DSpark.
        for changed in [
            ScratchEnvelope { slots: 1, ..e },
            ScratchEnvelope {
                context_tokens: 524_288,
                ..e
            },
            ScratchEnvelope {
                prefill_rows: 8192,
                ..e
            },
        ] {
            assert!(automatic
                .exclusion(changed, false, Some(false), false, false)
                .is_some());
        }
    }

    #[test]
    fn only_implicit_qualified_routes_can_back_off() {
        let resolve = |qualified, draft, exec: Option<&str>, spec: Option<&str>| {
            Routes::select(
                40,
                qualified,
                draft,
                exec.map(OsStr::new),
                spec.map(OsStr::new),
            )
        };
        let draft = Some(g6::DSPARK);
        let mut auto = resolve(true, draft, None, None).unwrap();
        auto.validate_device(g6::CHIP).unwrap();
        assert!(auto.validate_device("Apple M5 Max").is_err());
        auto.fallback("kv-budget");
        assert_eq!(auto.execution.value, Execution::Served);
        assert_eq!(auto.speculation, Resolved::fallback(false));
        for (qualified, draft, exec) in [
            (false, draft, None),
            (true, None, None),
            (true, Some("foreign"), None),
            (true, draft, Some("diagnostic")),
        ] {
            assert!(
                !resolve(qualified, draft, exec, None)
                    .unwrap()
                    .speculation
                    .value
            );
        }
        for (value, enabled) in [("off", false), ("dspark", true)] {
            let r = resolve(true, draft, None, Some(value)).unwrap();
            assert_eq!(r.execution.value, Execution::Served);
            assert_eq!(r.speculation, Resolved::environment(enabled));
            assert!(!r.automatic_draft());
        }
        assert!(resolve(true, None, None, Some("dspark")).is_err());
        assert!(resolve(true, draft, None, Some("unknown")).is_err());
        assert!(resolve(true, draft, Some(""), None).is_err());
    }
}
