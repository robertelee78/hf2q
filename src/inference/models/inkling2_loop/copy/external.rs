//! D4s inspects metadata, not training authority. The D2a investigation
//! explains refusals; it is NOT a denylist permitting unlisted artifacts.
//! Neither path yields an adapter, weights, taps, or a runtime config.
use crate::arch::entries::inkling2_loop::{ENTRY, REPO};
use crate::inference::spec_decode::dflash2::metadata;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path, sync::LazyLock};

const INVESTIGATION: &[u8] =
    include_bytes!("../../../../../scripts/fixtures/adr070-draft-authority.json");

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Verdict {
    Incompatible,
    InconclusiveUnadmitted,
    #[serde(skip_deserializing)]
    Unreviewed,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Refusal<'a> {
    pub verdict: Verdict,
    pub reason: &'a str,
}

#[derive(Deserialize)]
struct Review<'a> {
    #[serde(borrow)]
    candidates: BTreeMap<&'a str, Refusal<'a>>,
}

static D2A: LazyLock<Review<'static>> = LazyLock::new(|| {
    serde_json::from_slice(INVESTIGATION).expect("ADR-070 D2a compatibility record")
});

/// Exact repo@revision only. A mirror, alias or new export needs new evidence.
pub fn refusal(pin: &str) -> Refusal<'static> {
    D2A.candidates.get(pin).copied().unwrap_or(Refusal {
        verdict: Verdict::Unreviewed,
        reason: "no independently verified Inkling training/export binding",
    })
}

/// Authenticate a DFlash2 handoff against the original config and Inkling
/// family before reporting the research disposition. An invalid handoff is
/// an error; even an exact v1 handoff only explains a refusal.
pub fn inspect(pin: &str, config: &Path, handoff: &Path) -> Result<Refusal<'static>> {
    let (repo, revision) = pin
        .split_once('@')
        .context("expected external repo@revision")?;
    let descriptor = metadata::inspect(repo, revision, ENTRY.arch, REPO, config)?;
    descriptor.readback(handoff)?;
    Ok(refusal(pin))
}
