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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::entries::inkling2_loop::REVISION;
    use crate::inference::spec_decode::dflash2::schema::{
        DFlash2SchemaError, KNOWN_DFLASH2_CHECKPOINTS, QWEN38_DFLASH2,
    };
    use anyhow::ensure;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::{fs, path::PathBuf};

    const D: &str = "incoai/Inkling-2-Mini-DFlash2@4f9088ea66c21f2b99ed657d1941c306b03e84d2";

    #[test]
    fn reviewed_and_unknown_exports_are_distinct_refusals() {
        assert_eq!(
            hex::encode(Sha256::digest(INVESTIGATION)),
            "ae42b27a7f6e955a5ff13172548c6e9abd9de7f9ad954231f9f03fa4a7c14e52"
        );
        let mut incompatible = 0;
        for pin in D2A.candidates.keys() {
            let outcome = refusal(pin);
            match outcome.verdict {
                Verdict::Incompatible => incompatible += 1,
                Verdict::InconclusiveUnadmitted => {}
                Verdict::Unreviewed => panic!("lost reviewed export {pin}"),
            }
            assert!(!outcome.reason.is_empty());
            assert_eq!(refusal(&format!("{pin}0")).verdict, Verdict::Unreviewed);
        }
        assert_eq!((D2A.candidates.len(), incompatible), (104, 5));
        assert_eq!(refusal(D).reason, "D-runtime-only");
        assert_eq!(refusal(D).verdict, Verdict::InconclusiveUnadmitted);
        assert_eq!(
            refusal("incoai/Inkling-2-Mini-DFlash2@main").verdict,
            Verdict::Unreviewed
        );
    }

    #[test]
    fn foreign_exports_fail_family_binding_before_file_access() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let missing = dir.path().join("not-opened");
        let foreign = KNOWN_DFLASH2_CHECKPOINTS
            .iter()
            .map(|p| (p.repository, p.revision));
        for (repo, rev) in foreign.chain([
            (
                "RadixArk/Qwen4-35B-A3B-Dflash2",
                "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
            ),
            (
                "incoai/Qwen4-35B-A3B-DFlash2",
                "c5a9152602aa9af9165e518f1df3aa09688217fe",
            ),
        ]) {
            let error = inspect(&format!("{repo}@{rev}"), &missing, &missing).unwrap_err();
            assert!(
                matches!(
                    error.downcast_ref::<DFlash2SchemaError>(),
                    Some(DFlash2SchemaError::Identity { .. })
                ),
                "{error:#}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires D4s inkling.json and a fresh HF2Q_INKLING_COPY/external destination"]
    fn exact_export_still_refused() -> Result<()> {
        let config = PathBuf::from(std::env::var("HF2Q_DFLASH2_CONFIG_DIR")?).join("inkling.json");
        let dir = PathBuf::from(std::env::var("HF2Q_INKLING_COPY")?).join("external");
        fs::create_dir(&dir)?;
        let (repo, rev) = D.split_once('@').unwrap();
        let descriptor = metadata::inspect(repo, rev, ENTRY.arch, REPO, &config)?;
        let handoff = dir.join("descriptor.json");
        fs::write(&handoff, serde_json::to_vec_pretty(&descriptor)?)?;
        let denied = inspect(D, &config, &handoff)?;
        let original = serde_json::to_value(&descriptor)?;
        ensure!(original["schema_version"] == "hf2q.dflash2-descriptor.v1");
        ensure!(original["source"]["evidence"]["comparison_revision"] == REVISION);
        ensure!(denied.verdict == Verdict::InconclusiveUnadmitted);
        let mut errors = BTreeMap::new();
        for (name, field, value) in [
            (
                "target_revision",
                "/source/evidence/comparison_revision",
                json!("main"),
            ),
            ("draft_revision", "/source/revision", json!("main")),
            (
                "tap_as_slot",
                "/plan/dflash_config/target_layer_ids/1",
                json!(29),
            ),
            ("depth", "/plan/num_target_layers", json!(24)),
            (
                "selector",
                "/plan/dflash_config/selector_softcap_mode",
                json!("before_correction"),
            ),
            ("padded_head", "/plan/vocab_size", json!(200058)),
        ] {
            let mut changed = original.clone();
            *changed
                .pointer_mut(field)
                .context("missing descriptor field")? = value;
            let path = dir.join(format!("{name}.json"));
            fs::write(&path, serde_json::to_vec_pretty(&changed)?)?;
            errors.insert(name, inspect(D, &config, &path).unwrap_err().to_string());
        }
        let q = QWEN38_DFLASH2;
        let bytes = dir.join("qwen38-config.json");
        fs::write(&bytes, q.allocation_config_bytes()?)?;
        let other = metadata::inspect(
            q.repository,
            q.revision,
            q.target_architecture,
            q.target_model,
            &bytes,
        )?;
        let path = dir.join("qwen38-descriptor.json");
        fs::write(&path, serde_json::to_vec_pretty(&other)?)?;
        errors.insert(
            "cross_family",
            inspect(D, &config, &path).unwrap_err().to_string(),
        );
        fs::write(
            dir.join("refusals.json"),
            serde_json::to_vec_pretty(&json!({
                "schema": metadata::VERSION, "pin": D, "refusal": denied,
                "d2a_sha256": hex::encode(Sha256::digest(INVESTIGATION)),
                "candidates": D2A.candidates, "admitted": [], "invalid": errors,
            }))?,
        )?;
        Ok(())
    }
}
