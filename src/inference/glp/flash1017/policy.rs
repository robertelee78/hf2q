//! Flash's standard fold policy is distinct from the native envelope.
use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

use super::{VerifiedTarget, ARCH_DEEPSEEK41};
use crate::inference::glp::{
    standard::{Hook, Mode, StandardGlp, Stream},
    CheckpointIdentity, Compatibility,
};

#[derive(Debug)]
pub(crate) struct AdmittedStandard {
    pub(super) standard: StandardGlp,
    pub(super) strengths: BTreeMap<u32, Vec<f32>>,
    pub(super) alpha: f32,
    pub(super) cache_identity: [u8; 32],
}

impl AdmittedStandard {
    pub(super) fn admit(bytes: &[u8], target: &VerifiedTarget, dose: Option<f32>) -> Result<Self> {
        let standard = StandardGlp::from_bytes(bytes)?;
        let fields = &standard.provenance;
        let text = |key: &str| -> Result<Option<&str>> {
            fields
                .get(key)
                .map(|value| {
                    value
                        .as_str()
                        .with_context(|| format!("{key} must be a string"))
                })
                .transpose()
        };
        let checkpoint = CheckpointIdentity::from_fields(
            fields
                .get("general.base_model.count")
                .is_none_or(|value| value.as_u64() == Some(1)),
            text,
        )?;
        ensure!(
            checkpoint.repository.is_some(),
            "Flash-1214 standard GLP requires an exact base repository"
        );
        ensure!(
            checkpoint.validate_for(target.checkpoint())? == Compatibility::Checkpoint,
            "Flash-1214 standard GLP requires an exact base checkpoint revision"
        );
        if let Some(base) = text("glp.base_model")? {
            ensure!(
                Some(base) == target.checkpoint.repository.as_deref(),
                "glp.base_model differs from selected Flash-1214 checkpoint"
            );
        }
        if let Some(revision) = text("glp.base_revision")? {
            ensure!(
                Some(revision) == target.checkpoint.revision.as_deref(),
                "glp.base_revision differs from selected Flash-1214 checkpoint"
            );
        }
        ensure!(matches!(standard.spec_version, 3 | 4) && !standard.legacy
            && standard.mode == Mode::Project && standard.hook == Hook::HcFoldPreEngram,
            "Flash-1214 standard GLP supports only v3/v4 project/hc_fold_pre_engram with its paired attention writer");
        ensure!(
            target.hidden == 5120 && standard.width == target.hidden as usize,
            "Flash-1214 standard GLP requires H-wide directions (hidden=5120)"
        );
        let stream = standard.stream_convention.unwrap_or(Stream::Mean);
        ensure!(
            stream == Stream::Mean,
            "Flash-1214 fold requires the arithmetic mean stream convention, not {stream:?}"
        );
        ensure!(
            standard
                .directions
                .iter()
                .all(|row| (1..40).contains(&row.coordinate.layer)),
            "Flash-1214 fold GLP layer coverage must be within 1..40 (zero-based backbone layers)"
        );
        ensure!(
            standard.layer_scales.keys().all(|layer| standard
                .directions
                .iter()
                .any(|row| row.coordinate.layer == *layer)),
            "GLP layer scale names an uncovered layer"
        );
        let alpha = dose
            .or(standard.alpha_default)
            .context("standard project GLP needs a declared or explicit effective dose")?;
        ensure!(alpha.is_finite(), "standard GLP dose must be finite");
        let mut strengths = BTreeMap::new();
        for row in standard
            .directions
            .iter()
            .filter(|row| row.coordinate.direction == 0)
        {
            let layer = row.coordinate.layer;
            let scale = standard.layer_scales.get(&layer).copied().unwrap_or(1.0);
            let values = standard
                .dir_scales
                .iter()
                .map(|direction| alpha * *direction * scale)
                .collect::<Vec<_>>();
            ensure!(
                values.iter().all(|value| value.is_finite()),
                "effective GLP dose overflows float32 at layer {layer}"
            );
            strengths.insert(layer, values);
        }
        let mut hash = Sha256::new();
        hash.update(b"hf2q.flash1214.standard.fold-paired-writer.v1\0");
        hash.update(standard.file_sha256.as_bytes());
        hash.update(standard.policy_sha256.as_bytes());
        for identity in [
            ARCH_DEEPSEEK41,
            target.checkpoint.repository.as_deref().unwrap(),
            target.checkpoint.revision.as_deref().unwrap(),
            "hc_fold_pre_engram",
            "mean",
        ] {
            hash.update((identity.len() as u64).to_le_bytes());
            hash.update(identity.as_bytes());
        }
        hash.update(40u32.to_le_bytes());
        hash.update(target.hidden.to_le_bytes());
        hash.update(4u32.to_le_bytes());
        hash.update(alpha.to_bits().to_le_bytes());
        for (&layer, values) in &strengths {
            hash.update(layer.to_le_bytes());
            for value in values {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        Ok(Self {
            standard,
            strengths,
            alpha,
            cache_identity: hash.finalize().into(),
        })
    }

    pub(super) fn resident_bytes(&self) -> Result<u64> {
        // Conservative load-time peak: decoded raw banks + uploaded banks,
        // and host/device bias and effective-dose arrays. No probe copy when
        // probes are absent: the GPU reader aliases the direction bank.
        let raw = self
            .standard
            .directions
            .iter()
            .chain(&self.standard.probes)
            .try_fold(0u64, |total, row| {
                total
                    .checked_add(row.values.len() as u64)
                    .context("GLP bank size overflow")
            })?;
        let arrays = (self.strengths.len() as u64)
            .checked_mul(u64::from(self.standard.rank))
            .and_then(|n| n.checked_mul(2))
            .context("GLP bias/dose size overflow")?;
        raw.checked_add(arrays)
            .and_then(|n| n.checked_mul(8))
            .context("GLP resident size overflow")
    }

    pub(super) fn coefficient_bytes(&self, rows: u64, slots: u32) -> Result<u64> {
        rows.checked_mul(u64::from(slots))
            .and_then(|n| n.checked_mul(self.strengths.len() as u64))
            .and_then(|n| n.checked_mul(u64::from(self.standard.rank)))
            .and_then(|n| n.checked_mul(4))
            .context("GLP coefficient scratch size overflow")
    }

    pub(super) fn report(&self) -> serde_json::Value {
        let mut report = self.standard.report();
        report["effective_alpha"] = serde_json::json!(self.alpha);
        report["dose_domain"] = serde_json::json!("finite_signed");
        report["resolved_stream_convention"] = serde_json::json!(Stream::Mean);
        report["effective_policy_sha256"] = serde_json::json!(hex::encode(self.cache_identity));
        report["paired_attention_writer"] = serde_json::json!(true);
        report["target_architecture"] = serde_json::json!(ARCH_DEEPSEEK41);
        let checkpoint = super::flash1017_checkpoint();
        report["checkpoint"] = serde_json::json!({
            "repository": checkpoint.repository, "revision": checkpoint.revision,
            "source_inventory_verified": true,
        });
        report
    }
}

/// Namespace dispatch, not trial parsing: any native declaration is native
/// only, including unsupported native keys. Never retry semantic failures.
pub(super) fn native_namespace(bytes: &[u8]) -> Result<bool> {
    use crate::inference::glp::reader::Reader;
    fn string<'a>(reader: &mut Reader<'a>) -> Result<&'a str> {
        let len = reader.u64()?;
        ensure!(
            len <= 16 * 1024 * 1024,
            "GLP metadata string exceeds budget"
        );
        Ok(std::str::from_utf8(reader.take(usize::try_from(len)?)?)?)
    }
    fn skip(reader: &mut Reader<'_>, kind: u32) -> Result<()> {
        match kind {
            0 | 1 | 7 => {
                reader.take(1)?;
            }
            2 | 3 => {
                reader.take(2)?;
            }
            4..=6 => {
                reader.take(4)?;
            }
            8 => {
                string(reader)?;
            }
            9 => {
                let element = reader.u32()?;
                let count = reader.u64()?;
                ensure!(
                    element <= 12 && element != 9 && count <= 2_000_000,
                    "GLP metadata array exceeds budget or nests arrays"
                );
                for _ in 0..count {
                    skip(reader, element)?;
                }
            }
            10..=12 => {
                reader.take(8)?;
            }
            _ => anyhow::bail!("unknown GGUF metadata type {kind}"),
        }
        Ok(())
    }
    let mut reader = Reader::new(bytes);
    ensure!(
        reader.take(4)? == b"GGUF" && reader.u32()? == 3,
        "GLP needs GGUF v3"
    );
    let tensors = reader.u64()?;
    let count = reader.u64()?;
    ensure!(
        (1..=4096).contains(&tensors) && count <= 4096,
        "GLP GGUF count exceeds budget"
    );
    for _ in 0..count {
        let key = string(&mut reader)?;
        if key.starts_with("hf2q.glp.") {
            return Ok(true);
        }
        let kind = reader.u32()?;
        skip(&mut reader, kind)?;
    }
    Ok(false)
}
