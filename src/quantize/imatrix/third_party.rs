//! Imatrix files given with `--imatrix`: any file that fits the model is used.
//! The compiled digest only tells which one is hf2q's own Flash-1214 calibration.

use std::{collections::BTreeMap, path::Path};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{snapshot_file, ImatrixData, ImatrixError};

const C7B: &str = include_str!("../../../docs/research/ADR-066-c7b-1214-results.json");
const C7B_ORIGIN: &str = concat!(
    "https://github.com/robertelee78/hf2q/blob/192b4c55fba09170748ba9a59aae422431ae5520/",
    "docs/research/ADR-066-c7b-1214-results.json"
);

#[derive(Deserialize)]
struct NativeLock<'a> {
    imatrix_bytes: u64,
    #[serde(borrow)]
    report: Collection<'a>,
    #[serde(borrow)]
    audit: Audit<'a>,
}

#[derive(Deserialize)]
struct Collection<'a> {
    imatrix_sha256: &'a str,
}

#[derive(Deserialize)]
struct Audit<'a> {
    sha256: &'a str,
}

impl NativeLock<'_> {
    fn matches(&self, bytes: u64, sha256: &str) -> bool {
        self.imatrix_bytes == bytes && self.report.imatrix_sha256 == sha256
    }
}

static NATIVE: std::sync::LazyLock<serde_json::Result<NativeLock<'static>>> =
    std::sync::LazyLock::new(|| serde_json::from_str(C7B));
static C7B_DIGEST: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| hex::encode(Sha256::digest(C7B.as_bytes())));

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ImatrixInputReceipt {
    pub sha256: String,
    pub bytes: u64,
    pub origin_url: String,
    pub datasets: Vec<String>,
    pub reference_lock_sha256: String,
    /// The IQ profile was not made with hf2q's own calibration of these weights.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub interim: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bindings: Vec<ImatrixBindingReceipt>,
}

impl ImatrixInputReceipt {
    pub(crate) fn is_native_1214(&self) -> bool {
        NATIVE.as_ref().is_ok_and(|lock| {
            lock.matches(self.bytes, &self.sha256)
                && self.sha256 == lock.audit.sha256
                && self.reference_lock_sha256 == *C7B_DIGEST
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ImatrixBindingReceipt {
    pub source_tensor: String,
    pub target_tensor: String,
    pub start_row: usize,
    pub rows: usize,
    pub n_per_row: usize,
    pub n_mat: usize,
    pub codec: String,
    pub counts: Vec<i64>,
    pub disposition: String,
}

#[derive(Debug, Clone)]
pub(crate) struct ImatrixTarget {
    pub name: String,
    pub n_per_row: usize,
    pub n_mat: usize,
}

fn invalid(detail: impl Into<String>) -> ImatrixError {
    ImatrixError::Parse {
        detail: detail.into(),
    }
}

pub(crate) fn load(path: &Path) -> Result<(ImatrixData, ImatrixInputReceipt), ImatrixError> {
    let native = NATIVE
        .as_ref()
        .map_err(|e| invalid(format!("invalid compiled C7b receipt: {e}")))?;
    if native.report.imatrix_sha256 != native.audit.sha256 {
        return Err(invalid("C7b collection and audit disagree"));
    }
    let snapshot = snapshot_file(path)?;
    let own = native.matches(snapshot.bytes, &snapshot.sha256);
    let data = ImatrixData::load_from_snapshot(path, &snapshot)?;
    let receipt = ImatrixInputReceipt {
        sha256: snapshot.sha256,
        bytes: snapshot.bytes,
        origin_url: if own { C7B_ORIGIN.into() } else { String::new() },
        datasets: data.loaded.datasets.clone(),
        reference_lock_sha256: if own { C7B_DIGEST.clone() } else { String::new() },
        interim: false,
        bindings: Vec::new(),
    };
    Ok((data, receipt))
}

/// Validate every imported entry without relabeling, dropping, or averaging any matrix.
pub(crate) fn validate_targets(
    data: &ImatrixData,
    targets: &[ImatrixTarget],
) -> Result<(), ImatrixError> {
    let mut by_name = BTreeMap::new();
    for target in targets {
        if target.name.is_empty()
            || target.n_per_row == 0
            || target.n_mat == 0
            || target.n_per_row.checked_mul(target.n_mat).is_none()
            || by_name.insert(target.name.as_str(), target).is_some()
        {
            return Err(invalid(format!(
                "invalid or duplicate imatrix target {}",
                target.name
            )));
        }
    }
    if data.loaded.registry.is_empty() {
        return Err(invalid("empty imported imatrix registry"));
    }
    for (name, acc) in data.loaded.registry.iter() {
        let target = by_name
            .get(name)
            .ok_or_else(|| invalid(format!("the imatrix does not fit this model: the model has no {name}")))?;
        if acc.name != name
            || acc.n_per_row != target.n_per_row
            || acc.n_mat != target.n_mat
            || acc.n_per_row.checked_mul(acc.n_mat) != Some(acc.values.len())
            || acc.counts.len() != acc.n_mat
        {
            return Err(invalid(format!(
                "the imatrix does not fit this model: {name} is {} wide for {} matrices, the model's is {} wide for {}",
                acc.n_per_row, acc.n_mat, target.n_per_row, target.n_mat
            )));
        }
        if acc.values.iter().any(|v| !v.is_finite() || *v < 0.0)
            || acc.counts.iter().any(|c| *c < 0)
        {
            return Err(invalid(format!(
                "invalid imported imatrix weights/counts for {name}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::imatrix::{write_imatrix, AccumulatorRegistry};
    use std::io::Cursor;

    fn fixture() -> tempfile::NamedTempFile {
        let mut registry = AccumulatorRegistry::new();
        let acc = registry
            .register("blk.0.ffn_gate_exps.weight", 2, 2)
            .unwrap();
        acc.values = vec![1.0, 4.0, 9.0, 16.0];
        acc.counts = vec![2, 3];
        let bytes = write_imatrix(
            Cursor::new(Vec::new()),
            &registry,
            &["first".into(), "second".into(), "third".into()],
            1,
            512,
        )
        .unwrap()
        .into_inner();
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), &bytes).unwrap();
        file
    }

    fn target() -> ImatrixTarget {
        ImatrixTarget {
            name: "blk.0.ffn_gate_exps.weight".into(),
            n_per_row: 2,
            n_mat: 2,
        }
    }

    #[test]
    fn validator_rejects_unknown_dimensions_counts_values_and_empty_registry() {
        let (mut data, _) = load(fixture().path()).unwrap();
        assert!(validate_targets(&data, &[]).is_err());
        for (width, matrices) in [(1, 2), (2, 1), (0, 2), (usize::MAX, 2)] {
            let mut t = target();
            t.n_per_row = width;
            t.n_mat = matrices;
            assert!(validate_targets(&data, &[t]).is_err());
        }
        assert!(validate_targets(&data, &[target(), target()]).is_err());
        for value in [f32::NAN, f32::INFINITY, -1.0] {
            data.loaded.registry.get_mut(&target().name).unwrap().values[0] = value;
            assert!(validate_targets(&data, &[target()]).is_err());
        }
        data.loaded.registry.get_mut(&target().name).unwrap().values[0] = 1.0;
        data.loaded.registry.get_mut(&target().name).unwrap().counts[0] = 0;
        validate_targets(&data, &[target()]).unwrap();
        data.loaded.registry.get_mut(&target().name).unwrap().counts[0] = -1;
        assert!(validate_targets(&data, &[target()]).is_err());
        data.loaded.registry = AccumulatorRegistry::new();
        assert!(validate_targets(&data, &[target()]).is_err());
    }
}
