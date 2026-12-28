//! Compile-bound admission for explicit Flash-1214 calibration inputs.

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
    /// C9b: an IQ model calibrated with third-party data is for local comparison only.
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
    // Only checked-in, compile-bound bytes supply the production trust anchor.
    let native = NATIVE
        .as_ref()
        .map_err(|e| invalid(format!("invalid compiled C7b receipt: {e}")))?;
    if native.report.imatrix_sha256 != native.audit.sha256 {
        return Err(invalid("C7b collection and audit disagree"));
    }
    let snapshot = snapshot_file(path)?;
    if native.matches(snapshot.bytes, &snapshot.sha256) {
        return authenticate(
            path,
            snapshot,
            native.report.imatrix_sha256,
            native.imatrix_bytes,
            C7B_ORIGIN.into(),
            C7B_DIGEST.clone(),
        );
    }
    // Unsloth's file holds one 32768-wide sum for the grouped attn_output_a
    // matrices, whose rows are 4096 wide, so it never fitted this model.
    Err(invalid(format!(
        "{} is not hf2q's Flash-1214 calibration, the only imatrix V4.1 conversion accepts \
         (expected SHA256 {}, got {})",
        path.display(), native.report.imatrix_sha256, snapshot.sha256
    )))
}

fn authenticate(
    path: &Path,
    snapshot: super::ImatrixSnapshot,
    expected_sha256: &str,
    expected_bytes: u64,
    origin_url: String,
    reference_lock_sha256: String,
) -> Result<(ImatrixData, ImatrixInputReceipt), ImatrixError> {
    // No untrusted GGUF header parsing or payload allocation precedes this check.
    if snapshot.bytes != expected_bytes || snapshot.sha256 != expected_sha256 {
        return Err(invalid(format!(
            "{}: imatrix identity mismatch: expected locked Flash-1214 calibration, got {} bytes SHA256 {}",
            path.display(), snapshot.bytes, snapshot.sha256)));
    }
    let data = ImatrixData::load_from_snapshot(path, &snapshot)?;
    let receipt = ImatrixInputReceipt {
        sha256: snapshot.sha256,
        bytes: snapshot.bytes,
        origin_url,
        datasets: data.loaded.datasets.clone(),
        reference_lock_sha256,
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
            .ok_or_else(|| invalid(format!("unknown imported imatrix tensor {name}")))?;
        if acc.name != name
            || acc.n_per_row != target.n_per_row
            || acc.n_mat != target.n_mat
            || acc.n_per_row.checked_mul(acc.n_mat) != Some(acc.values.len())
            || acc.counts.len() != acc.n_mat
        {
            return Err(invalid(format!(
                "imatrix target shape mismatch for {name}: imported ({}, {}), target ({}, {})",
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
