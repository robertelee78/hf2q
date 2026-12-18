//! Compile-bound admission for explicit Flash-1214 calibration inputs.

use std::{collections::BTreeMap, path::Path};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{snapshot_file, ImatrixData, ImatrixError};
use crate::input::hf_download::gguf_set::{B2_REPOSITORY, B2_REVISION};

const REFERENCE_LOCK: &str = include_str!("../../../docs/research/adr066-reference-inventory.json");
const MEMBER: &str = "imatrix_unsloth.gguf_file";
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
    let lock: serde_json::Value = serde_json::from_str(REFERENCE_LOCK)
        .map_err(|e| invalid(format!("invalid compiled reference lock: {e}")))?;
    let hub = &lock["hub"]["unsloth"];
    let member = &hub["files"][MEMBER];
    let sha256 = member["lfs_sha256"]
        .as_str()
        .ok_or_else(|| invalid("missing B2 digest"))?;
    let bytes = member["lfs_size"]
        .as_u64()
        .ok_or_else(|| invalid("missing B2 size"))?;
    if hub["repo"] != B2_REPOSITORY || hub["revision"] != B2_REVISION {
        return Err(invalid("invalid B2 imatrix repository binding"));
    }
    if member["size"].as_u64() != Some(bytes) {
        return Err(invalid("B2 imatrix LFS size mismatch"));
    }
    authenticate(
        path,
        snapshot,
        sha256,
        bytes,
        format!("https://huggingface.co/{B2_REPOSITORY}/resolve/{B2_REVISION}/{MEMBER}"),
        format!("{:x}", Sha256::digest(REFERENCE_LOCK.as_bytes())),
    )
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

/// A scoped fixture lock; not compiled into production and never selected by an environment override.
#[cfg(test)]
pub(crate) fn load_fixture(
    path: &Path,
    sha256: &str,
    bytes: u64,
) -> Result<(ImatrixData, ImatrixInputReceipt), ImatrixError> {
    let fixture_lock = format!("hf2q.c7a.fixture.v1\n{sha256}\n{bytes}\n");
    authenticate(
        path,
        snapshot_file(path)?,
        sha256,
        bytes,
        "fixture://c7a".into(),
        format!("{:x}", Sha256::digest(fixture_lock.as_bytes())),
    )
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::imatrix::{write_imatrix, AccumulatorRegistry};
    use std::io::Cursor;

    fn fixture() -> (tempfile::NamedTempFile, Vec<u8>) {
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
        (file, bytes)
    }

    fn target() -> ImatrixTarget {
        ImatrixTarget {
            name: "blk.0.ffn_gate_exps.weight".into(),
            n_per_row: 2,
            n_mat: 2,
        }
    }

    #[test]
    fn fixture_authenticates_before_parse_and_preserves_experts_and_labels() {
        let (file, bytes) = fixture();
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let (data, receipt) = load_fixture(file.path(), &digest, bytes.len() as u64).unwrap();
        assert_eq!(receipt.datasets, ["first", "second", "third"]);
        assert!(!receipt.is_native_1214());
        assert!(load(file.path())
            .unwrap_err()
            .to_string()
            .contains("identity mismatch"));
        assert!(
            load_fixture(file.path(), &"0".repeat(64), bytes.len() as u64)
                .unwrap_err()
                .to_string()
                .contains("identity mismatch")
        );
        let acc = data.loaded.registry.get(&target().name).unwrap();
        assert_eq!(acc.values, [1.0, 4.0, 9.0, 16.0]);
        assert_eq!(acc.counts, [2, 3]);
        validate_targets(&data, &[target()]).unwrap();
        assert!(load_fixture(file.path(), &digest, bytes.len() as u64 + 1)
            .unwrap_err()
            .to_string()
            .contains("identity mismatch"));
        std::fs::write(file.path(), b"not a GGUF").unwrap();
        assert!(load_fixture(file.path(), &digest, bytes.len() as u64)
            .unwrap_err()
            .to_string()
            .contains("identity mismatch"));
        assert!(load(file.path())
            .unwrap_err()
            .to_string()
            .contains("identity mismatch"));
    }

    #[test]
    fn validator_rejects_unknown_dimensions_counts_values_and_empty_registry() {
        let (file, bytes) = fixture();
        let (mut data, _) = load_fixture(
            file.path(),
            &format!("{:x}", Sha256::digest(&bytes)),
            bytes.len() as u64,
        )
        .unwrap();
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

    #[test]
    fn actual_locked_input_when_requested() {
        let Some(path) = std::env::var_os("HF2Q_C7A_IMATRIX_INPUT") else {
            return;
        };
        let (data, receipt) = load(Path::new(&path)).unwrap();
        assert!(!receipt.is_native_1214());
        assert_eq!(
            receipt.sha256,
            "ff73254db4d352d74e3da05565c780946b1633fb4e7320a1261efecb0fda716d"
        );
        assert_eq!(receipt.bytes, 789_183_808);
        assert_eq!(
            receipt.origin_url,
            "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/\
             d84dcdef7b153330554f89c54070152486b12b8f/imatrix_unsloth.gguf_file"
        );
        assert_eq!(
            receipt.datasets,
            ["unsloth_calibration_DeepSeek-V4.1-Flash-1214.txt"]
        );
        assert_eq!(data.tensor_pair_count(), 590);
        assert_eq!((data.loaded.chunk_count, data.loaded.chunk_size), (792, 4096));
        let config: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/deepseek41/config.json"
        ))
        .unwrap();
        let text = &config["text_config"];
        let dim = |name: &str| text[name].as_u64().unwrap() as usize;
        let mut targets = Vec::new();
        for (name, _) in data.loaded.registry.iter() {
            let suffix = if name == "output.weight" {
                name
            } else {
                let (layer, suffix) = name.strip_prefix("blk.").unwrap().split_once('.').unwrap();
                assert!(layer.parse::<usize>().unwrap() < dim("num_hidden_layers"));
                suffix
            };
            let (n_per_row, n_mat) = match suffix {
                "attn_q_b.weight" | "indexer.attn_q_b.weight" => (dim("q_lora_rank"), 1),
                "attn_output_a.weight" => (dim("num_attention_heads") * dim("head_dim"), 1),
                "indexer.attn_k.weight" => (dim("head_dim"), 1),
                "attn_output_b.weight" => (dim("o_groups") * dim("o_lora_rank"), 1),
                "ffn_down_exps.weight" => (dim("moe_intermediate_size"), dim("n_routed_experts")),
                "ffn_gate_exps.weight" | "ffn_up_exps.weight" => {
                    (dim("hidden_size"), dim("n_routed_experts"))
                }
                "ffn_down_shexp.weight" => (dim("moe_intermediate_size"), 1),
                "hc_attn_fn.weight" | "hc_ffn_fn.weight" => {
                    (dim("hc_mult") * dim("hidden_size"), 1)
                }
                "engram_kv.weight" => (
                    (dim("engram_max_ngram_size") - 1)
                        * dim("engram_n_heads")
                        * dim("engram_head_dim"),
                    1,
                ),
                "attn_q_a.weight"
                | "attn_kv.weight"
                | "attn_compressor_gate.weight"
                | "attn_compressor_kv.weight"
                | "ffn_gate_shexp.weight"
                | "ffn_up_shexp.weight"
                | "ffn_gate_inp.weight"
                | "indexer.proj.weight"
                | "output.weight" => (dim("hidden_size"), 1),
                _ => panic!("unmapped pinned input tensor {name}"),
            };
            targets.push(ImatrixTarget {
                name: name.into(),
                n_per_row,
                n_mat,
            });
        }
        validate_targets(&data, &targets).unwrap();
    }
}
