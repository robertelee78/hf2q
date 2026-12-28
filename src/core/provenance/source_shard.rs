//! `SourceShard` + `compute_source_bundle_sha256` — the canonical
//! source-bundle hash inputs for GGUF provenance binding.
//!
//! Migrated 2026-05-16 from `src/serve/cache.rs` as part of the v0.1.0
//! workspace split (B1.3b).  Migration was gated on B1.3a (integrity
//! types into core) because `SourceShard::from_integrity` needs
//! `crate::core::integrity::ShardIntegrity`.
//!
//! Now that both types are in core, the cache (in serve/) and the
//! GGUF writer (in backends/, the convert side) can share the
//! provenance-binding contract without depending on each other's
//! crate-level modules.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::time::SystemTime;

use crate::core::integrity::ShardIntegrity;

/// One per-shard integrity record persisted into the cache manifest.
/// Mirrors [`crate::core::integrity::ShardIntegrity`] in JSON shape so
/// the two surfaces stay aligned and the `from_integrity` adapter is a
/// memberwise copy + a `verified_at_secs` stamp.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SourceShard {
    pub filename: String,
    pub bytes: u64,
    /// Lowercase hex SHA-256 from HF's `x-linked-etag` (LFS-managed
    /// shards only).  `None` for non-LFS files (config.json,
    /// tokenizer.json) — see [`crate::core::integrity`] module docs.
    pub sha256: Option<String>,
    /// Raw etag as returned by HF (LFS sha256 hex when LFS, Git-style
    /// blob SHA-1 otherwise) — kept verbatim for traceability.
    pub hf_etag: String,
    pub is_lfs: bool,
    /// Wall-clock seconds-since-epoch when this record was added.
    pub verified_at_secs: u64,
}

impl SourceShard {
    /// Adapter from the integrity-side struct.  Stamps `verified_at_secs`
    /// at adapter time so the cache's clock is the canonical timestamp.
    pub fn from_integrity(value: &ShardIntegrity) -> Self {
        Self {
            filename: value.filename.clone(),
            bytes: value.bytes,
            sha256: value.sha256.clone(),
            hf_etag: value.hf_etag.clone(),
            is_lfs: value.is_lfs,
            verified_at_secs: secs_since_epoch(),
        }
    }
}

fn secs_since_epoch() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Compute a deterministic source-bundle SHA-256 from a list of source
/// shards — ADR-005 Phase 4 iter-207 (provenance reader).
///
/// The result is the lowercase-hex SHA-256 of `"<filename>:<sha256-hex>\n"`
/// for every shard whose `sha256` is `Some(_)`, sorted by filename.  This
/// is the canonical "source-bundle hash" that a hf2q-emitted GGUF carries
/// as `hf2q.source_sha256` (writer side schedules behind ADR-014 P7).
/// The reader cross-verifies the GGUF's claim against this computed
/// value so a hf2q-origin GGUF can short-circuit the per-load 30 GB
/// integrity re-check.
///
/// Returns `None` when nothing in the shard list is hashable — i.e. the
/// list is empty (local-source path / `--no-integrity`) or every shard
/// is `is_lfs=false` (non-LFS files like `config.json`/`tokenizer.json`,
/// which don't carry a usable SHA-256).  Callers treat `None` as
/// "provenance binding unavailable; cannot short-circuit".
///
/// Determinism: filenames are compared byte-wise (`Ord` on `String`),
/// duplicates are kept (the reduction is stable under the same input),
/// and the trailing `\n` after the last entry is preserved so two lists
/// that differ only in shard order produce the same bundle SHA.
///
/// Algorithm is self-contained and matches the future writer's emit
/// path (no shared crate state needed).  Uppercase hex inputs are
/// lowercased before hashing so a writer that uppercases never breaks
/// reader cross-verification.
pub fn compute_source_bundle_sha256(shards: &[SourceShard]) -> Option<String> {
    let mut entries: Vec<(&str, String)> = shards
        .iter()
        .filter_map(|s| {
            s.sha256
                .as_ref()
                .map(|h| (s.filename.as_str(), h.to_ascii_lowercase()))
        })
        .collect();
    if entries.is_empty() {
        return None;
    }
    entries.sort_by(|a, b| a.0.cmp(b.0));
    let mut hasher = Sha256::new();
    for (filename, sha) in &entries {
        hasher.update(filename.as_bytes());
        hasher.update(b":");
        hasher.update(sha.as_bytes());
        hasher.update(b"\n");
    }
    Some(hex::encode(hasher.finalize()))
}
