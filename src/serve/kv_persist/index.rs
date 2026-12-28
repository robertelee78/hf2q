//! ADR-017 §A.1 — in-memory `BlockIndex` with restart-recovery scan.
//!
//! `BlockIndex` is a `HashMap<BlockHash, BlockMeta>` behind an
//! `Arc<RwLock<...>>` so it is cheaply cloneable and shared across the
//! eviction path (writer-side) and the prefill path (reader-side).
//!
//! ## Restart recovery (ADR-017 §D8)
//!
//! On `cmd_serve` startup with `--kv-persist PATH`, we walk the cache directory
//! and rebuild the index:
//!
//!   1. Walk `<cache_root>/models/*/kv/*/*.safetensors`.
//!   2. For each file, read the [`format::EnvelopeHeader`] and validate
//!      `format_version == CURRENT_FORMAT_VERSION.0`.
//!   3. Stat the file for `mtime` + `bytes_on_disk`.
//!   4. Insert a [`BlockMeta`] keyed on `header.block_hash`.
//!   5. Files with parse errors / version mismatch / body-hash mismatch
//!      are MOVED (not deleted) to
//!      `<cache_root>/models/<slug>/kv-quarantine/<original-name>` per
//!      ADR-017 §R-F9.
//!   6. Files matching `*.tmp.*` (atomic-rename leftovers from a prior
//!      crashed write per §D5) are ignored — neither indexed nor
//!      quarantined.
//!
//! Body-hash validation (the expensive part) runs lazily in the reader
//! path — the recovery scan only reads the JSON header and sanity-checks
//! the version field. This is intentional: O(file count) header reads
//! during startup vs O(byte count) full body reads. If the body is
//! actually corrupted, the reader path catches it via
//! [`format::read_envelope_body`] and the caller quarantines the file
//! at that point.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::SystemTime;

use crate::serve::kv_persist::format::{
    self, BlockHash, EnvelopeHeader, ModelFingerprint, ParentBlockHash, CURRENT_FORMAT_VERSION,
};

/// Per-block metadata held in the in-memory index. Cheap to clone — the
/// only large field is `file_path` and that's a `PathBuf` (no I/O).
#[derive(Clone, Debug)]
pub struct BlockMeta {
    /// Chain-hash identity of the block (ADR-017 §D4).
    pub hash: BlockHash,
    /// Parent in the chain. `None` denotes a genesis block.
    pub parent: ParentBlockHash,
    /// Stable per-model namespace key.
    pub model_fp: ModelFingerprint,
    /// Opaque payload-kind tag (set by the spiller).
    pub payload_kind: String,
    /// Per-payload codec version.
    pub codec_version: u32,
    /// Tokens covered by this block (≤ [`format::BLOCK_TOKENS`]).
    pub n_tokens: u32,
    /// Absolute path to the on-disk envelope file.
    pub file_path: PathBuf,
    /// Last-modified time at index-build/insert. Used by LRU policy.
    pub mtime: SystemTime,
    /// Total file size (envelope + body), used for budget enforcement
    /// (ADR-017 §R-F5).
    pub bytes_on_disk: u64,
}

impl BlockMeta {
    fn from_header_and_path(
        header: &EnvelopeHeader,
        path: PathBuf,
        mtime: SystemTime,
        bytes_on_disk: u64,
    ) -> Self {
        Self {
            hash: header.block_hash,
            parent: header.parent_block_hash,
            model_fp: header.model_fingerprint,
            payload_kind: header.payload_kind.clone(),
            codec_version: header.codec_version,
            n_tokens: header.n_tokens,
            file_path: path,
            mtime,
            bytes_on_disk,
        }
    }
}

/// Restart-recovery outcome for a single envelope file. Used internally
/// by [`BlockIndex::rebuild_from_disk`] and surfaced for tests so the
/// quarantine path can be asserted independently of the index state.
#[derive(Debug, PartialEq, Eq)]
enum RecoveryOutcome {
    Indexed,
    QuarantinedHeaderError,
    QuarantinedVersionMismatch,
    IgnoredTmpFile,
}

/// Cheaply-cloneable thread-safe block index. The inner `HashMap` is
/// guarded by an `RwLock` so reads can run concurrently with the
/// background writer thread updating the map.
#[derive(Clone)]
pub struct BlockIndex {
    inner: Arc<RwLock<HashMap<BlockHash, BlockMeta>>>,
}

impl Default for BlockIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl BlockIndex {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Insert or overwrite the entry keyed on `meta.hash`. Overwrite is
    /// intentional: a re-emit with the same `block_hash` is by
    /// definition a content-equal block (chain-hash identity) and the
    /// freshest mtime/path wins.
    pub fn insert(&self, meta: BlockMeta) {
        let mut guard = self
            .inner
            .write()
            .expect("BlockIndex inner RwLock poisoned");
        guard.insert(meta.hash, meta);
    }

    /// Clone-on-return lookup. Returns `None` if the hash is not in the
    /// index. The clone is a minor heap copy (file_path + payload_kind);
    /// for the read-hot prefill path we accept this cost in exchange for
    /// not holding the lock across the caller's I/O.
    pub fn lookup(&self, hash: &BlockHash) -> Option<BlockMeta> {
        let guard = self.inner.read().expect("BlockIndex inner RwLock poisoned");
        guard.get(hash).cloned()
    }

    /// Remove a block by hash. Returns the prior meta if present.
    pub fn remove(&self, hash: &BlockHash) -> Option<BlockMeta> {
        let mut guard = self
            .inner
            .write()
            .expect("BlockIndex inner RwLock poisoned");
        guard.remove(hash)
    }

    /// Collect all blocks belonging to a particular model fingerprint.
    /// Used by the cache-clear surface (ADR-017 §R-F5) to enumerate the
    /// blocks for a single model.
    pub fn iter_by_model(&self, model_fp: &ModelFingerprint) -> Vec<BlockMeta> {
        let guard = self.inner.read().expect("BlockIndex inner RwLock poisoned");
        guard
            .values()
            .filter(|m| m.model_fp == *model_fp)
            .cloned()
            .collect()
    }

    /// Sum of `bytes_on_disk` across all entries. Used by the budget
    /// enforcer (ADR-017 §R-F5) to decide when to evict the LRU tail.
    pub fn total_bytes_on_disk(&self) -> u64 {
        let guard = self.inner.read().expect("BlockIndex inner RwLock poisoned");
        guard.values().map(|m| m.bytes_on_disk).sum()
    }

    /// Number of blocks currently indexed.
    pub fn block_count(&self) -> usize {
        let guard = self.inner.read().expect("BlockIndex inner RwLock poisoned");
        guard.len()
    }

    /// Return a snapshot of all `BlockMeta` values. Used by the LRU-evict
    /// path (`block_store::DiskBlockStore::evict_lru_until_under_budget`)
    /// which needs to sort by `mtime` outside the read lock.
    pub fn snapshot_all(&self) -> Vec<BlockMeta> {
        let guard = self.inner.read().expect("BlockIndex inner RwLock poisoned");
        guard.values().cloned().collect()
    }

    /// Walk `<cache_root>/models/*/kv/*/*.safetensors`, parse each
    /// envelope header, and populate a fresh [`BlockIndex`]. Files that
    /// fail header parse / version check are MOVED to
    /// `<cache_root>/models/<slug>/kv-quarantine/<original-name>` per
    /// ADR-017 §R-F9. Files matching `*.tmp.*` (partial atomic-rename
    /// leftovers per §D5) are ignored.
    ///
    /// Body-hash validation runs lazily in [`format::read_envelope_body`];
    /// the recovery scan trusts the header `block_hash` and lets the
    /// reader path detect body corruption.
    pub fn rebuild_from_disk(cache_root: &Path) -> std::io::Result<BlockIndex> {
        let index = BlockIndex::new();
        let models_dir = cache_root.join("models");
        if !models_dir.exists() {
            return Ok(index);
        }

        for slug_ent in std::fs::read_dir(&models_dir)? {
            let slug_ent = slug_ent?;
            let slug_path = slug_ent.path();
            if !slug_path.is_dir() {
                continue;
            }
            let kv_dir = slug_path.join("kv");
            if !kv_dir.exists() {
                continue;
            }
            for fanout_ent in std::fs::read_dir(&kv_dir)? {
                let fanout_ent = fanout_ent?;
                let fanout_path = fanout_ent.path();
                if !fanout_path.is_dir() {
                    continue;
                }
                for blk_ent in std::fs::read_dir(&fanout_path)? {
                    let blk_ent = blk_ent?;
                    let blk_path = blk_ent.path();
                    if !blk_path.is_file() {
                        continue;
                    }
                    let _ = scan_one(&slug_path, &blk_path, &index)?;
                }
            }
        }
        Ok(index)
    }
}

/// Process a single file under a model's `kv/<fanout>/` directory.
///
/// Returns the [`RecoveryOutcome`] for the file. Errors are propagated
/// only for unrecoverable I/O (e.g. permission denied on the cache
/// root); per-file parse / version / hash failures route the file to
/// quarantine and return `Ok(QuarantinedXxx)` so the rest of the scan
/// proceeds.
fn scan_one(
    slug_path: &Path,
    blk_path: &Path,
    index: &BlockIndex,
) -> std::io::Result<RecoveryOutcome> {
    let name = blk_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();

    // Skip orphan tmp files left behind by a prior `kill -9` mid-write.
    // ADR-017 §D5 + §D8.
    if name.contains(".tmp.") {
        return Ok(RecoveryOutcome::IgnoredTmpFile);
    }

    // Read the JSON header. On error → quarantine.
    let header = match format::read_envelope_header(blk_path) {
        Ok(h) => h,
        Err(_) => {
            quarantine(slug_path, blk_path)?;
            return Ok(RecoveryOutcome::QuarantinedHeaderError);
        }
    };

    if header.format_version != CURRENT_FORMAT_VERSION.0 {
        quarantine(slug_path, blk_path)?;
        return Ok(RecoveryOutcome::QuarantinedVersionMismatch);
    }

    let metadata = std::fs::metadata(blk_path)?;
    let mtime = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
    let bytes = metadata.len();
    let meta = BlockMeta::from_header_and_path(&header, blk_path.to_path_buf(), mtime, bytes);
    index.insert(meta);
    Ok(RecoveryOutcome::Indexed)
}

/// Move a corrupted file from `<slug>/kv/<fanout>/<name>` to
/// `<slug>/kv-quarantine/<name>`. The destination directory is created
/// if missing. Per ADR-017 §R-F9, we MOVE (not delete) so an operator
/// can post-mortem the bytes.
fn quarantine(slug_path: &Path, blk_path: &Path) -> std::io::Result<()> {
    let q_dir = slug_path.join("kv-quarantine");
    if !q_dir.exists() {
        std::fs::create_dir_all(&q_dir)?;
    }
    let name = blk_path.file_name().ok_or_else(|| {
        std::io::Error::other(format!("blk path has no name: {}", blk_path.display()))
    })?;
    let dest = q_dir.join(name);
    // Try rename first (cheap, intra-fs). If that fails (e.g. cross-fs
    // edge case), fall back to copy + remove. We don't expect the
    // cross-fs case in practice — quarantine sits under the same
    // model slug — but the fallback keeps the recovery scan robust.
    match std::fs::rename(blk_path, &dest) {
        Ok(()) => Ok(()),
        Err(_) => {
            std::fs::copy(blk_path, &dest)?;
            std::fs::remove_file(blk_path)?;
            Ok(())
        }
    }
}
