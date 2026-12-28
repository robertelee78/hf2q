//! ADR-017 §A.2 — `DiskBlockStore` synchronous I/O surface.
//!
//! `DiskBlockStore` owns the on-disk lifecycle of envelope files for a
//! single `cache_root`:
//!
//!   * `write_block_sync` — atomic write via `format::write_envelope`,
//!     followed by an `index.insert(...)` so the freshly-published block
//!     is immediately visible to readers (ADR-017 §D5 + §R-F1).
//!   * `read_block` — header + body read with body-hash verification
//!     (ADR-017 §R-C1). Body integrity is checked via the existing
//!     `format::read_envelope_body` path; corrupted bodies bubble an
//!     `io::Error` and the *caller* (recovery path) decides quarantine.
//!   * `remove_block` — `fs::remove_file` + `index.remove`, returns
//!     bytes freed so `evict_lru_until_under_budget` can short-circuit.
//!   * `evict_lru_until_under_budget` — walks `index` entries by `mtime`
//!     ascending and removes until `total_bytes_on_disk <= budget`.
//!     Mtime ordering is *the* ground truth here (`fs::metadata`-driven,
//!     never synthesized — feedback_substrate_must_not_synthesize_ship_gates).
//!     Blocks held by an external `Arc<>` ref are skipped via the
//!     `is_block_pinned` callback (Phase A.3 wires the live KV-cache
//!     liveness check; A.2's tests inject the pin set directly).
//!   * `block_path` / `quarantine_dir` — pure-path helpers exposing the
//!     §D5 layout without touching the filesystem.
//!
//! ## Cross-process safety (ADR-017 §R-F10)
//!
//! Writes acquire an advisory `flock(LOCK_EX)` keyed on
//! `(model_fingerprint_short, block_hash[..2])` for the duration of the
//! atomic-rename publication. The lock file lives at
//! `<cache_root>/locks/<short>__<hash_prefix>.lock`. Pattern mirrors
//! `serve/cache.rs::CacheLock` (already-shipped in iter-205): own the
//! `File` to keep the fd alive, `flock(LOCK_EX)` on acquire, fd-drop
//! releases. Per-block-hash-prefix granularity (256 buckets per model)
//! keeps the contention surface tight without one-lock-per-block fan-out.
//!
//! ## Why writes go through `format::write_envelope`
//!
//! `format::write_envelope` is the canonical atomic-publication path:
//! `<path>.tmp.<pid>` + `sync_all` + `fs::rename`. `DiskBlockStore`
//! deliberately delegates rather than re-implementing — Phase A.1's
//! tests already lock in the byte-for-byte oMLX compat properties of
//! that path.

use std::fs::{self, File};
use std::io::{self, ErrorKind};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, RwLock};

use crate::serve::kv_persist::format::{self, BlockHash, EnvelopeHeader, ModelFingerprint};
use crate::serve::kv_persist::index::{BlockIndex, BlockMeta};
use crate::serve::kv_persist::metrics::KvCacheMetricsSink;

/// Hard upper bound on a single block's serialized size. Mirrors ADR-017
/// §R-F11 (oversized-block refusal). Bigger than this is treated as
/// almost-certainly a payload-codec bug — we refuse the write rather than
/// burn disk and corrupt the budget accounting. Value is conservative:
/// 256 tokens × 64 layers × 8 KV heads × 128 dim × 2 (K + V) × 4 bytes ≈
/// 128 MiB ceiling for dense F32; we round up to 256 MiB to leave
/// headroom for state-payload variants without ever shipping multi-GB
/// blocks in a single envelope.
pub const MAX_BLOCK_BYTES: u64 = 256 * 1024 * 1024;

/// One-shot completion handle the writer thread fires after a successful
/// (or failed) sync write. The async writer surface exposes this via
/// `WriteJob.completion_tx`; sync callers ignore it.
pub type CompletionTx = std::sync::mpsc::SyncSender<io::Result<()>>;

/// Job submitted to the [`AsyncWriterHandle`] queue. Owns its body bytes
/// (cheap `Vec<u8>` move). On a successful write the worker fires
/// `completion_tx` (if present) with `Ok(())` and `index.insert(...)`s
/// the block; on failure it fires `Err(...)` and emits a `tracing::warn!`
/// for operator visibility.
#[derive(Debug)]
pub struct WriteJob {
    pub header: EnvelopeHeader,
    pub body: Vec<u8>,
    pub completion_tx: Option<CompletionTx>,
}

/// Synchronous I/O surface over the on-disk envelope layout (§D5).
///
/// `DiskBlockStore` is `Send + Sync` and cheaply cloneable through `Arc`.
/// The async writer (`writer.rs`) holds `Arc<DiskBlockStore>` and calls
/// `write_block_sync` on the worker thread; `BlockPrefixCacheSpiller<E>`
/// (§A.3) holds another `Arc` for the read path.
pub struct DiskBlockStore {
    cache_root: PathBuf,
    index: BlockIndex,
    /// Operator-supplied byte budget (ADR-017 §R-F5). `0` disables the
    /// budget check — useful for tests and for an explicitly uncapped typed
    /// persistent store. Production callers pass the resolved CLI/config value.
    budget_bytes: AtomicU64,
    /// Per-store override of the §R-F11 oversized-block refusal ceiling.
    /// `0` means "use [`MAX_BLOCK_BYTES`]". Tests set this small so the
    /// rejection path is exercised without a 256-MiB allocation.
    max_block_bytes_override: AtomicU64,
    /// ADR-017 §R-F7: optional handle to the process-wide telemetry
    /// sink so `evict_lru_until_under_budget` can bump
    /// `hf2q_kv_cache_evictions_total{trigger="budget_overflow"}` per
    /// evicted block. Trait-objected (`Arc<dyn KvCacheMetricsSink>`)
    /// instead of the concrete `KvSpillCounters` so the narrow
    /// `kv_persist` lib facade (`src/lib.rs`) compiles without
    /// pulling `serve::api::state` into the lib build. `None` keeps
    /// the store metric-silent (the existing test path) — bump is a
    /// no-op when no sink is attached. Wired by `cmd_serve` via
    /// [`Self::set_kv_counters`] once `AppState` owns the same Arc.
    kv_counters: RwLock<Option<Arc<dyn KvCacheMetricsSink>>>,
}

impl DiskBlockStore {
    /// Open or create a store rooted at `cache_root`. Creates the
    /// `locks/` and `models/` subdirectories if missing. Does NOT scan
    /// the existing cache — call [`recovery::recover_from_disk`] for
    /// that and pass the resulting [`BlockIndex`] in via [`new_with_index`].
    pub fn new(cache_root: PathBuf, budget_bytes: u64) -> io::Result<Self> {
        Self::new_with_index(cache_root, BlockIndex::new(), budget_bytes)
    }

    /// Open with a pre-built [`BlockIndex`] (e.g. from
    /// `recovery::recover_from_disk`). The index becomes the store's
    /// live state; subsequent writes/removes mutate it in place.
    pub fn new_with_index(
        cache_root: PathBuf,
        index: BlockIndex,
        budget_bytes: u64,
    ) -> io::Result<Self> {
        if !cache_root.exists() {
            fs::create_dir_all(&cache_root)?;
        }
        fs::create_dir_all(cache_root.join("locks"))?;
        fs::create_dir_all(cache_root.join("models"))?;
        Ok(Self {
            cache_root,
            index,
            budget_bytes: AtomicU64::new(budget_bytes),
            max_block_bytes_override: AtomicU64::new(0),
            kv_counters: RwLock::new(None),
        })
    }

    /// ADR-017 §R-F7: attach the process-wide telemetry sink so the
    /// eviction path bumps
    /// `hf2q_kv_cache_evictions_total{trigger="budget_overflow"}`. Wired
    /// by `cmd_serve` after `AppState` is constructed; off-path the
    /// store stays metric-silent (no-op). The concrete sink is
    /// `serve::api::state::KvSpillCounters` in production; tests that
    /// want to inspect bumps construct any other type that impls
    /// [`KvCacheMetricsSink`].
    pub fn set_kv_counters(&self, counters: Arc<dyn KvCacheMetricsSink>) {
        if let Ok(mut guard) = self.kv_counters.write() {
            *guard = Some(counters);
        }
    }

    /// Effective per-block size ceiling (defaults to [`MAX_BLOCK_BYTES`]
    /// unless [`set_max_block_bytes_override`] has been called).
    pub fn max_block_bytes(&self) -> u64 {
        let override_val = self.max_block_bytes_override.load(AtomicOrdering::Relaxed);
        if override_val == 0 {
            MAX_BLOCK_BYTES
        } else {
            override_val
        }
    }

    /// Test-only: clamp the per-block size ceiling without allocating
    /// the full [`MAX_BLOCK_BYTES`]. `cfg(test)` and `pub(crate)` are
    /// the right gate; we keep it `pub` (not under `#[cfg(test)]`) so
    /// integration tests in `tests/kv_persist_writer_kill_minus_9.rs`
    /// can call it. There is no production caller.
    #[doc(hidden)]
    pub fn set_max_block_bytes_override(&self, override_bytes: u64) {
        self.max_block_bytes_override
            .store(override_bytes, AtomicOrdering::Relaxed);
    }

    /// Cache root path passed to [`new`] / [`new_with_index`].
    pub fn cache_root(&self) -> &Path {
        &self.cache_root
    }

    /// Current configured budget (bytes). `0` disables enforcement.
    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes.load(AtomicOrdering::Relaxed)
    }

    /// Update the byte budget at runtime. The next eviction call will
    /// observe the new value; existing in-flight writes are not affected.
    pub fn set_budget_bytes(&self, new_budget: u64) {
        self.budget_bytes.store(new_budget, AtomicOrdering::Relaxed);
    }

    /// Read-only view of the live index.
    pub fn index(&self) -> &BlockIndex {
        &self.index
    }

    /// `<cache_root>/models/<model_fp_short>/kv/<hash_hex0>/<hash_hex>.safetensors`
    /// per ADR-017 §D5. Pure-path helper — does NOT touch the filesystem.
    pub fn block_path(&self, model_fp: &ModelFingerprint, hash: &BlockHash) -> PathBuf {
        let hex = hash.to_string();
        let fanout = &hex[..1];
        self.cache_root
            .join("models")
            .join(model_fp.short_hex())
            .join("kv")
            .join(fanout)
            .join(format!("{hex}.safetensors"))
    }

    /// Per-model quarantine directory (§R-F9). Created lazily by the
    /// recovery path; this helper just returns the canonical PathBuf.
    pub fn quarantine_dir(&self, model_fp: &ModelFingerprint) -> PathBuf {
        self.cache_root
            .join("models")
            .join(model_fp.short_hex())
            .join("kv-quarantine")
    }

    /// Path to the per-`(model, hash[..2])` advisory lock file.
    /// `block_hash[..2]` is two hex characters → 256 buckets per model.
    fn lock_path(&self, model_fp: &ModelFingerprint, hash: &BlockHash) -> PathBuf {
        let hex = hash.to_string();
        let prefix = &hex[..2];
        self.cache_root
            .join("locks")
            .join(format!("{}__{}.lock", model_fp.short_hex(), prefix))
    }

    /// Synchronous write: enforce the §R-F11 size ceiling, acquire the
    /// per-prefix advisory lock, delegate to `format::write_envelope` for
    /// the atomic-rename, then `index.insert(...)` so readers see the
    /// freshly-published block immediately.
    ///
    /// Returns the absolute path of the published file.
    pub fn write_block_sync(&self, header: &EnvelopeHeader, body: &[u8]) -> io::Result<PathBuf> {
        let body_len = body.len() as u64;
        let ceiling = self.max_block_bytes();
        if body_len > ceiling {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("block body {body_len} bytes exceeds MAX_BLOCK_BYTES {ceiling}"),
            ));
        }

        let path = self.block_path(&header.model_fingerprint, &header.block_hash);
        let _lock =
            AdvisoryLock::acquire(&self.lock_path(&header.model_fingerprint, &header.block_hash))?;

        let total_bytes = format::write_envelope(&path, header, body)?;

        // fs::metadata is the ground-truth source for mtime + bytes_on_disk.
        // Per feedback_substrate_must_not_synthesize_ship_gates: never
        // synthesize size from `body.len() + header_estimate`.
        let metadata = fs::metadata(&path)?;
        let mtime = metadata.modified().unwrap_or(std::time::UNIX_EPOCH);
        let bytes_on_disk = metadata.len();
        debug_assert_eq!(
            bytes_on_disk, total_bytes,
            "stat size matches writer return"
        );

        let meta = BlockMeta {
            hash: header.block_hash,
            parent: header.parent_block_hash,
            model_fp: header.model_fingerprint,
            payload_kind: header.payload_kind.clone(),
            codec_version: header.codec_version,
            n_tokens: header.n_tokens,
            file_path: path.clone(),
            mtime,
            bytes_on_disk,
        };
        self.index.insert(meta);
        Ok(path)
    }

    /// Read a block by hash. Returns the body bytes only; callers that
    /// also want the header should use `read_block_with_header`.
    pub fn read_block(&self, hash: &BlockHash) -> io::Result<Vec<u8>> {
        let meta = self.index.lookup(hash).ok_or_else(|| {
            io::Error::new(ErrorKind::NotFound, format!("block {hash} not in index"))
        })?;
        let (_, body) = format::read_envelope_body(&meta.file_path)?;
        Ok(body)
    }

    /// Read header + body together. Used by code paths that need to
    /// re-validate the chain identity before consuming the body
    /// (ADR-017 §R-C2).
    pub fn read_block_with_header(
        &self,
        hash: &BlockHash,
    ) -> io::Result<(EnvelopeHeader, Vec<u8>)> {
        let meta = self.index.lookup(hash).ok_or_else(|| {
            io::Error::new(ErrorKind::NotFound, format!("block {hash} not in index"))
        })?;
        format::read_envelope_body(&meta.file_path)
    }

    /// Remove a block: `fs::remove_file` then `index.remove`. Returns
    /// bytes freed (file's `bytes_on_disk` from the index pre-remove)
    /// or `0` if the hash was not indexed. Missing-file is tolerated
    /// (idempotent remove) — the index is the authoritative state.
    pub fn remove_block(&self, hash: &BlockHash) -> io::Result<u64> {
        let Some(meta) = self.index.remove(hash) else {
            return Ok(0);
        };
        match fs::remove_file(&meta.file_path) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => {
                // Tolerated: the file was deleted out from under us
                // (e.g. operator ran `rm -rf`). Index entry is gone now;
                // we report the bytes the index *thought* we held so the
                // budget bookkeeping is consistent.
            }
            Err(e) => return Err(e),
        }
        Ok(meta.bytes_on_disk)
    }

    /// Evict in mtime-ascending order until `index.total_bytes_on_disk()
    /// <= budget_bytes`. Blocks held by an external `Arc<>` ref are
    /// skipped via `is_block_pinned`. Returns total bytes evicted.
    ///
    /// Mtime ordering uses real `fs::metadata`-derived values stored on
    /// each [`BlockMeta`] (§R-F5). Per
    /// `feedback_substrate_must_not_synthesize_ship_gates`, we never
    /// invent counts: the budget check, pin filter, and mtime sort all
    /// run against the live index + filesystem.
    ///
    /// `is_block_pinned` returns `true` if the block is currently in use
    /// (held by an inference engine, mid-restore, etc.). Phase A.3 will
    /// wire this to the live KV-cache liveness; A.2's callers (and tests)
    /// pass `|_| false` when the pin set is empty.
    pub fn evict_lru_until_under_budget<F>(&self, is_block_pinned: F) -> io::Result<u64>
    where
        F: Fn(&BlockHash) -> bool,
    {
        let budget = self.budget_bytes();
        if budget == 0 {
            return Ok(0);
        }

        let total = self.index.total_bytes_on_disk();
        if total <= budget {
            return Ok(0);
        }

        // Snapshot current entries; sort by mtime ascending. We sort by
        // mtime as the primary key and `bytes_on_disk` (descending) as a
        // tie-breaker so that ties evict the larger block first (frees
        // budget faster). The third tier is `hash` for a deterministic
        // total order — important for test reproducibility.
        let mut entries: Vec<BlockMeta> = self.index.snapshot_all();
        entries.sort_by(|a, b| {
            a.mtime
                .cmp(&b.mtime)
                .then_with(|| b.bytes_on_disk.cmp(&a.bytes_on_disk))
                .then_with(|| a.hash.0.cmp(&b.hash.0))
        });

        let mut freed = 0u64;
        // ADR-017 §R-F7: snapshot the counters Arc once outside the
        // per-block loop so the per-eviction increment doesn't take the
        // RwLock on every iteration. Cloned Arc is cheap; held by-value
        // for the loop's lifetime, dropped on return.
        let counters_snapshot: Option<Arc<dyn KvCacheMetricsSink>> = self
            .kv_counters
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(Arc::clone));
        for meta in entries {
            if self.index.total_bytes_on_disk() <= budget {
                break;
            }
            if is_block_pinned(&meta.hash) {
                continue;
            }
            // Re-check the index has the block; a concurrent writer may
            // have already removed it. `remove_block` is idempotent.
            if self.index.lookup(&meta.hash).is_none() {
                continue;
            }
            let bytes = self.remove_block(&meta.hash)?;
            freed = freed.saturating_add(bytes);
            // ADR-017 §R-F7: per-block (NOT per-call) — bump once for
            // each block actually removed. Skipped (pinned / racing
            // remove) blocks do NOT increment, mirroring the
            // `hf2q_pool_kv_spills_total` per-call invariant where
            // "no-op" outcomes never bump.
            if let Some(c) = counters_snapshot.as_ref() {
                c.record_eviction_budget_overflow();
            }
        }
        Ok(freed)
    }
}

/// Convenience: cheap `Arc` clone for sharing across the async writer
/// thread + the read path.
pub fn shared(store: DiskBlockStore) -> Arc<DiskBlockStore> {
    Arc::new(store)
}

// ---------------------------------------------------------------------------
// Advisory lock — flock(LOCK_EX) wrapper. Mirrors serve/cache.rs::CacheLock
// but lives in this module to keep the kv_persist surface decoupled. We
// could re-export CacheLock, but the lock-key shape and lifetime are
// distinct enough (per-block-hash-prefix vs per-quant) that a tiny
// wrapper here keeps the call sites readable.
// ---------------------------------------------------------------------------

struct AdvisoryLock {
    /// Held to keep the fd alive; flock releases on drop.
    _file: File,
}

impl AdvisoryLock {
    /// Block until granted. Creates `path` if missing (parent dir is
    /// expected to exist — `DiskBlockStore::new` creates `locks/`).
    fn acquire(path: &Path) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.exists() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::options()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)?;
        let fd = file.as_raw_fd();
        // SAFETY: fd is owned by `file`; flock is documented as thread-safe.
        let ret = unsafe { libc::flock(fd, libc::LOCK_EX) };
        if ret != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { _file: file })
    }
}
