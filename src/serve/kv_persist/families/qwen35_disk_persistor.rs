//! ADR-027 Phase A iter-5 — disk persistence for the Qwen3.5/3.6 hybrid
//! KV-cache snapshot via the QH35 envelope.
//!
//! Provides the cold-process resume path: serialize a
//! `HybridKvCacheSnapshot` through `qwen35_hybrid_persistor::serialize_*`
//! and write it to `~/.cache/hf2q/qwen35_kv/<fingerprint>/<lcp_key>.bin`;
//! on next process start, hydrate the in-memory `LcpRegistry` by walking
//! the directory and deserializing each file.
//!
//! This module is the disk back-end ONLY — wiring into `Qwen35LoadedModel`
//! and the serve/generate activation paths landed in iter-6 (gated separately
//! because that touches the engine load path). Serving now uses the typed
//! `--kv-persist PATH` authority; generation retains its development fallback.
//!
//! # File-on-disk contract
//!
//! ```text
//! <cache_dir>/<fingerprint>/<lcp_key_hex>.bin
//! ```
//!
//! `<fingerprint>` is a 16-hex-char (8-byte) digest of the
//! `Qwen35HybridConfig` compatibility fields. Request-only sequence
//! capacity is intentionally excluded: QH35 v5 compact checkpoints carry
//! their own prefix length and can hydrate into any larger live cache.
//! `<lcp_key_hex>`
//! is the lcp_key's stable hex form (mirrors what `LcpRegistry` would
//! produce for the same key in memory).
//!
//! Atomic writes use the standard tempfile-and-rename pattern so a
//! crash mid-write leaves the persisted file intact.
//!
//! # Iter sequence
//!
//! - **Iter 5 (this commit)**: write / read / hydrate_registry surface
//!   + 4 unit tests (round-trip via tempdir; no GPU model required).
//! - **Iter 6**: thread `Qwen35DiskPersistor` into `Qwen35LoadedModel` and
//!   validate cold-process LCP resume on Qwen 3.6 35B-A3B-APEX-Q5_K_M.

use anyhow::{anyhow, ensure, Context, Result};
use mlx_native::MlxDevice;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::inference::models::qwen35::kv_cache::HybridKvCacheSnapshot;

use super::qwen35_hybrid_persistor::{
    deserialize_hybrid_with_sidecar, serialize_hybrid_with_sidecar, FullAttnCodec,
    LcpSidecarMetadata, Qwen35HybridConfig,
};

/// Qwen checkpoints are large enough that a conventional bounded channel can
/// retain several gigabytes during a cold chunked prefill. This single pending
/// slot coalesces queued writes instead: one job may be in flight and the slot
/// always holds the newest checkpoint submitted while that write runs.
const QWEN35_ASYNC_PENDING_SLOTS: usize = 1;
const QWEN35_ASYNC_IDLE_GRACE: Duration = Duration::from_secs(2);

struct Qwen35DiskWriteJob {
    cfg: Qwen35HybridConfig,
    lcp_key_hex: String,
    snapshot: Arc<HybridKvCacheSnapshot>,
    sidecar: LcpSidecarMetadata,
}

struct Qwen35AsyncWriterState {
    pending: Option<Qwen35DiskWriteJob>,
    in_flight: bool,
    shutdown: bool,
    active_requests: usize,
    idle_since: Option<Instant>,
}

impl Default for Qwen35AsyncWriterState {
    fn default() -> Self {
        Self {
            pending: None,
            in_flight: false,
            shutdown: false,
            active_requests: 0,
            idle_since: Some(Instant::now()),
        }
    }
}

struct Qwen35AsyncWriter {
    shared: Arc<(Mutex<Qwen35AsyncWriterState>, Condvar)>,
    join_handle: Option<JoinHandle<()>>,
}

impl Qwen35AsyncWriter {
    fn spawn(cache_dir: PathBuf, budget_bytes: u64) -> Result<Self> {
        let shared = Arc::new((
            Mutex::new(Qwen35AsyncWriterState::default()),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        let join_handle = thread::Builder::new()
            .name("hf2q-qwen35-kv-writer".to_string())
            .spawn(move || {
                let sync_target = Qwen35DiskPersistor {
                    source: Default::default(),
                    cache_dir,
                    budget_bytes,
                    async_writer: None,
                };
                qwen35_async_writer_loop(&sync_target, &worker_shared);
            })
            .context("spawn hf2q-qwen35-kv-writer thread")?;
        Ok(Self {
            shared,
            join_handle: Some(join_handle),
        })
    }

    /// Queue without blocking inference. Replaces an older not-yet-started
    /// checkpoint so graceful shutdown persists the newest available state.
    fn enqueue(&self, job: Qwen35DiskWriteJob) -> bool {
        let (lock, ready) = &*self.shared;
        let mut state = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.shutdown {
            return false;
        }
        let replaced = state.pending.replace(job).is_some();
        debug_assert_eq!(QWEN35_ASYNC_PENDING_SLOTS, 1);
        ready.notify_one();
        replaced
    }

    fn pending_jobs(&self) -> usize {
        let (lock, _) = &*self.shared;
        let state = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        usize::from(state.in_flight) + usize::from(state.pending.is_some())
    }

}

impl Drop for Qwen35AsyncWriter {
    fn drop(&mut self) {
        let pending_at_shutdown = self.pending_jobs();
        let started = Instant::now();
        let (lock, ready) = &*self.shared;
        {
            let mut state = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            state.shutdown = true;
            ready.notify_all();
        }
        let joined = self
            .join_handle
            .take()
            .map(|handle| handle.join().is_ok())
            .unwrap_or(true);
        tracing::info!(
            target: "hf2q::serve::api::engine_qwen35::progress",
            pending_at_shutdown,
            drain_ms = started.elapsed().as_secs_f64() * 1_000.0,
            joined,
            "Qwen35 async checkpoint writer drained"
        );
    }
}

fn qwen35_async_writer_loop(
    target: &Qwen35DiskPersistor,
    shared: &Arc<(Mutex<Qwen35AsyncWriterState>, Condvar)>,
) {
    loop {
        let job = {
            let (lock, ready) = &**shared;
            let mut state = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            loop {
                if state.pending.is_none() {
                    if state.shutdown {
                        return;
                    }
                    state = ready
                        .wait(state)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    continue;
                }
                if state.shutdown {
                    break;
                }
                if state.active_requests > 0 {
                    state = ready
                        .wait(state)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    continue;
                }
                let idle_for = state
                    .idle_since
                    .map(|since| since.elapsed())
                    .unwrap_or_default();
                if idle_for >= QWEN35_ASYNC_IDLE_GRACE {
                    break;
                }
                let remaining = QWEN35_ASYNC_IDLE_GRACE - idle_for;
                let (next, _) = ready
                    .wait_timeout(state, remaining)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                state = next;
            }
            match state.pending.take() {
                Some(job) => {
                    state.in_flight = true;
                    job
                }
                None => break,
            }
        };

        if let Err(error) = target.write(
            &job.cfg,
            &job.lcp_key_hex,
            job.snapshot.as_ref(),
            &job.sidecar,
        ) {
            tracing::warn!(
                target: "hf2q::serve::api::engine_qwen35::progress",
                cache_dir = %target.cache_dir().display(),
                key_hex = %job.lcp_key_hex,
                error = %format!("{error:#}"),
                "Qwen35 async checkpoint write failed; continuing"
            );
        }

        let (lock, idle) = &**shared;
        let mut state = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        state.in_flight = false;
        idle.notify_all();
    }
}

/// Keeps disk serialization outside an active Qwen request. The guard owns an
/// Arc, so it does not borrow `Qwen35LoadedModel` across generation.
pub struct Qwen35DiskRequestGuard {
    persistor: Arc<Qwen35DiskPersistor>,
}

impl Drop for Qwen35DiskRequestGuard {
    fn drop(&mut self) {
        self.persistor.finish_request();
    }
}

/// Disk-backed cold-resume persistor for qwen35 hybrid snapshots.
///
/// Constructed once per `cache_dir` at engine load; the `cache_dir`
/// argument is sourced from the typed persistent-KV path for serving.
/// `Qwen35HybridConfig` is passed PER-CALL on `write` / `read` /
/// `hydrate_for_cfg` because cache shape (`max_seq_len`, `n_seqs`)
/// is per-prefill, not load-time (kv_cache.rs:347+ — see ADR-027
/// §4.7 iter-6a finding).
///
/// Multiple `Qwen35LoadedModel` instances using the same `cache_dir`
/// can safely share one persistor; per-cfg isolation is enforced by
/// the fingerprint subdir layout
/// (`<cache_dir>/<cfg-fingerprint>/<lcp_key>.bin`) — incompatible model
/// dimensions or substrate drift re-route to a different subdir, while
/// ordinary per-request `max_seq_len` changes share one compatible v5
/// namespace.
pub struct Qwen35DiskPersistor {
    /// Root cache directory (operator-controlled). Persisted files land
    /// under `<cache_dir>/<cfg-fingerprint>/<lcp_key>.bin`.
    cache_dir: PathBuf,
    /// ADR-027 sub-iter 23d-γ — on-disk byte budget per cfg-fingerprint
    /// subdir, enforced LRU-by-mtime after every successful `write`.
    /// `0` = unlimited (back-compat default for `new`). Production
    /// serve wires the typed persistent-KV disk budget through
    /// [`Self::new_with_budget`].
    ///
    /// Rationale: before this knob, a single ~100K-token agentic
    /// session wrote ~105 GB of chunk snapshots unbudgeted (measured
    /// live 2026-08-03), which is an operational disk-exhaustion hazard.
    budget_bytes: u64,
    /// `--kv-persist` and the identity of the weights.
    source: (PathBuf, [u8; 32]),
    /// Latest-wins, single-pending-slot writer. `None` only inside the
    /// background thread's synchronous target to avoid recursive workers.
    async_writer: Option<Qwen35AsyncWriter>,
}

impl Qwen35DiskPersistor {
    /// Construct a persistor rooted at `cache_dir`. Does NOT create
    /// the directory yet — the per-cfg subdir is created lazily on
    /// the first `write` for that cfg.
    pub fn new(cache_dir: PathBuf) -> Result<Self> {
        Self::new_with_budget(cache_dir, 0)
    }

    /// [`Self::new`] + an explicit on-disk byte budget (0 = unlimited).
    pub fn new_with_budget(cache_dir: PathBuf, budget_bytes: u64) -> Result<Self> {
        // Validate the parent dir is creatable; do not pre-create
        // per-cfg subdirs (we don't know which cfgs will be used yet).
        fs::create_dir_all(&cache_dir)
            .with_context(|| format!("Qwen35DiskPersistor: mkdir {}", cache_dir.display()))?;
        let async_writer = Qwen35AsyncWriter::spawn(cache_dir.clone(), budget_bytes)?;
        Ok(Self {
            source: (cache_dir.clone(), [0; 32]),
            cache_dir,
            budget_bytes,
            async_writer: Some(async_writer),
        })
    }

    /// A store below `root` that only the model with these weights uses.
    pub fn for_weights(root: &Path, weights: [u8; 32], budget_bytes: u64) -> Result<Self> {
        let cache_dir = root.join(hex::encode(&weights[..16]));
        let store = Self::new_with_budget(cache_dir, budget_bytes)?;
        Ok(Self { source: (root.to_path_buf(), weights), ..store })
    }

    /// `--kv-persist`, the identity of the weights and the budget.
    pub(crate) fn settings(&self) -> (&Path, [u8; 32], u64) {
        (&self.source.0, self.source.1, self.budget_bytes)
    }

    /// ADR-027 sub-iter 23d-γ — enforce `budget_bytes` within one
    /// cfg-fingerprint subdir: evict oldest-mtime `.bin` files until the
    /// subdir totals ≤ budget. The just-written file is never evicted
    /// (even when it alone exceeds the budget — a too-big latest
    /// snapshot is kept so the most recent resume point always
    /// survives; the next write re-evaluates). Eviction failures are
    /// warn-logged and swallowed (persistence-layer failure must not
    /// break inference).
    fn enforce_budget(&self, cfg_dir: &Path, keep: &Path) {
        if self.budget_bytes == 0 {
            return;
        }
        let read = match fs::read_dir(cfg_dir) {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(
                    dir = %cfg_dir.display(),
                    error = %e,
                    "ADR-027 23d-γ: budget scan failed; skipping eviction"
                );
                return;
            }
        };
        let mut files: Vec<(PathBuf, std::time::SystemTime, u64)> = Vec::new();
        for entry in read.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("bin") {
                continue;
            }
            let meta = match entry.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            let mtime = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            files.push((path, mtime, meta.len()));
        }
        let mut total: u64 = files.iter().map(|f| f.2).sum();
        if total <= self.budget_bytes {
            return;
        }
        // Oldest mtime first; keep the just-written file regardless.
        files.sort_by_key(|f| f.1);
        for (path, _, size) in files {
            if total <= self.budget_bytes {
                break;
            }
            if path == keep {
                continue;
            }
            match fs::remove_file(&path) {
                Ok(()) => {
                    total = total.saturating_sub(size);
                    tracing::info!(
                        evicted = %path.display(),
                        freed_bytes = size,
                        remaining_bytes = total,
                        budget_bytes = self.budget_bytes,
                        "ADR-027 23d-γ: LRU evicted qwen35 LCP snapshot (budget)"
                    );
                }
                Err(e) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %e,
                        "ADR-027 23d-γ: budget eviction failed; continuing"
                    );
                }
            }
        }
    }

    /// Path to the file that would back `(cfg, lcp_key)`, regardless
    /// of whether the file currently exists on disk.
    pub fn path_for_key(&self, cfg: &Qwen35HybridConfig, lcp_key_hex: &str) -> PathBuf {
        let fingerprint_hex = compute_config_fingerprint_hex(cfg);
        self.cache_dir
            .join(fingerprint_hex)
            .join(format!("{lcp_key_hex}.bin"))
    }

    /// Serialize `snapshot` + `sidecar` through the QH35 envelope (under
    /// `cfg`) and write the bytes to
    /// `<cache_dir>/<cfg-fingerprint>/<lcp_key>.bin` atomically
    /// (tempfile + rename). Creates the per-cfg subdir on first use.
    /// Overwrites any existing file at the same key.
    ///
    /// `sidecar` carries the in-memory `LcpRegistry::store(...)` arguments
    /// (key fields, prompt_tokens, sliding_window, linear_capacity) that
    /// the cold-start hydrate path replays via
    /// `Qwen35LoadedModel::hydrate_lcp_registry_from_disk`. The caller
    /// constructs it from the live request state.
    pub fn write(
        &self,
        cfg: &Qwen35HybridConfig,
        lcp_key_hex: &str,
        snapshot: &HybridKvCacheSnapshot,
        sidecar: &LcpSidecarMetadata,
    ) -> Result<()> {
        ensure!(
            !lcp_key_hex.is_empty(),
            "Qwen35DiskPersistor::write: empty lcp_key_hex"
        );
        ensure!(
            lcp_key_hex
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
            "Qwen35DiskPersistor::write: lcp_key_hex must be alphanumeric/_/- only \
             (got {lcp_key_hex:?})"
        );
        let bytes = serialize_hybrid_with_sidecar(snapshot, cfg, sidecar)
            .context("Qwen35DiskPersistor::write: serialize_hybrid_with_sidecar")?;
        let final_path = self.path_for_key(cfg, lcp_key_hex);
        let cfg_dir = final_path
            .parent()
            .ok_or_else(|| anyhow!("Qwen35DiskPersistor::write: path has no parent"))?;
        fs::create_dir_all(cfg_dir).with_context(|| {
            format!(
                "Qwen35DiskPersistor::write: per-cfg mkdir {}",
                cfg_dir.display()
            )
        })?;
        let tmp_path = final_path.with_extension("bin.tmp");
        {
            let mut tmp = fs::File::create(&tmp_path).with_context(|| {
                format!("Qwen35DiskPersistor::write: create {}", tmp_path.display())
            })?;
            tmp.write_all(&bytes).with_context(|| {
                format!(
                    "Qwen35DiskPersistor::write: write_all {}",
                    tmp_path.display()
                )
            })?;
            tmp.sync_all().with_context(|| {
                format!("Qwen35DiskPersistor::write: sync {}", tmp_path.display())
            })?;
        }
        fs::rename(&tmp_path, &final_path).with_context(|| {
            format!(
                "Qwen35DiskPersistor::write: rename {} -> {}",
                tmp_path.display(),
                final_path.display()
            )
        })?;
        // ADR-027 sub-iter 23d-γ: enforce the on-disk budget after every
        // successful write (no-op when budget = 0).
        self.enforce_budget(cfg_dir, &final_path);
        Ok(())
    }

    /// Submit a checkpoint without putting serialization, file I/O, or
    /// `fsync` on the inference thread. At most one older pending checkpoint
    /// is retained while the worker writes; a newer submission replaces it.
    /// The in-flight write is never interrupted, and dropping the persistor
    /// drains the newest pending job before joining the worker.
    ///
    /// Returns `true` when an older pending job was replaced. Returns an error
    /// only when shutdown has begun; persistence failure inside the worker is
    /// logged and does not affect the live in-memory cache.
    pub fn enqueue_write(
        &self,
        cfg: Qwen35HybridConfig,
        lcp_key_hex: String,
        snapshot: Arc<HybridKvCacheSnapshot>,
        sidecar: LcpSidecarMetadata,
    ) -> Result<bool> {
        let writer = self.async_writer.as_ref().ok_or_else(|| {
            anyhow!("Qwen35DiskPersistor::enqueue_write: async writer is unavailable")
        })?;
        let shutting_down = {
            let (lock, _) = &*writer.shared;
            let state = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            state.shutdown
        };
        ensure!(
            !shutting_down,
            "Qwen35DiskPersistor::enqueue_write: writer is shutting down"
        );
        Ok(writer.enqueue(Qwen35DiskWriteJob {
            cfg,
            lcp_key_hex,
            snapshot,
            sidecar,
        }))
    }

    /// Number of accepted writes currently running or pending. Intended for
    /// verbose operator feedback and shutdown diagnostics.
    pub fn pending_writes(&self) -> usize {
        self.async_writer
            .as_ref()
            .map(Qwen35AsyncWriter::pending_jobs)
            .unwrap_or(0)
    }

    /// Mark the beginning of a Qwen request. The returned guard clears the
    /// activity mark on every exit path, including cancellation and errors.
    pub fn begin_request(self: &Arc<Self>) -> Qwen35DiskRequestGuard {
        if let Some(writer) = self.async_writer.as_ref() {
            let (lock, _) = &*writer.shared;
            let mut state = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            state.active_requests = state.active_requests.saturating_add(1);
            state.idle_since = None;
        }
        Qwen35DiskRequestGuard {
            persistor: Arc::clone(self),
        }
    }

    fn finish_request(&self) {
        if let Some(writer) = self.async_writer.as_ref() {
            let (lock, ready) = &*writer.shared;
            let mut state = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            state.active_requests = state.active_requests.saturating_sub(1);
            if state.active_requests == 0 {
                state.idle_since = Some(Instant::now());
                ready.notify_all();
            }
        }
    }

    /// Read the snapshot + sidecar metadata keyed by `(cfg, lcp_key_hex)`
    /// from disk; returns `Ok(None)` when the file doesn't exist (clean
    /// cache miss). Returns `Err` on file-present-but-corrupt (caller
    /// should treat as a cache miss + delete + log; iter-6b's wire-up
    /// implements that recovery).
    ///
    /// The returned tuple is `(snapshot, sidecar)`; the sidecar carries
    /// the original `LcpRegistry::store(...)` arguments needed for
    /// hydrate-time re-insertion.
    pub fn read(
        &self,
        cfg: &Qwen35HybridConfig,
        lcp_key_hex: &str,
        device: &MlxDevice,
    ) -> Result<Option<(HybridKvCacheSnapshot, LcpSidecarMetadata)>> {
        let path = self.path_for_key(cfg, lcp_key_hex);
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(anyhow!(
                    "Qwen35DiskPersistor::read: open {}: {e}",
                    path.display()
                ))
            }
        };
        let pair = deserialize_hybrid_with_sidecar(&bytes, cfg, device).with_context(|| {
            format!(
                "Qwen35DiskPersistor::read: deserialize {} ({} bytes)",
                path.display(),
                bytes.len()
            )
        })?;
        Ok(Some(pair))
    }

    /// Walk `<cache_dir>/<cfg-fingerprint>/` and return every
    /// `(lcp_key, snapshot, sidecar)` triple that successfully
    /// deserializes against `cfg`. Files that fail to deserialize
    /// (corrupt / wrong-config / drift) are skipped with a warning
    /// trace — they don't poison the hydrate.
    ///
    /// Iter-6b.3 calls this at first prefill (when cfg is known) to
    /// seed the in-memory `LcpRegistry` for that cfg via the
    /// sidecar's `(LcpKey, prompt_tokens, sliding_window,
    /// linear_capacity)` fields. Earlier-cfg snapshots (under
    /// different fingerprint subdirs) are NOT hydrated — they live
    /// correctly under their own subdir until a matching-cfg prefill
    /// arrives.
    pub fn hydrate_for_cfg(
        &self,
        cfg: &Qwen35HybridConfig,
        device: &MlxDevice,
    ) -> Result<Vec<(String, HybridKvCacheSnapshot, LcpSidecarMetadata)>> {
        let fingerprint_hex = compute_config_fingerprint_hex(cfg);
        let dir = self.cache_dir.join(&fingerprint_hex);
        let entries = match fs::read_dir(&dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Empty cfg-subdir is a clean cold start — return [].
                return Ok(Vec::new());
            }
            Err(e) => {
                return Err(anyhow!(
                    "Qwen35DiskPersistor::hydrate_for_cfg: read_dir {}: {e}",
                    dir.display()
                ))
            }
        };
        let mut out = Vec::new();
        for entry in entries {
            let entry = entry.with_context(|| {
                format!(
                    "Qwen35DiskPersistor::hydrate_for_cfg: dir entry under {}",
                    dir.display()
                )
            })?;
            let path = entry.path();
            let name = match path.file_name().and_then(|s| s.to_str()) {
                Some(n) => n,
                None => continue,
            };
            if !name.ends_with(".bin") || name.ends_with(".tmp") {
                continue;
            }
            let lcp_key_hex = name.trim_end_matches(".bin").to_string();
            match self.read(cfg, &lcp_key_hex, device) {
                Ok(Some((snap, sidecar))) => out.push((lcp_key_hex, snap, sidecar)),
                Ok(None) => {
                    // Race window: file vanished between read_dir and
                    // open. Skip silently.
                }
                Err(e) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %e,
                        "Qwen35DiskPersistor::hydrate_for_cfg: skipping corrupt cache file"
                    );
                }
            }
        }
        Ok(out)
    }

    /// `cache_dir` getter — used by iter-6b wire-up + tests.
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Compute the cfg-fingerprint subdir name (16-hex chars) for an
    /// arbitrary `cfg` — exposed for tests + log lines that want to
    /// surface "which cfg-subdir is in use" without exposing the full
    /// hashing details.
    pub fn fingerprint_hex_for(cfg: &Qwen35HybridConfig) -> String {
        compute_config_fingerprint_hex(cfg)
    }
}

/// Compute the 8-byte (16-hex-char) compatibility fingerprint of a
/// `Qwen35HybridConfig`.
///
/// QH35 v5 snapshots may compact axis 2 (sequence capacity) to the stored
/// prefix. The fingerprint therefore excludes axis 2 from full-attention
/// and MTP shapes while retaining every non-sequence dimension, layer count,
/// sequence count, codec, fixed DeltaNet state shape, and substrate. This is
/// what lets a checkpoint written by one OpenCode turn hydrate after restart
/// into the differently-sized cache allocated for the next turn.
///
/// The fingerprint also binds [`QWEN35_ROPE_CONVENTION`]: snapshots store K
/// after RoPE, so K written under a different rotary pairing must never
/// hydrate into a cache whose Q uses the current one.
fn compute_config_fingerprint_hex(cfg: &Qwen35HybridConfig) -> String {
    config_fingerprint_hex_with_rope_tag(cfg, QWEN35_ROPE_CONVENTION)
}

/// RoPE convention of the K stored in snapshots. Partial-rotary IMROPE pairs
/// `(p, p + rotary_dim/2)` with the tail passed through (mlx-native 0.15.18).
/// Snapshots written before this tag existed used `(p, p + head_dim/2)`; an
/// empty tag reproduces their fingerprint, so they live in a different
/// directory and are never read. Change this tag whenever the stored K's
/// rotation changes.
pub(crate) const QWEN35_ROPE_CONVENTION: &[u8] = b"rope:imrope-pairs-within-rotary-block";

fn config_fingerprint_hex_with_rope_tag(cfg: &Qwen35HybridConfig, rope_tag: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"QH35-cfg-fp-v2-capacity-independent");
    h.update(rope_tag);
    h.update(&cfg.n_full_attn.to_le_bytes());
    h.update(&cfg.n_linear_attn.to_le_bytes());
    h.update(&[u8::from(cfg.has_mtp)]);
    h.update(&cfg.n_seqs.to_le_bytes());
    for &dim in &[
        cfg.full_attn_shape[0],
        cfg.full_attn_shape[1],
        cfg.full_attn_shape[3],
    ] {
        h.update(&dim.to_le_bytes());
    }
    h.update(&[full_attn_codec_byte(cfg.full_attn_codec)]);
    for &dim in &cfg.linear_conv_shape {
        h.update(&dim.to_le_bytes());
    }
    for &dim in &cfg.linear_recurrent_shape {
        h.update(&dim.to_le_bytes());
    }
    for &dim in &[cfg.mtp_shape[0], cfg.mtp_shape[1], cfg.mtp_shape[3]] {
        h.update(&dim.to_le_bytes());
    }
    // ADR-027 sub-iter 23d-γ: mix the KV substrate into the fingerprint
    // so a snapshot written under one substrate (F32-only / TQ-only /
    // Both) never hydrates into a cache allocated under another — the
    // mismatched (snapshot, cache) substrate pairs would restore nothing
    // and leave the resumed prefix zeroed (silent coherence corruption).
    // Same-process mode is fixed at startup, so same-mode writes and
    // reads still collide exactly as before.
    h.update(&[cfg.kv_substrate as u8]);
    let digest = h.finalize();
    hex::encode(&digest[..8])
}

fn full_attn_codec_byte(codec: FullAttnCodec) -> u8 {
    match codec {
        FullAttnCodec::F32Dense => 0,
    }
}
