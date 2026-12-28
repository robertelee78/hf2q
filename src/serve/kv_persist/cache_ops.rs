//! ADR-017 §R-F6 — operator-facing KV-cache namespace ops.
//!
//! This module backs `hf2q cache --kv-namespace {list,size,clear}`,
//! closing `docs/operating-kv-cache.md` §11 #4. It deliberately
//! scopes to filesystem walks over the on-disk layout documented in
//! §3 of the runbook (and in `block_store.rs::block_path` /
//! `quarantine_dir`):
//!
//! ```text
//! <PATH>/
//!   locks/                              # advisory flock files (NEVER touched by clear)
//!   models/<fp_short>/
//!     kv/<hex0>/<full_hex>.safetensors  # block envelopes
//!     kv-quarantine/<reason>__<orig>    # corrupted-block holding
//! ```
//!
//! ## Why a fresh module rather than reusing `cache::ModelCache`
//!
//! The weights-side `ModelCache` (`src/serve/cache.rs`) is
//! manifest-driven (it owns `cache_index.json`); the KV cache has
//! NO manifest — `BlockIndex` is rebuilt from disk by
//! `recover_from_disk`. The two trees share `models/` semantics but
//! not state-shape, so a thin fs-walker is the right primitive. The
//! walk pattern itself mirrors `index.rs::recover_from_disk` (lines
//! 177-180) at the directory layer; we just don't validate
//! envelopes — `cache --kv-namespace list` is a sizing report, not
//! a parity check.
//!
//! ## What this module does NOT do
//!
//! - Does not load any model. Pure fs-walk + `fs::remove_dir_all`.
//! - Does not invoke `compute_model_fingerprint`. The CLI's
//!   `--model <repo> [--quant <q>]` arguments are translated to
//!   `<fp_short>` by the same `compute_model_fingerprint(repo,
//!   quant, "", "", "")` rule the spiller uses
//!   (`spiller.rs:242-244`); see [`fp_short_for`].
//! - Does not write to `<root>/locks/`. The §11 #4 spec is explicit
//!   that lock files survive a cache clear (they're session-scoped,
//!   bound to the live `flock(LOCK_EX)` fds in
//!   `block_store.rs::AdvisoryLock`).
//! - Does not honour `<root>/models/<fp_short>/kv-quarantine/` as a
//!   separate clearable scope at this commit — `clear --model` removes
//!   the whole `<fp_short>/` directory (kv + kv-quarantine) since
//!   the operator's intent is "purge everything for this repo".

use std::fs;
use std::io;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::serve::kv_persist::format::compute_model_fingerprint;
use crate::serve::quant_select::QuantType;

/// Env-var consulted as fallback when `--kv-path` is absent. See ADR-017
/// §R-F1 — the runbook documents the operator-facing convention.
pub const HF2Q_KV_PERSIST_PATH_ENV: &str = "HF2Q_KV_PERSIST_PATH";

/// Sentinel file at `<kv_root>/.cache_lock` — touched + flocked
/// non-blocking by the clear path so concurrent clears (and a
/// future serve-side root-lock) collide cleanly. See [`active_serve_guard`].
pub const ACTIVE_SERVE_SENTINEL: &str = ".cache_lock";

/// Resolve the kv-persist root: explicit path wins, else env var, else
/// error. No silent default — see CLI docstring on `CacheAction`.
pub fn resolve_kv_root(kv_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = kv_path {
        return Ok(p.to_path_buf());
    }
    match std::env::var(HF2Q_KV_PERSIST_PATH_ENV) {
        Ok(s) if !s.is_empty() => Ok(PathBuf::from(s)),
        _ => Err(anyhow::anyhow!(
            "hf2q cache --kv-namespace: kv-persist path not provided. \
             Pass --kv-path PATH or set {}=PATH (the path supplied to \
             `hf2q serve --kv-persist=PATH`).",
            HF2Q_KV_PERSIST_PATH_ENV
        )),
    }
}

/// Translate `(repo, quant)` into the same 16-hex `<fp_short>`
/// directory name the spiller writes
/// (`spiller.rs::family_model_fp` calls
/// `compute_model_fingerprint(repo, quant, "", "", "")`).
pub fn fp_short_for(repo: &str, quant: QuantType) -> String {
    compute_model_fingerprint(repo, quant.as_str(), "", "", "").short_hex()
}

pub(crate) fn clear_set_namespace(
    kv_root: &Path,
    repository: &str,
    revision: &str,
    selector: &str,
    identity: &crate::core::provenance::artifact_identity::set::SetIdentity,
    force: bool,
) -> std::result::Result<ClearOutcome, ClearRefusalErr> {
    let fp_short = compute_model_fingerprint(
        &identity.request_model(repository, revision, selector),
        selector,
        "",
        "",
        "",
    )
    .short_hex();
    clear_fingerprint_namespace(kv_root, fp_short, force)
}

/// Catalog commitments suffice to address/delete a namespace; this grants no
/// payload verification or activation authority.
pub(crate) fn clear_catalog_namespace(
    kv_root: &Path,
    catalog: &crate::input::hf_download::gguf_set::HubGgufSet,
    force: bool,
) -> Result<ClearOutcome> {
    catalog.validate()?;
    let fp_short = compute_model_fingerprint(&catalog.request_model(), &catalog.selector, "", "", "").short_hex();
    clear_fingerprint_namespace(kv_root, fp_short, force).map_err(Into::into)
}

fn clear_fingerprint_namespace(
    kv_root: &Path, fp_short: String, force: bool,
) -> std::result::Result<ClearOutcome, ClearRefusalErr> {
    let _guard = if force { None } else {
        Some(active_serve_guard(kv_root).map_err(|error| ClearRefusalErr::Locked(error.to_string()))?)
    };
    let target = kv_root.join("models").join(&fp_short);
    let existed = target.exists();
    let bytes_freed = if existed { dir_total_bytes(&target) } else { 0 };
    if existed {
        fs::remove_dir_all(&target).map_err(|error| ClearRefusalErr::Io(error.to_string()))?;
    }
    Ok(ClearOutcome { fp_short, bytes_freed, existed })
}

/// One row of `cache --kv-namespace list` output. Per-`<fp_short>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvNamespaceEntry {
    /// 16-hex directory name under `<root>/models/`.
    pub fp_short: String,
    /// Total bytes-on-disk under `<root>/models/<fp_short>/` (kv + kv-quarantine).
    pub bytes_on_disk: u64,
    /// Count of `*.safetensors` files under `<root>/models/<fp_short>/kv/`.
    /// Excludes quarantine and `*.tmp.<pid>` scratch (recovery.rs:167-171).
    pub block_count: u64,
}

/// Walk `<root>/models/` and tally one [`KvNamespaceEntry`] per
/// child directory. Tolerates a missing root or a missing `models/`
/// subdir (returns `Ok(vec![])` — the operator may have run before
/// `cmd_serve --kv-persist=PATH` ever started).
pub fn list_namespaces(kv_root: &Path) -> Result<Vec<KvNamespaceEntry>> {
    let models_dir = kv_root.join("models");
    if !models_dir.exists() {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    for entry in
        fs::read_dir(&models_dir).with_context(|| format!("read_dir {}", models_dir.display()))?
    {
        let entry = entry.with_context(|| format!("read entry under {}", models_dir.display()))?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(fp_short) = path.file_name().and_then(|s| s.to_str()).map(str::to_owned) else {
            continue;
        };
        let bytes_on_disk = dir_total_bytes(&path);
        let block_count = count_block_files(&path.join("kv"));
        out.push(KvNamespaceEntry {
            fp_short,
            bytes_on_disk,
            block_count,
        });
    }
    out.sort_by(|a, b| a.fp_short.cmp(&b.fp_short));
    Ok(out)
}

/// Total bytes-on-disk under `<root>/models/`. Mirror of `list_namespaces`
/// summed; kept as a separate primitive so a `cache size --kv-namespace`
/// invocation skips per-entry allocation for very large caches.
pub fn total_bytes(kv_root: &Path) -> u64 {
    dir_total_bytes(&kv_root.join("models"))
}

/// Reason a `--kv-namespace clear` was refused.
#[derive(Debug)]
pub enum ClearRefusal {
    /// `--all` (or `--all --yes`) is not supported under `--kv-namespace`.
    AllNotSupported,
    /// `--model` was missing; per §11 #4 we refuse rather than silently
    /// deleting the whole tree.
    ModelMissing,
    /// Active-serve sentinel flock could not be acquired non-blocking.
    /// Pass `--force` to override.
    Locked,
}

/// Outcome of a successful `--kv-namespace clear`.
#[derive(Debug)]
pub struct ClearOutcome {
    /// 16-hex `<fp_short>` of the removed directory (target of the rm).
    pub fp_short: String,
    /// Bytes freed (computed pre-rm by walking the subtree).
    pub bytes_freed: u64,
    /// `true` when the target directory existed; `false` is idempotent
    /// no-op (operator passed `--model` for a repo that was never cached).
    pub existed: bool,
}

/// Implementation of `hf2q cache clear --kv-namespace --model <repo>
/// [--quant <q>]`. Removes ONE `<fp_short>` directory exactly, never
/// `locks/`, never sibling `<fp_short_other>` dirs.
///
/// `force = true` skips the active-serve sentinel-flock check. The
/// caller is responsible for ensuring `cmd_serve` is stopped.
pub fn clear_namespace(
    kv_root: &Path,
    repo: &str,
    quant: QuantType,
    force: bool,
) -> std::result::Result<ClearOutcome, ClearRefusalErr> {
    if !force {
        match active_serve_guard(kv_root) {
            Ok(_guard) => { /* drop releases */ }
            Err(e) => {
                return Err(ClearRefusalErr::Locked(format!(
                    "kv_root sentinel locked at {}: {}; another `hf2q` \
                     process appears to be holding it. Stop the serve \
                     first or pass --force.",
                    kv_root.join(ACTIVE_SERVE_SENTINEL).display(),
                    e
                )));
            }
        }
    }

    let fp_short = fp_short_for(repo, quant);
    let target = kv_root.join("models").join(&fp_short);
    let existed = target.exists();
    let bytes_freed = if existed { dir_total_bytes(&target) } else { 0 };

    if existed {
        fs::remove_dir_all(&target).map_err(|e| {
            ClearRefusalErr::Io(format!("remove_dir_all({}): {}", target.display(), e))
        })?;
    }

    Ok(ClearOutcome {
        fp_short,
        bytes_freed,
        existed,
    })
}

/// `clear_namespace` removing every quant variant cached for `repo`.
/// Iterates over all known `QuantType`s — kv-namespace fingerprints
/// only vary on `(repo, quant)` per §3 of the runbook.
pub fn clear_namespace_all_quants(
    kv_root: &Path,
    repo: &str,
    force: bool,
) -> std::result::Result<Vec<ClearOutcome>, ClearRefusalErr> {
    let _guard;
    if !force {
        _guard = active_serve_guard(kv_root).map_err(|e| {
            ClearRefusalErr::Locked(format!(
                "kv_root sentinel locked at {}: {}; another `hf2q` \
                 process appears to be holding it. Stop the serve \
                 first or pass --force.",
                kv_root.join(ACTIVE_SERVE_SENTINEL).display(),
                e
            ))
        })?;
    }

    let mut outcomes = Vec::new();
    for q in QuantType::ALL {
        let fp_short = fp_short_for(repo, q);
        let target = kv_root.join("models").join(&fp_short);
        let existed = target.exists();
        let bytes_freed = if existed { dir_total_bytes(&target) } else { 0 };
        if existed {
            fs::remove_dir_all(&target).map_err(|e| {
                ClearRefusalErr::Io(format!("remove_dir_all({}): {}", target.display(), e))
            })?;
        }
        outcomes.push(ClearOutcome {
            fp_short,
            bytes_freed,
            existed,
        });
    }
    Ok(outcomes)
}

/// Error variants returned from `clear_namespace*`. `anyhow::Error`
/// would lose the structured `Locked` discrimination tests check on,
/// so we expose a tiny enum.
#[derive(Debug)]
pub enum ClearRefusalErr {
    Locked(String),
    Io(String),
}

impl std::fmt::Display for ClearRefusalErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Locked(msg) | Self::Io(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for ClearRefusalErr {}

// ---------------------------------------------------------------------------
// Active-serve sentinel — non-blocking flock on `<kv_root>/.cache_lock`.
//
// At this commit `cmd_serve --kv-persist=PATH` does NOT lock the root
// (only per-block files via `block_store.rs::AdvisoryLock`). So this
// guard primarily protects against concurrent clear ops invoked from
// two operator shells; once a future iter adds root-side flock to
// `cmd_serve` (the natural extension), the same sentinel will refuse
// a clear under live serve.
// ---------------------------------------------------------------------------

/// RAII flock-on-drop. Returned to the caller so the lock outlives
/// the directory walk + remove.
pub struct ActiveServeGuard {
    _file: fs::File,
}

/// Acquire `<kv_root>/.cache_lock` via `flock(LOCK_EX | LOCK_NB)`.
/// Errors when the lock is already held by another process. Creates
/// the sentinel file (and `kv_root` if missing) lazily.
fn active_serve_guard(kv_root: &Path) -> io::Result<ActiveServeGuard> {
    if !kv_root.exists() {
        fs::create_dir_all(kv_root)?;
    }
    let path = kv_root.join(ACTIVE_SERVE_SENTINEL);
    let file = fs::File::options()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&path)?;
    let fd = file.as_raw_fd();
    // SAFETY: fd owned by `file`; flock is documented thread-safe.
    let ret = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
    if ret != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(ActiveServeGuard { _file: file })
}

// ---------------------------------------------------------------------------
// Filesystem walk helpers — kept private to the module.
// ---------------------------------------------------------------------------

/// Recursive bytes-on-disk under `dir`. Returns `0` for missing /
/// permission-denied entries so the operator gets a value rather
/// than a hard error on a partially-populated cache. Mirrors
/// `serve::cache::dir_total_bytes` semantics.
fn dir_total_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    for entry in rd.flatten() {
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() {
            total = total.saturating_add(dir_total_bytes(&entry.path()));
        } else {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

/// Count `*.safetensors` files under `kv_dir` (one level deep below the
/// hex-fanout buckets `<kv_dir>/<hex0>/`). Skips `*.tmp.<pid>` scratch
/// per `recovery.rs:167-171`.
fn count_block_files(kv_dir: &Path) -> u64 {
    let mut count = 0u64;
    let Ok(rd) = fs::read_dir(kv_dir) else {
        return 0;
    };
    for fanout in rd.flatten() {
        let path = fanout.path();
        if !path.is_dir() {
            continue;
        }
        let Ok(inner) = fs::read_dir(&path) else {
            continue;
        };
        for f in inner.flatten() {
            let p = f.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                count += 1;
            }
        }
    }
    count
}
