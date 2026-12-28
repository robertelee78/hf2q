//! ADR-005 Phase 3 (lines 901–917) item 4/4 — auto-pipeline closer.
//!
//! `hf2q serve --model <repo-or-path>` end-to-end glue that chains:
//!
//! - W51 iter-201 [`crate::serve::quant_select`] (hardware → quant type)
//! - W70 iter-202 [`crate::serve::cache`] (manifest + locks + atomic writes)
//! - W71 iter-203 [`crate::input::integrity`] (per-shard SHA-256 verify)
//!
//! into one entry point: [`resolve_or_prepare_model`].  Given either a
//! filesystem GGUF path or a HuggingFace repo-id, returns a path to a
//! ready-to-load `.gguf` file — downloading + integrity-checking +
//! quantizing as needed, with no manual operator steps.
//!
//! # Design decisions (Chesterton's fence)
//!
//! - **CLI surface unchanged**: `ServeArgs::model` stays `Option<PathBuf>`.
//!   clap's `PathBuf` parser accepts any string, so `--model
//!   google/gemma-4-27b-it` still parses cleanly; we classify in code.
//! - **HF detection heuristic**: a string is a repo-id iff (a) does not
//!   exist on disk AND (b) matches `^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$`.
//!   This is the same shape HF uses (`org/repo-name`) and excludes
//!   absolute paths (start `/`), relative paths (start `./` or `../`),
//!   Windows-shaped paths, and anything with an extension.
//! - **Quantize via subprocess**: per the iter-204 brief, we `Command`-spawn
//!   `hf2q convert` rather than calling the convert library directly. The
//!   convert/ tree is the OOM session's territory (see CLAUDE.md fence
//!   list), and a subprocess boundary keeps the auto-pipeline's failure
//!   modes — non-zero exit, stderr — uniformly observable.
//! - **Exact quant selection**: the hardware-selected quant maps to the
//!   matching conversion selector. The cache and pool identity therefore
//!   describe the bytes that were actually emitted.
//! - **HF cache reuse**: when the source has already been downloaded by
//!   `hf-hub`, the auto-pipeline detects the snapshot via
//!   [`crate::serve::cache::ModelCache::detect_hf_hub_source`] and skips
//!   the re-download.  Bytes never leave `~/.cache/huggingface/hub/`.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{anyhow, Context, Result};

use super::cache::{cache_model_path, ModelCache, QuantEntry, SourcePointer};
use super::quant_select::{quant_type_from_gguf_path, select_quant, GpuInfo, QuantType};
use crate::core::hardware::HardwareProfile;
use crate::core::provenance::{self, compute_source_bundle_sha256, Provenance};
use crate::core::sha256::sha256_file;
use crate::input::integrity::verify_repo;

/// Classify a `--model` argument into one of the two supported shapes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelInput {
    /// Filesystem path that exists; pass through unchanged.
    Path(PathBuf),
    /// HuggingFace repo-id (`org/repo-name`); needs the auto-pipeline.
    HfRepoId(String),
}

/// Classify a `--model` arg as a path or a HF repo-id.
///
/// Decision order (cheapest first):
/// 1. If the arg, treated as a path, exists on disk → `Path`.
/// 2. Else if the arg matches the HF repo-id shape → `HfRepoId`.
/// 3. Else → `Err` with both checks named so the user can fix the input.
///
/// The HF repo-id shape: `^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$`.  Single `/`
/// separator; ASCII alphanumerics + `.`/`_`/`-` only (HF practice; the
/// canonical character class is documented at huggingface.co).  Multi-`/`
/// inputs (subpaths within a repo, anything with a directory component)
/// are rejected — the auto-pipeline operates on whole repos, not files
/// within them.
pub fn classify_model_input(arg: &str) -> Result<ModelInput> {
    if arg.is_empty() {
        return Err(anyhow!("--model is empty"));
    }
    let p = Path::new(arg);
    if p.exists() {
        return Ok(ModelInput::Path(p.to_path_buf()));
    }
    if looks_like_hf_repo_id(arg) {
        return Ok(ModelInput::HfRepoId(arg.to_string()));
    }
    Err(anyhow!(
        "--model={arg} does not exist on disk and is not a valid \
         HuggingFace repo-id (expected `org/repo-name` with only \
         ASCII alphanumerics, '.', '_', '-')"
    ))
}

/// Pure-text check for the HF repo-id shape.  Public for unit tests.
pub fn looks_like_hf_repo_id(arg: &str) -> bool {
    // Reject leading separators / dots so absolute / relative paths
    // never match.  Also reject backslash so Windows-shaped paths get
    // a clean error message rather than an attempted hub fetch.
    if arg.is_empty()
        || arg.starts_with('/')
        || arg.starts_with('.')
        || arg.starts_with('\\')
        || arg.contains('\\')
    {
        return false;
    }
    let parts: Vec<&str> = arg.split('/').collect();
    if parts.len() != 2 {
        return false;
    }
    let valid_part = |s: &str| {
        !s.is_empty()
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
    };
    valid_part(parts[0]) && valid_part(parts[1])
}

/// Map the W51 selection table's `QuantType` to the convert CLI's
/// `--quant <name>` argument.
///
/// Returned `&'static str` matches the exact selectors accepted by the
/// conversion CLI. `IQ2_XXS` is an external-file identity with no
/// conversion path, so it fails closed.
fn map_quant_to_cli(quant: QuantType) -> Result<&'static str> {
    Ok(match quant {
        QuantType::Q2_K => "q2_k",
        QuantType::Q8_0 => "q8_0",
        QuantType::Q6_K => "q6_k",
        QuantType::Q5_K_M => "q5_k_m",
        QuantType::Q4_K_M => "q4_k_m",
        QuantType::Q3_K_M => "q3_k_m",
        QuantType::MXFP4_MOE => {
            return Err(anyhow!(
                "MXFP4_MOE does not select a unique conversion profile; supply the converted split model"
            ))
        }
        QuantType::OTHER => {
            return Err(anyhow!(
                "a mixed or unnamed quantization does not select a conversion target"
            ))
        }
        QuantType::IQ2_XXS => {
            return Err(anyhow!(
                "hf2q convert has no IQ2_XXS target; IQ2_XXS identifies external GGUF files only"
            ))
        }
    })
}

/// Returned by [`resolve_or_prepare_model`].  Carries the path the serve
/// loader needs plus enough metadata for the caller to log + observe
/// what the pipeline did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    /// Final filesystem path to a GGUF ready for `mlx_native::gguf::GgufFile::open`.
    pub gguf_path: PathBuf,
    /// `Some` when the auto-pipeline ran (HF input); `None` for a path passthrough.
    pub repo_id: Option<String>,
    /// `Some` when the auto-pipeline ran; `None` for a path passthrough.
    pub quant: Option<QuantType>,
    /// `true` if the cached entry was used as-is (lookup + verify hit);
    /// `false` if a download/quantize ran (or N/A for a path passthrough).
    pub from_cache: bool,
}

/// End-to-end resolution.  Either passes a filesystem GGUF through, or
/// runs the full auto-pipeline (download → integrity → quantize → record
/// → return) for a HF repo-id.
///
/// `model_arg` accepts either:
/// - A path string (absolute or relative) that exists on disk; returned as-is.
/// - A HF repo-id like `google/gemma-4-27b-it`; downloads + quantizes if
///   not already cached.
///
/// The `cache` argument is `&mut` because the success path mutates the
/// manifest (records source / records quantized / touches LRU).  Pass
/// `&mut ModelCache::open()?` from the caller.
///
/// `no_integrity == true` mirrors the `--no-integrity` CLI flag (off by
/// default, ON only when the operator explicitly opts out).
pub fn resolve_or_prepare_model(
    model_arg: &str,
    cache: &mut ModelCache,
    hw: &HardwareProfile,
    no_integrity: bool,
) -> Result<ResolvedModel> {
    let input = classify_model_input(model_arg)?;
    match input {
        ModelInput::Path(p) => Ok(ResolvedModel {
            gguf_path: p,
            repo_id: None,
            quant: None,
            from_cache: false,
        }),
        ModelInput::HfRepoId(repo_id) => run_auto_pipeline(&repo_id, cache, hw, no_integrity),
    }
}

/// HF-repo-id branch — extracted so unit tests can cover classification +
/// pipeline separately.
fn run_auto_pipeline(
    repo_id: &str,
    cache: &mut ModelCache,
    hw: &HardwareProfile,
    no_integrity: bool,
) -> Result<ResolvedModel> {
    let info = GpuInfo::from_hardware_profile(hw);
    let quant =
        select_quant(&info).with_context(|| format!("hardware → quant selection for {repo_id}"))?;

    tracing::info!(
        repo = repo_id,
        memory_gib = info.memory_gib_floor(),
        quant = quant.as_str(),
        "auto-pipeline: hardware → quant selected"
    );

    // Pre-lock fast path: if cache hit + verify PASS (or short-circuit
    // PASS for hf2q-origin provenance), return immediately.  An `Err`
    // here is load-bearing — it means a hf2q-origin provenance claim
    // was REJECTED (cross-verify against cache shards failed); refuse
    // to proceed rather than silently falling through to re-quantize.
    if let Some(hit) = lookup_and_verify(cache, repo_id, quant, no_integrity)? {
        cache.touch(repo_id).ok(); // best-effort LRU bump
        return Ok(hit);
    }

    // Cache miss (or verify-fail / corruption).  Acquire write lock and
    // re-check after; another concurrent process may have populated it.
    let _lock = cache
        .lock_quant(repo_id, quant)
        .with_context(|| format!("acquire cache write lock for {repo_id}@{}", quant.as_str()))?;

    if let Some(hit) = lookup_and_verify(cache, repo_id, quant, no_integrity)? {
        cache.touch(repo_id).ok();
        return Ok(hit);
    }

    // Step 1: source bytes.  Reuse hf-hub cache if it already has them;
    // otherwise download.
    let snapshot = ensure_source_present(cache, repo_id, no_integrity)?;

    // Step 2: invoke convert subprocess to produce the GGUF.
    let target_gguf = cache_model_path(cache.root(), repo_id, quant)?;
    if let Some(parent) = target_gguf.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create quant dir: {}", parent.display()))?;
    }
    run_convert_subprocess(&snapshot.local_dir, &target_gguf, quant, no_integrity)?;
    verify_quant_identity(&target_gguf, quant).with_context(|| {
        format!(
            "verify converted GGUF quant identity for {repo_id}@{}",
            quant.as_str()
        )
    })?;

    // Step 3: hash + record + flush manifest.
    let bytes = std::fs::metadata(&target_gguf)
        .with_context(|| format!("stat produced GGUF: {}", target_gguf.display()))?
        .len();
    let sha256 = sha256_file(&target_gguf)?;
    let entry = QuantEntry {
        quant_type: quant.as_str().to_string(),
        gguf_path: target_gguf.clone(),
        mmproj_path: None,
        bytes,
        sha256,
        quantized_at_secs: secs_since_epoch(),
        last_used_at_secs: 0,
        quantized_by_version: env!("CARGO_PKG_VERSION").to_string(),
    };
    cache
        .record_quantized(repo_id, entry)
        .with_context(|| format!("record_quantized for {repo_id}@{}", quant.as_str()))?;

    tracing::info!(
        repo = repo_id,
        quant = quant.as_str(),
        path = %target_gguf.display(),
        bytes,
        "auto-pipeline: cache populated"
    );

    Ok(ResolvedModel {
        gguf_path: target_gguf,
        repo_id: Some(repo_id.to_string()),
        quant: Some(quant),
        from_cache: false,
    })
}

/// Try the cache; return `Ok(Some(hit))` only when the manifest entry
/// exists AND the cached GGUF clears the integrity bar by one of three
/// routes:
///
/// 1. `--no-integrity` is set (operator opt-out, logged as `warn`).
/// 2. The GGUF carries hf2q-origin provenance keys (ADR-005 Phase 4
///    iter-207) AND the claimed `hf2q.source_sha256` matches the
///    [`compute_source_bundle_sha256`] of the manifest's recorded
///    `source_shards` — short-circuits the per-load 30 GB SHA-256
///    re-check (logged at `info`).
/// 3. [`ModelCache::verify_quantized`] (W71 / iter-203) PASSES — the
///    full SHA-256 of the cached file matches the manifest entry.
///
/// Returns `Ok(None)` for the "cache miss / cache corrupt / GGUF
/// missing" cases so the caller proceeds to re-populate.
///
/// Returns `Err` for the load-bearing FAILURE mode introduced by
/// iter-207: a GGUF that claims hf2q origin but whose declared
/// `source_sha256` does NOT match the cache's recorded shards.  That's
/// either tampering (bytes mutated post-emit while keys remained), a
/// stale cache that lost shards (we already have the GGUF but not the
/// source bundle that produced it), or a writer/reader version skew —
/// all three are operator-action cases, not "silently re-quantize"
/// cases.
fn lookup_and_verify(
    cache: &ModelCache,
    repo_id: &str,
    quant: QuantType,
    no_integrity: bool,
) -> Result<Option<ResolvedModel>> {
    let entry = match cache.lookup(repo_id, quant) {
        Some(e) => e,
        None => return Ok(None),
    };
    let path = entry.gguf_path.clone();
    if !path.exists() {
        tracing::warn!(
            repo = repo_id,
            quant = quant.as_str(),
            path = %path.display(),
            "cache manifest entry references missing GGUF; re-quantizing"
        );
        return Ok(None);
    }
    if no_integrity {
        tracing::warn!(
            repo = repo_id,
            quant = quant.as_str(),
            "auto-pipeline: --no-integrity set; skipping cached SHA-256 verify (NOT recommended)"
        );
    } else {
        match check_integrity(cache, repo_id, quant, &path)? {
            IntegrityOutcome::Pass => {}
            IntegrityOutcome::Fail => {
                // verify_quantized failed; re-quantize.  Already logged
                // inside check_integrity.
                return Ok(None);
            }
        }
    }
    verify_quant_identity(&path, quant).with_context(|| {
        format!(
            "verify cached GGUF quant identity for {repo_id}@{}",
            quant.as_str()
        )
    })?;
    tracing::info!(
        repo = repo_id,
        quant = quant.as_str(),
        path = %path.display(),
        "auto-pipeline: cache hit"
    );
    Ok(Some(ResolvedModel {
        gguf_path: path,
        repo_id: Some(repo_id.to_string()),
        quant: Some(quant),
        from_cache: true,
    }))
}

fn verify_quant_identity(path: &Path, expected: QuantType) -> Result<()> {
    let actual = quant_type_from_gguf_path(path)?;
    if actual != expected {
        return Err(anyhow!(
            "GGUF quant identity mismatch at {}: cache/conversion selected {} but general.file_type={} identifies {}",
            path.display(),
            expected.as_str(),
            actual.gguf_file_type(),
            actual.as_str(),
        ));
    }
    Ok(())
}

/// Outcome of the integrity check after eliminating `--no-integrity`.
/// Internal to the auto-pipeline; tests assert on its public sibling
/// (`lookup_and_verify`'s `Result<Option<_>>` shape).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntegrityOutcome {
    /// Either `verify_quantized` passed OR the hf2q-origin short-
    /// circuit fired with a matching source-bundle SHA.
    Pass,
    /// `verify_quantized` failed (corruption / mid-write / disk bit-rot).
    /// Caller falls through to re-quantize.
    Fail,
}

/// Run the integrity check for a cached GGUF.  Encapsulates iter-207's
/// three-way branch (provenance short-circuit / verify_quantized /
/// reject-on-mismatch) so `lookup_and_verify` stays readable.
///
/// Errors (the `Err` arm of the return) are reserved for the iter-207
/// **mismatch** case: a GGUF claims hf2q origin but its declared
/// `hf2q.source_sha256` doesn't match the cache's recorded shards.
/// This is a refuse-to-proceed event by design.
fn check_integrity(
    cache: &ModelCache,
    repo_id: &str,
    quant: QuantType,
    gguf_path: &Path,
) -> Result<IntegrityOutcome> {
    // Step 1: cheap GGUF metadata read for provenance detection.
    // GGUF header parsing is O(metadata_count) — milliseconds even on
    // a 30 GB file because tensors are not touched.  If parsing fails,
    // we fall through to the W71 SHA path; the loader will surface a
    // clearer error later if the file is genuinely corrupt at the
    // header level.
    let prov = match mlx_native::gguf::GgufFile::open(gguf_path) {
        Ok(g) => provenance::detect(&g),
        Err(e) => {
            tracing::debug!(
                repo = repo_id,
                quant = quant.as_str(),
                path = %gguf_path.display(),
                error = %e,
                "auto-pipeline: GGUF header peek failed; falling back to verify_quantized"
            );
            Provenance::External
        }
    };

    if let Provenance::Hf2q {
        producer_version,
        source_sha256,
        ..
    } = &prov
    {
        // Compute the cache's notion of the source-bundle SHA from
        // the recorded shards.  `None` here means the manifest has
        // no hashable shards (local source, --no-integrity at
        // download time, or all-non-LFS) — we have nothing to
        // cross-verify against, so fall through to the W71 SHA path.
        let cache_bundle_sha = cache
            .lookup_model(repo_id)
            .and_then(|m| compute_source_bundle_sha256(&m.source_shards));

        match cache_bundle_sha {
            Some(expected) if expected == *source_sha256 => {
                tracing::info!(
                    repo = repo_id,
                    quant = quant.as_str(),
                    producer_version,
                    "auto-pipeline: hf2q-origin GGUF detected; integrity re-check short-circuited"
                );
                return Ok(IntegrityOutcome::Pass);
            }
            Some(expected) => {
                // Provenance claim does NOT match the cache's recorded
                // shards.  Refuse to proceed — operator must remove the
                // cached GGUF or re-source.
                return Err(anyhow!(
                    "hf2q-origin provenance mismatch for {repo}@{quant} at {path}: \
                     GGUF claims hf2q.source_sha256={claimed}, \
                     cache shards compute {expected}. \
                     Either the cached GGUF was tampered with (header keys \
                     altered while the shard manifest stayed put), the \
                     source shards under {repo} were re-fetched after the \
                     GGUF was emitted (so the bundle SHA drifted), or a \
                     writer/reader version skew is in play. \
                     Refusing to short-circuit; remove the cached GGUF \
                     (rm {path}) and re-quantize, or pass --no-integrity \
                     to skip the check entirely (NOT recommended).",
                    repo = repo_id,
                    quant = quant.as_str(),
                    path = gguf_path.display(),
                    claimed = source_sha256,
                ));
            }
            None => {
                tracing::debug!(
                    repo = repo_id,
                    quant = quant.as_str(),
                    "auto-pipeline: hf2q-origin GGUF detected but cache has no \
                     hashable shards; falling back to verify_quantized"
                );
                // fall through to verify_quantized
            }
        }
    }

    // Either External or Hf2q-with-no-cache-shards; run the W71 path.
    if let Err(e) = cache.verify_quantized(repo_id, quant) {
        tracing::warn!(
            repo = repo_id,
            quant = quant.as_str(),
            error = %e,
            "cached GGUF failed integrity check; re-quantizing"
        );
        Ok(IntegrityOutcome::Fail)
    } else {
        Ok(IntegrityOutcome::Pass)
    }
}

/// Source-bytes invariant: after this returns, `<snapshot.local_dir>`
/// holds the unquantized HF snapshot AND the cache manifest carries a
/// matching `SourcePointer::HfHub` entry (with per-shard integrity
/// records when integrity is on).
struct SnapshotInfo {
    local_dir: PathBuf,
}

fn ensure_source_present(
    cache: &mut ModelCache,
    repo_id: &str,
    no_integrity: bool,
) -> Result<SnapshotInfo> {
    // Cheap pre-check — skip download if hf-hub already has the snapshot.
    let detected = ModelCache::detect_hf_hub_source(repo_id);
    let (local_dir, revision) = if let Some(snap) = detected {
        tracing::info!(
            repo = repo_id,
            path = %snap.path.display(),
            revision = %snap.revision,
            "auto-pipeline: hf-hub snapshot already present; skipping download"
        );
        (snap.path, snap.revision)
    } else {
        tracing::info!(repo = repo_id, "auto-pipeline: downloading from HF Hub");
        let progress = crate::progress::ProgressReporter::new();
        let dir = crate::input::hf_download::download_model(repo_id, &progress)
            .map_err(|e| anyhow!("HF download for {repo_id}: {e}"))?;
        // Revision is the snapshot dir's name when it looks like a 40-hex
        // commit SHA — same lift as `cli::resolve_convert_config`.
        let revision = dir
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit()))
            .unwrap_or("main")
            .to_string();
        (dir, revision)
    };

    // Integrity verify (W71) + record into manifest.
    let source = SourcePointer::HfHub {
        path: local_dir.clone(),
        revision: revision.clone(),
    };
    if no_integrity {
        tracing::warn!(
            repo = repo_id,
            "auto-pipeline: --no-integrity set; skipping HF integrity verify (NOT recommended)"
        );
        cache
            .record_source(repo_id, &revision, source)
            .with_context(|| format!("record_source for {repo_id}"))?;
    } else {
        let shards = verify_repo(repo_id, &revision, &local_dir)
            .map_err(|e| anyhow!("HF integrity check for {repo_id}@{revision}: {e}"))?;
        cache
            .record_source_with_shards(repo_id, &revision, source, shards)
            .with_context(|| format!("record_source_with_shards for {repo_id}"))?;
    }

    Ok(SnapshotInfo { local_dir })
}

/// Spawn `hf2q convert` to produce the cached GGUF.
///
/// Subprocess boundary preserves the convert/ tree's fence (ADR-014 P7
/// is actively editing src/quantize/, src/backends/gguf.rs, etc.).  Failure
/// is the subprocess returning non-zero: the auto-pipeline propagates
/// stderr verbatim so an operator sees the convert-side error message.
fn run_convert_subprocess(
    snapshot_dir: &Path,
    target_gguf: &Path,
    quant: QuantType,
    _no_integrity: bool,
) -> Result<()> {
    let bin = std::env::var("CARGO_BIN_EXE_hf2q").unwrap_or_else(|_| {
        // Production fallback: same-binary self-spawn.  `current_exe` is
        // the canonical lookup outside of cargo.
        std::env::current_exe()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "hf2q".to_string())
    });
    let cli_quant = map_quant_to_cli(quant)?;
    let mut cmd = Command::new(&bin);
    cmd.args(convert_command_args(snapshot_dir, target_gguf, quant)?);

    tracing::info!(
        bin = %bin,
        snapshot = %snapshot_dir.display(),
        target = %target_gguf.display(),
        cli_quant,
        "auto-pipeline: spawning convert subprocess"
    );
    let started = std::time::Instant::now();
    let output = cmd
        .output()
        .with_context(|| format!("spawn convert subprocess: {bin}"))?;
    let elapsed_ms = started.elapsed().as_millis();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        return Err(anyhow!(
            "convert subprocess exited with {} (elapsed {}ms)\n\
             --- stdout ---\n{}\n--- stderr ---\n{}",
            output.status,
            elapsed_ms,
            stdout.trim_end(),
            stderr.trim_end(),
        ));
    }
    if !target_gguf.exists() {
        return Err(anyhow!(
            "convert subprocess returned 0 but target GGUF is missing at {}",
            target_gguf.display()
        ));
    }
    tracing::info!(
        target = %target_gguf.display(),
        elapsed_ms = elapsed_ms as u64,
        "auto-pipeline: convert subprocess complete"
    );
    Ok(())
}

fn convert_command_args(
    snapshot_dir: &Path,
    target_gguf: &Path,
    quant: QuantType,
) -> Result<Vec<std::ffi::OsString>> {
    Ok(vec![
        "convert".into(),
        snapshot_dir.as_os_str().to_owned(),
        "--quant".into(),
        map_quant_to_cli(quant)?.into(),
        "--output".into(),
        target_gguf.as_os_str().to_owned(),
    ])
}

fn secs_since_epoch() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
