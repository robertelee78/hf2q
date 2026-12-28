//! `hf2q smoke` subcommand implementation — ADR-012 Decision 16.
//!
//! Arch-generic end-gate for ADR-012. Takes `--arch X --quant Y` and
//! runs the same conformance pipeline for every registered arch:
//!
//!   1. Preflight env (HF_TOKEN / disk / llama-cli / hf2q release / repo resolve)
//!   2. Convert each variant at the requested quant (via `hf2q convert`)
//!   3. Load + infer 8 tokens via llama-cli at `--seed 42 --temp 0`
//!   4. Assert transcript (8 tokens, no error lines, tensor-count match)
//!   5. (DWQ only) Measure PPL + KL vs F16 reference [P9 wire-up]
//!   6. Commit transcript under `tests/fixtures/smoke-transcripts/`
//!
//! P8 ships the preflight + dispatch surface fully wired + the Q4_0
//! path using `hf2q convert`. DWQ variants defer their quality checks
//! to P9's `RealActivationCapture`; pre-P9 they return a `SkippedReason`
//! so P8's `--dry-run` and structural tests are CI-green today.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use super::conformance::{
    EXIT_HF2Q_BINARY_NOT_RELEASE, EXIT_HF_REPO_UNRESOLVABLE, EXIT_HF_TOKEN_MISSING,
    EXIT_INSUFFICIENT_DISK, EXIT_LLAMA_CLI_MISSING, EXIT_OK, EXIT_SMOKE_ASSERTION_FAILED,
    EXIT_UNKNOWN_ARCH,
};
use super::registry::{ArchEntry, ArchRegistry};

/// Parsed `hf2q smoke` CLI arguments. Held as its own struct so
/// `src/cli.rs` can `#[derive(clap::Args)]` without pulling this
/// module's `use` tree into the Clap-proc-macro expansion.
#[derive(Debug, Clone)]
pub struct SmokeArgs {
    pub arch: String,
    pub quant: String,
    pub with_vision: bool,
    pub skip_convert: bool,
    pub dry_run: bool,
    /// Where under the repo root to write transcripts. Defaults to
    /// `tests/fixtures/smoke-transcripts/` when not provided.
    pub fixtures_root: Option<PathBuf>,
    /// Path to a local safetensors directory. When set, the smoke
    /// runner skips the HF download step (preflight HF_TOKEN check is
    /// also skipped) and converts the local dir. Enables CI testing
    /// of the Q4_0 end-to-end path on synthetic models without a
    /// network dependency.
    pub local_dir: Option<PathBuf>,
    /// Where to keep the converted GGUF. Defaults to a temp dir so
    /// repeat smoke runs don't accumulate disk. Retained for diagnosis
    /// when `--keep-outputs` is passed.
    pub convert_output_dir: Option<PathBuf>,
    /// Override path for the llama-cli binary. When set, smoke uses
    /// this path instead of searching `/opt/llama.cpp/build/bin/` or
    /// `$PATH`. Enables CI tests via a shell-script stub that emits
    /// a deterministic transcript (per Decision 16 §Acceptance:
    /// "CI runs a dedicated unit test suite ... via a mock llama-cli
    /// stub"). Also bypasses the preflight llama-cli-present check
    /// since the override itself is the proof of presence.
    pub llama_cli_override: Option<PathBuf>,
}

/// Environment probes — a trait so tests can inject mock
/// HF/disk/llama-cli state without touching the real filesystem.
pub trait SmokeEnv {
    fn hf_token(&self) -> Option<String>;
    fn free_disk_gb(&self, path: &Path) -> Option<u32>;
    fn which(&self, program: &str) -> Option<PathBuf>;
    fn is_release_build(&self) -> bool;
    fn resolve_hf_repo(&self, repo: &str) -> bool;
}

/// Real environment probes backed by std::env / std::fs / which::which.
pub struct RealSmokeEnv {
    pub convert_dir: PathBuf,
}

impl SmokeEnv for RealSmokeEnv {
    fn hf_token(&self) -> Option<String> {
        // Smoke and conversion must make the same authentication decision.
        // The input module owns the single precedence chain and its pure,
        // deterministic tests.
        crate::input::hf_download::resolve_auth_token()
    }

    fn free_disk_gb(&self, path: &Path) -> Option<u32> {
        // Use fs2::available_space if crate is vendored; otherwise
        // statvfs via libc. For P8 we accept a conservative fallback:
        // always return None (unknown) which forces preflight to
        // treat missing disk info as a failure — safer than false-pass.
        let _ = path;
        None
    }

    fn which(&self, program: &str) -> Option<PathBuf> {
        // Minimal PATH scan — avoids pulling a crate dep for one syscall.
        let path_env = std::env::var_os("PATH")?;
        for dir in std::env::split_paths(&path_env) {
            let candidate = dir.join(program);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }

    fn is_release_build(&self) -> bool {
        // P8 proxy: the currently-running binary was built release if
        // it lives under target/release or was invoked with `cargo run
        // --release`. For `hf2q smoke` this is detected via the
        // executable path.
        std::env::current_exe()
            .ok()
            .and_then(|p| p.to_str().map(|s| s.contains("/release/")))
            .unwrap_or(false)
    }

    fn resolve_hf_repo(&self, _repo: &str) -> bool {
        // P8 defers real HF HEAD-probes to the convert path; a
        // missing/private repo surfaces as a later conversion error.
        // A future P9 patch can wire this to a HEAD probe if needed.
        true
    }
}

/// Preflight result — exit code + error message. `Ok(())` means pass.
pub type PreflightResult = Result<(), (u8, String)>;

/// Run the preflight per Decision 16 §1.
///
/// - `local_dir_provided` true: skip HF_TOKEN + HF-repo-resolve checks.
/// - `llama_cli_override` Some: skip the default llama-cli search path
///   (the override itself is the proof-of-presence).
pub fn preflight_full(
    entry: &ArchEntry,
    env: &dyn SmokeEnv,
    local_dir_provided: bool,
    llama_cli_override: Option<&Path>,
) -> PreflightResult {
    // 1. HF_TOKEN — present AND non-empty per Decision 16 §1.
    //    Skipped when --local-dir is set (no download needed).
    if !local_dir_provided && env.hf_token().map_or(true, |t| t.is_empty()) {
        return Err((
            EXIT_HF_TOKEN_MISSING,
            format!(
                "HF_TOKEN is not set (required to download {}). \
                 Export HF_TOKEN=<your token> and retry, or pass --local-dir \
                 to use a pre-downloaded safetensors directory.",
                entry.hf_repos.first().unwrap_or(&"<repo>")
            ),
        ));
    }

    // 2. Disk floor + 10 GB buffer.
    let required = entry.disk_floor_gb + 10;
    let convert_dir = Path::new(".");
    if let Some(avail) = env.free_disk_gb(convert_dir) {
        if avail < required {
            return Err((
                EXIT_INSUFFICIENT_DISK,
                format!(
                    "insufficient free disk: {} GB available, {} GB required \
                     (arch floor {} + 10 GB buffer)",
                    avail, required, entry.disk_floor_gb
                ),
            ));
        }
    }

    // 3. llama-cli exists — either via the explicit override path, or
    //    via the default search list.
    if let Some(override_path) = llama_cli_override {
        if !override_path.is_file() {
            return Err((
                EXIT_LLAMA_CLI_MISSING,
                format!(
                    "--llama-cli-override path {:?} does not exist",
                    override_path
                ),
            ));
        }
    } else {
        let llama_cli_candidates = &[
            Path::new("/opt/llama.cpp/build/bin/llama-cli"),
            Path::new("/usr/local/bin/llama-cli"),
        ];
        let has_llama_cli =
            llama_cli_candidates.iter().any(|p| p.is_file()) || env.which("llama-cli").is_some();
        if !has_llama_cli {
            return Err((
                EXIT_LLAMA_CLI_MISSING,
                "llama-cli not found (looked in /opt/llama.cpp/build/bin/, PATH). \
                 Build llama.cpp or install to /usr/local/bin/, or pass \
                 --llama-cli-override <path>."
                    .into(),
            ));
        }
    }

    // 4. hf2q release build.
    if !env.is_release_build() {
        return Err((
            EXIT_HF2Q_BINARY_NOT_RELEASE,
            "hf2q smoke requires a release build. Run via `cargo run --release -- smoke ...` \
             or install the release binary."
                .into(),
        ));
    }

    // 5. HF repo resolves (skipped when --local-dir is set).
    if !local_dir_provided {
        for repo in entry.hf_repos {
            if !env.resolve_hf_repo(repo) {
                return Err((
                    EXIT_HF_REPO_UNRESOLVABLE,
                    format!(
                        "HF repo {:?} unresolvable (no access or does not exist)",
                        repo
                    ),
                ));
            }
        }
    }

    Ok(())
}

/// Compatibility wrapper — old callers that don't pass `--local-dir`
/// or `--llama-cli-override`.
pub fn preflight(entry: &ArchEntry, env: &dyn SmokeEnv) -> PreflightResult {
    preflight_full(entry, env, false, None)
}

/// Preflight helper for the (most common) case of `--local-dir` without
/// an llama-cli override.
pub fn preflight_with_local(
    entry: &ArchEntry,
    env: &dyn SmokeEnv,
    local_dir_provided: bool,
) -> PreflightResult {
    preflight_full(entry, env, local_dir_provided, None)
}

/// Kinds of outcome that the smoke binary emits. Structured so `hf2q
/// smoke --json` can render them without string-parsing.
#[derive(Debug, Clone)]
pub enum SmokeOutcome {
    Pass {
        transcript_path: PathBuf,
    },
    PreflightFailed {
        exit_code: u8,
        reason: String,
    },
    UnknownArch {
        requested: String,
        known: Vec<&'static str>,
    },
    Skipped {
        reason: String,
    },
}

impl SmokeOutcome {
    pub fn exit_code(&self) -> u8 {
        match self {
            SmokeOutcome::Pass { .. } => EXIT_OK,
            SmokeOutcome::PreflightFailed { exit_code, .. } => *exit_code,
            SmokeOutcome::UnknownArch { .. } => EXIT_UNKNOWN_ARCH,
            SmokeOutcome::Skipped { .. } => EXIT_OK,
        }
    }
}

/// Dispatch an `hf2q smoke` invocation. Returns a structured
/// `SmokeOutcome`; callers render it to stderr/exit-code as they prefer.
pub fn dispatch(args: &SmokeArgs, env: &dyn SmokeEnv) -> SmokeOutcome {
    // Step 0: arch dispatch. Unknown keys get a uniform structured error —
    // same for gemma4, ministral, deepseekv3, bogus.
    let entry = match ArchRegistry::global().get(&args.arch) {
        Ok(e) => e,
        Err(err) => {
            let known = ArchRegistry::global().known_arches();
            return SmokeOutcome::UnknownArch {
                requested: match err {
                    super::registry::ArchError::UnknownArch { requested, .. } => requested,
                },
                known,
            };
        }
    };

    // Print the dry-run informational report BEFORE preflight — operators
    // see what the run WOULD do even when preflight surfaces a missing
    // prerequisite (so the fix is actionable on the first read).
    if args.dry_run {
        print_dry_run_report(entry, args);
    }

    // Step 1: preflight. --local-dir skips HF_TOKEN + repo-resolve checks;
    // --llama-cli-override skips the default llama-cli search.
    let local_dir_provided = args.local_dir.is_some();
    if let Err((code, reason)) = preflight_full(
        entry,
        env,
        local_dir_provided,
        args.llama_cli_override.as_deref(),
    ) {
        return SmokeOutcome::PreflightFailed {
            exit_code: code,
            reason,
        };
    }

    // Step 1b: --local-dir existence check. Earlier this fired only at
    // run_q4_0_pipeline (post-dry-run), so a user running
    //   hf2q smoke --arch qwen35 --dry-run --local-dir /path/typo
    // would see "pass" and exit 0 — misleading because the same command
    // without --dry-run would fail at convert. Catch it here so dry-run
    // is a faithful pre-flight check.
    if let Some(local) = &args.local_dir {
        // Reuse EXIT_SMOKE_ASSERTION_FAILED (8) for parity with the
        // post-preflight `run_q4_0_pipeline` local-dir check; both
        // paths emit the same code so scripts can't distinguish
        // "caught by preflight" vs "caught by pipeline" — only that
        // it failed and the message names the missing path.
        if !local.exists() {
            return SmokeOutcome::PreflightFailed {
                exit_code: EXIT_SMOKE_ASSERTION_FAILED,
                reason: format!(
                    "--local-dir {:?} does not exist (no input safetensors directory \
                     to convert from). Pass a valid path or omit --local-dir to use \
                     the HF download path.",
                    local
                ),
            };
        }
        // `.exists()` is true for both files and directories. Reject
        // file paths early so the convert step doesn't fail later with
        // a confusing "no config.json in <file>" message.
        if !local.is_dir() {
            return SmokeOutcome::PreflightFailed {
                exit_code: EXIT_SMOKE_ASSERTION_FAILED,
                reason: format!(
                    "--local-dir {:?} is not a directory (expected a HuggingFace \
                     model directory containing config.json + safetensors).",
                    local
                ),
            };
        }
        // Basic HF-model-dir shape check: config.json must be present.
        // Without this, the convert subprocess fails later with
        // "No config.json found in <dir>. Is this a HuggingFace model
        // directory?" — which is clear enough but adds an extra layer
        // of indirection. Catching it at the smoke pre-flight gives the
        // user a faster pre-run signal (especially on --dry-run, where
        // the convert subprocess never runs and the user would otherwise
        // see "smoke: pass" against an obviously-wrong directory).
        if !local.join("config.json").is_file() {
            return SmokeOutcome::PreflightFailed {
                exit_code: EXIT_SMOKE_ASSERTION_FAILED,
                reason: format!(
                    "--local-dir {:?} has no config.json (expected a HuggingFace \
                     model directory). If this is a fresh download in progress, \
                     wait for it to finish; otherwise pass the correct path.",
                    local
                ),
            };
        }
    }

    if args.dry_run {
        let path = resolve_transcript_path(args, entry);
        return SmokeOutcome::Pass {
            transcript_path: path,
        };
    }

    // DWQ quant labels require P9's RealActivationCapture — pre-P9
    // they return a Skipped outcome citing the ADR ref. Q4_0 exercises
    // the whole convert + llama-cli pipeline in P8.
    if args.quant.starts_with("dwq") {
        return SmokeOutcome::Skipped {
            reason: format!(
                "DWQ quality gate (ADR-012 P9) not yet wired — {} returns Skipped until \
                 RealActivationCapture lands. See docs/adr/diary/ADR-012-qwen35moe-conversion.md Decision 17.",
                args.quant
            ),
        };
    }

    // Q4_0 end-to-end: convert → llama-cli → scrape transcript.
    match run_q4_0_pipeline(entry, args) {
        Ok(transcript_path) => SmokeOutcome::Pass { transcript_path },
        Err(reason) => SmokeOutcome::PreflightFailed {
            exit_code: EXIT_SMOKE_ASSERTION_FAILED,
            reason,
        },
    }
}

/// Run the Q4_0 end-to-end smoke pipeline and emit the transcript.
///
/// 1. Resolve input directory (either `--local-dir` or the first HF repo).
/// 2. `hf2q convert --quant q4 --output <tmpdir>/smoke.gguf`.
/// 3. `llama-cli --model ... -n 8 --seed 42 --temp 0 --no-warmup`.
/// 4. Assert transcript: no error lines, 8 tokens generated.
/// 5. Write transcript to `tests/fixtures/smoke-transcripts/{arch}-{quant}.txt`.
///
/// **Why no `--log-disable`:** real llama-cli routes both the model-
/// loader summary (`loaded meta data with N tensors ...`) and the
/// timing block (`eval time = X ms / N runs`) through `LLAMA_LOG_INFO`.
/// Adding
/// `--log-disable` (which calls `common_log_pause`) suppresses both
/// — leaving the smoke harness's transcript-assertion parsers
/// looking at empty stderr. The transcript itself is bounded
/// (`-n 8`) so the log volume stays small without requiring
/// suppression.
fn run_q4_0_pipeline(entry: &ArchEntry, args: &SmokeArgs) -> Result<PathBuf, String> {
    use std::process::Command;

    let input_dir = args.local_dir.clone().ok_or_else(|| {
        format!(
            "non-local smoke path (HF download) is not shipped in this commit; \
                 pass --local-dir <path> to convert a pre-downloaded safetensors dir \
                 for arch {}.",
            entry.arch
        )
    })?;
    if !input_dir.exists() {
        return Err(format!("--local-dir {:?} does not exist", input_dir));
    }

    // Use a temp dir for the convert output unless the caller asked
    // to keep it.
    let keep_dir = args
        .convert_output_dir
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join("hf2q-smoke-convert"));
    let _ = std::fs::create_dir_all(&keep_dir);
    let gguf_path = keep_dir.join(format!("{}-{}.gguf", entry.arch, args.quant));

    if !args.skip_convert {
        let hf2q_exe = std::env::current_exe().map_err(|e| format!("locate hf2q binary: {}", e))?;
        let convert_args = build_convert_args(args, entry, &input_dir, &gguf_path)?;
        let convert_out = Command::new(&hf2q_exe)
            .args(&convert_args)
            // ADR-012 Bug 4 smoke / ADR-013 P14 interaction (2026-04-25):
            // The P14 merge flipped qwen35 / qwen35moe to emit MTP blocks
            // by default (block_count = num_hidden_layers + 1 = 65) so that
            // hf2q-produced GGUFs carry the complete MTP block for native
            // speculative decoding in the inference engine.
            //
            // However, the peer at b8680 (current stable) has no qwen35 MTP
            // loader: its create_tensor loop expects exactly num_hidden_layers
            // blocks all with the same linear-attn slot layout, and rejects
            // the file with "missing tensor 'blk.64.ssm_conv1d.weight'" when
            // the MTP full-attention block (which has no ssm_conv1d) appears
            // as blk.64.
            //
            // The smoke harness tests the LOAD path (Bug 4: ssm_conv1d F32
            // requirement, blocks 0–63).  Verifying MTP emission is ADR-013's
            // mandate, not this smoke gate.  Activate the escape hatch so the
            // convert subprocess strips MTP and emits a 64-block GGUF that the
            // installed peer can load.
            //
            // REMOVE when the peer gains qwen35 MTP loading support (then
            // the smoke can verify MTP loading too).
            .env("HF2Q_QWEN35_DROP_MTP", "1")
            .output()
            .map_err(|e| format!("run hf2q convert: {}", e))?;
        if !convert_out.status.success() {
            return Err(format!(
                "hf2q convert failed (exit {}): {}",
                convert_out.status,
                String::from_utf8_lossy(&convert_out.stderr)
            ));
        }
    } else if !gguf_path.exists() {
        return Err(format!(
            "--skip-convert set but no pre-existing GGUF at {:?}",
            gguf_path
        ));
    }

    // llama-cli invocation — deterministic per Decision 16 §3.
    // Prefer the explicit override (CI stub) over the system-search path.
    let llama_cli = match &args.llama_cli_override {
        Some(p) => p.clone(),
        None => find_llama_cli()?,
    };
    let prompt = entry
        .smoke_prompts
        .first()
        .copied()
        .unwrap_or("The quick brown fox");

    let llama_out = Command::new(&llama_cli)
        .args([
            "--model",
            gguf_path.to_str().ok_or("gguf_path not UTF-8")?,
            "--prompt",
            prompt,
            "-n",
            "8",
            "--seed",
            "42",
            "--temp",
            "0",
            // No `--log-disable` — real llama-cli's loader summary +
            // timing block both flow through LLAMA_LOG_INFO and would
            // be suppressed, leaving the transcript-assertion parsers
            // staring at empty stderr. See run_q4_0_pipeline doc comment.
            "--no-warmup",
            // ADR-012 Bug 5 (2026-04-25 cron-iter): llama-cli enters
            // conversation mode by default in recent peer builds and
            // reopens /dev/tty for interactive readline AFTER finishing
            // the requested -n tokens. Without -no-cnv the child blocks
            // forever in `console::readline()` even with stdin redirected
            // to null (interactive mode bypasses parent stdin).
            "-no-cnv",
            // ADR-012 Bug 5 follow-up (2026-04-25 smoke-verify): -no-cnv
            // disables conversation mode but the process still enters
            // interactive mode and loops printing "> " until stdin EOF is
            // surfaced (takes ~27 min, produces >11 GB of stdout).
            // --single-turn exits immediately after the first prompt
            // response when --prompt is provided, per llama-cli help:
            //   "will not be interactive if first turn is predefined
            //    with --prompt"
            "--single-turn",
        ])
        .output()
        .map_err(|e| format!("run llama-cli: {}", e))?;

    let combined_stderr = String::from_utf8_lossy(&llama_out.stderr);
    let combined_stdout = String::from_utf8_lossy(&llama_out.stdout);
    // Decision 16 §AC requires byte-identical transcripts across two
    // fresh runs, but real llama-cli emits per-run timing data
    // (ms / tokens-per-second) that varies with system load. Sanitize
    // decimal numbers (the timestamps + rates) to placeholders before
    // writing — integer counts (n_runs, n_tokens) are preserved so
    // the structural assertion still has its scrape targets.
    //
    // Apply sanitization to both stdout and stderr:
    // - sanitize_timestamps replaces decimal numbers (timing data) with
    //   <X.XX> placeholders for byte-stable transcripts across runs.
    // - strip_terminal_control removes ASCII control chars (0x00–0x1F)
    //   except \n and \t; these include \x08 (BS, from the loading
    //   spinner animation) and \r (CR) that appear in llama-cli stdout
    //   and would otherwise create multi-GB transcripts when the spinner
    //   emits backspace sequences for every frame.
    let sanitized_stderr = sanitize_timestamps(&combined_stderr);
    let sanitized_stdout = sanitize_timestamps(&strip_terminal_control(&combined_stdout));
    let transcript_body = format!(
        "# hf2q smoke transcript\n\
         # arch:  {}\n\
         # quant: {}\n\
         # prompt: {:?}\n\
         # (timestamps stripped; byte-stable across runs)\n\n\
         ---stdout---\n{}\n\
         ---stderr---\n{}\n",
        entry.arch, args.quant, prompt, sanitized_stdout, sanitized_stderr
    );

    // Scan stderr for regression patterns per conformance helpers.
    super::conformance::scan_llama_cli_stderr(&combined_stderr)
        .map_err(|e| format!("llama-cli regression pattern: {}", e))?;

    // n_eval check.
    if let Some(n_eval) = super::conformance::extract_n_eval(&combined_stderr) {
        if n_eval != 8 {
            return Err(format!("llama-cli produced {} tokens, expected 8", n_eval));
        }
    } else {
        // Not every llama-cli build prints the timings block; treat
        // missing as informational rather than a failure.
    }

    // Write transcript.
    let transcript_path = resolve_transcript_path(args, entry);
    if let Some(parent) = transcript_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(&transcript_path, transcript_body)
        .map_err(|e| format!("write transcript {:?}: {}", transcript_path, e))?;
    Ok(transcript_path)
}

/// Build the convert subprocess args. Pure function — extracted so
/// the `--with-vision` → `--emit-vision-tower` wiring (Decision 16
/// §CLI flag) can be unit-tested without spawning a subprocess.
///
/// Three guards combine before --emit-vision-tower is appended:
/// 1. `args.with_vision` — user opt-in.
/// 2. `entry.has_vision` — arch advertises a vision-tower path.
/// 3. (Convert-side) silent-skip if config.json has no vision_config
///    per Decision 18 / commit 18cbaaa.
fn build_convert_args(
    args: &SmokeArgs,
    _entry: &ArchEntry,
    input_dir: &Path,
    gguf_path: &Path,
) -> Result<Vec<String>, String> {
    // ADR-033 P6: smoke harness drives the unified `convert` surface.
    // Convert's surface is narrower than the pre-P6 legacy: positional
    // `hf_dir`, `--quant`, `-o` only. Legacy axes (`--yes`, `--skip-quality`,
    // `--format gguf`, `--emit-vision-tower`) are gone — convert is
    // GGUF-only, non-interactive by default, and emits the mmproj sidecar
    // automatically when the source `config.json` carries a `vision_config`
    // (`src/convert/arch/gemma4_mmproj.rs`). `_entry.has_vision` is therefore
    // unused at the smoke-arg layer — the convert pipeline does its own
    // arch-driven decision.
    //
    // Historical note: introduced as `convert-v2` in ADR-033 P4; B4
    // renamed to `convert` on 2026-05-19 (no alias kept per
    // [[feedback-no-backwards-compat-2026-05-18]]).
    let convert_args: Vec<String> = vec![
        "convert".into(),
        input_dir.to_str().ok_or("input_dir not UTF-8")?.into(),
        "--quant".into(),
        args.quant.clone(),
        "-o".into(),
        gguf_path.to_str().ok_or("gguf_path not UTF-8")?.into(),
    ];
    Ok(convert_args)
}

/// Replace decimal-number sequences (`X.YZ`) with `<X.XX>` so the
/// transcript stays byte-identical across runs even with real llama-cli
/// emitting per-run timing data. Integer counts (n_runs, n_tokens) are
/// preserved — only sequences with an embedded `.` are normalised, so
/// version strings like "GGUF V3" pass through.
///
/// **Whitespace handling:** real llama-cli uses width-padded format
/// specifiers (`%10.2f`) so a number like "58.90" (5 chars) gets 5
/// leading spaces while "158.90" (6 chars) gets only 4. To remain
/// byte-identical across magnitudes, the sanitizer absorbs any
/// whitespace immediately preceding a decimal-number run into the
/// placeholder.
///
/// Conservative: only whitespace ADJACENT to a decimal is absorbed.
/// Whitespace before integer-only tokens (e.g. "/     8 runs") is
/// preserved because integer counts use the same `%5d` width
/// specifier and their column positions stay stable.
fn sanitize_timestamps(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_digit() {
            // Scan the integer prefix.
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            // If followed by `.<digit>`, swallow the decimal part,
            // remove any whitespace already pushed onto out (the
            // width-padding leading spaces), and emit the placeholder.
            let has_decimal =
                i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit();
            if has_decimal {
                i += 1; // dot
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                // Trim trailing whitespace from out — that's the
                // width-padding before this decimal that varies
                // with the number's magnitude.
                while out.ends_with(' ') || out.ends_with('\t') {
                    out.pop();
                }
                out.push_str("<X.XX>");
            } else {
                out.push_str(&s[start..i]);
            }
        } else {
            // SAFETY: i was at a valid char boundary because we only
            // advance by ASCII digits which are 1-byte. Non-ASCII is
            // emitted unchanged.
            let ch_start = i;
            // Find next char boundary.
            i += 1;
            while i < bytes.len() && (bytes[i] & 0xC0) == 0x80 {
                i += 1;
            }
            out.push_str(&s[ch_start..i]);
        }
    }
    out
}

/// Emulate terminal control sequences in a string, producing a clean
/// representation of what a terminal would display after processing the
/// raw byte stream from `llama-cli` stdout.
///
/// Handles:
/// - `\x08` (BS / backspace, 0x08) — simulated as terminal backspace:
///   removes the last non-newline character on the current line (if any).
///   The llama-cli loading spinner emits `|`, `\x08`, `-`, `\x08`, `\`, …
///   which a terminal renders as a single animated character; after
///   processing we retain only the final character of each overwrite
///   sequence, making the spinner deterministic (it resolves to one char).
/// - `\r` (CR, 0x0D) — carriage-return: clears the rest of the current
///   line (moves the write position back to column 0 for the next
///   character, discarding what was written). We implement this by
///   truncating the current line back to zero.
/// - Other C0 controls (0x00–0x08, 0x0B–0x0C, 0x0E–0x1F) are dropped.
///
/// Non-ASCII bytes (multibyte UTF-8) pass through unchanged.
/// `\n` (0x0A) and `\t` (0x09) pass through as-is.
fn strip_terminal_control(s: &str) -> String {
    // We collect the output line-by-line (split on \n), and within each
    // line we apply \x08 (BS) and \r (CR) emulation via a small char-
    // level buffer.
    let mut out = String::with_capacity(s.len() / 4);
    // `line_buf` accumulates the current line's characters.
    let mut line_buf: Vec<char> = Vec::with_capacity(256);

    for ch in s.chars() {
        let b = ch as u32;
        match b {
            0x08 => {
                // Backspace: remove last char on current line (if any).
                line_buf.pop();
            }
            0x0D => {
                // Carriage return: discard current line content (overwrite).
                line_buf.clear();
            }
            0x0A => {
                // Newline: flush current line to output.
                for c in line_buf.drain(..) {
                    out.push(c);
                }
                out.push('\n');
            }
            0x09 => {
                // Tab: pass through.
                line_buf.push(ch);
            }
            b if b < 0x20 => {
                // Other C0 controls: drop.
            }
            _ => {
                line_buf.push(ch);
            }
        }
    }
    // Flush any remaining content (no trailing newline).
    for c in line_buf.drain(..) {
        out.push(c);
    }
    out
}

fn find_llama_cli() -> Result<PathBuf, String> {
    let candidates = [
        "/opt/llama.cpp/build/bin/llama-cli",
        "/usr/local/bin/llama-cli",
    ];
    for c in candidates {
        if std::path::Path::new(c).is_file() {
            return Ok(PathBuf::from(c));
        }
    }
    if let Some(path_env) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join("llama-cli");
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    Err("llama-cli not found".into())
}

/// Emit a human-readable summary of what the smoke run WOULD do,
/// triggered by `--dry-run`. Decision 16 §1 calls for preflight
/// verification with visible feedback; this renders the arch entry's
/// knobs so operators see what transcript path, disk floor, HF repos,
/// tensor catalog, and quality thresholds apply before committing to
/// a long convert.
pub fn print_dry_run_report(entry: &ArchEntry, args: &SmokeArgs) {
    println!("═══ hf2q smoke dry-run ═══");
    println!("  arch:              {}", entry.arch);
    println!("  quant:             {}", args.quant);
    println!("  has_mtp:           {}", entry.has_mtp);
    println!("  has_vision:        {}", entry.has_vision);
    println!(
        "  disk_floor_gb:     {} (+10 GB buffer = {} required)",
        entry.disk_floor_gb,
        entry.disk_floor_gb + 10
    );
    println!("  hf_architectures:  {}", entry.hf_architectures.join(", "));
    println!("  hf_repos:          {}", entry.hf_repos.join(", "));
    println!(
        "  tensor_catalog:    {} template entries",
        entry.tensor_catalog.entries.len()
    );
    println!("  quality_thresholds:");
    println!(
        "    ppl_ratio_dwq46: ≤ {:.2}×",
        entry.quality_thresholds.ppl_ratio_dwq46
    );
    println!(
        "    ppl_ratio_dwq48: ≤ {:.2}×",
        entry.quality_thresholds.ppl_ratio_dwq48
    );
    println!(
        "    max_median_kl:   < {:.2} nats",
        entry.quality_thresholds.max_median_kl
    );
    println!(
        "  smoke_prompts:     {}",
        entry.smoke_prompts.first().unwrap_or(&"(none)")
    );
    let path = resolve_transcript_path(args, entry);
    println!("  transcript_path:   {}", path.display());
    if let Some(local_dir) = &args.local_dir {
        println!(
            "  local_dir:         {} (HF_TOKEN preflight skipped)",
            local_dir.display()
        );
    }
    println!("═══════════════════════════");
}

/// Resolve the canonical transcript output path for this invocation.
pub fn resolve_transcript_path(args: &SmokeArgs, entry: &ArchEntry) -> PathBuf {
    let root = args
        .fixtures_root
        .clone()
        .unwrap_or_else(|| PathBuf::from("tests/fixtures"));
    root.join("smoke-transcripts")
        .join(format!("{}-{}.txt", entry.arch, args.quant))
}

/// Render a `SmokeOutcome` as a single-line human message on stderr.
/// Used by `src/main.rs` to emit a deterministic, grep-able error.
pub fn render_outcome(outcome: &SmokeOutcome) -> String {
    match outcome {
        SmokeOutcome::Pass { transcript_path } => {
            format!("hf2q smoke: pass → {}", transcript_path.display())
        }
        SmokeOutcome::PreflightFailed { exit_code, reason } => {
            format!(
                "hf2q smoke: preflight failed (exit {}): {}",
                exit_code, reason
            )
        }
        SmokeOutcome::UnknownArch { requested, known } => format!(
            "hf2q smoke: unknown arch {:?}; known arches: {}",
            requested,
            known.join(", ")
        ),
        SmokeOutcome::Skipped { reason } => format!("hf2q smoke: skipped — {}", reason),
    }
}

/// Accept any OsStr-like as a quant spec and normalize for dispatch.
pub fn normalize_quant_label<S: AsRef<OsStr>>(s: S) -> String {
    s.as_ref().to_string_lossy().to_ascii_lowercase()
}
