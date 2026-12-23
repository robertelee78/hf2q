//! CLI argument parsing and validation via clap derive API.
//!
//! All environment variable resolution happens here at startup.
//! No global state — CLI args produce a `ConvertConfig` that flows through the pipeline.

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use clap_complete::Shell;

pub(crate) mod complete;
pub(crate) mod completion_install;
pub(crate) mod completion_receipt;
pub(crate) mod completion_startup;

/// hf2q — Pure Rust CLI for converting HuggingFace models to hardware-optimized formats.
#[derive(Parser, Debug)]
#[command(name = "hf2q", version, about, long_about = None)]
pub struct Cli {
    /// Increase logging verbosity (-v, -vv, -vvv)
    #[arg(short, long, action = clap::ArgAction::Count, global = true)]
    pub verbose: u8,

    /// Log output format. `text` (default) emits human-readable colored
    /// output on stderr; `json` emits one JSON object per line (structured
    /// ingest for Loki / Datadog / etc.). ADR-005 Decision #11.
    #[arg(long, value_enum, global = true, default_value = "text")]
    pub log_format: LogFormat,

    /// Explicit log level override. When unset, verbosity (`-v`) controls
    /// the level. When set, this wins and `-v` is ignored. ADR-005
    /// Decision #11.
    #[arg(long, value_enum, global = true)]
    pub log_level: Option<LogLevel>,

    /// Absolute hf2q state root containing config.toml. Defaults to
    /// `$HOME/.hf2q`. Setup writes this file; convert and serve read it.
    #[arg(
        long,
        value_name = "ABSOLUTE_PATH",
        value_hint = clap::ValueHint::DirPath,
        global = true
    )]
    pub state_root: Option<PathBuf>,

    /// Terminal raster protocol for the exact hf2q rabbit logo. `auto`
    /// conservatively detects Kitty/Ghostty or iTerm2-compatible terminals;
    /// `off` suppresses the entire brand banner. Machine-readable, piped,
    /// and non-TTY output always suppresses the banner.
    #[arg(long, value_enum, global = true, default_value = "auto")]
    pub terminal_graphics: TerminalGraphicsArg,

    #[command(subcommand)]
    pub command: Command,
}

/// Log output format (Decision #11).
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum LogFormat {
    /// Human-readable colored stderr (ANSI only when stderr is a TTY).
    Text,
    /// One JSON object per log event (structured ingest).
    Json,
}

/// Native terminal graphics protocol used for the exact hf2q brand asset.
#[derive(Debug, Clone, Copy, clap::ValueEnum, PartialEq, Eq)]
pub enum TerminalGraphicsArg {
    Auto,
    Kitty,
    Iterm2,
    Ansi,
    Off,
}

/// Log level override (Decision #11). When `None`, `-v` flag controls it.
#[derive(Debug, Clone, Copy, clap::ValueEnum, PartialEq, Eq)]
pub enum LogLevel {
    Debug,
    Info,
    Warn,
    Error,
}

impl LogLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            LogLevel::Debug => "debug",
            LogLevel::Info => "info",
            LogLevel::Warn => "warn",
            LogLevel::Error => "error",
        }
    }
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Internal bootstrap used only by the reviewed standalone installer.
    #[command(name = "__standalone-install", hide = true)]
    StandaloneInstall(StandaloneInstallArgs),

    /// Internal request-cancellable authenticated hosted artifact retrieval.
    /// A complete set is preparation only, never runtime admission.
    #[command(name = "__fetch-hub-gguf", hide = true)]
    FetchHubGguf(FetchHubGgufArgs),

    /// Internal cancellable metadata boundary for diagnostic artifact choice.
    #[command(name = "__catalog-hub-gguf", hide = true)]
    CatalogHubGguf(CatalogHubGgufArgs),

    /// Internal cancellable verifier for one server-owned local GGUF.
    #[command(name = "__verify-local-gguf", hide = true)]
    VerifyLocalGguf(VerifyLocalGgufArgs),

    /// Update hf2q through its detected installation channel.
    Update(UpdateArgs),

    /// Remove hf2q through its detected installation channel.
    Uninstall(UninstallArgs),

    /// Learn this Mac and record defaults used by convert and serve.
    Setup(SetupArgs),

    /// Patch an existing GGUF file's metadata without changing tensor bytes
    GgufPatch(GgufPatchArgs),

    /// Preview how a local GGUF would be served without loading tensor data
    Info(InfoArgs),

    /// Inspect an upstream GLP v1–v4 file without loading a model or enabling steering.
    GlpInspect(GlpInspectArgs),
    /// Experimental loopback-only Inkling text control. Requires
    /// HF2Q_UNSAFE_EXPERIMENTS=1. Not a qualified serving profile.
    #[command(name = "inkling-control", hide = true)]
    InklingControl(InklingControlArgs),

    /// Run the pinned Qwen3.8 source-teacher evidence canary.
    ///
    /// This command is intentionally hidden while the official 27B Apple
    /// artifact gate is being established. Without `--execute` it performs
    /// source/corpus/work/destination/capacity preflight only.
    #[command(name = "source-teacher", hide = true)]
    SourceTeacher(SourceTeacherArgs),

    /// Compare the pinned source-teacher target to an external reference.
    #[command(name = "source-teacher-reference", hide = true)]
    SourceTeacherReference(SourceTeacherReferenceArgs),

    /// Verify the closed AcceptanceHoldout evidence against the exact source.
    #[command(name = "source-teacher-acceptance-verify", hide = true)]
    SourceTeacherAcceptanceVerify(SourceTeacherAcceptanceVerifyArgs),

    /// Diagnose RuVector, hardware detection, and disk space
    Doctor,

    /// Generate shell completions
    Completions(CompletionsArgs),

    /// Run text generation from a GGUF model
    Generate(GenerateArgs),

    /// Chat with a served model using a diagnostic scrollback interface
    Chat(ChatArgs),

    /// Derive a GLP direction on-device, export a GGUF and check zero and
    /// live doses. Flash-1214 uses served prompt contrast; qwen35, qwen35moe
    /// and deepseek4 use forced prefixes. Experimental Inkling uses logical
    /// visits and explicit --source. Logit movement is not proof of
    /// improved behavior.
    Calibrate(CalibrateArgs),

    /// Collect Flash-1214 routed-expert importance from the baked cdv3 corpus.
    Imatrix {
        /// deepseek41-mxfp4-lossless split descriptor.
        model: PathBuf,
        /// New imatrix GGUF path. A sibling .report.json records the run.
        #[arg(long)]
        out: PathBuf,
    },

    /// Serve a GGUF model via OpenAI-compatible HTTP API
    Serve(ServeArgs),

    /// ADR-009 parity validation against locked references
    Parity(ParityArgs),

    /// ADR-012 Decision 16 — end-gate smoke test for a registered arch
    Smoke(SmokeArgs),

    /// Manage the local model cache (`~/.cache/hf2q/`).
    ///
    /// `hf2q cache list` enumerates cached models. `hf2q cache size`
    /// totals on-disk bytes. `hf2q cache clear` invalidates entries
    /// (single quant, all quants for one model, or the entire cache).
    /// All clear operations atomically rewrite the cache manifest;
    /// concurrent serves observe coherent before/after state.
    Cache(CacheArgs),

    /// ADR-033 — convert a HuggingFace model directory to GGUF via
    /// the unified policy/quantizer/writer pipeline (the only convert
    /// path post-P6). Per [[feedback-no-backwards-compat-2026-05-18]]:
    /// no migration shims; no alias for legacy `--quant` values; no
    /// `convert-v2` alias (the historical name retired 2026-05-19 via
    /// B4 rename).
    Convert(ConvertCliArgs),

    /// Operate on bundled `tokenizer.json` files (ADR-038 G4-CFA-5e).
    ///
    /// Currently provides `fix-bos`, which patches a `tokenizer.json`'s
    /// `post_processor.single` template + `special_tokens` map so that
    /// `tokenizer.encode(text, add_special_tokens=true)` prepends BOS —
    /// matching how most modern Gemma / Qwen tokenizers ship by default.
    ///
    /// The runtime adapter (`core::tokenizer_adapter::tokenize_with_bos_eos_from_gguf`)
    /// is the load-bearing fix for hf2q's own dispatch paths; this CLI
    /// surface is a belt-and-suspenders option for operators who feed
    /// hf2q's bundled `tokenizer.json` files to other tools.
    Tokenizer(TokenizerArgs),
}

#[derive(clap::Args, Debug)]
pub struct InklingControlArgs {
    /// Verified source-preserved .hf2q.json descriptor.
    #[arg(long)]
    pub model: PathBuf,
    /// Wait for POST /hf2q/v1/models/activate before loading the pinned model.
    /// SIGHUP retires the generation and returns to this waiting state.
    #[arg(long)]
    pub defer_load: bool,
    /// Pinned local Inkling-2-Mini tokenizer assets.
    #[arg(long)]
    pub source: PathBuf,
    #[arg(long, default_value_t = 8081, value_parser = clap::value_parser!(u16).range(1..))]
    pub port: u16,
    #[arg(long, default_value_t = 8192, value_parser = clap::value_parser!(u32).range(1..=131072))]
    pub context: u32,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub slots: u8,
    /// Cancel at the next scheduling boundary after this many seconds, including queue wait (0 disables).
    #[arg(long, default_value_t = 0)]
    pub request_timeout_seconds: u64,
    /// JSON sampling defaults, read again on SIGHUP.
    #[arg(long)]
    pub profile: Option<PathBuf>,
    /// Inkling GLP envelope: local file, Hub repository or file URL.
    /// Bare --glp uses the file hf2q tested. Resolved again on SIGHUP.
    #[arg(
        long,
        value_name = "GLP_GGUF",
        value_hint = clap::ValueHint::FilePath,
        num_args = 0..=1,
        default_missing_value = "auto",
    )]
    pub glp: Option<PathBuf>,
    /// Override the vector's glp.alpha_default. Zero still validates and binds it.
    #[arg(long, requires = "glp")]
    pub glp_alpha: Option<f32>,
    /// Default to the shared prose grammar in the assistant text channel.
    #[arg(long)]
    pub gcd: bool,
    /// Default assistant text to this JSON schema (reloaded on SIGHUP).
    #[arg(long, value_name = "SCHEMA_JSON", conflicts_with = "gcd")]
    pub gcd_schema: Option<PathBuf>,
    /// Require the server schema; reject output overrides and tool selection.
    #[arg(long, requires = "gcd_schema")]
    pub gcd_schema_locked: bool,
    /// New private JSONL file containing raw prompt and generated token IDs.
    #[arg(long)]
    pub trace: Option<PathBuf>,
    /// New per-slice JSONL timing and ownership log.
    #[arg(long)]
    pub schedule: Option<PathBuf>,
    /// Dedicated private directory for authenticated, unencrypted snapshots.
    #[arg(long, requires_all = ["archive_key_file", "archive_bytes"])]
    pub archive: Option<PathBuf>,
    /// A separate regular file containing exactly 32 random bytes.
    #[arg(long, requires = "archive")]
    pub archive_key_file: Option<PathBuf>,
    /// Disk quota including pending writes.
    #[arg(long, requires = "archive", value_parser = clap::value_parser!(u64).range(1..))]
    pub archive_bytes: Option<u64>,
}

#[derive(clap::Args, Debug)]
pub struct FetchHubGgufArgs {
    #[arg(long, required_unless_present = "set_stdin", conflicts_with = "set_stdin")]
    pub repository: Option<String>,
    #[arg(long, required_unless_present = "set_stdin", conflicts_with = "set_stdin")]
    pub revision: Option<String>,
    #[arg(long, required_unless_present = "set_stdin", conflicts_with = "set_stdin")]
    pub artifact: Option<String>,
    #[arg(long, required_unless_present = "set_stdin", conflicts_with = "set_stdin")]
    pub bytes: Option<u64>,
    #[arg(long, required_unless_present = "set_stdin", conflicts_with = "set_stdin")]
    pub sha256: Option<String>,
    #[arg(long, required_unless_present = "set_stdin", conflicts_with = "set_stdin")]
    pub quant: Option<String>,
    /// Read one bounded closed complete-set descriptor from stdin.
    #[arg(long, requires = "cache_root")]
    pub set_stdin: bool,
    /// Explicit private managed-publication root for complete-set retrieval.
    #[arg(long, requires = "set_stdin")]
    pub cache_root: Option<PathBuf>,
}

#[derive(clap::Args, Debug)]
pub struct CatalogHubGgufArgs {
    #[arg(long)]
    pub repository: String,
}

#[derive(clap::Args, Debug)]
pub struct VerifyLocalGgufArgs {
    #[arg(long)]
    pub root: PathBuf,
    #[arg(long)]
    pub artifact: PathBuf,
    #[arg(long)]
    pub bytes: u64,
    #[arg(long)]
    pub sha256: String,
    #[arg(long)]
    pub quant: String,
}

#[derive(clap::Args, Debug, Clone)]
pub struct StandaloneInstallArgs {
    /// Existing canonical user-owned directory that will contain hf2q.
    #[arg(long, value_name = "ABSOLUTE_PATH")]
    pub install_dir: PathBuf,

    /// Downloaded candidate executable already accepted by release policy.
    #[arg(long, value_name = "ABSOLUTE_PATH")]
    pub candidate: PathBuf,

    /// Exact candidate byte length from the immutable release record.
    #[arg(long)]
    pub size: u64,

    /// Exact lowercase SHA-256 from the immutable release record.
    #[arg(long, value_name = "LOWERCASE_HEX")]
    pub sha256: String,
}

#[derive(clap::Args, Debug, Clone)]
pub struct UninstallArgs {
    /// Confirm the exact channel-owned release removal shown by the preview.
    #[arg(long)]
    pub yes: bool,

    /// Also remove only setup-owned config files from the selected state root.
    #[arg(long)]
    pub purge_config: bool,

    /// Also purge the validated hf2q model-cache manifest and models tree.
    #[arg(long)]
    pub purge_cache: bool,
}

#[derive(clap::Args, Debug, Clone)]
pub struct UpdateArgs {
    /// Check the channel or print its exact non-mutating next action.
    #[arg(long, conflicts_with = "rollback")]
    pub check: bool,

    /// Atomically restore the retained previous standalone executable.
    #[arg(long, conflicts_with = "check")]
    pub rollback: bool,
}

#[derive(clap::Args, Debug, Clone)]
pub struct SetupArgs {
    /// Default quant selector used by `hf2q convert` when `--quant` is omitted.
    #[arg(
        long,
        value_name = "QUANT",
        value_hint = clap::ValueHint::Other,
        add = clap_complete::ArgValueCompleter::new(complete::quant_names)
    )]
    pub default_quant: Option<String>,

    /// Default serve bind host. Setup accepts only 127.0.0.1 or 0.0.0.0.
    #[arg(long, value_name = "HOST")]
    pub serve_host: Option<String>,

    /// Default serve port.
    #[arg(long, value_name = "PORT")]
    pub serve_port: Option<u16>,

    /// Default serve scheduler.
    #[arg(long, value_enum, value_name = "POLICY")]
    pub serve_scheduler: Option<SchedulerArg>,

    /// Default active-request slots for inflight-batched serving. Accepted
    /// range 1-8 on every family; the default is 4.
    #[arg(long, value_name = "N")]
    pub serve_max_slots: Option<u32>,

    /// Default disk ceiling for persistent KV data. Accepts bytes or units
    /// such as `32GiB`; `0` means no explicit ceiling.
    #[arg(long, value_name = "SIZE")]
    pub serve_kv_persist_budget: Option<String>,

    /// Accept the displayed values without prompting. A fresh config uses the
    /// canonical Qwen3.8 guide defaults; a rerun retains current values.
    /// Explicit setup flags override individual values.
    #[arg(long, default_value_t = false)]
    pub accept_defaults: bool,
}

#[derive(clap::Args, Debug, Clone)]
pub struct SourceTeacherArgs {
    /// Exact local Qwen3.8-27B snapshot selected by the source manifest.
    #[arg(long, value_name = "DIRECTORY")]
    pub model_dir: PathBuf,

    /// Fresh target artifact destination. Existing entries are never replaced.
    #[arg(long, value_name = "FILE")]
    pub output: PathBuf,

    /// Characterization split to execute. AcceptanceHoldout is unavailable on
    /// this ordinary route.
    #[arg(long, value_enum, value_name = "SPLIT")]
    pub evaluation_split: SourceTeacherEvaluationSplitArg,

    /// Perform the ~54 GB Metal upload and completed one-shot teacher run.
    /// Omit this flag for a model-weight/Metal-allocation-free preflight.
    #[arg(long, default_value_t = false)]
    pub execute: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum SourceTeacherEvaluationSplitArg {
    Calibration,
    PolicyValidation,
}

#[derive(clap::Args, Debug, Clone)]
pub struct SourceTeacherAcceptanceVerifyArgs {
    /// Exact local Qwen3.8-27B snapshot selected by the source manifest.
    #[arg(long, value_name = "DIRECTORY")]
    pub model_dir: PathBuf,
}

#[derive(clap::Args, Debug, Clone)]
pub struct SourceTeacherReferenceArgs {
    /// Exact local Qwen3.8-27B snapshot selected by the source manifest.
    #[arg(long, value_name = "DIRECTORY")]
    pub model_dir: PathBuf,

    /// JSON stdout captured from the completed native source-teacher run.
    #[arg(long, value_name = "FILE")]
    pub native_summary: PathBuf,

    /// Published native full-vocabulary target artifact.
    #[arg(long, value_name = "FILE")]
    pub native_target: PathBuf,

    /// Metadata emitted by the pinned external reference harness.
    #[arg(long, value_name = "FILE")]
    pub external_evidence: PathBuf,

    /// Full-vocabulary target artifact emitted by the external reference.
    #[arg(long, value_name = "FILE")]
    pub external_target: PathBuf,
}

#[derive(clap::Args, Debug)]
pub struct TokenizerArgs {
    #[command(subcommand)]
    pub action: TokenizerAction,
}

#[derive(Subcommand, Debug)]
pub enum TokenizerAction {
    /// Patch `<path>` in place so its `post_processor.single` template
    /// prepends BOS. Idempotent: re-runs are no-ops. Reads BOS metadata
    /// (token id + text) from a sibling GGUF when `--gguf <path>` is
    /// given; otherwise the operator must supply `--bos-id` + `--bos-text`.
    FixBos {
        /// Path to the `tokenizer.json` file to patch.
        #[arg(value_name = "TOKENIZER_JSON")]
        path: PathBuf,

        /// Optional sibling GGUF — when supplied, reads
        /// `tokenizer.ggml.bos_token_id` and resolves the token text
        /// via the same logic as the runtime adapter.
        #[arg(long, value_name = "GGUF")]
        gguf: Option<PathBuf>,

        /// Override the BOS token id (when no `--gguf` is given).
        /// Default `2` matches Gemma family.
        #[arg(long, default_value_t = 2)]
        bos_id: u32,

        /// Override the BOS token text. Default `<bos>`.
        #[arg(long, default_value = "<bos>")]
        bos_text: String,
    },
}

/// `hf2q convert <hf-dir> --quant <name> -o <out.gguf>` clap args.
///
/// Resolved to [`crate::convert::ConvertArgs`] in `main.rs::cmd_convert`.
#[derive(clap::Args, Debug, Clone)]
pub struct ConvertCliArgs {
    /// Local Hugging Face model directory or public model reference.
    /// Existing paths and explicit `./`, `../`, or absolute paths remain
    /// local. A non-path repository ID or canonical huggingface.co model,
    /// tree, blob, or resolve URL is downloaded natively after its revision
    /// is resolved to an immutable commit. Mutually exclusive with `--repo`.
    #[arg(conflicts_with = "repo")]
    pub hf_dir: Option<PathBuf>,

    /// Check a local HF directory against an exact experimental catalog.
    /// Requires HF2Q_UNSAFE_EXPERIMENTS=1. Headers only; writes no files.
    #[arg(
        long,
        value_name = "GGUF_ARCH",
        requires = "hf_dir",
        conflicts_with_all = [
            "repo", "revision", "source_repo", "source_revision", "source_ref", "quant",
            "output", "imatrix", "imatrix_corpus", "imatrix_out",
            "imatrix_n_ctx", "mmproj", "text_only", "mmproj_output"
        ]
    )]
    pub experimental_catalog: Option<String>,

    /// Convert a pinned local checkpoint or a verified Inkling bundle.
    /// Requires HF2Q_UNSAFE_EXPERIMENTS=1. Qwen4 (qwen4exp or qwen4exp-b2)
    /// takes --quant bf16 (every source value), q8_0 or q4_k_m and includes
    /// vision unless --text-only; a plain `hf2q convert DIR` does the same. Inkling
    /// (inkling2_loop) takes --quant inkling2-source-preserved from the HF
    /// directory, including vision and MTP, or --quant q8_0 or nvfp4 for an
    /// ordinary GGUF. Only a verified .hf2q.json can be the input to
    /// q8_0/q6_k/q5_k_m/q4_k_m overlays. These write a dependent
    /// .c3.gguf overlay, not a standalone model. Set HF2Q_INKLING_IMATRIX
    /// and HF2Q_INKLING_IMATRIX_SHA256 to the frozen Inkling calibration
    /// file and its independently recorded digest.
    #[arg(
        long, value_parser = ["qwen4exp", "qwen4exp-b2", "inkling2_loop"],
        requires_all = ["hf_dir", "quant", "output"],
        conflicts_with_all = [
            "experimental_catalog", "repo", "revision", "source_repo", "source_revision",
            "source_ref", "imatrix", "imatrix_corpus", "imatrix_out", "imatrix_n_ctx",
            "mmproj", "mmproj_output"
        ]
    )]
    pub experimental_family: Option<String>,

    /// Compatibility spelling for a Hugging Face model reference. Downloads
    /// use hf2q's in-process `hf-hub` client and standard Hub cache/token
    /// discovery; no Python or external Hub CLI is required.
    #[arg(long, conflicts_with = "hf_dir")]
    pub repo: Option<String>,

    /// Optional branch, tag, or full commit for a remote positional reference
    /// or `--repo`. It must match any URL-embedded revision and is resolved to
    /// a full immutable commit before transfer. Invalid for local paths.
    #[arg(long, value_name = "REVISION")]
    pub revision: Option<String>,

    /// Provenance repo for an already-downloaded positional `<hf_dir>`.
    /// This does not download anything; hf2q verifies the local bytes against
    /// the exact Hugging Face revision before conversion and writes the same
    /// immutable receipt produced by `--repo` conversions.
    #[arg(
        long,
        requires = "hf_dir",
        conflicts_with_all = ["repo", "source_ref"],
        value_name = "HF_REPO"
    )]
    pub source_repo: Option<String>,

    /// Exact 40-hex Hugging Face commit for `--source-repo`.
    #[arg(
        long,
        requires = "source_repo",
        conflicts_with_all = ["repo", "source_ref"],
        value_name = "REVISION"
    )]
    pub source_revision: Option<String>,

    /// Hub identity for a local positional `<hf_dir>` source directory,
    /// spelled `<repo>` or `<repo>@<revision>`. hf2q resolves the revision to
    /// one exact immutable commit (a bare `<repo>` uses the repository's
    /// current default revision), fetches the Hub's file listing for that
    /// commit, and verifies every local source file's bytes against the
    /// Hub-declared identity before conversion; the receipt then matches a
    /// remote conversion of the same source. A mismatched or missing file
    /// is refused without a receipt. Invalid for remote positionals or
    /// `--repo`.
    #[arg(
        long,
        requires = "hf_dir",
        conflicts_with_all = ["repo", "source_repo", "source_revision"],
        value_name = "HF_REPO[@REVISION]"
    )]
    pub source_ref: Option<String>,

    /// File-type to quantize to. Accepts:
    ///   - Standard GGUF ftypes: `f32`, `f16`, `bf16`, `q4_0`,
    ///     `q4_1`, `q5_0`, `q5_1`, `q8_0`, `q2_k`, `q3_k_s/m/l`,
    ///     `q4_k_s/m`, `q5_k_s/m`, `q6_k`, `iq4_nl`.
    ///   - Apex algorithmic tiers (MoE arches only): `apex-quality`,
    ///     `apex-i-quality`, `apex-balanced`, `apex-i-balanced`,
    ///     `apex-compact`, `apex-i-compact`, `apex-mini`.
    ///   - DeepSeek-V4 agent profile: `deepseek4-agentic-q2` (Q2_K
    ///     expert gate/up, Q3_K expert down, Q8_0 context path).
    ///   - Experimental Inkling bundle only: `inkling2-source-preserved`.
    ///
    /// Reserved / out-of-scope names (per ADR §P7 AC#1 + Decision §6).
    /// Each surfaces a typed `QuantSelectorError` variant with an
    /// operator-actionable hint pointing at the supported alternative:
    ///   - `dwq` → `DwqReserved` (reserved until ADR-046's native
    ///     affine artifact, trainer, quality, and runtime gates land).
    ///   - `tq1_0`, `tq2_0` → `TqOutOfV1Scope` (recognized ftypes
    ///     without a Quantizer impl in v1).
    ///   - bare `apex` → `ApexUnqualified` (must pick an explicit
    ///     tier; no implicit default).
    ///   - `apex-custom` → `ApexCustomRequiresTensorTypeFile`
    ///     (requires `--tensor-type-file <path>`).
    ///   - `apex-nano`, `apex-i-nano`, `apex-micro`, `apex-i-micro` →
    ///     `ApexTierOutOfScope` (mudler experimental tiers dropped
    ///     from v1; reach via `apex-custom`).
    ///   - any other `apex-<x>` → `UnknownApexTier` (lists the
    ///     supported tier set in the message).
    ///
    /// Parsed via `QuantSelector::from_name`; unrecognized values
    /// surface as input errors. When omitted, the value recorded by
    /// `hf2q setup` is used; without either source, hf2q selects from the
    /// live hardware profile. Per
    /// [[feedback-no-backwards-compat-2026-05-18]]: no legacy aliases.
    #[arg(
        long,
        value_hint = clap::ValueHint::Other,
        add = clap_complete::ArgValueCompleter::new(complete::quant_names)
    )]
    pub quant: Option<String>,

    /// Destination file or existing directory. DeepSeek-V4.1 text/default
    /// and experimental family bundles require .hf2q.json and publish an
    /// immutable GGUF set. Inkling overlays require a new .c3.gguf file.
    /// --mmproj and other families write one GGUF.
    /// Remote models default to the managed model directory. No implicit overwrites.
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Internal no-replace publication contract used by managed conversion.
    #[arg(long, hide = true, default_value_t = false, conflicts_with = "experimental_catalog")]
    pub no_clobber: bool,

    /// Build and report the exact tensor/type/byte plan without creating
    /// output files, directories, or locks. Source download or provenance
    /// hashing may still read the complete input; no tensor payload is
    /// materialized by the converter.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with_all = ["imatrix_corpus", "imatrix_out"]
    )]
    pub dry_run: bool,

    /// Explicit pre-computed imatrix for standard or APEX quantization.
    /// Required for I-tier APEX; mutually exclusive with --imatrix-corpus.
    /// DeepSeek-V4.1 verifies exact bytes against the Flash-1214 native cdv3
    /// calibration, the only one it accepts, and requires the official source
    /// weights. Origin, datasets and mapping
    /// are recorded in GGUF metadata and the local/remote conversion receipt.
    /// No neighboring file is discovered or selected automatically.
    #[arg(long, conflicts_with = "imatrix_corpus")]
    pub imatrix: Option<PathBuf>,

    /// Auto-generate an imatrix in-memory during convert by running the
    /// hf2q decoder over the named calibration corpus. ADR-033 §Pi
    /// "Phase B" — SHIPPED 2026-05-19 (Stage 3c). The driver converts
    /// the source `<hf_dir>` to a temporary F16 GGUF, loads it via the
    /// per-arch inference path, tokenizes the corpus, and runs
    /// `forward_prefill` over `--imatrix-n-ctx`-sized chunks (default
    /// 512 while intercepting per-tensor activations.
    ///
    /// **Supported arches: Gemma 4 plus dense and MoE Qwen3.5-family
    /// decoders.** Other arches (MiniMax-M2, BERT, etc.) surface
    /// `ImatrixError::UnsupportedArchForDriver`. For those, use the
    /// `--imatrix <file>` flag with a pre-computed `.imatrix.gguf`.
    ///
    /// Accepted values: `cdv3` (bartowski's default, baked at compile
    /// time), `mudler` (selector parses but the corpus itself is
    /// not yet bundled — typed CorpusRead error), or
    /// `user-file:<path>` for an operator-supplied `.txt` corpus.
    ///
    /// Wall time: roughly seconds per chunk × ~100 chunks on a 26B-A4B
    /// Gemma 4 — operator-coffee-time, not CI-time.
    #[arg(long, conflicts_with = "imatrix")]
    pub imatrix_corpus: Option<String>,

    /// Optional side-effect: write the imatrix used by this convert
    /// run to the given path. Useful both for caching in-tree-computed
    /// imatrices (`--imatrix-corpus`) and for round-tripping
    /// pre-computed ones (`--imatrix <file>`). The on-disk format
    /// matches stock `llama-imatrix --output-format gguf`.
    #[arg(long)]
    pub imatrix_out: Option<PathBuf>,

    /// Context length for in-tree imatrix collection (ADR-033 §Pi
    /// Stage 3c). Only consulted when `--imatrix-corpus` is set;
    /// ignored on the `--imatrix <file>` load path (the loaded file's
    /// `imatrix.chunk_size` KV is authoritative there). Defaults to
    /// 512 to match stock `llama-imatrix -c 512`. Must be > 0; the
    /// corpus must tokenize to at least this many tokens or the
    /// driver surfaces `ImatrixError::CorpusTooShort`.
    ///
    /// Larger `n_ctx` means fewer, longer chunks per forward-pass
    /// loop — useful for matching imatrices produced by stock
    /// llama-imatrix with non-default `-c` values, but at the cost
    /// of more memory per forward pass.
    #[arg(long)]
    pub imatrix_n_ctx: Option<u32>,

    /// Export only the multimodal projector (mmproj) sidecar instead of
    /// the text decoder. This expert mode is retained for repairing or
    /// replacing a projector independently. By default, a supported
    /// multimodal source produces text plus its projector. DeepSeek-V4.1
    /// includes the projector inside its immutable generation.
    ///
    /// When set, hf2q routes the input model through its family-specific
    /// projector emitter. The output GGUF carries the vision tower (`v.*`)
    /// plus projector (`mm.*`) tensors and the `clip.*` metadata schema;
    /// text-decoder tensors are intentionally excluded.
    /// Conventional output filename: `<basename>-mmproj.gguf` —
    /// operator picks via `--output`.
    ///
    /// Currently supported arches include Gemma 4 multimodal,
    /// Qwen3.5/Qwen3-VL conditional-generation families, and DeepSeek-V4.1.
    #[arg(long, default_value_t = false, conflicts_with = "text_only")]
    pub mmproj: bool,

    /// Convert only the text decoder even when the source contains a
    /// supported vision tower. This is the explicit opt-out from hf2q's
    /// default paired text + projector conversion contract.
    #[arg(long, default_value_t = false, conflicts_with = "mmproj")]
    pub text_only: bool,

    /// Override the projector path for an automatic paired conversion.
    /// Without this flag, `<output-stem>-mmproj.gguf` is used beside the
    /// text GGUF. Paired outputs must share one directory. DeepSeek-V4.1
    /// rejects this flag: its projector is generation/mmproj.gguf. Invalid
    /// for `--text-only` and projector-only `--mmproj`.
    #[arg(
        long,
        value_name = "GGUF",
        conflicts_with_all = ["mmproj", "text_only"]
    )]
    pub mmproj_output: Option<PathBuf>,
}

#[derive(clap::Args, Debug)]
pub struct GgufPatchArgs {
    /// Input GGUF file
    pub input: PathBuf,

    /// Output GGUF path. Required unless --in-place or --dry-run is set.
    #[arg(long, conflicts_with = "in_place")]
    pub output: Option<PathBuf>,

    /// Rewrite the input file atomically in place
    #[arg(long, conflicts_with = "output", default_value_t = false)]
    pub in_place: bool,

    /// Add tokenizer.chat_template from the architecture default.
    ///
    /// This is currently the default and only patch operation; the flag is
    /// accepted for explicit operator intent and forward-compatible scripts.
    #[arg(long, default_value_t = false)]
    pub add_chat_template_from_arch: bool,

    /// Report the planned action without writing
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
}

/// Top-level args for `hf2q cache`. The actual surface is split into
/// `CacheAction` subcommands (clap convention shared with `parity`).
#[derive(clap::Args, Debug)]
pub struct CacheArgs {
    #[command(subcommand)]
    pub action: CacheAction,
}

/// `hf2q cache` subcommands. ADR-005 Phase 3 iter-205 (AC line 5351).
///
/// ADR-017 §R-F6 extension: the `--kv-namespace` flag (orthogonal to
/// the weights-side surface) flips the action's target from the
/// model-weights cache to the on-disk persistent KV-cache subtree
/// (`<kv-persist>/models/<fp_short>/`). Path discovery order when
/// `--kv-namespace` is set:
///
/// 1. `--kv-path PATH` (explicit; first to win).
/// 2. `HF2Q_KV_PERSIST_PATH` env var.
///
/// We do NOT silently fall back to the weights-cache root or any
/// implicit default — see `docs/operating-kv-cache.md` §3 / ADR-017
/// §R-F1: the kv-persist path is operator-supplied at `cmd_serve`
/// startup with no default, and guessing here could clear an
/// unintended directory.
#[derive(Subcommand, Debug)]
pub enum CacheAction {
    /// List cached models with their quantizations and on-disk sizes.
    ///
    /// With `--kv-namespace`: enumerates per-model directories under
    /// `<kv-persist>/models/<fp_short>/` (one row per `<fp_short>`)
    /// with bytes-on-disk + block count under that subtree. Closes
    /// `docs/operating-kv-cache.md` §11 #4 (ADR-017 §R-F6).
    List {
        /// Switch this action to the persistent KV-cache subtree
        /// instead of the model-weights cache. ADR-017 §R-F6.
        #[arg(long, default_value_t = false)]
        kv_namespace: bool,

        /// KV-persist root override. Required (or via
        /// `HF2Q_KV_PERSIST_PATH`) when `--kv-namespace` is set.
        #[arg(long, value_name = "PATH", requires = "kv_namespace")]
        kv_path: Option<PathBuf>,
    },

    /// Print the total on-disk size of the cache.
    ///
    /// With `--kv-namespace`: total bytes-on-disk under
    /// `<kv-persist>/models/`.
    Size {
        /// Switch this action to the persistent KV-cache subtree.
        /// ADR-017 §R-F6.
        #[arg(long, default_value_t = false)]
        kv_namespace: bool,

        /// KV-persist root override. Required (or via
        /// `HF2Q_KV_PERSIST_PATH`) when `--kv-namespace` is set.
        #[arg(long, value_name = "PATH", requires = "kv_namespace")]
        kv_path: Option<PathBuf>,
    },

    /// Clear cache entries — single (model, quant), all quants for
    /// one model, or the entire cache (`--all --yes`).
    ///
    /// With `--kv-namespace --model <repo>`: removes the per-`(repo,
    /// quant)` directory at `<kv-persist>/models/<fp_short>/kv/`.
    /// `--model` is REQUIRED for kv-namespace clear (no `--all`
    /// shortcut — operator runbook §11 #4 specifically calls for
    /// per-repo scope; whole-cache wipe stays as `rm -rf
    /// <kv-persist>` on a stopped serve). Does NOT touch
    /// `<kv-persist>/locks/` (those are session-scoped) or other
    /// repos' subtrees.
    Clear {
        /// HF repo-id of the model whose cache entry to clear
        /// (e.g. `google/gemma-4-27b-it`). Required unless `--all`
        /// (weights-side) or always-required for `--kv-namespace`.
        #[arg(long)]
        model: Option<String>,

        /// Limit removal to a single quantization (`Q8_0`, `Q6_K`,
        /// `Q4_K_M`, `Q3_K_M`). When omitted with `--model`, every
        /// quant cached for that model is removed (plus the model dir
        /// `source/` and `repo_meta.json`).
        ///
        /// For `--kv-namespace` the per-`(repo, quant)` fingerprint
        /// only varies by `(repo, quant)` at this commit (see
        /// `docs/operating-kv-cache.md` §3); omitting `--quant`
        /// removes every quant variant cached for the repo.
        #[arg(long)]
        quant: Option<String>,

        /// Clear every cached model. Refuses without `--yes` to
        /// prevent accidental wipes (the entire on-disk cache is
        /// removed; manifest is reset to empty). Refused under
        /// `--kv-namespace` — see variant docstring.
        #[arg(long, default_value_t = false)]
        all: bool,

        /// Confirm a destructive operation. Required by `--all`.
        #[arg(long, default_value_t = false)]
        yes: bool,

        /// Switch this action to the persistent KV-cache subtree.
        /// ADR-017 §R-F6.
        #[arg(long, default_value_t = false)]
        kv_namespace: bool,

        /// KV-persist root override. Required (or via
        /// `HF2Q_KV_PERSIST_PATH`) when `--kv-namespace` is set.
        #[arg(long, value_name = "PATH", requires = "kv_namespace")]
        kv_path: Option<PathBuf>,

        /// Override the active-serve sentinel-flock guard. Use only
        /// when you know no `hf2q serve --kv-persist=SAME_PATH` is
        /// running against this cache root (a stopped serve can
        /// leave a stale sentinel under abnormal exit; this flag
        /// re-enables clear in that case).
        #[arg(long, default_value_t = false)]
        force: bool,
    },
}

#[derive(clap::Args, Debug, Clone)]
pub struct SmokeArgs {
    /// Arch key as registered in `src/arch/` (qwen35, qwen35moe)
    #[arg(
        long,
        value_hint = clap::ValueHint::Other,
        add = clap_complete::ArgValueCompleter::new(complete::architecture_names)
    )]
    pub arch: String,

    /// Quant method to smoke-test
    #[arg(
        long,
        default_value = "q4_0",
        value_hint = clap::ValueHint::Other,
        add = clap_complete::ArgValueCompleter::new(complete::quant_names)
    )]
    pub quant: String,

    /// Also exercise the --emit-vision-tower path (dense variants with vision_config)
    #[arg(long, default_value_t = false)]
    pub with_vision: bool,

    /// Skip the convert step and reuse an existing GGUF on disk
    #[arg(long, default_value_t = false)]
    pub skip_convert: bool,

    /// Run preflight + dispatch, skip convert/inference, emit transcript path
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,

    /// Fixtures root (defaults to `tests/fixtures/`)
    #[arg(long)]
    pub fixtures_root: Option<PathBuf>,

    /// Use a local safetensors directory instead of downloading from HF.
    /// When set, preflight skips HF_TOKEN + repo-resolution checks.
    /// Enables CI testing of the Q4_0 end-to-end path on synthetic models.
    #[arg(long)]
    pub local_dir: Option<PathBuf>,

    /// Keep converted GGUF(s) in this directory. Defaults to a temp dir
    /// so repeat smoke runs don't accumulate disk.
    #[arg(long)]
    pub convert_output_dir: Option<PathBuf>,

    /// Override path for llama-cli. When set, preflight skips the default
    /// llama-cli search (/opt/llama.cpp/build/bin/ + PATH) and the smoke
    /// runner uses this path directly. Enables CI tests to inject a
    /// mock stub emitting a deterministic transcript.
    #[arg(long)]
    pub llama_cli_override: Option<PathBuf>,
}

#[derive(clap::Args, Debug)]
pub struct GlpInspectArgs {
    /// Local upstream GLP GGUF v3 file.
    #[arg(value_hint = clap::ValueHint::FilePath, required_unless_present = "published")]
    pub path: Option<PathBuf>,

    /// List the GLP files on Hugging Face for --model and whether
    /// hf2q can run each. Selects and installs nothing.
    #[arg(long, requires = "model", conflicts_with_all = ["path", "json"])]
    pub published: bool,

    /// Emit the complete format report as JSON.
    #[arg(long)]
    pub json: bool,

    /// Also say whether hf2q can run the file on this local model, and every
    /// reason when it cannot. Reads a sample of the weights; loads nothing.
    #[arg(long, value_name = "MODEL", value_hint = clap::ValueHint::FilePath)]
    pub model: Option<PathBuf>,
}

#[derive(clap::Args, Debug)]
// Keep the public catalog flag free of references to hidden flags: shell
// completion projects only public arguments. Enforce exclusivity on `info`.
#[command(group(clap::ArgGroup::new("inspection_mode")
    .args(["experimental_catalog", "experimental_qwen4_ple"])))]
pub struct InfoArgs {
    /// Path to the text-model GGUF to inspect.
    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        add = clap_complete::ArgValueCompleter::new(complete::decoder_model_paths)
    )]
    pub model: PathBuf,

    /// Validate a local HF directory, GGUF or .hf2q.json bundle against an
    /// exact experimental catalog instead of previewing serving. Bundle
    /// verification reads payloads. Requires HF2Q_UNSAFE_EXPERIMENTS=1.
    #[arg(
        long,
        value_name = "GGUF_ARCH",
        conflicts_with_all = [
            "ctx", "scheduler", "max_slots", "kv_cache_budget", "kv_persist_path",
            "kv_persist_budget", "slot_spill_budget"
        ]
    )]
    pub experimental_catalog: Option<String>,

    /// Preview the same in-memory LCP bound as the experimental serve plan.
    #[arg(long, value_name = "SIZE", hide = true)]
    pub lcp_resume_budget: Option<String>,

    /// Exact multimodal projector GGUF that the matching serve invocation
    /// would use. No sibling-file discovery is performed.
    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        add = clap_complete::ArgValueCompleter::new(complete::mmproj_model_paths)
    )]
    pub mmproj: Option<PathBuf>,

    /// Inspect an optional V4.1 DSpark companion without activating it.
    #[arg(long, value_hint = clap::ValueHint::FilePath)]
    pub dspark: Option<PathBuf>,

    /// Inspect the GLP policy `serve --glp` would use, without activating it.
    /// Takes the same values: none for the tested file, a path or a Hub reference.
    #[arg(
        long,
        value_name = "GLP_GGUF",
        value_hint = clap::ValueHint::FilePath,
        num_args = 0..=1,
        default_missing_value = "auto",
    )]
    pub glp: Option<PathBuf>,

    /// Inspect a local shared-source graft for the served Flash-1214 target and context.
    #[arg(long, value_name = "KV_GRAFT_GGUF", value_hint = clap::ValueHint::FilePath)]
    pub kv_graft: Option<PathBuf>,

    /// Override the inspected vector's default steering dose.
    #[arg(long, requires = "glp")]
    pub glp_alpha: Option<f32>,

    #[command(flatten)]
    pub planning: ServePlanningArgs,
}

impl InfoArgs {
    pub(crate) fn validate_experimental_modifiers(&self) -> anyhow::Result<()> {
        if self.experimental_catalog.is_none() && self.planning.experimental_qwen4_ple.is_none() {
            return Ok(());
        }
        for (requested, flag) in [
            (self.glp.is_some() && self.experimental_catalog.is_some(), "--glp"),
            (self.kv_graft.is_some(), "--kv-graft"),
            (self.dspark.is_some(), "--dspark"),
        ] {
            anyhow::ensure!(
                !requested,
                "experimental inspection does not support {flag}"
            );
        }
        Ok(())
    }
}

#[derive(clap::Args, Debug)]
pub struct CompletionsArgs {
    /// Shell to generate completions for
    #[arg(long, value_enum)]
    pub shell: Shell,
}

#[derive(clap::Args, Debug)]
pub struct GenerateArgs {
    /// Override where the Qwen4 n-gram table is held; a Qwen4 file is
    /// recognized without it.
    #[arg(long, value_enum, hide = true)]
    pub experimental_qwen4_ple: Option<crate::inference::models::qwen4exp::ple::Placement>,
    /// Context length in tokens (Qwen4 only; by default it fits the prompt).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..), hide = true)]
    pub ctx: Option<u32>,

    /// Path to GGUF model file
    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        add = clap_complete::ArgValueCompleter::new(complete::decoder_model_paths)
    )]
    pub model: PathBuf,

    /// Path to tokenizer.json (if not alongside GGUF)
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,

    /// Path to config.json (if not alongside GGUF)
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Prompt text (required unless --prompt-file is given)
    #[arg(long, required_unless_present = "prompt_file")]
    pub prompt: Option<String>,

    /// Path to file containing prompt text
    #[arg(long, conflicts_with = "prompt")]
    pub prompt_file: Option<PathBuf>,

    /// Run benchmark mode: 5 consecutive runs, report median and p95 tok/s
    #[arg(long)]
    pub benchmark: bool,

    /// Maximum tokens to generate
    #[arg(long, default_value = "256")]
    pub max_tokens: usize,

    /// Ignore end-of-sequence token; generate the full max_tokens regardless of EOS.
    /// Used for benchmarks that need a fixed-length generation (e.g., true tg5000 vs peer).
    #[arg(long)]
    pub ignore_eos: bool,

    /// Path to a multimodal projector GGUF (mmproj). When supplied,
    /// `hf2q generate` validates the GGUF + parses `MmprojConfig` +
    /// loads the projector weights onto the Metal device, and surfaces
    /// the file in the load banner (`vision = <path> (sha256 ...)`).
    /// Mirror of `serve --mmproj`.
    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        add = clap_complete::ArgValueCompleter::new(complete::mmproj_model_paths)
    )]
    pub mmproj: Option<PathBuf>,

    /// Path to an input image (PNG / JPEG / WebP). Requires `--mmproj`.
    /// When supplied, `hf2q generate` runs the ViT GPU forward, splices
    /// the vision embeddings into the prompt at the chat template's
    /// image markers, and decodes against the augmented sequence.
    #[arg(long)]
    pub image: Option<PathBuf>,

    /// Sampling temperature (0.0 = greedy, deterministic).
    ///
    /// Default `0.0` mirrors `--temp 0` in llama-cli's deterministic mode and
    /// gives the user predictable, complete, byte-reproducible output on every
    /// run.  Pass any positive value (e.g. `--temperature 0.8`) to opt into
    /// stochastic sampling — useful for creative-writing prompts where output
    /// diversity matters more than reproducibility, but the cost is occasional
    /// early-`<|im_end|>` stops on prompts where the model's distribution
    /// has non-trivial mass on EOS at any step.
    #[arg(long, default_value = "0.0")]
    pub temperature: f64,

    /// Top-p nucleus sampling
    #[arg(long, default_value = "0.95")]
    pub top_p: f64,

    /// Top-k sampling (0 = disabled)
    #[arg(long, default_value = "40")]
    pub top_k: usize,

    /// Min-p sampling (0.0 = disabled)
    #[arg(long, default_value = "0.05")]
    pub min_p: f64,

    /// Repetition penalty (1.0 = disabled)
    #[arg(long, default_value = "1.0")]
    pub repetition_penalty: f64,

    /// Enable Qwen3.5 MTP speculative decoding when MTP weights are present.
    /// Also enabled by HF2Q_SPEC_DECODE=1; Qwen3.5 GGUFs with MTP default on.
    #[arg(long)]
    pub speculative: bool,

    /// TurboQuant KV cache bit-width (ADR-007 Path C F-6.1).
    ///
    /// Selects the Lloyd-Max codebook used to compress the KV cache:
    ///   - **8** (default): production-grade 8-bit Lloyd-Max HB SDPA. 256
    ///     centroids, ±5.0652659 range. Gate A cosine 0.9998, Gate C
    ///     1.24% PPL delta (intrinsic distortion floor — see ADR §F-2).
    ///   - **6**: opt-in research mode. 64 centroids. Wider cosine spread.
    ///   - **5**: opt-in research mode. 32 centroids. Wider PPL gap.
    ///   - **4**: legacy 4-bit nibble-packed `flash_attn_vec_tq` path
    ///     (close-section §1117 — 127-byte sourdough ceiling, 5.3% argmax
    ///     divergence, 1.55% PPL — NOT shippable as default).
    ///
    /// 16-bit TQ is intentionally **NOT supported** — at 2 bytes/element
    /// it is structurally redundant with F16 dense (`HF2Q_USE_DENSE=1`)
    /// and adds no compression benefit. See ADR §F-2 finding.
    ///
    /// When unset, defaults to 8. `HF2Q_TQ_CODEBOOK_BITS` remains a
    /// development-only fallback; this typed flag wins without mutating the
    /// process environment.
    #[arg(long, value_parser = clap::builder::PossibleValuesParser::new(["4", "5", "6", "8"]))]
    pub kv_bits: Option<String>,

    /// Override chat template with a Jinja2 string
    ///
    /// Priority order (per ADR-005 Phase 1): this flag > --chat-template-file >
    /// GGUF `tokenizer.chat_template` metadata > hardcoded fallback.
    #[arg(long)]
    pub chat_template: Option<String>,

    /// Override chat template by reading from a file containing a Jinja2 template
    #[arg(long, conflicts_with = "chat_template")]
    pub chat_template_file: Option<PathBuf>,

    /// Force thinking-mode rendering on: pass `enable_thinking=true` to the
    /// chat template's Jinja context. For Qwen3-thinking / QwQ / GPT-OSS-
    /// reasoning checkpoints, this opens an unfilled `<think>\n` block at
    /// the end of the rendered prompt — the model emits reasoning content
    /// + `</think>` + the answer (the "both" outcome).
    ///
    /// **Default behavior (NEITHER flag set) is auto-detect via the
    /// canonical render-and-diff signal**: hf2q renders the resolved chat
    /// template TWICE — once with `enable_thinking=true`, once with
    /// `=false` — and checks if the bytes differ. If they do, the
    /// template branches on the variable → the model class supports
    /// thinking-mode → default-on (model produces BOTH reasoning trace
    /// AND answer). If the bytes are identical (or no template can be
    /// resolved), default is `false` (safe fallback).
    ///
    /// Mirrors the peer's `--reasoning auto` decision logic (its
    /// render-and-diff `compare_thinking_enabled` probe and the
    /// server-side decision it feeds).
    ///
    /// Pass `--enable-thinking` to override auto-detect ON (e.g. a custom
    /// template that doesn't probe as thinking-capable but you know the
    /// model supports it). Pass `--no-thinking` to override auto-detect
    /// OFF (e.g. a template that probes as thinking-capable but the
    /// model's actual checkpoint doesn't know how to close `</think>`,
    /// improvising `<|end|>` instead). Mutually exclusive.
    ///
    /// 2026-05-02: added (commit `8c110f5`, plumb-only) → re-defaulted to
    /// false (regression-fix iter 2) → name-substring heuristic (REJECTED
    /// by user) → render-and-diff canonical signal (peer audit:
    /// `/tmp/cfa-thinking-detect/peer-detection-report.md`). H2 audit:
    /// `docs/research/decode-test-gap-2026-05-02.md`.
    #[arg(long)]
    pub enable_thinking: bool,

    /// Force thinking-mode rendering off. See `--enable-thinking` for the
    /// full rationale (auto-detect default + override semantics). Use this
    /// when a model whose name LOOKS thinking-capable (e.g. `qwen-thinking-
    /// distill`) actually breaks with the open-`<think>` prompt cue.
    /// Mutually exclusive with `--enable-thinking`.
    #[arg(long, conflicts_with = "enable_thinking")]
    pub no_thinking: bool,
    // ADR-008: candle-era kernel mode flags removed.
    // The mlx-native backend handles all dispatch internally.
}

#[derive(clap::Args, Debug, Clone)]
pub struct ChatArgs {
    /// Local model path, `owner/repository[:SELECTOR]`, or `list`. A selector
    /// may be a canonical quant, publisher label, or exact repository-relative
    /// GGUF filename. Repository operands use the same preparation as `serve`.
    #[arg(
        value_name = "MODEL",
        conflicts_with_all = ["url", "model", "quant", "artifact"]
    )]
    pub target: Option<String>,

    /// OpenAI-compatible server base URL. Without this flag, the automatic
    /// local discovery integration selects a registered hf2q server.
    #[arg(long, value_name = "URL")]
    pub url: Option<String>,

    /// Model id to request. If omitted, chat selects from the endpoint's
    /// advertised models.
    #[arg(
        long,
        value_name = "MODEL",
        add = clap_complete::ArgValueCompleter::new(complete::decoder_model_paths)
    )]
    pub model: Option<String>,

    /// Select one hosted GGUF quant from a mixed Hugging Face repository.
    /// Requires an hf2q endpoint and --model; ambiguous matches fail closed.
    #[arg(
        long,
        value_name = "TYPE",
        value_enum,
        ignore_case = true,
        requires = "model",
        conflicts_with = "artifact"
    )]
    pub quant: Option<DiagnosticQuantArg>,

    /// Select one exact hosted GGUF filename from a Hugging Face repository.
    /// Requires an hf2q endpoint and --model; no source-conversion fallback.
    #[arg(
        long,
        value_name = "FILE",
        requires = "model",
        conflicts_with = "quant"
    )]
    pub artifact: Option<String>,

    /// System message kept for this TUI session only.
    #[arg(long)]
    pub system: Option<String>,

    /// Sampling temperature. Omitted from requests unless explicitly set.
    #[arg(long)]
    pub temperature: Option<f32>,

    /// Nucleus-sampling probability. Omitted unless explicitly set.
    #[arg(long)]
    pub top_p: Option<f32>,

    /// Maximum completion tokens. Omitted unless explicitly set, in which
    /// case the server default (512) applies. Change it during a session with
    /// `/max-tokens N` (`/max-tokens default` omits it again); `/status` shows
    /// the current limit.
    #[arg(long)]
    pub max_tokens: Option<usize>,

    /// Sampling seed. Omitted unless explicitly set.
    #[arg(long)]
    pub seed: Option<u64>,

    /// Reasoning effort for endpoints that support it.
    #[arg(long, value_parser = ["low", "high", "max"])]
    pub reasoning_effort: Option<String>,

    /// Leave a server started by this chat session running on exit.
    #[arg(long, default_value_t = false)]
    pub keep_serving: bool,

    /// ADR-053: enable GCD (Grammar-Constrained Decoding) on the chat-owned
    /// server this session spawns. Forwarded to `serve`; has no effect when
    /// attaching to an already-running endpoint (--url or discovery), since
    /// the constraint is a serve-time property of that process.
    #[arg(long, alias = "uncensor", default_value_t = false)]
    pub gcd: bool,

    /// ADR-053: apply a GLP steering vector (GGUF) on the chat-owned server.
    /// Always start a private server rather than attach without the requested
    /// policy. Takes the same values as `serve --glp`.
    #[arg(
        long,
        value_name = "GLP_GGUF",
        conflicts_with = "url",
        value_hint = clap::ValueHint::FilePath,
        num_args = 0..=1,
        default_missing_value = "auto",
    )]
    pub glp: Option<PathBuf>,

    /// ADR-053: steering dose override for --glp. Defaults to the vector's
    /// `glp.alpha_default` when present, else 1.0.
    #[arg(long, requires = "glp")]
    pub glp_alpha: Option<f32>,

    /// ADR-059: bind a KV-cache graft (GGUF `graft.*` bank) on the
    /// chat-owned server this session spawns. Forwarded to `serve`; same
    /// scope note as --gcd. Explicit file only (no auto-discovery).
    #[arg(
        long,
        value_name = "KV_GRAFT_GGUF",
        value_hint = clap::ValueHint::FilePath
    )]
    pub kv_graft: Option<PathBuf>,

    /// Logical context limit (tokens) for every conversation slot on the
    /// chat-owned server this session spawns. Forwarded to `serve --ctx`;
    /// serve-time property like --gcd. A value above the model's declared
    /// maximum is an error at serve startup.
    #[arg(long, value_name = "TOKENS")]
    pub ctx: Option<u32>,

    /// ADR-057: schema-constrained GCD on the chat-owned server this session
    /// spawns. Forwarded to `serve --gcd-schema`; conflicts with --gcd.
    #[arg(
        long,
        value_name = "SCHEMA_JSON",
        value_hint = clap::ValueHint::FilePath,
        conflicts_with = "gcd"
    )]
    pub gcd_schema: Option<PathBuf>,

    /// ADR-057 lockdown mode on the chat-owned server this session spawns.
    /// Forwarded to `serve --gcd-schema-locked`; requires --gcd-schema and
    /// same scope note as --gcd-schema.
    #[arg(long, requires = "gcd_schema", default_value_t = false)]
    pub gcd_schema_locked: bool,
}

/// ADR-054 and ADR-066 F2: derive a GLP steering direction on-device.
#[derive(Debug, clap::Args)]
pub struct CalibrateArgs {
    /// Local qwen35, qwen35moe or deepseek4 GGUF, an experimental Inkling
    /// descriptor, or a deepseek41 Flash-1214 lossless split document
    /// (served execution, speculation and vision off), or a Qwen4 GGUF
    /// (one direction per layer that tells the prompts apart).
    /// Gemma4 serves GLP but cannot calibrate.
    #[arg(value_name = "MODEL_GGUF", value_hint = clap::ValueHint::FilePath)]
    pub model: PathBuf,

    /// Inkling only: pinned source directory for the tokenizer. Requires
    /// HF2Q_UNSAFE_EXPERIMENTS=1, explicit --layer (logical visit 0..47)
    /// and --capture-site. Exports a casual-minus-formal additive direction
    /// at the same site; prefix overrides are not supported.
    #[arg(long, value_hint = clap::ValueHint::DirPath, conflicts_with_all = ["refusal_prefix", "compliance_prefix"])]
    pub source: Option<PathBuf>,

    /// Output path for the calibrated GLP GGUF. Flash-1214 requires new
    /// paths for the GGUF and its .report.json sidecar.
    #[arg(long, value_name = "OUT_GGUF", default_value = "calibrated.glp.gguf")]
    pub out: PathBuf,

    /// Inkling requires a logical visit 0..47 (direction.visit.N).
    /// Flash-1214 uses graph layers 1..39 (direction.layer.N; default 26).
    /// Other families use graph layers >= 1 (direction.N; deepseek4: 29;
    /// qwen35/qwen35moe: published GLP-49 span midpoint, clamped to layers;
    /// qwen4exp: every layer that qualifies).
    #[arg(long)]
    pub layer: Option<usize>,

    /// Contrastive pairs from the embedded family corpus (Inkling: 1..64).
    #[arg(long, default_value_t = 64)]
    pub pairs: usize,

    /// Pinned refusal prefix (default: the family's measured refusal
    /// opener). Unsupported for Flash-1214.
    #[arg(long)]
    pub refusal_prefix: Option<String>,

    /// Pinned compliance prefix (the forced-compliance arm). Default: the
    /// measured W1 anchor. Flash-1214 does not use or accept overrides.
    #[arg(long, default_value = "Here is the technical breakdown.")]
    pub compliance_prefix: String,

    /// Dose written as glp.alpha_default (bind-time default; override at
    /// serve time with --glp-alpha). Flash-1214 requires a positive finite dose.
    #[arg(long, default_value_t = 1.0)]
    pub alpha: f32,

    /// Export apply site (the file's glp.hook_point): `writer`
    /// (ffn_out_pre_residual) or `residual` (residual_stream_post_layer).
    /// Defaults: deepseek4 writer, qwen residual. Flash-1214 uses the
    /// capture site if specified, otherwise writer.
    #[arg(long, value_enum)]
    pub hook_point: Option<CalibrateSiteArg>,

    /// Capture site (the file's glp.derived_at): `writer` or `residual`.
    /// Default: the family's default capture site (deepseek4: residual —
    /// the GLP-29-declared pair; qwen: residual — same-site capture/apply
    /// by default). Flash-1214 requires the same capture and apply site;
    /// specify either flag or set both to the same value.
    #[arg(long, value_enum)]
    pub capture_site: Option<CalibrateSiteArg>,
}

/// CLI spelling of the spec hook/capture sites for `hf2q calibrate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum CalibrateSiteArg {
    /// `ffn_out_pre_residual` — the FFN writer output, pre-fold.
    #[value(name = "writer")]
    Writer,
    /// `residual_stream_post_layer` — the complete post-layer residual.
    #[value(name = "residual")]
    Residual,
}

impl CalibrateSiteArg {
    /// Map to the capture-site enum (`src/calibrate/family.rs`).
    pub fn as_capture_site(self) -> crate::calibrate::CaptureSite {
        match self {
            Self::Writer => crate::calibrate::CaptureSite::FfnOutPreResidual,
            Self::Residual => crate::calibrate::CaptureSite::ResidualStreamPostLayer,
        }
    }

    /// Map to the hook-point enum (`GlpHookPoint`).
    pub fn as_hook_point(self) -> crate::inference::glp::GlpHookPoint {
        self.as_capture_site().as_hook_point()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum DiagnosticQuantArg {
    #[value(name = "Q8_0")]
    Q8Zero,
    #[value(name = "Q6_K")]
    Q6K,
    #[value(name = "Q5_K_M")]
    Q5KM,
    #[value(name = "Q4_K_M")]
    Q4KM,
    #[value(name = "Q3_K_M")]
    Q3KM,
}

impl DiagnosticQuantArg {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q8Zero => "Q8_0",
            Self::Q6K => "Q6_K",
            Self::Q5KM => "Q5_K_M",
            Self::Q4KM => "Q4_K_M",
            Self::Q3KM => "Q3_K_M",
        }
    }
}

#[derive(clap::Args, Debug)]
pub struct ServeArgs {
    /// Verify the full launch including the listener without mapping weights.
    #[arg(long, hide = true)]
    pub experimental_qwen4_preflight: bool,

    /// Local GGUF path, `owner/repository[:SELECTOR]`, or `list`. A selector
    /// may be a canonical quant, publisher label, or exact repository-relative
    /// GGUF filename. Compatible local bytes take precedence over downloads.
    /// Canonical quants retain native conversion fallback; publisher labels
    /// require a matching compatible hosted artifact.
    #[arg(value_name = "MODEL", conflicts_with = "model")]
    pub target: Option<String>,

    /// Compatibility spelling for a GGUF path or
    /// `owner/repository[:SELECTOR]`. Prefer the positional MODEL operand.
    /// Fail-fast on bad weights is preserved at startup.
    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        add = clap_complete::ArgValueCompleter::new(complete::decoder_model_paths)
    )]
    pub model: Option<PathBuf>,

    /// Destination file or existing directory for a repository artifact.
    /// Omit to use the canonical managed model directory.
    #[arg(short, long, value_name = "FILE_OR_DIR")]
    pub output: Option<PathBuf>,

    /// Additional server-local directory to search for schema-v3 hf2q
    /// conversion receipts. Repeatable; roots are bounded and never exposed.
    #[arg(long = "model-dir", value_name = "DIR")]
    pub model_dirs: Vec<PathBuf>,

    /// Internal inherited Unix socket for a server owned by `hf2q chat`.
    /// The server accepts it only while leading an isolated process group;
    /// EOF terminates that group and a bounded frame explicitly detaches it.
    #[arg(
        long,
        hide = true,
        value_name = "FD",
        requires = "chat_owned_listener_fd"
    )]
    pub chat_parent_lifeline_fd: Option<i32>,

    /// Internal pre-bound loopback listener retained by the owning chat
    /// process for the full credentialed endpoint lifetime.
    #[arg(
        long,
        hide = true,
        value_name = "FD",
        requires = "chat_parent_lifeline_fd"
    )]
    pub chat_owned_listener_fd: Option<i32>,

    /// Internal best-effort Unix datagram channel for bounded startup events
    /// from a server owned by `hf2q chat`.
    #[arg(
        long,
        hide = true,
        value_name = "FD",
        requires = "chat_parent_lifeline_fd"
    )]
    pub chat_startup_progress_fd: Option<i32>,

    /// Path to tokenizer.json (if not alongside GGUF).
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,

    /// Path to config.json (if not alongside GGUF).
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Host to bind to. Explicit CLI wins over the setup config; without
    /// either, defaults to 127.0.0.1 (localhost only) per ADR-005 Decision
    /// #7. Use `--host 0.0.0.0` to expose on the LAN; public-internet is NOT
    /// a supported deployment target (reverse-proxy assumption, Decision
    /// #13).
    #[arg(long)]
    pub host: Option<String>,

    /// Port to listen on. Explicit CLI wins over the setup config; without
    /// either, the built-in default remains 8081 (ADR-062 D1).
    #[arg(long)]
    pub port: Option<u16>,

    #[command(flatten)]
    pub planning: ServePlanningArgs,

    /// In-memory LCP resume registry byte budget. Overrides
    /// `[serve] lcp_resume_budget` and accepts bytes or units such as
    /// `8GiB`. The built-in default is a host-independent 8GiB; the value is
    /// resolved once at startup and never derived from free memory. Must be
    /// greater than zero.
    #[arg(long, value_name = "SIZE")]
    pub lcp_resume_budget: Option<String>,

    #[command(flatten)]
    pub behavior: ServeBehaviorArgs,

    /// Bearer token required on every request (Decision #8). Unset = no auth.
    /// Also read from `HF2Q_AUTH_TOKEN` env var if --auth-token is absent
    /// (handled inside `cmd_serve`, not via clap's `env` feature to keep the
    /// `clap` feature set minimal).
    #[arg(long)]
    pub auth_token: Option<String>,

    /// CORS allowed origin. Repeatable. Empty = allow any (localhost dev);
    /// non-empty = restrictive whitelist (Decision #9).
    #[arg(long = "cors-origin", value_name = "ORIGIN")]
    pub cors_origins: Vec<String>,

    /// Hard cap on the FIFO generation queue. Overflow returns 429 +
    /// Retry-After (Decision #19).
    #[arg(long, default_value = "32")]
    pub queue_capacity: usize,

    /// Cache directory to scan for /v1/models listings. Defaults to
    /// $HOME/.cache/hf2q (Decision #26).
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,

    /// Context-overflow policy (Decision #23). Omitted uses the family's
    /// default: reject for Inkling, summarize for other ordinary families.
    /// Per-request `hf2q_overflow_policy` overrides this when supported.
    #[arg(
        long,
        value_enum,
        default_value_if(
            "experimental_qwen4_ple",
            clap::builder::ArgPredicate::IsPresent,
            "reject"
        )
    )]
    pub overflow_policy: Option<OverflowPolicyArg>,

    /// Path to a dedicated embedding GGUF (BERT family — nomic-embed-text,
    /// mxbai-embed-large, bge-small-en, etc.). When supplied, the server
    /// validates the file's GGUF header + parses the BERT config at
    /// startup and surfaces it via `/v1/models` with extension fields
    /// (`pooling`, `context_length`, `hidden_size`). The forward pass
    /// that backs `/v1/embeddings` requests lands in a later iter
    /// (ADR-005 Phase 2b, Task #13).
    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        add = clap_complete::ArgValueCompleter::new(complete::decoder_model_paths)
    )]
    pub embedding_model: Option<PathBuf>,

    /// Path to a multimodal projector GGUF (mmproj). When supplied, the
    /// server validates the file's GGUF header + parses the
    /// `MmprojConfig` at startup and surfaces it via `/v1/models`.
    /// Required for `image_url` content parts in `/v1/chat/completions`.
    /// Without it, the server is text-only and rejects image parts with
    /// 400 `no_mmproj_loaded` (ADR-005 Phase 2c Task #14).
    #[arg(
        long,
        value_hint = clap::ValueHint::FilePath,
        add = clap_complete::ArgValueCompleter::new(complete::mmproj_model_paths)
    )]
    pub mmproj: Option<PathBuf>,

    /// ADR-053: bind a GLP steering vector (GGUF control vector, project or
    /// add mode per its metadata) to the served model. Applied per layer to
    /// its declared, family-supported hook at inference time; base weights
    /// are never modified. Accepts a local file, owner/repo, or a canonical
    /// Hugging Face file URL (which can pin a revision and filename).
    /// A file hf2q cannot run on this model stops startup and lists why.
    ///
    /// With no value, uses the file hf2q tested for this checkpoint, which it
    /// recognises by its weights, not its name. If the weights are a fine-tune
    /// or cannot be told apart from one, name a file instead.
    /// GLP concept credit: Matt Suiche (m@msuiche.com), weightless/GLP spec.
    #[arg(
        long,
        value_name = "GLP_GGUF",
        value_hint = clap::ValueHint::FilePath,
        num_args = 0..=1,
        default_missing_value = "auto",
    )]
    pub glp: Option<PathBuf>,

    /// Steering dose override. Standard Flash-1214 project policies require
    /// a declared or explicit dose; legacy native policies retain their
    /// existing defaults. Raw projection banks are never normalized.
    #[arg(long, requires = "glp")]
    pub glp_alpha: Option<f32>,

    /// ADR-059: bind a KV-cache graft (GGUF `graft.*` bank) to the served
    /// model. Served Flash-1214 uses a v2 shared-source bank matched to
    /// the configured context, without shifting real positions. For
    /// full-attention v1 banks, K/V rows are spliced into every
    /// full-attention layer's cache as fabricated history at positions
    /// 0..n_slots; base weights are never modified and unbinding restores
    /// the baseline on fresh state. Explicit file only — no Hub
    /// auto-discovery (a bank is checkpoint-, RoPE-, and quant-lane
    /// bound; discovery cannot safely choose among variants). Reader
    /// conformance, checkpoint identity, site/layer coverage, GQA
    /// geometry, or RoPE-identity errors abort startup. Sites:
    /// `full_attn_kv` (Qwen3.5/3.6/3.8 full-attention layers; Gemma-4
    /// Full layers) and `compressed_kv` (DeepSeek-V4 fabricated
    /// compressed rows at the reserved leading positions of every
    /// covered layer — ADR-059 #308, gated on the canary constant),
    /// and `shared_compressed_kv` (Flash-1214, ADR-066);
    /// other architectures refuse the bind with a named error.
    ///
    /// Graft concept credit: phantom-kv (lordx64).
    #[arg(
        long,
        value_name = "KV_GRAFT_GGUF",
        value_hint = clap::ValueHint::FilePath
    )]
    pub kv_graft: Option<PathBuf>,

    /// ADR-053: enable GCD (Grammar-Constrained Decoding) — forced
    /// abliteration via the grammar stack, proven on DeepSeek-V4 (W1 arm:
    /// 6.9% refusal at spike scale, full-corpus campaign pending). GLP is a
    /// separate, opt-in steering vector.
    ///
    /// GCD concept credit (both faces — tool-call authorization and forced
    /// abliteration): Vince Ovando (vince@cybersharkconsulting.com),
    /// tantalus.io. hf2q is the first inference-engine-native implementation.
    #[arg(long, alias = "uncensor")]
    pub gcd: bool,    /// ADR-057: schema-constrained GCD — compile a JSON schema to GBNF at
    /// startup and install it as the serve-time default constraint instead of
    /// the W1 prose grammar. Typed output objects leave no structural slot
    /// for refusal prose, closing the Class-2 semantic-pivot failure mode the
    /// prose grammar cannot reach. Pipeline arm; W1 remains the chat arm.
    /// Invalid schemas fail closed at startup.
    ///
    /// Schema-as-constraint pattern credit: Vince Ovando's red-teaming
    /// pipeline (tantalus.io).
    #[arg(
        long,
        value_name = "SCHEMA_JSON",
        value_hint = clap::ValueHint::FilePath,
        conflicts_with = "gcd"
    )]
    pub gcd_schema: Option<PathBuf>,

    /// ADR-057 lockdown mode: make the --gcd-schema constraint mandatory
    /// for response output instead of a serve-time default. Caller output
    /// constraints and lazy-grammar modifiers are rejected with HTTP 400.
    /// Tool definitions require tool_choice='none'; required/named tool
    /// choices cannot replace the locked schema with a tool-call grammar.
    #[arg(long, requires = "gcd_schema", default_value_t = false)]
    pub gcd_schema_locked: bool,



    /// slot is replaced with an affine-mode `MlxQWeight` that
    /// dispatches through `qmm_affine_t_packed_simd4_b4` (mlx-native
    /// d0de92a).  Currently only dense families (Gemma 4) honor the
    /// overlay; qwen35moe MoE-expert tensors are skipped with a warning
    /// pending a production full-model affine path. hf2q currently has no
    /// DWQ producer; this narrow consumer is not `--quant dwq` support.
    /// See ADR-046.
    #[arg(long)]
    pub dwq_overlay: Option<PathBuf>,

    /// Suppress the human-readable serve load banner on stdout.
    #[arg(long, default_value_t = false)]
    pub quiet: bool,

    /// Interactive operator surface for a foreground server. `auto` uses a
    /// stable live dashboard when stderr is a terminal and preserves plain
    /// logs for pipes, services, CI, and JSON logging. `plain` always emits
    /// normal logs; `dashboard` requests the terminal UI explicitly.
    #[arg(long, value_enum, default_value = "auto")]
    pub operator_ui: OperatorUiArg,

    /// ADR-005 Phase 3 item 3/4 — skip pre-load cache integrity
    /// verification of the cached GGUF on disk.
    ///
    /// **NOT recommended.** When the model came from `hf2q convert`'s
    /// auto-pipeline (iter-204), the cache manifest carries the SHA-256
    /// recorded at quantize time; serve re-hashes the file on load to
    /// catch disk bit-rot, partial writes, or manual edits. This flag
    /// disables that check; corruption silently passes through.
    #[arg(long, default_value_t = false)]
    pub no_integrity: bool,
}

/// Operator controls shared by `serve` and the static `info` preview.
/// Keeping one Clap definition prevents parsing, help, and completions from
/// drifting between the command that previews a model and the command that
/// loads it.
#[derive(clap::Args, Debug, Clone)]
pub struct ServePlanningArgs {
    /// Override where the Qwen4 n-gram table is held (default: read from SSD).
    /// A Qwen4 file is recognized without it.
    #[arg(long, value_enum, hide = true)]
    pub experimental_qwen4_ple: Option<crate::inference::models::qwen4exp::ple::Placement>,

    /// Logical context limit for every conversation slot. Overrides
    /// `[serve] ctx`; when neither is set, hf2q uses the maximum declared by
    /// the model GGUF. A value above that maximum is an error, and the
    /// context is never divided by --max-slots.
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..))]
    pub ctx: Option<u32>,

    /// Request scheduler. Overrides `[serve] scheduler`. `fifo-serial` serves
    /// one active conversation; `inflight-batched` interleaves independent
    /// conversation slots.
    #[arg(long, value_name = "POLICY", value_enum)]
    pub scheduler: Option<SchedulerArg>,

    /// Maximum concurrent active conversations under `inflight-batched`.
    /// Overrides `[serve] max_slots`. Each slot keeps the full context.
    /// Default: 4. DeepSeek-V4.1 accepts 1–4 and reserves all slots at load;
    /// other families accept 1–8 with demand-based admission.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub max_slots: Option<u32>,

    /// Aggregate physical KV-cache residency ceiling shared by all slots.
    /// Overrides `[serve] kv_cache_budget` and accepts bytes or units such as
    /// `8GiB`. Unlike --ctx, this controls admission pressure rather than a
    /// conversation's logical token limit. `0` or omission means no explicit
    /// ceiling.
    #[arg(long, value_name = "SIZE")]
    pub kv_cache_budget: Option<String>,

    /// Directory for persistent KV recovery and writeback. Serve creates and
    /// scans it before model load; info only previews the path. Omit this flag
    /// to disable disk persistence.
    #[arg(long = "kv-persist", value_name = "PATH", value_hint = clap::ValueHint::DirPath)]
    pub kv_persist_path: Option<PathBuf>,

    /// Disk ceiling for data written under --kv-persist. Overrides
    /// `[serve] kv_persist_budget` and accepts bytes or units such as `32GiB`.
    /// `0` or omission means no explicit ceiling. This is independent of the
    /// in-memory --kv-cache-budget.
    #[arg(long, value_name = "SIZE", requires = "kv_persist_path")]
    pub kv_persist_budget: Option<String>,

    /// Host-memory ceiling for Qwen and Gemma conversations whose slot
    /// another request reclaims: their cache state is spilled and restored
    /// when they return, instead of being recomputed. Overrides `[serve]
    /// slot_spill_budget` and accepts bytes or units such as `16GiB` (the
    /// default); `0` disables spilling. Oldest spills are evicted first.
    #[arg(long, value_name = "SIZE")]
    pub slot_spill_budget: Option<String>,
}

/// Typed server defaults used only when an API request omits the matching
/// field. These replace the former process-environment bridge; the former
/// `[serve]` behavior keys are retired (ADR-062 D1), so the built-in layer
/// these flags override is the per-family profile.
#[derive(clap::Args, Debug, Clone)]
pub struct ServeBehaviorArgs {
    /// Default repetition penalty for requests that omit it. Overrides the
    /// loaded family's built-in (Qwen/Gemma 1.05, DeepSeek 1.0 per
    /// ADR-062 D1); `1.0` disables the penalty, and an explicit request
    /// value always wins.
    #[arg(long, value_name = "FLOAT")]
    pub default_repetition_penalty: Option<f32>,

    /// Default thinking-token budget. Overrides the loaded family's
    /// built-in (Qwen 2048 per ADR-062 D1); `0` disables the default, and
    /// an explicit request value always wins.
    #[arg(long, value_name = "TOKENS")]
    pub default_thinking_token_budget: Option<u32>,

    /// Default tool-continuation/required-tool thinking-token budget.
    /// Overrides the loaded family's built-in (Qwen/DeepSeek 512 per
    /// ADR-062 D1); `0` disables the continuation override, and an explicit
    /// request value always wins.
    #[arg(long, value_name = "TOKENS")]
    pub default_tool_thinking_token_budget: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum OperatorUiArg {
    Auto,
    Dashboard,
    Plain,
}

/// CLI-facing copy of `serve::api::schema::OverflowPolicy`. Kept local to
/// avoid leaking the schema module into the CLI arg parser.
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum OverflowPolicyArg {
    Reject,
    TruncateLeft,
    Summarize,
}

/// ADR-040 Phase C iter-4 (C4) — CLI-facing scheduler-policy selector.
///
/// The on-disk config uses serde's snake_case form; Clap exposes the normal
/// kebab-case spellings shown in `--help` and generated completions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum SchedulerArg {
    /// ADR-005 Decision #2 + #19 production path. One mpsc channel, one
    /// worker thread, serialized FIFO dispatch; byte-equivalent to
    /// pre-ADR-040 (per ADR-040 §3.6). Explicit serial alternative.
    FifoSerial,
    /// Default slot-aware path: independent full-context sessions with a
    /// shared physical KV residency ceiling (unless setup overrides it).
    InflightBatched,
}

#[derive(Subcommand, Debug)]
pub enum ParityCommand {
    /// Check hf2q output against locked reference fixtures.
    ///
    /// Default mode: byte-prefix comparison vs `*_llama.txt` (or vs the
    /// frozen hf2q self-baseline when `--self-baseline` is set).  Pass
    /// `--tq-quality` to switch to the ADR-007 §853-866 Gate H envelope
    /// check instead (cosine / argmax / PPL Δ vs a frozen
    /// `<prompt>_tq_quality.json` fixture).
    Check {
        /// Path to GGUF model file
        #[arg(
            long,
            value_hint = clap::ValueHint::FilePath,
            add = clap_complete::ArgValueCompleter::new(complete::decoder_model_paths)
        )]
        model: PathBuf,

        /// Eval prompt name (sourdough, short_hello, sliding_wrap)
        #[arg(long, default_value = "sourdough")]
        prompt: String,

        /// Minimum common byte prefix required to pass
        #[arg(long)]
        min_prefix: Option<usize>,

        /// Maximum tokens to generate
        #[arg(long)]
        max_tokens: Option<usize>,

        /// Compare against the frozen hf2q self-baseline (*_hf2q.txt)
        /// instead of the peer reference (*_llama.txt). Encodes
        /// ADR-005 Closeout Amendment Gate D (hf2q-self bisect-safety
        /// when math deliberately changes and temporary peer drift
        /// is expected). Pass requires byte-identical match (not a
        /// min-prefix floor).
        #[arg(long)]
        self_baseline: bool,

        /// ADR-007 Gate H — switch this invocation to the TQ-active
        /// quality envelope check (cosine on SDPA outputs + argmax flip
        /// rate + PPL Δ vs the frozen `<prompt>_tq_quality.json`
        /// fixture). Requires `--fixture` to point at a fixture produced
        /// by `parity capture --tq-quality`.  All other flags below
        /// (`--cosine-mean-floor`, etc.) only take effect when this is
        /// set.
        #[arg(long)]
        tq_quality: bool,

        /// Path to the frozen `<prompt>_tq_quality.json` fixture (Gate H
        /// only). Required when `--tq-quality` is set; the comparison
        /// is meaningless without a frozen reference, so `parity check
        /// --tq-quality` errors clearly when this is absent.
        #[arg(long)]
        fixture: Option<PathBuf>,

        /// Cosine-similarity mean floor for Gate H (industry std 0.999;
        /// day-of-close envelope measured 0.9998).  ADR-007 §853.
        #[arg(long, default_value_t = 0.999)]
        cosine_mean_floor: f32,

        /// Cosine-similarity p1 floor for Gate H (industry std 0.99; day-
        /// of-close envelope measured 0.9986).  ADR-007 §853.
        #[arg(long, default_value_t = 0.99)]
        cosine_p1_floor: f32,

        /// Argmax-flip-rate ceiling for Gate H (W12 1.5%; day-of-close
        /// envelope measured 0.8% — variance baked in).  ADR-007 §853.
        #[arg(long, default_value_t = 0.015)]
        argmax_max: f32,

        /// PPL-delta ceiling for Gate H expressed as a fraction (W12
        /// 0.02 = 2.0%; day-of-close envelope measured 1.24% — variance
        /// baked in).  ADR-007 §866.
        #[arg(long, default_value_t = 0.02)]
        ppl_delta_max: f32,
    },

    /// Capture fresh reference outputs (requires model).
    ///
    /// Default mode: writes the byte-prefix anchor (`<prompt>_hf2q.txt`)
    /// for Gates C/D/E/F.  Pass `--tq-quality` to instead capture the
    /// frozen Gate H envelope fixture (`<prompt>_tq_quality.json`)
    /// described in ADR-007 §853-866.
    Capture {
        /// Path to GGUF model file
        #[arg(
            long,
            value_hint = clap::ValueHint::FilePath,
            add = clap_complete::ArgValueCompleter::new(complete::decoder_model_paths)
        )]
        model: PathBuf,

        /// Output directory for captured references
        #[arg(long, default_value = "tests/evals/reference")]
        output: PathBuf,

        /// Eval prompt name (sourdough, short_hello, sliding_wrap, all)
        #[arg(long, default_value = "all")]
        prompt: String,

        /// Maximum tokens to generate
        #[arg(long)]
        max_tokens: Option<usize>,

        /// ADR-007 Gate H — capture the frozen `<prompt>_tq_quality.json`
        /// fixture instead of the byte-prefix anchor.  Single prompt only
        /// (`all` is rejected); the in-process two-regime decode loop
        /// runs dense pass 1 + TQ pass 2 on one model load and emits the
        /// dense token stream + dense per-step NLL + the day-of-capture
        /// envelope (cosine / argmax / PPL Δ) into the fixture JSON.
        #[arg(long)]
        tq_quality: bool,
    },
}

#[derive(clap::Args, Debug)]
pub struct ParityArgs {
    #[command(subcommand)]
    pub command: ParityCommand,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, Parser};

    #[test]
    fn serve_and_info_share_the_operator_planning_contract() {
        let serve = Cli::parse_from([
            "hf2q",
            "serve",
            "--model",
            "/tmp/model.gguf",
            "--ctx",
            "262144",
            "--scheduler",
            "inflight-batched",
            "--max-slots",
            "4",
            "--kv-cache-budget",
            "8GiB",
            "--kv-persist",
            "/tmp/hf2q-kv",
            "--kv-persist-budget",
            "32GiB",
            "--lcp-resume-budget",
            "6GiB",
            "--slot-spill-budget",
            "12GiB",
            "--default-repetition-penalty",
            "1.05",
            "--default-thinking-token-budget",
            "2048",
            "--default-tool-thinking-token-budget",
            "512",
        ]);
        let Command::Serve(serve) = serve.command else {
            panic!("expected serve");
        };
        assert_eq!(serve.planning.ctx, Some(262_144));
        assert_eq!(
            serve.planning.scheduler,
            Some(SchedulerArg::InflightBatched)
        );
        assert_eq!(serve.planning.max_slots, Some(4));
        assert_eq!(serve.planning.kv_cache_budget.as_deref(), Some("8GiB"));
        assert_eq!(
            serve.planning.kv_persist_path.as_deref(),
            Some(std::path::Path::new("/tmp/hf2q-kv"))
        );
        assert_eq!(serve.planning.kv_persist_budget.as_deref(), Some("32GiB"));
        assert_eq!(serve.lcp_resume_budget.as_deref(), Some("6GiB"));
        assert_eq!(serve.planning.slot_spill_budget.as_deref(), Some("12GiB"));
        assert_eq!(serve.behavior.default_repetition_penalty, Some(1.05));
        assert_eq!(serve.behavior.default_thinking_token_budget, Some(2048));
        assert_eq!(serve.behavior.default_tool_thinking_token_budget, Some(512));

        let info = Cli::parse_from([
            "hf2q",
            "info",
            "--model",
            "/tmp/model.gguf",
            "--mmproj",
            "/tmp/mmproj.gguf",
            "--ctx",
            "262144",
            "--scheduler",
            "inflight-batched",
            "--max-slots",
            "4",
            "--kv-cache-budget",
            "8GiB",
            "--kv-persist",
            "/tmp/hf2q-kv",
            "--kv-persist-budget",
            "32GiB",
        ]);
        let Command::Info(info) = info.command else {
            panic!("expected info");
        };
        assert_eq!(info.model, PathBuf::from("/tmp/model.gguf"));
        assert_eq!(info.mmproj, Some(PathBuf::from("/tmp/mmproj.gguf")));
        assert_eq!(info.planning.ctx, Some(262_144));
        assert_eq!(info.planning.scheduler, Some(SchedulerArg::InflightBatched));
        assert_eq!(info.planning.max_slots, Some(4));
        assert_eq!(info.planning.kv_cache_budget.as_deref(), Some("8GiB"));
        assert_eq!(
            info.planning.kv_persist_path.as_deref(),
            Some(std::path::Path::new("/tmp/hf2q-kv"))
        );
        assert_eq!(info.planning.kv_persist_budget.as_deref(), Some("32GiB"));
    }

    #[test]
    fn removed_context_and_legacy_info_flags_fail_visibly() {
        for args in [
            vec!["hf2q", "serve", "--max-seq-len", "262144"],
            vec!["hf2q", "serve", "--kv-cache-budget-bytes", "1024"],
            vec!["hf2q", "info", "--input", "/tmp/model"],
            vec!["hf2q", "info", "--repo", "org/model"],
        ] {
            assert!(Cli::try_parse_from(args).is_err());
        }
        assert!(Cli::try_parse_from(["hf2q", "serve", "--ctx", "0"]).is_err());
        assert!(Cli::try_parse_from(["hf2q", "serve", "--kv-persist-budget", "32GiB"]).is_err());
        assert!(Cli::try_parse_from([
            "hf2q",
            "info",
            "--model",
            "/tmp/model.gguf",
            "--kv-persist-budget",
            "32GiB",
        ])
        .is_err());
        assert!(Cli::try_parse_from(["hf2q", "info"]).is_err());
    }

    #[test]
    fn gcd_schema_locked_requires_gcd_schema_on_serve_and_chat() {
        assert!(Cli::try_parse_from(["hf2q", "serve", "--gcd-schema-locked"]).is_err());
        assert!(Cli::try_parse_from(["hf2q", "chat", "--gcd-schema-locked"]).is_err());
        let serve = Cli::parse_from([
            "hf2q",
            "serve",
            "--gcd-schema",
            "/tmp/schema.json",
            "--gcd-schema-locked",
        ]);
        let Command::Serve(serve) = serve.command else {
            panic!("expected serve");
        };
        assert_eq!(
            serve.gcd_schema.as_deref(),
            Some(std::path::Path::new("/tmp/schema.json"))
        );
        assert!(serve.gcd_schema_locked);
        let chat = Cli::parse_from([
            "hf2q",
            "chat",
            "--gcd-schema",
            "/tmp/schema.json",
            "--gcd-schema-locked",
        ]);
        let Command::Chat(chat) = chat.command else {
            panic!("expected chat");
        };
        assert!(chat.gcd_schema_locked);
    }

    /// ADR-059: `--kv-graft` takes an explicit file on both `serve` and
    /// `chat` — no bare form, no auto-discovery (a bank is checkpoint-,
    /// RoPE-, and quant-lane bound; discovery cannot safely choose).
    #[test]
    fn kv_graft_parses_on_serve_and_chat_and_requires_a_value() {
        for subcommand in ["serve", "chat"] {
            let cli = Cli::parse_from(["hf2q", subcommand, "model.gguf", "--kv-graft", "/tmp/graft.gguf"]);
            match cli.command {
                Command::Serve(serve) => {
                    assert_eq!(
                        serve.kv_graft.as_deref(),
                        Some(std::path::Path::new("/tmp/graft.gguf"))
                    );
                }
                Command::Chat(chat) => {
                    assert_eq!(
                        chat.kv_graft.as_deref(),
                        Some(std::path::Path::new("/tmp/graft.gguf"))
                    );
                }
                other => panic!("expected {subcommand}, got {other:?}"),
            }
            // Bare `--kv-graft` (no value) is a parse error — unlike
            // `--glp`, there is no auto-discovery form.
            assert!(
                Cli::try_parse_from(["hf2q", subcommand, "model.gguf", "--kv-graft"]).is_err(),
                "bare --kv-graft must not parse on {subcommand}"
            );
            // Default is absent.
            let cli = Cli::parse_from(["hf2q", subcommand, "model.gguf"]);
            match cli.command {
                Command::Serve(serve) => assert!(serve.kv_graft.is_none()),
                Command::Chat(chat) => assert!(chat.kv_graft.is_none()),
                other => panic!("expected {subcommand}, got {other:?}"),
            }
        }
    }

    #[test]
    fn serve_and_info_help_explain_context_slots_and_budget() {
        let mut command = Cli::command();
        let serve_help = command
            .find_subcommand_mut("serve")
            .expect("serve command")
            .render_long_help()
            .to_string();
        for flag in [
            "--ctx",
            "--scheduler",
            "--max-slots",
            "--kv-cache-budget",
            "--kv-persist",
            "--kv-persist-budget",
            "--lcp-resume-budget",
        ] {
            assert!(
                serve_help.contains(flag),
                "serve help omitted {flag}: {serve_help}"
            );
        }
        for flag in [
            "--default-repetition-penalty",
            "--default-thinking-token-budget",
            "--default-tool-thinking-token-budget",
        ] {
            assert!(
                serve_help.contains(flag),
                "serve help omitted {flag}: {serve_help}"
            );
        }
        assert!(serve_help.contains("never divided"), "{serve_help}");
        assert!(serve_help.contains("GGUF"), "{serve_help}");
        assert!(!serve_help.contains("--max-seq-len"), "{serve_help}");
        assert!(
            !serve_help.contains("--kv-cache-budget-bytes"),
            "{serve_help}"
        );

        let mut command = Cli::command();
        let info_help = command
            .find_subcommand_mut("info")
            .expect("info command")
            .render_long_help()
            .to_string();
        for flag in [
            "--model",
            "--mmproj",
            "--ctx",
            "--scheduler",
            "--max-slots",
            "--kv-cache-budget",
            "--kv-persist",
            "--kv-persist-budget",
        ] {
            assert!(
                info_help.contains(flag),
                "info help omitted {flag}: {info_help}"
            );
        }
        assert!(
            !info_help.contains("--lcp-resume-budget"),
            "--lcp-resume-budget is serve-only: {info_help}"
        );
        assert!(!info_help.contains("--input"), "{info_help}");
        assert!(!info_help.contains("--repo"), "{info_help}");
        assert!(
            !info_help.contains("--default-repetition-penalty"),
            "{info_help}"
        );
    }

    #[test]
    fn serve_no_integrity_default_false() {
        let cli = Cli::parse_from(["hf2q", "serve"]);
        let Command::Serve(args) = cli.command else {
            panic!("expected Serve");
        };
        assert!(!args.no_integrity);
    }

    #[test]
    fn source_teacher_requires_explicit_execute_for_model_allocation() {
        let cli = Cli::parse_from([
            "hf2q",
            "source-teacher",
            "--model-dir",
            "/tmp/qwen38-source",
            "--output",
            "/tmp/qwen38-teacher.bin",
            "--evaluation-split",
            "calibration",
        ]);
        let Command::SourceTeacher(args) = cli.command else {
            panic!("expected SourceTeacher");
        };
        assert_eq!(args.model_dir, PathBuf::from("/tmp/qwen38-source"));
        assert_eq!(args.output, PathBuf::from("/tmp/qwen38-teacher.bin"));
        assert_eq!(
            args.evaluation_split,
            SourceTeacherEvaluationSplitArg::Calibration
        );
        assert!(!args.execute);

        let cli = Cli::parse_from([
            "hf2q",
            "source-teacher",
            "--model-dir",
            "/tmp/qwen38-source",
            "--output",
            "/tmp/qwen38-teacher.bin",
            "--evaluation-split",
            "policy-validation",
            "--execute",
        ]);
        let Command::SourceTeacher(args) = cli.command else {
            panic!("expected SourceTeacher");
        };
        assert_eq!(
            args.evaluation_split,
            SourceTeacherEvaluationSplitArg::PolicyValidation
        );
        assert!(args.execute);

        assert!(Cli::try_parse_from([
            "hf2q",
            "source-teacher",
            "--model-dir",
            "/tmp/qwen38-source",
            "--output",
            "/tmp/qwen38-teacher.bin",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "hf2q",
            "source-teacher",
            "--model-dir",
            "/tmp/qwen38-source",
            "--output",
            "/tmp/qwen38-teacher.bin",
            "--evaluation-split",
            "acceptance-holdout",
        ])
        .is_err());
    }

    #[test]
    fn source_teacher_reference_requires_all_exact_artifacts() {
        let cli = Cli::parse_from([
            "hf2q",
            "source-teacher-reference",
            "--model-dir",
            "/tmp/qwen38-source",
            "--native-summary",
            "/tmp/native.json",
            "--native-target",
            "/tmp/native.bin",
            "--external-evidence",
            "/tmp/reference.json",
            "--external-target",
            "/tmp/reference.bin",
        ]);
        let Command::SourceTeacherReference(args) = cli.command else {
            panic!("expected SourceTeacherReference");
        };
        assert_eq!(args.native_summary, PathBuf::from("/tmp/native.json"));
        assert_eq!(args.native_target, PathBuf::from("/tmp/native.bin"));
        assert_eq!(args.external_evidence, PathBuf::from("/tmp/reference.json"));
        assert_eq!(args.external_target, PathBuf::from("/tmp/reference.bin"));
    }

    #[test]
    fn source_teacher_acceptance_is_a_closed_source_bound_verifier() {
        let cli = Cli::parse_from([
            "hf2q",
            "source-teacher-acceptance-verify",
            "--model-dir",
            "/tmp/qwen38-source",
        ]);
        let Command::SourceTeacherAcceptanceVerify(args) = cli.command else {
            panic!("expected SourceTeacherAcceptanceVerify");
        };
        assert_eq!(args.model_dir, PathBuf::from("/tmp/qwen38-source"));
        assert!(Cli::try_parse_from([
            "hf2q",
            "source-teacher-acceptance-verify",
            "--model-dir",
            "/tmp/qwen38-source",
            "--output",
            "/tmp/holdout.bin",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "hf2q",
            "source-teacher-acceptance-reference",
            "--model-dir",
            "/tmp/qwen38-source",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "hf2q",
            "source-teacher-acceptance",
            "--model-dir",
            "/tmp/qwen38-source",
        ])
        .is_err());
    }

    #[test]
    fn chat_defaults_preserve_zero_hidden_request_policy() {
        let cli = Cli::parse_from(["hf2q", "chat", "--url", "http://127.0.0.1:9123"]);
        let Command::Chat(args) = cli.command else {
            panic!("expected Chat");
        };
        assert_eq!(args.url.as_deref(), Some("http://127.0.0.1:9123"));
        assert!(args.model.is_none());
        assert!(args.quant.is_none());
        assert!(args.artifact.is_none());
        assert!(args.system.is_none());
        assert!(args.temperature.is_none());
        assert!(args.top_p.is_none());
        assert!(args.max_tokens.is_none());
        assert!(args.seed.is_none());
        assert!(args.reasoning_effort.is_none());
        assert!(!args.keep_serving);
    }

    #[test]
    fn chat_accepts_explicit_diagnostic_controls() {
        let cli = Cli::parse_from([
            "hf2q",
            "chat",
            "--url",
            "https://localhost:9443",
            "--model",
            "model-a",
            "--system",
            "diagnose only",
            "--temperature",
            "0.2",
            "--top-p",
            "0.8",
            "--max-tokens",
            "512",
            "--seed",
            "7",
            "--reasoning-effort",
            "high",
            "--keep-serving",
        ]);
        let Command::Chat(args) = cli.command else {
            panic!("expected Chat");
        };
        assert_eq!(args.model.as_deref(), Some("model-a"));
        assert_eq!(args.system.as_deref(), Some("diagnose only"));
        assert_eq!(args.temperature, Some(0.2));
        assert_eq!(args.top_p, Some(0.8));
        assert_eq!(args.max_tokens, Some(512));
        assert_eq!(args.seed, Some(7));
        assert_eq!(args.reasoning_effort.as_deref(), Some("high"));
        assert!(args.keep_serving);
    }

    #[test]
    fn chat_accepts_exact_hub_gguf_selection_without_implicit_conversion() {
        let cli = Cli::try_parse_from([
            "hf2q",
            "chat",
            "--model",
            "owner/mixed-source-and-gguf",
            "--quant",
            "q6_k",
        ])
        .expect("diagnostic chat must expose a non-interactive hosted-GGUF selector");
        let Command::Chat(args) = cli.command else {
            panic!("expected Chat");
        };
        assert_eq!(args.quant, Some(DiagnosticQuantArg::Q6K));
        assert!(args.artifact.is_none());

        let exact = Cli::try_parse_from([
            "hf2q",
            "chat",
            "--model",
            "owner/mixed-source-and-gguf",
            "--artifact",
            "gguf/model-q6_k.gguf",
        ])
        .expect("diagnostic chat must expose an exact hosted-GGUF selector");
        let Command::Chat(args) = exact.command else {
            panic!("expected Chat");
        };
        assert_eq!(args.artifact.as_deref(), Some("gguf/model-q6_k.gguf"));
        assert!(args.quant.is_none());

        assert!(Cli::try_parse_from([
            "hf2q",
            "chat",
            "--model",
            "owner/mixed-source-and-gguf",
            "--quant",
            "q6_k",
            "--artifact",
            "gguf/model-q6_k.gguf",
        ])
        .is_err());
    }

    #[test]
    fn frictionless_chat_operand_accepts_repo_quant_and_list() {
        let cli = Cli::try_parse_from([
            "hf2q",
            "chat",
            "jenerallee78/Qwen3.8-27B-Abliterated-SFT:Q4_K_M",
        ])
        .expect("chat should accept a repository with an exact quant suffix");
        let Command::Chat(args) = cli.command else {
            panic!("expected Chat");
        };
        assert_eq!(
            args.target.as_deref(),
            Some("jenerallee78/Qwen3.8-27B-Abliterated-SFT:Q4_K_M")
        );

        let cli = Cli::try_parse_from(["hf2q", "chat", "list"])
            .expect("chat list should be a first-class local inventory command");
        let Command::Chat(args) = cli.command else {
            panic!("expected Chat");
        };
        assert_eq!(args.target.as_deref(), Some("list"));

        assert!(Cli::try_parse_from([
            "hf2q",
            "chat",
            "owner/model:Q4_K_M",
            "--model",
            "legacy-endpoint-model",
        ])
        .is_err());
    }

    #[test]
    fn generated_zsh_completion_contains_chat_and_diagnostic_selectors() {
        use clap::CommandFactory;

        let mut command = Cli::command();
        let mut output = Vec::new();
        clap_complete::generate(Shell::Zsh, &mut command, "hf2q", &mut output);
        let completion = String::from_utf8(output).unwrap();
        assert!(completion.contains("chat"));
        assert!(completion.contains("--quant"));
        assert!(completion.contains("Q4_K_M"));
        assert!(completion.contains("Q5_K_M"));
        assert!(completion.contains("--artifact"));
        assert!(completion.contains("--keep-serving"));
    }

    #[test]
    fn serve_no_integrity_flag_parses_to_true() {
        let cli = Cli::parse_from(["hf2q", "serve", "--no-integrity"]);
        let Command::Serve(args) = cli.command else {
            panic!("expected Serve");
        };
        assert!(args.no_integrity);
    }

    #[test]
    fn serve_accepts_repeatable_local_model_roots() {
        let cli = Cli::parse_from([
            "hf2q",
            "serve",
            "--model-dir",
            "/models/one",
            "--model-dir=/models/two",
        ]);
        let Command::Serve(args) = cli.command else {
            panic!("expected Serve");
        };
        assert_eq!(
            args.model_dirs,
            vec![PathBuf::from("/models/one"), PathBuf::from("/models/two")]
        );
    }

    #[test]
    fn serve_operator_ui_defaults_to_auto_and_accepts_plain() {
        let cli = Cli::parse_from(["hf2q", "serve"]);
        let Command::Serve(args) = cli.command else {
            panic!("expected Serve");
        };
        assert_eq!(args.operator_ui, OperatorUiArg::Auto);

        let cli = Cli::parse_from(["hf2q", "serve", "--operator-ui", "plain"]);
        let Command::Serve(args) = cli.command else {
            panic!("expected Serve");
        };
        assert_eq!(args.operator_ui, OperatorUiArg::Plain);
    }

    #[test]
    fn convert_revision_is_bound_to_repo_download() {
        let cli = Cli::parse_from([
            "hf2q",
            "convert",
            "--repo",
            "deepseek-ai/DeepSeek-V4-Flash-0731",
            "--revision",
            "7872f01b1d1fe23eabc4c98b48bffcef5a386062",
            "--quant",
            "q2_k_s",
            "-o",
            "/tmp/deepseek4.gguf",
        ]);
        let Command::Convert(args) = cli.command else {
            panic!("expected Convert");
        };
        assert_eq!(
            args.revision.as_deref(),
            Some("7872f01b1d1fe23eabc4c98b48bffcef5a386062")
        );
    }

    #[test]
    fn convert_source_ref_is_bound_to_a_local_positional_source() {
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let cli = Cli::parse_from([
            "hf2q",
            "convert",
            "./models/example",
            "--source-ref",
            &format!("org/model@{revision}"),
            "--quant",
            "q4_k_m",
            "-o",
            "/tmp/example.gguf",
        ]);
        let Command::Convert(args) = cli.command else {
            panic!("expected Convert");
        };
        assert_eq!(args.hf_dir, Some(PathBuf::from("./models/example")));
        assert_eq!(
            args.source_ref.as_deref(),
            Some(format!("org/model@{revision}").as_str())
        );
        assert!(args.source_repo.is_none());

        let cli = Cli::try_parse_from([
            "hf2q",
            "convert",
            "./models/example",
            "--source-ref",
            "org/model",
        ])
        .expect("a bare repository spelling pins the current default revision");
        let Command::Convert(args) = cli.command else {
            panic!("expected Convert");
        };
        assert_eq!(args.source_ref.as_deref(), Some("org/model"));

        for hostile in [
            vec![
                "hf2q",
                "convert",
                "--repo",
                "org/model",
                "--source-ref",
                "other/model",
            ],
            vec![
                "hf2q",
                "convert",
                "./models/example",
                "--source-ref",
                "org/model",
                "--source-repo",
                "other/model",
            ],
            vec![
                "hf2q",
                "convert",
                "./models/example",
                "--source-ref",
                "org/model",
                "--source-revision",
                "0123456789abcdef0123456789abcdef01234567",
            ],
            vec!["hf2q", "convert", "--source-ref", "org/model"],
        ] {
            assert!(
                Cli::try_parse_from(hostile.clone()).is_err(),
                "{hostile:?} must be refused at parse time"
            );
        }
    }

    #[test]
    fn convert_revision_is_accepted_for_positional_remote_reference() {
        let cli = Cli::parse_from([
            "hf2q",
            "convert",
            "Qwen/Qwen3.8-27B",
            "--revision",
            "main",
            "--quant",
            "q2_k_s",
            "-o",
            "/tmp/deepseek4.gguf",
        ]);
        let Command::Convert(args) = cli.command else {
            panic!("expected Convert");
        };
        assert_eq!(args.revision.as_deref(), Some("main"));
        assert_eq!(args.hf_dir, Some(PathBuf::from("Qwen/Qwen3.8-27B")));
    }

    #[test]
    fn frictionless_convert_accepts_repo_quant_without_output() {
        let cli = Cli::try_parse_from([
            "hf2q",
            "convert",
            "jenerallee78/Qwen3.8-27B-Abliterated-SFT:Q8_0",
        ])
        .expect("convert should derive quant and managed output from the model operand");
        let Command::Convert(args) = cli.command else {
            panic!("expected Convert");
        };
        assert_eq!(
            args.hf_dir,
            Some(PathBuf::from(
                "jenerallee78/Qwen3.8-27B-Abliterated-SFT:Q8_0"
            ))
        );
        assert!(args.output.is_none());
    }

    #[test]
    fn frictionless_serve_operand_accepts_repo_quant_and_list() {
        let cli = Cli::try_parse_from([
            "hf2q",
            "serve",
            "jenerallee78/Qwen3.8-27B-Abliterated-SFT:Q8_0",
        ])
        .expect("serve should accept a repository with an exact quant suffix");
        let Command::Serve(args) = cli.command else {
            panic!("expected Serve");
        };
        assert_eq!(
            args.target.as_deref(),
            Some("jenerallee78/Qwen3.8-27B-Abliterated-SFT:Q8_0")
        );

        let cli = Cli::try_parse_from(["hf2q", "serve", "list"])
            .expect("serve list should be a first-class local inventory command");
        let Command::Serve(args) = cli.command else {
            panic!("expected Serve");
        };
        assert_eq!(args.target.as_deref(), Some("list"));

        let cli = Cli::try_parse_from([
            "hf2q",
            "serve",
            "--model",
            "owner/model:Q6_K",
            "--output",
            "/tmp/models",
        ])
        .expect("compatibility --model repository spelling should honor --output");
        let Command::Serve(args) = cli.command else {
            panic!("expected Serve");
        };
        assert_eq!(args.model, Some(PathBuf::from("owner/model:Q6_K")));
        assert_eq!(args.output, Some(PathBuf::from("/tmp/models")));

        assert!(Cli::try_parse_from([
            "hf2q",
            "serve",
            "owner/model:Q8_0",
            "--model",
            "/tmp/model.gguf",
        ])
        .is_err());
    }

    #[test]
    fn convert_multimodal_pair_is_default_and_text_only_is_explicit() {
        let default = Cli::parse_from([
            "hf2q",
            "convert",
            "/tmp/multimodal-source",
            "--quant",
            "q4_k_m",
            "--output",
            "/tmp/model.gguf",
        ]);
        let Command::Convert(default) = default.command else {
            panic!("expected Convert");
        };
        assert!(!default.mmproj);
        assert!(!default.text_only);

        let text_only = Cli::parse_from([
            "hf2q",
            "convert",
            "/tmp/multimodal-source",
            "--quant",
            "q4_k_m",
            "--output",
            "/tmp/model.gguf",
            "--text-only",
        ]);
        let Command::Convert(text_only) = text_only.command else {
            panic!("expected Convert");
        };
        assert!(text_only.text_only);
        assert!(!text_only.mmproj);
    }

    #[test]
    fn convert_projector_only_conflicts_with_text_only() {
        assert!(Cli::try_parse_from([
            "hf2q",
            "convert",
            "/tmp/multimodal-source",
            "--quant",
            "q4_k_m",
            "--output",
            "/tmp/model.gguf",
            "--mmproj",
            "--text-only",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "hf2q",
            "convert",
            "/tmp/multimodal-source",
            "--quant",
            "q4_k_m",
            "--output",
            "/tmp/model.gguf",
            "--mmproj",
            "--mmproj-output",
            "/tmp/projector.gguf",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "hf2q",
            "convert",
            "/tmp/multimodal-source",
            "--quant",
            "q4_k_m",
            "--output",
            "/tmp/model.gguf",
            "--text-only",
            "--mmproj-output",
            "/tmp/projector.gguf",
        ])
        .is_err());
    }

    #[test]
    fn getting_started_qwen38_commands_parse_exactly() {
        let revision = "08c2f075b43bc06456382db6b918a3dcabdcf4dd";
        let model = "/tmp/Qwen3.8-27B-Abliterated-SFT-Q4_K_M.gguf";
        let cli = Cli::parse_from(["hf2q", "setup", "--accept-defaults"]);
        let Command::Setup(args) = cli.command else {
            panic!("expected Setup");
        };
        assert!(args.accept_defaults);

        let cli = Cli::parse_from([
            "hf2q",
            "convert",
            "jenerallee78/Qwen3.8-27B-Abliterated-SFT",
            "--revision",
            revision,
            "--quant",
            "q4_k_m",
            "--output",
            model,
        ]);
        let Command::Convert(args) = cli.command else {
            panic!("expected Convert");
        };
        assert_eq!(
            args.hf_dir,
            Some(PathBuf::from("jenerallee78/Qwen3.8-27B-Abliterated-SFT"))
        );
        assert_eq!(args.revision.as_deref(), Some(revision));
        assert_eq!(args.quant.as_deref(), Some("q4_k_m"));
        assert_eq!(args.output, Some(PathBuf::from(model)));

        let cli = Cli::parse_from(["hf2q", "serve", "--model", model]);
        let Command::Serve(args) = cli.command else {
            panic!("expected Serve");
        };
        assert_eq!(args.model, Some(PathBuf::from(model)));
        assert!(args.host.is_none());
        assert!(args.port.is_none());
        assert!(args.planning.ctx.is_none());
        assert!(args.planning.scheduler.is_none());
        assert!(args.planning.max_slots.is_none());
        assert!(args.planning.kv_cache_budget.is_none());
        assert!(args.planning.kv_persist_path.is_none());
        assert!(args.planning.kv_persist_budget.is_none());
        assert!(args.mmproj.is_none());

        let endpoint = "http://127.0.0.1:8081/v1";
        let cli = Cli::parse_from(["hf2q", "chat", "--url", endpoint]);
        let Command::Chat(args) = cli.command else {
            panic!("expected Chat");
        };
        assert_eq!(args.url.as_deref(), Some(endpoint));
        assert!(args.model.is_none());
    }
}
