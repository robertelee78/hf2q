//! Shared resolution for the operator controls used by `serve` and `info`.
//!
//! This module is deliberately free of process-environment reads. The public
//! operator contract is CLI > the loaded family's built-in profile
//! (ADR-062 D1); the former `[serve]` behavior keys are retired (parse warns
//! and ignores), and the same functions drive both static preview and the
//! eventual model load.

use std::path::Path;

use mlx_native::gguf::GgufFile;

use crate::cli;
use crate::setup::{ServeDefaultsV2, GUIDE_MAX_SLOTS, GUIDE_SCHEDULER};

use super::api::engine::EngineMode;
use super::kv_persist::lcp_registry::LcpResumeBudget;

pub(crate) const DEFAULT_MAX_SLOTS_UNDER_INFLIGHT: u32 = GUIDE_MAX_SLOTS;

/// ADR-062 D3 (2026-10-08) — the slot count `--max-slots`, `[serve] max_slots`,
/// and the `hf2q setup` prompt accept on every family. Raising the bound
/// requires a hands-on qualification at the new width; it is not lifted by an
/// environment variable.
pub(crate) const MAX_SUPPORTED_SLOTS: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SettingOrigin {
    Cli,
    Config,
    Gguf,
    /// ADR-062 D1 — the built-in layer: the shared scheduler/slot constant,
    /// the built-in port (8081), and the per-family built-in serving
    /// profile. The former `[serve]` behavior keys retire into this layer.
    BuiltIn,
}

impl SettingOrigin {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Cli => "CLI",
            Self::Config => "config.toml",
            Self::Gguf => "GGUF",
            Self::BuiltIn => "built-in",
        }
    }

    /// Stable lowercase wire label for JSON origin fields such as
    /// `/hf2q/v1/runtime`'s per-value origin reporting.
    pub(crate) const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Cli => "cli",
            Self::Config => "config",
            Self::Gguf => "gguf",
            Self::BuiltIn => "builtin",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RequestedContext {
    pub(crate) tokens: u32,
    pub(crate) origin: SettingOrigin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedContext {
    pub(crate) declared_tokens: u32,
    pub(crate) effective_tokens: u32,
    pub(crate) origin: SettingOrigin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedKvBudget {
    pub(crate) bytes: Option<u64>,
    pub(crate) origin: Option<SettingOrigin>,
}

/// #727: built-in host byte budget of the Qwen and Gemma SlotAware
/// reclaimed-slot spill store when neither `--slot-spill-budget` nor
/// `[serve] slot_spill_budget` sets one. A fixed constant, never derived
/// from available memory, so the spill/evict sequence depends only on the
/// request sequence. One 32K-token Qwen spill (cache rows, both DeltaNet
/// ping-pong buffers, and the prompt anchor) is about 1.6 GB on Qwen3.8 27B
/// and 0.57 GB on Qwen3.6 35B-A3B, so 16 GiB holds about ten or thirty such
/// conversations. A Gemma 4 spill holds the global rows below the cursor
/// plus two copies of the sliding rings (the live slot's and the prompt
/// anchor's); one ring copy is the ~150 MiB per-slot anchor plan on Gemma 4
/// 26B-A4B.
pub(crate) const DEFAULT_SLOT_SPILL_BUDGET_BYTES: u64 = 16 << 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedSlotSpillBudget {
    /// Host bytes the spill store may hold; `0` disables spilling.
    pub(crate) bytes: u64,
    pub(crate) origin: SettingOrigin,
}

/// ADR-062 D1 — provenance of the effective scheduler and slot count,
/// reported by `hf2q info` and `/hf2q/v1/runtime` (CLI flag, `[serve]`
/// config key, or the built-in default from one shared constant).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedSchedulerOrigins {
    pub(crate) scheduler: SettingOrigin,
    pub(crate) max_slots: SettingOrigin,
}

pub(crate) fn resolve_scheduler_origins(
    planning: &cli::ServePlanningArgs,
    defaults: Option<&ServeDefaultsV2>,
) -> ResolvedSchedulerOrigins {
    // The same precedence chain as `resolve_scheduler`. Under `fifo-serial`
    // the slot count is structurally 1, so only the scheduler origin applies.
    let layer = if planning.scheduler.is_some() {
        SettingOrigin::Cli
    } else if defaults.is_some() {
        SettingOrigin::Config
    } else {
        SettingOrigin::BuiltIn
    };
    let max_slots = if planning.max_slots.is_some() {
        SettingOrigin::Cli
    } else if defaults.is_some() {
        SettingOrigin::Config
    } else {
        SettingOrigin::BuiltIn
    };
    ResolvedSchedulerOrigins {
        scheduler: layer,
        max_slots,
    }
}

/// Explicit CLI `--default-*` serving-behavior layer resolved at startup.
///
/// Every value field stays `None` until the operator passes the matching
/// flag. The family built-in layer ([`family_serve_profile`]) is applied per
/// loaded engine at request time (ADR-062 D1), so a serve with no startup
/// model resolves the same values once its engine loads. The `*_origin`
/// fields state where each effective value comes from: `Cli` when the flag
/// is passed, otherwise the family built-in layer (the former `[serve]`
/// behavior keys are retired, so no Config origin exists for these keys).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ResolvedServeBehavior {
    pub(crate) repetition_penalty: Option<f32>,
    /// `Cli` when `--default-repetition-penalty` is passed; otherwise
    /// `BuiltIn` — every family profile states a repetition penalty.
    pub(crate) repetition_penalty_origin: SettingOrigin,
    pub(crate) thinking_token_budget: Option<u32>,
    /// `Some(Cli)` when `--default-thinking-token-budget` is passed;
    /// otherwise `None` — whether the family built-in layer supplies a
    /// value is resolved per loaded engine.
    pub(crate) thinking_token_budget_origin: Option<SettingOrigin>,
    pub(crate) tool_thinking_token_budget: Option<u32>,
    /// `Some(Cli)` when `--default-tool-thinking-token-budget` is passed;
    /// otherwise `None` — resolved per loaded engine.
    pub(crate) tool_thinking_token_budget_origin: Option<SettingOrigin>,
}

/// Per-family built-in serving profile (ADR-062 D1). One table states every
/// key per family — an absent key is a decision, not an omission. The values
/// are the ones each canonical launcher already passes, so a plain
/// `hf2q serve` reproduces launcher-qualified behavior with no `HF2Q_*`
/// ritual, and the built-ins move with the binary when a family is
/// re-qualified.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FamilyServeProfile {
    pub(crate) repetition_penalty: f32,
    pub(crate) thinking_token_budget: Option<u32>,
    pub(crate) tool_thinking_token_budget: Option<u32>,
}

/// The built-in serving values for a loaded family. The `qwen35` registration
/// covers the `qwen35` and `qwen35moe` GGUF architectures.
pub(crate) fn family_serve_profile(family: Option<&str>) -> FamilyServeProfile {
    match family {
        // serve_qwen36_opencode.sh: loop mitigation plus bounded native
        // reasoning for fresh turns and tool-result continuations.
        Some("qwen35") => FamilyServeProfile {
            repetition_penalty: 1.05,
            thinking_token_budget: Some(2_048),
            tool_thinking_token_budget: Some(512),
        },
        // serve_gemma4_opencode.sh: loop mitigation only. The Gemma 4
        // template has no thinking channel, so there are no thinking
        // budgets (an absent key is a decision).
        Some("gemma4") => FamilyServeProfile {
            repetition_penalty: 1.05,
            thinking_token_budget: None,
            tool_thinking_token_budget: None,
        },
        // serve_deepseek4_opencode.sh values with the owner's 2026-10-08
        // retirement of its 8-token budget (ADR-062 D1/D5): no repetition
        // penalty (1.05 distorted constrained tool strings), a 512-token
        // tool-thinking budget, and no base thinking budget.
        Some("deepseek4" | "deepseek41") => FamilyServeProfile {
            repetition_penalty: 1.0,
            thinking_token_budget: None,
            tool_thinking_token_budget: Some(512),
        },
        // qwen3vl and unregistered families keep the neutral values.
        _ => FamilyServeProfile {
            repetition_penalty: 1.0,
            thinking_token_budget: None,
            tool_thinking_token_budget: None,
        },
    }
}

pub(crate) fn requested_context(
    cli_tokens: Option<u32>,
    defaults: Option<&ServeDefaultsV2>,
) -> Result<Option<RequestedContext>, String> {
    let requested = cli_tokens
        .map(|tokens| RequestedContext {
            tokens,
            origin: SettingOrigin::Cli,
        })
        .or_else(|| {
            defaults.and_then(|defaults| {
                defaults.ctx.map(|tokens| RequestedContext {
                    tokens,
                    origin: SettingOrigin::Config,
                })
            })
        });
    if let Some(RequestedContext { tokens: 0, origin }) = requested {
        return Err(format!(
            "context length from {} must be positive; omit `ctx` to use the GGUF maximum",
            origin.as_str()
        ));
    }
    Ok(requested)
}

pub(crate) fn declared_context_length(gguf: &GgufFile) -> Result<u32, String> {
    let arch = gguf
        .metadata_string("general.architecture")
        .filter(|arch| !arch.is_empty())
        .ok_or_else(|| "GGUF is missing required `general.architecture`".to_owned())?;
    let key = format!("{arch}.context_length");
    let declared = gguf
        .metadata_u32(&key)
        .ok_or_else(|| format!("GGUF is missing required declared context metadata `{key}`"))?;
    if declared == 0 {
        return Err(format!("GGUF declares invalid `{key}=0`"));
    }
    Ok(declared)
}

pub(crate) fn resolve_context_length(
    declared_tokens: u32,
    requested: Option<RequestedContext>,
) -> Result<ResolvedContext, String> {
    if declared_tokens == 0 {
        return Err("GGUF declared context maximum must be positive".to_owned());
    }
    let Some(requested) = requested else {
        return Ok(ResolvedContext {
            declared_tokens,
            effective_tokens: declared_tokens,
            origin: SettingOrigin::Gguf,
        });
    };
    if requested.tokens == 0 {
        return Err(format!(
            "context length from {} must be positive; omit `ctx` to use the GGUF maximum",
            requested.origin.as_str()
        ));
    }
    if requested.tokens > declared_tokens {
        return Err(format!(
            "requested context length {} from {} exceeds the GGUF declared maximum of {} tokens",
            requested.tokens,
            requested.origin.as_str(),
            declared_tokens
        ));
    }
    Ok(ResolvedContext {
        declared_tokens,
        effective_tokens: requested.tokens,
        origin: requested.origin,
    })
}

pub(crate) fn resolve_context_for_gguf(
    gguf: &GgufFile,
    requested: Option<RequestedContext>,
) -> Result<ResolvedContext, String> {
    resolve_context_length(declared_context_length(gguf)?, requested)
}

pub(crate) fn resolve_scheduler(
    planning: &cli::ServePlanningArgs,
    defaults: Option<&ServeDefaultsV2>,
) -> Result<EngineMode, String> {
    // CLI > config.toml > the guide profile. Without any of them, `serve`
    // runs exactly what `hf2q setup --accept-defaults` would have recorded,
    // so an unconfigured server handles long agent prompts.
    let scheduler = planning
        .scheduler
        .or_else(|| defaults.map(|defaults| defaults.scheduler.as_cli()))
        .unwrap_or(GUIDE_SCHEDULER.as_cli());
    if scheduler == cli::SchedulerArg::FifoSerial {
        if planning.max_slots.is_some_and(|max_slots| max_slots != 1) {
            return Err(
                "--max-slots greater than 1 requires `--scheduler inflight-batched` or an inflight-batched setup config"
                    .to_owned(),
            );
        }
        return Ok(EngineMode::SerialFifo);
    }

    let max_slots = planning
        .max_slots
        .or_else(|| defaults.map(|defaults| defaults.max_slots))
        .unwrap_or(DEFAULT_MAX_SLOTS_UNDER_INFLIGHT);
    validate_max_slots(max_slots)?;
    Ok(EngineMode::SlotAware { max_slots })
}

/// ADR-062 D3 (2026-10-08) — one slot-range authority shared by the CLI, the
/// `config.toml` load, and the `hf2q setup` prompt. Every family accepts
/// 1-[`MAX_SUPPORTED_SLOTS`]; the check is family-independent.
pub(crate) fn validate_max_slots(max_slots: u32) -> Result<(), String> {
    if max_slots > MAX_SUPPORTED_SLOTS {
        return Err(format!(
            "max_slots {max_slots} exceeds the supported maximum of {MAX_SUPPORTED_SLOTS}; \
             the accepted range is 1-{MAX_SUPPORTED_SLOTS}, and raising the bound requires \
             a hands-on qualification at the new width"
        ));
    }
    if max_slots == 0 {
        return Err(format!(
            "max_slots must be in 1-{MAX_SUPPORTED_SLOTS}; omit `max_slots` to use the \
             inflight default of {DEFAULT_MAX_SLOTS_UNDER_INFLIGHT}"
        ));
    }
    Ok(())
}

pub(crate) fn resolve_kv_cache_budget(
    cli_value: Option<&str>,
    defaults: Option<&ServeDefaultsV2>,
) -> Result<ResolvedKvBudget, String> {
    let selected = cli_value
        .map(|value| (value, SettingOrigin::Cli))
        .or_else(|| {
            defaults
                .and_then(|defaults| defaults.kv_cache_budget.as_deref())
                .map(|value| (value, SettingOrigin::Config))
        });
    let Some((value, origin)) = selected else {
        return Ok(ResolvedKvBudget {
            bytes: None,
            origin: None,
        });
    };
    let bytes = parse_byte_size(value).map_err(|error| {
        let setting = match origin {
            SettingOrigin::Cli => "--kv-cache-budget",
            SettingOrigin::Config => "serve.kv_cache_budget",
            SettingOrigin::Gguf => unreachable!("GGUF never supplies a KV-cache byte budget"),
            SettingOrigin::BuiltIn => {
                unreachable!("the built-in layer never supplies a KV-cache byte budget")
            }
        };
        format!("{setting}: {error}")
    })?;
    Ok(ResolvedKvBudget {
        bytes: (bytes != 0).then_some(bytes),
        origin: Some(origin),
    })
}

/// Disk limit under `--kv-persist` when the user sets none.
const KV_PERSIST_DEFAULT: u64 = 64 << 30;

/// A default must not fill a small disk: never more than half of what is free
/// plus what the directory already holds.
fn default_kv_persist_budget(directory: &Path) -> u64 {
    fn held(directory: &Path) -> u64 {
        let entries = std::fs::read_dir(directory).into_iter().flatten().flatten();
        entries
            .filter_map(|entry| {
                let meta = entry.metadata().ok()?;
                Some(if meta.is_dir() {
                    held(&entry.path())
                } else {
                    meta.len()
                })
            })
            .sum()
    }
    // The directory may not exist yet; its nearest parent is on the same disk.
    let absolute = std::path::absolute(directory).unwrap_or_else(|_| directory.to_owned());
    let free = absolute
        .ancestors()
        .find_map(|path| rustix::fs::statvfs(path).ok())
        .map(|disk| disk.f_bavail.saturating_mul(disk.f_frsize));
    match free {
        // Zero would mean "no limit".
        Some(free) => (free.saturating_add(held(directory)) / 2).clamp(1, KV_PERSIST_DEFAULT),
        None => KV_PERSIST_DEFAULT,
    }
}

/// The start line for a configuration that still names the serial scheduler.
/// Whoever passes `--scheduler` means it and gets no line.
pub(crate) fn describe_configured_serial(
    planning: &cli::ServePlanningArgs,
    defaults: Option<&ServeDefaultsV2>,
    config: &Path,
    state_root: Option<&Path>,
) -> Option<String> {
    let serial = defaults.is_some_and(|d| d.scheduler.as_cli() == cli::SchedulerArg::FifoSerial);
    (serial && planning.scheduler.is_none()).then(|| {
        // The same folder again, or setup would change another file.
        let root = state_root.map_or(String::new(), |root| format!("--state-root {root:?} "));
        format!(
            "Scheduler: fifo_serial, from {}. It serves one request at a time, \
             and Qwen 3.x and Gemma 4 refuse prompts over 2,048 and 4,096 tokens with it. \
             To change that, run `hf2q {root}setup`, or pass --scheduler inflight-batched.",
            config.display()
        )
    })
}

/// The start line of `serve --kv-persist`, the same for every model family.
pub(crate) fn describe_kv_persist(directory: &Path, budget: ResolvedKvBudget) -> String {
    let limit = match budget.bytes {
        Some(bytes) if bytes >= 1 << 30 => {
            format!("up to {:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
        }
        Some(bytes) => format!("up to {:.1} MiB", bytes as f64 / (1u64 << 20) as f64),
        None => "no limit".to_owned(),
    };
    let hint = match budget.origin {
        Some(SettingOrigin::BuiltIn) => " (default; change it with --kv-persist-budget)",
        _ => "",
    };
    format!(
        "Saved conversations: {}, {limit}{hint}",
        directory.display()
    )
}

/// `bytes` is `None` only when the user wrote `0`, or when nothing is saved.
pub(crate) fn resolve_kv_persist_budget(
    cli_value: Option<&str>,
    defaults: Option<&ServeDefaultsV2>,
    directory: Option<&Path>,
) -> Result<ResolvedKvBudget, String> {
    let selected = cli_value
        .map(|value| (value, SettingOrigin::Cli))
        .or_else(|| {
            defaults
                .and_then(|defaults| defaults.kv_persist_budget.as_deref())
                .map(|value| (value, SettingOrigin::Config))
        });
    let Some((value, origin)) = selected else {
        return Ok(ResolvedKvBudget {
            bytes: directory.map(default_kv_persist_budget),
            origin: directory.map(|_| SettingOrigin::BuiltIn),
        });
    };
    let bytes = parse_byte_size(value).map_err(|error| {
        let setting = match origin {
            SettingOrigin::Cli => "--kv-persist-budget",
            SettingOrigin::Config => "serve.kv_persist_budget",
            SettingOrigin::Gguf => unreachable!("GGUF never supplies a persistent-KV budget"),
            SettingOrigin::BuiltIn => {
                unreachable!("the built-in layer never supplies a persistent-KV budget string")
            }
        };
        format!("{setting}: {error}")
    })?;
    Ok(ResolvedKvBudget {
        bytes: (bytes != 0).then_some(bytes),
        origin: Some(origin),
    })
}

/// Effective in-memory LCP resume budget and the layer that supplied it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedLcpResumeBudget {
    pub(crate) budget: LcpResumeBudget,
    pub(crate) origin: SettingOrigin,
}

impl ResolvedLcpResumeBudget {
    /// Label for the `[hf2q lcp] byte_budget=... (source=...)` startup line.
    pub(crate) const fn source_label(self) -> &'static str {
        match self.origin {
            SettingOrigin::Cli => "cli",
            SettingOrigin::Config => "config",
            SettingOrigin::Gguf | SettingOrigin::BuiltIn => "default",
        }
    }
}

/// Parse one LCP resume budget value. Zero is rejected: a zero-byte registry
/// would evict every snapshot on store.
pub(crate) fn parse_lcp_resume_budget(value: &str) -> Result<u64, String> {
    let bytes = parse_byte_size(value)?;
    if bytes == 0 {
        return Err("must be greater than zero".to_owned());
    }
    Ok(bytes)
}

/// Resolve the LCP resume registry budget: `--lcp-resume-budget` >
/// `[serve] lcp_resume_budget` > [`LcpResumeBudget::DEFAULT`]. A pure
/// function of operator input; host memory is never consulted.
pub(crate) fn resolve_lcp_resume_budget(
    cli_value: Option<&str>,
    defaults: Option<&ServeDefaultsV2>,
) -> Result<ResolvedLcpResumeBudget, String> {
    let selected = cli_value
        .map(|value| (value, SettingOrigin::Cli))
        .or_else(|| {
            defaults
                .and_then(|defaults| defaults.lcp_resume_budget.as_deref())
                .map(|value| (value, SettingOrigin::Config))
        });
    let Some((value, origin)) = selected else {
        return Ok(ResolvedLcpResumeBudget {
            budget: LcpResumeBudget::DEFAULT,
            origin: SettingOrigin::BuiltIn,
        });
    };
    let bytes = parse_lcp_resume_budget(value).map_err(|error| {
        let setting = match origin {
            SettingOrigin::Cli => "--lcp-resume-budget",
            SettingOrigin::Config => "serve.lcp_resume_budget",
            SettingOrigin::Gguf | SettingOrigin::BuiltIn => {
                unreachable!("only the CLI and config layers supply an LCP resume budget")
            }
        };
        format!("{setting}: {error}")
    })?;
    Ok(ResolvedLcpResumeBudget {
        budget: LcpResumeBudget::from_bytes(bytes),
        origin,
    })
}

/// #727: resolve the reclaimed-slot spill budget, CLI > `[serve]` config >
/// [`DEFAULT_SLOT_SPILL_BUDGET_BYTES`]. An explicit `0` disables spilling.
pub(crate) fn resolve_slot_spill_budget(
    cli_value: Option<&str>,
    defaults: Option<&ServeDefaultsV2>,
) -> Result<ResolvedSlotSpillBudget, String> {
    let selected = cli_value
        .map(|value| (value, SettingOrigin::Cli))
        .or_else(|| {
            defaults
                .and_then(|defaults| defaults.slot_spill_budget.as_deref())
                .map(|value| (value, SettingOrigin::Config))
        });
    let Some((value, origin)) = selected else {
        return Ok(ResolvedSlotSpillBudget {
            bytes: DEFAULT_SLOT_SPILL_BUDGET_BYTES,
            origin: SettingOrigin::BuiltIn,
        });
    };
    let bytes = parse_byte_size(value).map_err(|error| {
        let setting = match origin {
            SettingOrigin::Cli => "--slot-spill-budget",
            SettingOrigin::Config => "serve.slot_spill_budget",
            SettingOrigin::Gguf | SettingOrigin::BuiltIn => {
                unreachable!("only the CLI and config.toml supply a spill budget string")
            }
        };
        format!("{setting}: {error}")
    })?;
    Ok(ResolvedSlotSpillBudget { bytes, origin })
}

/// Reject a command-line disk budget that cannot affect the requested
/// invocation. A setup-level budget may remain dormant until a particular
/// serve/info invocation supplies `--kv-persist PATH`.
pub(crate) fn validate_kv_persist_plan(
    persist_path: Option<&Path>,
    budget: ResolvedKvBudget,
) -> Result<(), String> {
    if persist_path.is_some_and(|path| path.as_os_str().is_empty()) {
        return Err("--kv-persist PATH cannot be empty".to_owned());
    }
    if persist_path.is_none() && budget.origin == Some(SettingOrigin::Cli) {
        return Err(
            "--kv-persist-budget requires --kv-persist PATH so the disk ceiling has an active store"
                .to_owned(),
        );
    }
    Ok(())
}

/// Resolve the CLI behavior layer. Request-time precedence is
/// request field > these CLI values > [`family_serve_profile`] (ADR-062 D1);
/// the former `[serve]` behavior keys are retired (parse warns and ignores).
pub(crate) fn resolve_serve_behavior(
    cli: &cli::ServeBehaviorArgs,
) -> Result<ResolvedServeBehavior, String> {
    if let Some(repetition_penalty) = cli.default_repetition_penalty {
        if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
            return Err("--default-repetition-penalty must be a finite positive number".to_owned());
        }
    }
    // Preserve an explicit zero through the typed configuration. Qwen's
    // policy treats a zero base as disabled and, importantly, a zero tool
    // override as "do not derive a continuation budget from the base".
    // Collapsing zero to `None` here would lose that distinction.
    Ok(ResolvedServeBehavior {
        repetition_penalty: cli.default_repetition_penalty,
        // ADR-062 D1 reporting: every family profile states a repetition
        // penalty, so an absent flag always resolves to the built-in layer.
        repetition_penalty_origin: if cli.default_repetition_penalty.is_some() {
            SettingOrigin::Cli
        } else {
            SettingOrigin::BuiltIn
        },
        thinking_token_budget: cli.default_thinking_token_budget,
        thinking_token_budget_origin: cli
            .default_thinking_token_budget
            .map(|_| SettingOrigin::Cli),
        tool_thinking_token_budget: cli.default_tool_thinking_token_budget,
        tool_thinking_token_budget_origin: cli
            .default_tool_thinking_token_budget
            .map(|_| SettingOrigin::Cli),
    })
}

/// ADR-062 D1 — the effective per-family serving values with the origin of
/// each value, as reported by `hf2q info` and the measurement snapshot.
/// Precedence is CLI `--default-*` > [`family_serve_profile`]; the former
/// `[serve]` behavior keys are retired, so the only possible origins are
/// `Cli` and `BuiltIn`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct EffectiveServeBehavior {
    pub(crate) repetition_penalty: f32,
    pub(crate) repetition_penalty_origin: SettingOrigin,
    pub(crate) thinking_token_budget: Option<u32>,
    pub(crate) thinking_token_budget_origin: Option<SettingOrigin>,
    pub(crate) tool_thinking_token_budget: Option<u32>,
    pub(crate) tool_thinking_token_budget_origin: Option<SettingOrigin>,
}

/// Fold the startup CLI behavior layer over the loaded family's built-in
/// profile. An explicit CLI zero is preserved (it disables the budget
/// instead of deferring to the profile).
pub(crate) fn resolve_effective_serve_behavior(
    cli_layer: &ResolvedServeBehavior,
    family: Option<&str>,
) -> EffectiveServeBehavior {
    let profile = family_serve_profile(family);
    EffectiveServeBehavior {
        repetition_penalty: cli_layer
            .repetition_penalty
            .unwrap_or(profile.repetition_penalty),
        repetition_penalty_origin: cli_layer.repetition_penalty_origin,
        thinking_token_budget: cli_layer
            .thinking_token_budget
            .or(profile.thinking_token_budget),
        thinking_token_budget_origin: cli_layer
            .thinking_token_budget_origin
            .or(profile.thinking_token_budget.map(|_| SettingOrigin::BuiltIn)),
        tool_thinking_token_budget: cli_layer
            .tool_thinking_token_budget
            .or(profile.tool_thinking_token_budget),
        tool_thinking_token_budget_origin: cli_layer
            .tool_thinking_token_budget_origin
            .or(profile
                .tool_thinking_token_budget
                .map(|_| SettingOrigin::BuiltIn)),
    }
}

/// Parse a non-negative byte count with an optional SI or IEC suffix.
/// Bare integers remain byte-compatible with the former raw-byte flag.
pub(crate) fn parse_byte_size(raw: &str) -> Result<u64, String> {
    let value = raw.trim();
    if value.is_empty() {
        return Err("size cannot be empty".to_owned());
    }
    let split = value
        .find(|ch: char| !ch.is_ascii_digit())
        .unwrap_or(value.len());
    let (number, unit) = value.split_at(split);
    if number.is_empty() {
        return Err(byte_size_error(raw));
    }
    let amount = number.parse::<u64>().map_err(|_| byte_size_error(raw))?;
    let normalized = unit.trim().to_ascii_lowercase();
    let multiplier = match normalized.as_str() {
        "" | "b" => 1,
        "kb" => 1_000,
        "mb" => 1_000_000,
        "gb" => 1_000_000_000,
        "tb" => 1_000_000_000_000,
        "kib" => 1 << 10,
        "mib" => 1 << 20,
        "gib" => 1 << 30,
        "tib" => 1u64 << 40,
        _ => return Err(byte_size_error(raw)),
    };
    amount
        .checked_mul(multiplier)
        .ok_or_else(|| format!("size {raw:?} exceeds the u64 byte range"))
}

fn byte_size_error(raw: &str) -> String {
    format!("size {raw:?} is invalid; use a non-negative byte count or a unit such as `8GiB`")
}
