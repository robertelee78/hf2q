//! ADR-063 Q4-GEMMA-PREFILL-MOE (P1): route of the Gemma 4 prefill MoE
//! down projection (design `docs/research/adr063-q4-gemma-prefill-moe-design.md`
//! §4.1).
//!
//! The down call either flattens its rows to `seq_len·top_k` tokens with
//! `top_k = 1` (`Flat`, the previous route) or passes the `[seq_len, top_k,
//! K]` activations to the slotted expert entry point (`Slotted`). Both read
//! the same activation and weight bytes, write the same output offsets and
//! list each expert's rows in the same order, so they are bitwise equal
//! (Q1 Class A). Slotted launches `top_k`× fewer expert-matmul threadgroups.
//!
//! `HF2Q_GEMMA_PREFILL_MOE_DOWN=flat|slotted` exists only for the
//! same-binary A/B; it is removed at promotion (design §4.5, §7.4).

use std::ffi::OsStr;

use mlx_native::MM_ID_ROUTING_THRESHOLD;

use crate::inference::models::route_default::{is_kill_spelling, Resolved};

pub(crate) const PREFILL_MOE_DOWN_ENV: &str = "HF2Q_GEMMA_PREFILL_MOE_DOWN";

/// Shape of the Gemma prefill MoE down call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GemmaPrefillMoeDown {
    /// `n_tokens = seq_len·top_k`, `top_k = 1` (the previous route).
    Flat,
    /// `n_tokens = seq_len`, `top_k = top_k` on the slotted entry point.
    Slotted,
}

const PREFILL_MOE_DOWN_DEFAULT: GemmaPrefillMoeDown = GemmaPrefillMoeDown::Slotted;

impl GemmaPrefillMoeDown {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Flat => "flat",
            Self::Slotted => "slotted",
        }
    }
}

fn parse_switch(raw: Option<&str>) -> std::result::Result<GemmaPrefillMoeDown, String> {
    let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return Ok(PREFILL_MOE_DOWN_DEFAULT);
    };
    match raw.to_ascii_lowercase().as_str() {
        "flat" => Ok(GemmaPrefillMoeDown::Flat),
        "slotted" => Ok(GemmaPrefillMoeDown::Slotted),
        _ => Err(format!(
            "{PREFILL_MOE_DOWN_ENV} must be flat or slotted, got {raw:?}"
        )),
    }
}

fn switch_value(raw: Option<&str>) -> GemmaPrefillMoeDown {
    parse_switch(raw).unwrap_or_else(|error| {
        tracing::warn!(
            error,
            fallback = PREFILL_MOE_DOWN_DEFAULT.as_str(),
            "invalid Gemma prefill MoE down switch"
        );
        PREFILL_MOE_DOWN_DEFAULT
    })
}

/// `HF2Q_GEMMA_PREFILL_MOE_DOWN`, resolved once at model load.
pub(crate) fn prefill_moe_down_from_env() -> GemmaPrefillMoeDown {
    let raw = std::env::var(PREFILL_MOE_DOWN_ENV).ok();
    let down = switch_value(raw.as_deref());
    tracing::info!(route = down.as_str(), "Gemma prefill MoE down route");
    down
}

/// The value the runtime-controls surface publishes (the environment is
/// fixed for the process, so it equals the value every load resolved).
pub(crate) fn published_prefill_moe_down() -> &'static str {
    static VALUE: std::sync::LazyLock<GemmaPrefillMoeDown> = std::sync::LazyLock::new(|| {
        switch_value(std::env::var(PREFILL_MOE_DOWN_ENV).ok().as_deref())
    });
    VALUE.as_str()
}

/// Expert-ID matmul parameters of one down call:
/// `(n_tokens, top_k, slotted)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct DownCall {
    pub(crate) n_tokens: u32,
    pub(crate) top_k: u32,
    pub(crate) slotted: bool,
}

/// Route rule of the down call (DeepSeek-V4's paired-prefill rule,
/// `deepseek4::ffn_forward::use_paired_expert_prefill`):
/// slotted only when the switch asks for it, the stack is block-quantized or
/// scalar GGUF (not affine), the rows take `mm_id`
/// (`seq_len > MM_ID_ROUTING_THRESHOLD`, where the slotted contract accepts
/// them) and no `HF2Q_MM_ID_ROUTING_THRESHOLD` override moves that boundary.
/// Every other case keeps the flattened call, so the `mm_id`/`mv_id` choice
/// is today's in every case (design §3.1 R3).
pub(crate) fn down_call(
    switch: GemmaPrefillMoeDown,
    seq_len: usize,
    top_k: usize,
    affine: bool,
    threshold_override_present: bool,
) -> DownCall {
    let slotted = switch == GemmaPrefillMoeDown::Slotted
        && !affine
        && !threshold_override_present
        && seq_len > MM_ID_ROUTING_THRESHOLD as usize
        // The mm_id route (and its map0 instantiations) exists only for
        // these top_k; any other top_k keeps today's flattened call.
        && matches!(top_k, 1 | 6 | 8);
    if slotted {
        DownCall {
            n_tokens: seq_len as u32,
            top_k: top_k as u32,
            slotted: true,
        }
    } else {
        DownCall {
            n_tokens: (seq_len * top_k) as u32,
            top_k: 1,
            slotted: false,
        }
    }
}

/// `HF2Q_MM_ID_ROUTING_THRESHOLD` presence, the check DeepSeek-V4 makes.
pub(crate) fn mm_id_threshold_override_present() -> bool {
    std::env::var_os("HF2Q_MM_ID_ROUTING_THRESHOLD").is_some()
}

/// Expert entry point of one down call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DownEntry {
    /// `dispatch_expert_matmul_id_pooled` (flattened rows).
    Flat,
    /// `dispatch_expert_matmul_id_pooled_slotted`: builds its own schedule.
    Slotted,
    /// `dispatch_expert_matmul_id_pooled_slotted_reusing_schedule`: reuses
    /// the schedule the gate/up `map0` left in the scratch (design §4.3).
    SlottedReusingSchedule,
}

/// Entry point of a down call (design §4.3, P2b). The gate/up call built a
/// reusable schedule only when both expert stacks are block-quantized (a
/// scalar stack never writes the scratch) and the call is slotted (the same
/// `mm_id` rows, ids, `n_tokens` and `top_k` as gate/up). A session the
/// body rotated between gate/up and down (profiling pre-finishes, the
/// imatrix intercept) takes the self-scheduling slotted call, so a valid
/// run never meets a key mismatch; without rotation a reuse error is a bug
/// and propagates.
pub(crate) fn down_entry(
    call: DownCall,
    both_stacks_block_quantized: bool,
    session_rotated: bool,
) -> DownEntry {
    if !call.slotted {
        DownEntry::Flat
    } else if both_stacks_block_quantized && !session_rotated {
        DownEntry::SlottedReusingSchedule
    } else {
        DownEntry::Slotted
    }
}

/// The native expert-matmul tile schedule the process resolves
/// (`HF2Q_MM_ID_SCHEDULE`), for the runtime-controls surface.
pub(crate) fn published_mm_id_schedule() -> serde_json::Value {
    serde_json::to_value(mlx_native::ggml_routing_policy_from_environment().expert_mm_schedule)
        .unwrap_or(serde_json::Value::Null)
}

pub(crate) const Q5_0_TENSOR_MM_ENV: &str = "HF2Q_Q5_0_TENSOR_MM";

/// Gemma 4 resolution of `HF2Q_Q5_0_TENSOR_MM`. Unset (or empty) selects the
/// tensor pipeline for Q5_0 dense and expert matrix multiplications, the
/// configuration of the Gemma 4 release gate (ADR-063 Q4-GEMMA-ATTN,
/// campaign `q4-gemma-release-gate-max40-v3`). `1` selects it explicitly
/// (mlx-native's own spelling, which also turns it on for every other
/// family); `0`, `off`, `false` or `stock` is the kill switch. Any other
/// value is an error: a Gemma 4 load refuses it rather than guess.
fn resolve_q5_0_tensor_mm(raw: Option<&OsStr>) -> std::result::Result<Resolved<bool>, String> {
    let raw = raw
        .map(|raw| {
            raw.to_str()
                .ok_or_else(|| format!("{Q5_0_TENSOR_MM_ENV} is not valid UTF-8"))
        })
        .transpose()?;
    let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return Ok(Resolved::default_value(true));
    };
    match raw.to_ascii_lowercase().as_str() {
        "1" => Ok(Resolved::environment(true)),
        value if is_kill_spelling(value) => Ok(Resolved::environment(false)),
        _ => Err(format!(
            "{Q5_0_TENSOR_MM_ENV} must be 1 or 0/off/false/stock for a Gemma 4 model, got {raw:?}"
        )),
    }
}

fn q5_0_tensor_mm_from_env() -> std::result::Result<Resolved<bool>, String> {
    resolve_q5_0_tensor_mm(std::env::var_os(Q5_0_TENSOR_MM_ENV).as_deref())
}

/// `environment` with the Gemma 4 Q5_0 tensor-MM resolution applied; no other
/// field changes.
fn gemma4_policy_over(
    environment: mlx_native::GgmlRoutingPolicy,
    q5_0_tensor_mm: Resolved<bool>,
) -> mlx_native::GgmlRoutingPolicy {
    mlx_native::GgmlRoutingPolicy {
        q5_0_tensor_mm: q5_0_tensor_mm.value,
        ..environment
    }
}

/// The GGML routing policy a Gemma 4 model freezes into its kernel
/// registries: the process-environment policy with `q5_0_tensor_mm` resolved
/// for this family. mlx-native's own default stays off, so no other family's
/// registry sees the Gemma default. The native device probe still decides
/// whether a tensor pipeline exists; without one the simdgroup route serves,
/// as for every other tensor-routed type. An invalid switch value is an
/// error (the load refuses).
pub(crate) fn gemma4_routing_policy() -> anyhow::Result<mlx_native::GgmlRoutingPolicy> {
    Ok(gemma4_policy_over(
        mlx_native::ggml_routing_policy_from_environment(),
        q5_0_tensor_mm_from_env().map_err(anyhow::Error::msg)?,
    ))
}

/// Audit spelling of where the Q5_0 tensor-MM value frozen in a Gemma 4
/// model's `policy` came from: the family resolution (`default` or `env`),
/// or `caller` when the model was given a context that does not carry the
/// family policy (a harness that built its own).
pub(crate) fn q5_0_tensor_mm_audit_source(policy: &mlx_native::GgmlRoutingPolicy) -> &'static str {
    audit_source(policy.q5_0_tensor_mm, q5_0_tensor_mm_from_env().ok())
}

fn audit_source(frozen: bool, family: Option<Resolved<bool>>) -> &'static str {
    match family {
        Some(family) if frozen == family.value => family.source.as_str(),
        _ => "caller",
    }
}

/// The Q5_0 tensor-MM routing value the loaded engine's family resolves, for
/// the runtime-controls surface: the Gemma 4 policy for a Gemma 4 engine,
/// mlx-native's environment policy for every other family. (A process whose
/// switch value a Gemma 4 load refuses has no Gemma 4 engine.)
pub(crate) fn published_q5_0_tensor_mm(gemma4: bool) -> bool {
    let environment = mlx_native::ggml_routing_policy_from_environment();
    if gemma4 {
        gemma4_routing_policy().map_or(environment.q5_0_tensor_mm, |policy| policy.q5_0_tensor_mm)
    } else {
        environment.q5_0_tensor_mm
    }
}

/// Logs the native routing switches a Gemma model froze, once per process at
/// the first Gemma model load: `Gemma4 native routing:
/// q5_0_tensor_mm=<true|false> mm_id_schedule=<grid|compact>` (the
/// `HF2Q_MM_ID_SCHEDULE` spellings). The environment is fixed for the
/// process, so later loads resolve the same values. Campaign checkers match
/// this line; keep its text stable.
pub(crate) fn log_native_routing(policy: &mlx_native::GgmlRoutingPolicy) {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        let mm_id_schedule = match policy.expert_mm_schedule {
            mlx_native::ExpertMmSchedule::UniformGrid => "grid",
            mlx_native::ExpertMmSchedule::CompactTiles => "compact",
        };
        tracing::info!(
            "Gemma4 native routing: q5_0_tensor_mm={} mm_id_schedule={mm_id_schedule}",
            policy.q5_0_tensor_mm
        );
    });
}
