//! Server policy, isolation state, and telemetry for exact Qwen speculation.
//!
//! SlotAware request state, proposer cost gates, and KV transactions live in
//! `engine_qwen35`; this module owns admission policy and process telemetry.
//! Sampled requests still fail closed to ordinary target decode because the
//! server path has not qualified rejection sampling for every API constraint.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Server policy selected with `HF2Q_QWEN_SPECULATION`.
///
/// An explicit `off`/`auto` always wins. When the variable is unset the
/// default depends on the worker ([`default_server_policy`]): `off` on a
/// SlotAware worker that selected joint decode and has at least
/// [`UNSET_OFF_MIN_SLOTS`] slots (dense and MoE), `auto` everywhere else
/// (ADR-044, updated 2026-08-21: every admission path fails closed, so the
/// worst case is ordinary decode plus telemetry).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenSpeculationPolicy {
    Off,
    Auto,
}

/// Narrowest SlotAware width at which an unset policy resolves to `off` for
/// joint-decode workers. Dense (Qwen3.8): ADR-063 D1 (#364) measured `auto`
/// vs `off` own-output makespan 1.020 at four slots (95% CI 1.0095-1.0308,
/// 8 ABBA pairs; `adr063-preflight-20261023/d1-speculation-ext-v2`). MoE
/// (Qwen3.6): operator ruling 2026-11-06 for repeatable four-agent serving,
/// supported by #719 (joint vs serial makespan 0.800 with speculation at its
/// default in both arms, i.e. per-slot serial K3 at N4 cost about 25% against
/// mostly-joint M1 rows). D1's Qwen3.6 result is Inconclusive and was
/// measured with joint decode off, so it is not the evidence for MoE.
pub const UNSET_OFF_MIN_SLOTS: usize = 4;

/// Unset default for a worker serving `max_slots` slots: `off` for a worker
/// whose joint decode is selected at [`UNSET_OFF_MIN_SLOTS`] or more slots,
/// `auto` otherwise (SerialFifo, narrower workers, workers whose joint
/// decode is off or unavailable).
pub fn default_server_policy(max_slots: usize, joint_decode: bool) -> QwenSpeculationPolicy {
    if joint_decode && max_slots >= UNSET_OFF_MIN_SLOTS {
        QwenSpeculationPolicy::Off
    } else {
        QwenSpeculationPolicy::Auto
    }
}

const JOINT_WIDE_DEFAULT_OFF_REASON: &str = "unset: joint-decode workers with max_slots >= 4 \
     default off (dense: ADR-063 D1 makespan 1.020; MoE: repeatable four-agent serving, #719); \
     set HF2Q_QWEN_SPECULATION=auto to opt in";
const DEFAULT_AUTO_REASON: &str = "unset: auto default (ADR-044); joint-decode workers with \
     max_slots >= 4 default off";
const EXPLICIT_REASON: &str = "explicit HF2Q_QWEN_SPECULATION";

/// How a speculating SlotAware lane is routed and gated, selected with
/// `HF2Q_QWEN_SPECULATION_ROUTE`.
///
/// - `Repeatable` (default): each tick's route is decided from the lane's
///   own state only. A lane whose tick speculates never joins a joint step,
///   and the proposer cost gates read a fixed cost model
///   ([`MTP_ROUND_COST_UNITS`], [`HISTORY_ROUND_COST_UNITS`]) instead of
///   wall time, so identical requests take identical routes in every run.
/// - `Adaptive`: the phase-1 behaviour. A speculation-capable lane joins any
///   joint group as an M1 row, and the gates compare measured wall time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenSpeculationRoute {
    Repeatable,
    Adaptive,
}

impl QwenSpeculationRoute {
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim).filter(|value| !value.is_empty()) {
            None => Ok(Self::Repeatable),
            Some(value) if value.eq_ignore_ascii_case("repeatable") => Ok(Self::Repeatable),
            Some(value) if value.eq_ignore_ascii_case("adaptive") => Ok(Self::Adaptive),
            Some(value) => Err(format!(
                "HF2Q_QWEN_SPECULATION_ROUTE must be repeatable or adaptive (got {value:?})"
            )),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Repeatable => "repeatable",
            Self::Adaptive => "adaptive",
        }
    }

    fn from_environment() -> Self {
        Self::parse(std::env::var("HF2Q_QWEN_SPECULATION_ROUTE").ok().as_deref()).unwrap_or_else(
            |message| {
                tracing::warn!(%message, fallback = "repeatable", "invalid Qwen speculation route");
                Self::Repeatable
            },
        )
    }
}

/// Modelled cost of one MTP K3 round (draft + four-row verify + catch-up +
/// commit) in ordinary target decisions. From the cost controllers' own
/// counters in the ADR-063 D2 H1 receipts (Qwen3.8 27B, binary 38485a23;
/// `adr063-preflight-20261023/d2-v1/extra-runs/{A/01,A/10,N/01,N/14}-*-H1-*
/// .metrics/last.prom`): 102 rounds, 8.077 s of round time = 79.2 ms per
/// round; 21.355 s of equivalent ordinary time over about 339 decisions
/// (accepted + rounds) = 63.0 ms per ordinary decision; 79.2 / 63.0 = 1.26.
/// No Qwen3.6 receipt carries these counters; Qwen3.6 uses the same value.
pub const MTP_ROUND_COST_UNITS: f64 = 1.26;

/// Modelled cost of one history-lookup verify round, one constant for every
/// row count (aggregate counters cannot split it by rows). Same receipts:
/// 17 rounds, 1.640 s = 96.5 ms per round; 3.171 s over about 49 decisions
/// = 64.7 ms per ordinary decision; 96.5 / 64.7 = 1.49.
///
/// Caveat for both constants: those runs were four-slot `adaptive` with joint
/// decode, so the ordinary-decision time comes from joint rows (prepare to
/// the lane's own finish). Speculation now runs by default only at one to
/// three slots, where a serial ordinary decision is cheaper. ADR-044's
/// one-slot profile suggests about 2.1 for MTP (68–75 ms per round against
/// about 34 ms per token) [INFERENCE], so these constants may undercharge a
/// round there. This is a speed effect only; the route stays request-local.
pub const HISTORY_ROUND_COST_UNITS: f64 = 1.49;

/// Development-only overrides of the modelled round costs, used by the
/// repeatability gate to force a cost-disabled proposer. Invalid or
/// non-positive values warn and keep the default.
fn modelled_round_cost(env: &str, default: f64) -> f64 {
    match std::env::var(env) {
        Ok(raw) => match raw.trim().parse::<f64>() {
            Ok(value) if value.is_finite() && value > 0.0 => value,
            _ => {
                tracing::warn!(variable = env, value = %raw, fallback = default, "invalid Qwen speculation cost override");
                default
            }
        },
        Err(_) => default,
    }
}

impl QwenSpeculationPolicy {
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim).filter(|value| !value.is_empty()) {
            None | Some("off") | Some("0") => Ok(Self::Off),
            Some("auto") | Some("1") => Ok(Self::Auto),
            Some(value) => Err(format!(
                "HF2Q_QWEN_SPECULATION must be off or auto (got {value:?})"
            )),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
        }
    }

    /// The operator's explicit choice: `None` when the variable is absent;
    /// a present value is parsed strictly and an invalid value warns and
    /// fails closed to an explicit `off` (it never inherits the default).
    /// Kept pure (the caller passes the env read) so it is unit-testable
    /// without mutating process state.
    pub fn requested(value: Option<&str>) -> Option<Self> {
        let value = value?;
        Some(Self::parse(Some(value)).unwrap_or_else(|message| {
            tracing::warn!(%message, "disabling Qwen speculation");
            Self::Off
        }))
    }

    pub fn requested_from_environment() -> Option<Self> {
        Self::requested(std::env::var("HF2Q_QWEN_SPECULATION").ok().as_deref())
    }

    /// Server-side resolution for the qwen35 engine: an explicit request
    /// wins; an unset one takes [`default_server_policy`] for a worker of
    /// `max_slots` slots, with or without joint decode selected. Pure.
    pub fn resolve_server_policy(
        requested: Option<Self>,
        max_slots: usize,
        joint_decode: bool,
    ) -> Self {
        requested.unwrap_or_else(|| default_server_policy(max_slots, joint_decode))
    }

    fn resolution_reason(
        requested: Option<Self>,
        max_slots: usize,
        joint_decode: bool,
    ) -> &'static str {
        match (requested, default_server_policy(max_slots, joint_decode)) {
            (Some(_), _) => EXPLICIT_REASON,
            (None, Self::Off) => JOINT_WIDE_DEFAULT_OFF_REASON,
            (None, Self::Auto) => DEFAULT_AUTO_REASON,
        }
    }
}

/// Why a Qwen request used ordinary target decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenSpeculationDecision {
    Disabled,
    UnsupportedSemantics,
    PromptCacheHit,
    Unprofitable,
    RuntimeUnavailable,
    Eligible,
}

impl QwenSpeculationDecision {
    pub const fn metric_reason(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::UnsupportedSemantics => "unsupported_semantics",
            Self::PromptCacheHit => "prompt_cache_hit",
            Self::Unprofitable => "unprofitable",
            Self::RuntimeUnavailable => "runtime_unavailable",
            Self::Eligible => "eligible",
        }
    }
}

/// Classify a request without retaining conversation-local state. SlotAware
/// scheduling uses this at admission; the per-slot decoder owns all
/// request-local proposer and KV state and never shares a serial controller.
pub fn classify_request(
    policy: QwenSpeculationPolicy,
    exact_semantics: bool,
    prompt_cache_hit: bool,
) -> QwenSpeculationDecision {
    if policy == QwenSpeculationPolicy::Off {
        QwenSpeculationDecision::Disabled
    } else if !exact_semantics {
        QwenSpeculationDecision::UnsupportedSemantics
    } else if prompt_cache_hit {
        QwenSpeculationDecision::PromptCacheHit
    } else {
        QwenSpeculationDecision::Eligible
    }
}

/// SlotAware admission decision: [`classify_request`] plus the bound-graft
/// fallback (ADR-059). The MTP cache is a separate slot arena that never
/// receives the graft, so its drafts and any retained speculative boundary
/// describe the ungrafted context. Speculation is an optimization, never a
/// semantic path: an otherwise eligible grafted request is served by ordinary
/// grafted decode and reported as `RuntimeUnavailable`.
pub fn classify_slot_request(
    policy: QwenSpeculationPolicy,
    exact_semantics: bool,
    prompt_cache_hit: bool,
    graft_bound: bool,
) -> QwenSpeculationDecision {
    match classify_request(policy, exact_semantics, prompt_cache_hit) {
        QwenSpeculationDecision::Eligible if graft_bound => {
            QwenSpeculationDecision::RuntimeUnavailable
        }
        decision => decision,
    }
}

/// Whether a bounded SlotAware prefill chunk also runs the MTP prompt
/// catch-up that seeds K3 drafting. It needs `auto`, exact request semantics,
/// a text-only chunk, MTP weights with an MTP cache arena, and no bound KV
/// graft (same reason as [`classify_slot_request`]).
pub fn prefill_mtp_catchup_allowed(
    policy: QwenSpeculationPolicy,
    exact_semantics: bool,
    text_only: bool,
    mtp_runtime: bool,
    graft_bound: bool,
) -> bool {
    policy == QwenSpeculationPolicy::Auto
        && exact_semantics
        && text_only
        && mtp_runtime
        && !graft_bound
}

/// Fixed round costs the repeatable route's proposer gates read, in ordinary
/// target decisions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QwenSpeculationCostModel {
    pub mtp_round: f64,
    pub history_round: f64,
}

/// One-worker controller. It holds no KV tensors and only carries the
/// current conversation identity plus the previous speculative result.
#[derive(Debug, Clone)]
pub struct QwenSpeculationController {
    /// Operator choice (`None` = `HF2Q_QWEN_SPECULATION` unset).
    requested: Option<QwenSpeculationPolicy>,
    /// Policy every admission/prefill/decode consumer reads.
    policy: QwenSpeculationPolicy,
    /// Routing and cost-gate mode for speculating lanes.
    route: QwenSpeculationRoute,
    /// Round costs of the repeatable gates.
    cost_model: QwenSpeculationCostModel,
    /// Joint MTP verify (`HF2Q_QWEN_JOINT_MTP`): speculating lanes verify
    /// their MTP drafts as windows of the joint step, and no request runs a
    /// serial K3 round or history lookup.
    joint_mtp: bool,
    conversation_prompt: Option<Vec<u32>>,
}

impl QwenSpeculationController {
    /// Controller with an explicit policy and the default (repeatable)
    /// route; worker resolution keeps both.
    pub fn new(policy: QwenSpeculationPolicy) -> Self {
        Self {
            requested: Some(policy),
            policy,
            route: QwenSpeculationRoute::Repeatable,
            cost_model: QwenSpeculationCostModel {
                mtp_round: MTP_ROUND_COST_UNITS,
                history_round: HISTORY_ROUND_COST_UNITS,
            },
            joint_mtp: false,
            conversation_prompt: None,
        }
    }

    /// Reads `HF2Q_QWEN_SPECULATION`, `HF2Q_QWEN_SPECULATION_ROUTE` and the
    /// development-only cost overrides once at engine load. Until a SlotAware
    /// worker calls [`Self::resolve_for_worker`], the policy is the one-slot
    /// (SerialFifo) resolution, which is `auto` when unset.
    pub fn from_environment() -> Self {
        let requested = QwenSpeculationPolicy::requested_from_environment();
        Self {
            requested,
            policy: requested.unwrap_or(QwenSpeculationPolicy::Auto),
            route: QwenSpeculationRoute::from_environment(),
            cost_model: QwenSpeculationCostModel {
                mtp_round: modelled_round_cost("HF2Q_QWEN_SPEC_COST_MTP", MTP_ROUND_COST_UNITS),
                history_round: modelled_round_cost(
                    "HF2Q_QWEN_SPEC_COST_HISTORY",
                    HISTORY_ROUND_COST_UNITS,
                ),
            },
            joint_mtp: false,
            conversation_prompt: None,
        }
    }

    /// Resolve the unset default for a SlotAware worker of `max_slots`
    /// slots once at worker start and log the decision. `joint_decode` is
    /// whether the worker selected Qwen joint decode; `moe` is logged only.
    pub fn resolve_for_worker(&mut self, max_slots: usize, moe: bool, joint_decode: bool) {
        let requested = self.requested;
        self.policy =
            QwenSpeculationPolicy::resolve_server_policy(requested, max_slots, joint_decode);
        let reason = QwenSpeculationPolicy::resolution_reason(requested, max_slots, joint_decode);
        tracing::info!(
            target: "hf2q::serve::api::engine_qwen35::progress",
            requested = requested.map_or("unset", QwenSpeculationPolicy::label),
            policy = self.policy.label(),
            route = self.route.label(),
            mtp_round_cost = self.cost_model.mtp_round,
            history_round_cost = self.cost_model.history_round,
            max_slots,
            moe,
            joint_decode,
            reason,
            "Qwen speculation worker policy"
        );
    }

    /// Select the joint MTP verify route for a joint-decode worker after
    /// [`Self::resolve_for_worker`]. An unset policy resolves to `auto` (the
    /// route needs MTP prompt catch-up and per-request MTP state); an
    /// explicit `off` keeps speculation and the route off. Returns whether
    /// the route is active.
    pub fn select_joint_mtp(&mut self, requested: bool) -> bool {
        if requested && self.requested.is_none() {
            self.policy = QwenSpeculationPolicy::Auto;
        }
        self.joint_mtp = requested && self.policy == QwenSpeculationPolicy::Auto;
        tracing::info!(
            target: "hf2q::serve::api::engine_qwen35::progress",
            requested,
            policy = self.policy.label(),
            joint_mtp = self.joint_mtp,
            "Qwen joint MTP verify route"
        );
        self.joint_mtp
    }

    /// Whether the joint MTP verify route is active.
    pub fn joint_mtp(&self) -> bool {
        self.joint_mtp
    }

    pub fn policy(&self) -> QwenSpeculationPolicy {
        self.policy
    }

    pub fn route(&self) -> QwenSpeculationRoute {
        self.route
    }

    /// The fixed round costs when the route is repeatable; `None` keeps the
    /// measured (wall-time) gates of the adaptive route.
    pub fn cost_model(&self) -> Option<QwenSpeculationCostModel> {
        (self.route == QwenSpeculationRoute::Repeatable).then_some(self.cost_model)
    }

    /// Decide the transaction path. A non-extension resets the state before
    /// inspection, which prevents one chat's negative acceptance outcome from
    /// disabling (or enabling) another chat.
    pub fn decide(
        &mut self,
        prompt: &[u32],
        greedy_exact: bool,
        _has_mtp: bool,
        prompt_cache_hit: bool,
    ) -> QwenSpeculationDecision {
        let same_conversation = self
            .conversation_prompt
            .as_ref()
            .is_some_and(|prior| prompt.starts_with(prior));
        if !same_conversation {
            self.conversation_prompt = None;
            TELEMETRY
                .conversation_resets
                .fetch_add(1, Ordering::Relaxed);
        }
        self.conversation_prompt = Some(prompt.to_vec());

        classify_request(self.policy, greedy_exact, prompt_cache_hit)
    }
}

/// Process telemetry, emitted by the server `/metrics` endpoint and tracing.
#[derive(Debug, Default)]
pub struct QwenSpeculationTelemetry {
    pub drafted_tokens: AtomicU64,
    pub accepted_tokens: AtomicU64,
    pub rejected_tokens: AtomicU64,
    pub target_forwards: AtomicU64,
    pub cached_token_reuse: AtomicU64,
    pub fallback_requests: AtomicU64,
    pub fallback_disabled: AtomicU64,
    pub fallback_unsupported_semantics: AtomicU64,
    // Retained as a zero-valued compatibility metric while `auto` can use
    // history lookup without MTP weights.
    pub fallback_no_mtp_weights: AtomicU64,
    pub fallback_prompt_cache_hit: AtomicU64,
    pub fallback_unprofitable: AtomicU64,
    pub fallback_slot_aware_unavailable: AtomicU64,
    pub fallback_runtime_unavailable: AtomicU64,
    pub conversation_resets: AtomicU64,
    pub history_lookup_proposals: AtomicU64,
    pub mtp_proposals: AtomicU64,
    pub history_lookup_no_match: AtomicU64,
    pub history_lookup_drafted_tokens: AtomicU64,
    pub history_lookup_accepted_tokens: AtomicU64,
    pub history_lookup_rejected_tokens: AtomicU64,
    pub history_lookup_target_forwards: AtomicU64,
    pub mtp_drafted_tokens: AtomicU64,
    pub mtp_accepted_tokens: AtomicU64,
    pub mtp_rejected_tokens: AtomicU64,
    pub mtp_target_forwards: AtomicU64,
    pub history_lookup_cost_disabled: AtomicU64,
    pub mtp_cost_disabled: AtomicU64,
    pub history_lookup_round_nanos: AtomicU64,
    pub mtp_round_nanos: AtomicU64,
    pub history_lookup_equivalent_ordinary_nanos: AtomicU64,
    pub mtp_equivalent_ordinary_nanos: AtomicU64,
}

pub static TELEMETRY: QwenSpeculationTelemetry = QwenSpeculationTelemetry {
    drafted_tokens: AtomicU64::new(0),
    accepted_tokens: AtomicU64::new(0),
    rejected_tokens: AtomicU64::new(0),
    target_forwards: AtomicU64::new(0),
    cached_token_reuse: AtomicU64::new(0),
    fallback_requests: AtomicU64::new(0),
    fallback_disabled: AtomicU64::new(0),
    fallback_unsupported_semantics: AtomicU64::new(0),
    fallback_no_mtp_weights: AtomicU64::new(0),
    fallback_prompt_cache_hit: AtomicU64::new(0),
    fallback_unprofitable: AtomicU64::new(0),
    fallback_slot_aware_unavailable: AtomicU64::new(0),
    fallback_runtime_unavailable: AtomicU64::new(0),
    conversation_resets: AtomicU64::new(0),
    history_lookup_proposals: AtomicU64::new(0),
    mtp_proposals: AtomicU64::new(0),
    history_lookup_no_match: AtomicU64::new(0),
    history_lookup_drafted_tokens: AtomicU64::new(0),
    history_lookup_accepted_tokens: AtomicU64::new(0),
    history_lookup_rejected_tokens: AtomicU64::new(0),
    history_lookup_target_forwards: AtomicU64::new(0),
    mtp_drafted_tokens: AtomicU64::new(0),
    mtp_accepted_tokens: AtomicU64::new(0),
    mtp_rejected_tokens: AtomicU64::new(0),
    mtp_target_forwards: AtomicU64::new(0),
    history_lookup_cost_disabled: AtomicU64::new(0),
    mtp_cost_disabled: AtomicU64::new(0),
    history_lookup_round_nanos: AtomicU64::new(0),
    mtp_round_nanos: AtomicU64::new(0),
    history_lookup_equivalent_ordinary_nanos: AtomicU64::new(0),
    mtp_equivalent_ordinary_nanos: AtomicU64::new(0),
};

pub fn record_fallback(decision: QwenSpeculationDecision) {
    TELEMETRY.fallback_requests.fetch_add(1, Ordering::Relaxed);
    let counter = match decision {
        QwenSpeculationDecision::Disabled => &TELEMETRY.fallback_disabled,
        QwenSpeculationDecision::UnsupportedSemantics => &TELEMETRY.fallback_unsupported_semantics,
        QwenSpeculationDecision::PromptCacheHit => &TELEMETRY.fallback_prompt_cache_hit,
        QwenSpeculationDecision::Unprofitable => &TELEMETRY.fallback_unprofitable,
        QwenSpeculationDecision::RuntimeUnavailable => &TELEMETRY.fallback_runtime_unavailable,
        QwenSpeculationDecision::Eligible => return,
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenSpeculationProposer {
    HistoryLookup,
    Mtp,
}

pub fn record_history_lookup_no_match() {
    TELEMETRY
        .history_lookup_no_match
        .fetch_add(1, Ordering::Relaxed);
}

pub fn record_outcome(
    drafted: usize,
    accepted: usize,
    rejected: usize,
    target_forwards: usize,
    cached_tokens: usize,
) {
    TELEMETRY
        .drafted_tokens
        .fetch_add(drafted as u64, Ordering::Relaxed);
    TELEMETRY
        .accepted_tokens
        .fetch_add(accepted as u64, Ordering::Relaxed);
    TELEMETRY
        .rejected_tokens
        .fetch_add(rejected as u64, Ordering::Relaxed);
    TELEMETRY
        .target_forwards
        .fetch_add(target_forwards as u64, Ordering::Relaxed);
    TELEMETRY
        .cached_token_reuse
        .fetch_add(cached_tokens as u64, Ordering::Relaxed);
}

pub fn record_proposer_outcome(
    proposer: QwenSpeculationProposer,
    drafted: usize,
    accepted: usize,
    rejected: usize,
    target_forwards: usize,
    cached_tokens: usize,
) {
    match proposer {
        QwenSpeculationProposer::HistoryLookup => {
            TELEMETRY
                .history_lookup_proposals
                .fetch_add(1, Ordering::Relaxed);
            TELEMETRY
                .history_lookup_drafted_tokens
                .fetch_add(drafted as u64, Ordering::Relaxed);
            TELEMETRY
                .history_lookup_accepted_tokens
                .fetch_add(accepted as u64, Ordering::Relaxed);
            TELEMETRY
                .history_lookup_rejected_tokens
                .fetch_add(rejected as u64, Ordering::Relaxed);
            TELEMETRY
                .history_lookup_target_forwards
                .fetch_add(target_forwards as u64, Ordering::Relaxed);
        }
        QwenSpeculationProposer::Mtp => {
            TELEMETRY.mtp_proposals.fetch_add(1, Ordering::Relaxed);
            TELEMETRY
                .mtp_drafted_tokens
                .fetch_add(drafted as u64, Ordering::Relaxed);
            TELEMETRY
                .mtp_accepted_tokens
                .fetch_add(accepted as u64, Ordering::Relaxed);
            TELEMETRY
                .mtp_rejected_tokens
                .fetch_add(rejected as u64, Ordering::Relaxed);
            TELEMETRY
                .mtp_target_forwards
                .fetch_add(target_forwards as u64, Ordering::Relaxed);
        }
    };
    record_outcome(drafted, accepted, rejected, target_forwards, cached_tokens);
}

pub fn record_cost_disabled(proposer: QwenSpeculationProposer) {
    let counter = match proposer {
        QwenSpeculationProposer::HistoryLookup => &TELEMETRY.history_lookup_cost_disabled,
        QwenSpeculationProposer::Mtp => &TELEMETRY.mtp_cost_disabled,
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

pub fn record_proposer_timing(
    proposer: QwenSpeculationProposer,
    elapsed: Duration,
    equivalent_ordinary: Duration,
) {
    let elapsed = elapsed.as_nanos().min(u128::from(u64::MAX)) as u64;
    let equivalent = equivalent_ordinary.as_nanos().min(u128::from(u64::MAX)) as u64;
    let (round, baseline) = match proposer {
        QwenSpeculationProposer::HistoryLookup => (
            &TELEMETRY.history_lookup_round_nanos,
            &TELEMETRY.history_lookup_equivalent_ordinary_nanos,
        ),
        QwenSpeculationProposer::Mtp => (
            &TELEMETRY.mtp_round_nanos,
            &TELEMETRY.mtp_equivalent_ordinary_nanos,
        ),
    };
    round.fetch_add(elapsed, Ordering::Relaxed);
    baseline.fetch_add(equivalent, Ordering::Relaxed);
}
