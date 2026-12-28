//! Cold-admission policy, before any slot reset or GPU submission.
//!
//! * [`plan`]: the iter-G(a) no-boundary cold batch. Since ADR-063
//!   Q4-GEMMA-COLD (decision D2) its lanes run the per-sequence cold
//!   attention, so a lane must exceed 32 rows ([`MIN_LANE_ROWS`]): a 32-row
//!   lane's MoE runs `mv_id` alone but `mm_id` in the joint stream. Graft-bound
//!   workers keep per-slot cold admission until a graft bitwise gate exists.
//! * [`stable_plan`]: the cold stable cohort rule (design §3.1), the turn-0
//!   shape of the four-agent task: every lane cold, with an exact
//!   pre-generation boundary of at least 33 rows.
//! * [`worker_enabled`]: the `HF2Q_GEMMA_JOINT_COLD_PREFILL` kill switch and
//!   the worker substrate, resolved once per SlotAware worker.
use super::*;

pub(super) const JOINT_COLD_PREFILL_ENV: &str = "HF2Q_GEMMA_JOINT_COLD_PREFILL";
/// On by default (operator decision D3): the official-artifact bitwise gates
/// are the contract, and the root runs them before merge.
const JOINT_COLD_PREFILL_DEFAULT: bool = true;
/// Smallest cold multi-sequence lane whose row-wise kernels route exactly as
/// its single-slot prefill (`gemma_warm_batch::MIN_SUFFIX_TOKENS`).
pub(super) const MIN_LANE_ROWS: usize = gemma_warm_batch::MIN_SUFFIX_TOKENS;

#[derive(Debug, Eq, PartialEq)]
pub(super) struct Plan {
    pub(super) has_tiny_prefill: bool,
    transaction_too_large: bool,
    has_reusable_prefix: bool,
    graft_bound: bool,
}
impl Plan {
    pub(super) fn requires_slot_admission(&self) -> bool {
        self.has_tiny_prefill
            || self.transaction_too_large
            || self.has_reusable_prefix
            || self.graft_bound
    }
}

/// The caller supplies the actual request-aware retained-slot preference.
/// No generation cue (S == P) is not proof that a request has no reusable KV.
/// Every lane falls back in its original order if any lane needs slot reuse.
pub(super) fn plan(candidates: impl IntoIterator<Item = (usize, usize)>, graft_len: usize) -> Plan {
    let mut total_rows = Some(0usize);
    let mut result = Plan {
        has_tiny_prefill: false,
        transaction_too_large: false,
        has_reusable_prefix: false,
        graft_bound: graft_len > 0,
    };
    for (rows, cached) in candidates {
        total_rows = total_rows.and_then(|total| total.checked_add(rows));
        result.has_tiny_prefill |= rows < MIN_LANE_ROWS;
        result.has_reusable_prefix |= cached > 0;
    }
    result.transaction_too_large =
        total_rows.is_none_or(|rows| rows > GEMMA4_SLOT_PREFILL_CHUNK_TOKENS as usize);
    result
}

fn parse_switch(raw: Option<&str>) -> std::result::Result<bool, String> {
    let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return Ok(JOINT_COLD_PREFILL_DEFAULT);
    };
    match raw.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" => Ok(true),
        "0" | "off" | "false" => Ok(false),
        _ => Err(format!(
            "{JOINT_COLD_PREFILL_ENV} must be 1/on/true or 0/off/false, got {raw:?}"
        )),
    }
}

/// The worker setting that keeps the cohort off, if any. Each one either
/// changes the per-slot reference route the cohort reproduces or bypasses
/// the route the cohort runs.
fn unavailable_reason(
    cross_slot_admit: bool,
    hybrid_kv: bool,
    env: impl Fn(&str) -> Option<String>,
) -> Option<&'static str> {
    let is = |name: &str, values: &[&str]| {
        env(name).is_some_and(|value| values.contains(&value.trim().to_ascii_lowercase().as_str()))
    };
    if !cross_slot_admit {
        Some("cross-slot admission is off")
    } else if !hybrid_kv {
        Some("the hybrid KV regime is off")
    } else if is("HF2Q_BATCHED_BODY", &["0"]) {
        Some("HF2Q_BATCHED_BODY=0 removes the batched decode body of the cue replay")
    } else if let Some(reason) = gemma_warm_batch::per_slot_route_override(&env) {
        Some(reason)
    } else if is("HF2Q_DFLASH_XLEN_SDPA", &["1"]) {
        Some("HF2Q_DFLASH_XLEN_SDPA=1 is not supported by multi-sequence prefill")
    } else if is("HF2Q_FA_F16", &["0", "false", "off"]) {
        Some("HF2Q_FA_F16=0 is a diagnostic attention override")
    } else if env("HF2Q_NO_FA").is_some() {
        Some("HF2Q_NO_FA is a diagnostic attention override")
    } else if env("HF2Q_GLOBAL_FA").is_some() {
        Some("HF2Q_GLOBAL_FA is a diagnostic attention override")
    } else {
        None
    }
}

#[derive(Debug, Eq, PartialEq)]
pub(super) struct WorkerDecision {
    pub(super) requested: bool,
    pub(super) active: bool,
    pub(super) unavailable: Option<&'static str>,
    pub(super) invalid: Option<String>,
}

pub(super) fn worker_decision(
    switch: Option<&str>,
    cross_slot_admit: bool,
    hybrid_kv: bool,
    env: impl Fn(&str) -> Option<String>,
) -> WorkerDecision {
    let (requested, invalid) = match parse_switch(switch) {
        Ok(requested) => (requested, None),
        Err(error) => (JOINT_COLD_PREFILL_DEFAULT, Some(error)),
    };
    let unavailable = unavailable_reason(cross_slot_admit, hybrid_kv, env);
    WorkerDecision {
        requested,
        active: requested && unavailable.is_none(),
        unavailable,
        invalid,
    }
}

/// Resolve the switch once when the Gemma SlotAware worker starts.
pub(super) fn worker_enabled(cross_slot_admit: bool) -> bool {
    let raw = std::env::var(JOINT_COLD_PREFILL_ENV).ok();
    let decision = worker_decision(
        raw.as_deref(),
        cross_slot_admit,
        crate::debug::INVESTIGATION_ENV.hybrid_kv,
        |name| std::env::var(name).ok(),
    );
    if let Some(error) = decision.invalid.as_deref() {
        tracing::warn!(
            error,
            fallback = JOINT_COLD_PREFILL_DEFAULT,
            "invalid Gemma joint cold prefill switch"
        );
    }
    tracing::info!(
        requested = decision.requested,
        active = decision.active,
        unavailable = decision.unavailable,
        "Gemma joint cold prefill worker decision"
    );
    decision.active
}

/// How one lane processes its generation cue `prompt[S..P]` (design §3.2
/// step 5).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CueRoute {
    /// Fewer than 32 rows: replayed through the batched decode body, one
    /// step per position, as the per-slot resume replays it through
    /// `forward_decode_slot_aware`.
    Replay,
    /// Every lane has at least 33 cue rows: one joint
    /// `forward_prefill_batched_multi_seq_live` (the single-slot warm route).
    JointLive,
    /// A 32-row cue, or a long cue beside a short one: the per-slot resume
    /// inside the same transaction (exact by identity).
    PerSlot,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct StableLane {
    pub(super) boundary: usize,
    pub(super) prompt_len: usize,
    pub(super) cue: CueRoute,
}

impl StableLane {
    pub(super) fn cue_rows(&self) -> usize {
        self.prompt_len - self.boundary
    }
}

/// A cold stable cohort, lanes in FIFO order.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct StablePlan {
    pub(super) lanes: Vec<StableLane>,
}

/// The worker and quantum state the rule reads.
#[derive(Clone, Copy, Debug)]
pub(super) struct StableContext {
    /// [`worker_enabled`].
    pub(super) worker_active: bool,
    /// Every slot was idle when the quantum was collected.
    pub(super) all_slots_idle: bool,
    pub(super) graft_len: usize,
    pub(super) max_seq_len: usize,
}

fn cue_routes(cues: &[usize]) -> Vec<CueRoute> {
    let all_long = cues.iter().all(|&cue| cue >= MIN_LANE_ROWS);
    cues.iter()
        .map(|&cue| {
            if cue < crate::serve::forward_prefill::GEMMA_SLOT_BATCHED_PREFILL_MIN_TOKENS {
                CueRoute::Replay
            } else if cue >= MIN_LANE_ROWS && all_long {
                CueRoute::JointLive
            } else {
                CueRoute::PerSlot
            }
        })
        .collect()
}

/// The cold stable cohort rule (design §3.1). Pure: it reads token lengths,
/// params, the slot preference (`preference(i)` for lane `i`, the serial
/// admission's preference) and the anchor-quota pre-check, and performs no
/// reservation, reset or GPU work. `None` keeps today's path, in FIFO order.
pub(super) fn stable_plan<'a>(
    ctx: &StableContext,
    requests: impl IntoIterator<Item = (&'a [u32], &'a SamplingParams)>,
    mut preference: impl FnMut(usize) -> Option<Gemma4SlotPreference>,
    anchors_fit: impl FnOnce(&[StableLane]) -> bool,
) -> Option<StablePlan> {
    if !ctx.worker_active || !ctx.all_slots_idle || ctx.graft_len > 0 {
        return None;
    }
    let mut shapes = Vec::new();
    for (index, (prompt, params)) in requests.into_iter().enumerate() {
        let boundary = params.stable_prompt_prefix_tokens?;
        let text = params.pictures.is_empty()
            && gemma_full_input::effective(params).is_none()
            // A tool or response grammar is validated per lane at its
            // reservation point, as per-slot admission does.
            // `max_tokens == 1` finishes at the seed and releases its slot
            // before the next serial lane is planned; keep it per slot.
            && params.max_tokens > 1;
        let cold = preference(index).is_none_or(|preference| preference.cached_tokens == 0);
        if !text
            || !cold
            || boundary < MIN_LANE_ROWS
            || boundary >= prompt.len()
            || validate_gemma4_generation_request(
                prompt.len(),
                params.max_tokens,
                ctx.max_seq_len,
                ctx.graft_len,
            )
            .is_err()
        {
            return None;
        }
        shapes.push((boundary, prompt.len()));
    }
    if shapes.len() < 2
        || !gemma4_batch_rows_within_transaction_limit(shapes.iter().map(|&(_, prompt)| prompt))
    {
        return None;
    }
    let cues: Vec<usize> = shapes.iter().map(|&(s, p)| p - s).collect();
    let lanes: Vec<StableLane> = shapes
        .into_iter()
        .zip(cue_routes(&cues))
        .map(|((boundary, prompt_len), cue)| StableLane {
            boundary,
            prompt_len,
            cue,
        })
        .collect();
    anchors_fit(&lanes).then_some(StablePlan { lanes })
}
