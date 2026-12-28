//! Gemma-only full-input checkpoint (ADR-063). A native Gemma tool-result
//! input renders identically with and without the generation cue, so the
//! completed input P is the next turn's exact prefix. The slot captures its
//! Hybrid sliding rings at P (no extra forward/sample) and the next turn
//! restores them and prefills only the appended suffix. Never relax the
//! strict cue boundary for any other family or request shape.
use anyhow::{anyhow, Result};
use sha2::{Digest, Sha256};

use crate::debug::investigation_env::gemma_full_input as activation;
use crate::inference::models::gemma4::kv_cache::{anchor_budget, MultiSeqHybridKvBuffers};

#[derive(Clone, Debug)]
pub(crate) struct Checkpoint {
    len: usize,
    tokens_sha256: [u8; 32],
}
fn digest(tokens: &[u32]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for token in tokens {
        hash.update(token.to_le_bytes());
    }
    hash.finalize().into()
}
/// `enabled` comes from [`enabled_for_engine`]; the tag binds the exact
/// nonempty text/tool-result input whose cue-less render equals the prompt.
pub(crate) fn request_tag(
    enabled: bool,
    last_is_tool: bool,
    prompt: &[u32],
    stable: &[u32],
) -> Option<Checkpoint> {
    (enabled && last_is_tool && !prompt.is_empty() && prompt == stable).then(|| Checkpoint {
        len: prompt.len(),
        tokens_sha256: digest(prompt),
    })
}
impl Checkpoint {
    pub(crate) fn validate(&self, prompt: &[u32]) -> Result<()> {
        anyhow::ensure!(
            self.len == prompt.len() && self.tokens_sha256 == digest(prompt),
            "Gemma full-input checkpoint token identity changed"
        );
        Ok(())
    }
}

/// Static substrate: Gemma, SlotAware 1–4, Hybrid KV, TQ8 codebook.
fn substrate_supported(gemma: bool, slots: Option<u32>, hybrid: bool, bits: u32) -> bool {
    gemma && matches!(slots, Some(1..=4)) && hybrid && bits == 8
}
fn env_substrate_supported(gemma: bool, slots: Option<u32>) -> bool {
    let env = &crate::debug::INVESTIGATION_ENV;
    substrate_supported(gemma, slots, env.hybrid_kv, env.tq_codebook_bits)
}
fn slot_count(mode: super::EngineMode) -> Option<u32> {
    match mode {
        super::EngineMode::SlotAware { max_slots } => Some(max_slots),
        _ => None,
    }
}

/// Spawn-time refusal of invalid or unsatisfiable explicit intent, before
/// any provisioning. Default mode never refuses.
pub(super) fn validate_spawn(gemma: bool, mode: super::EngineMode) -> Result<(), String> {
    let intent = activation::mode();
    intent.validate()?;
    intent.decide(env_substrate_supported(gemma, slot_count(mode)))?;
    Ok(())
}

/// HTTP side: tag requests only for an engine whose worker can activate.
/// The worker additionally requires the provisioned geometry to fit the
/// four-slot anchor quota; if it does not, [`effective`] ignores the tag.
pub(crate) fn enabled_for_engine(gemma: bool, mode: super::EngineMode) -> bool {
    activation::mode()
        .decide(env_substrate_supported(gemma, slot_count(mode)))
        .unwrap_or(false)
}

/// Provisioned decision shared by the spawn arm (refusal) and the worker
/// thread (activation). `max_prompt_tokens` bounds the token ledger. The kill
/// switch is decided before any planning, and in default mode a plan error
/// means "unsupported", so only an explicit `=1` can refuse here.
pub(super) fn decide_for_scaffold(
    slots: u32,
    scaffold: Option<&[MultiSeqHybridKvBuffers]>,
    max_prompt_tokens: usize,
) -> Result<(bool, Option<anchor_budget::QuotaPlan>)> {
    let intent = activation::mode();
    if intent == activation::Mode::Off {
        return Ok((false, None));
    }
    let plan = match scaffold
        .map(|scaffold| anchor_budget::quota_plan(scaffold, max_prompt_tokens))
        .transpose()
    {
        Ok(plan) => plan,
        Err(error) if intent == activation::Mode::Default => {
            tracing::warn!(error = %error, "Gemma full-input checkpoint quota plan failed; staying off");
            None
        }
        Err(error) => return Err(error),
    };
    let supported =
        env_substrate_supported(true, Some(slots)) && plan.is_some_and(|plan| plan.fits());
    let active = intent.decide(supported).map_err(|e| anyhow!(e))?;
    Ok((active, plan))
}

/// Install the worker decision on the calling (worker) thread.
pub(super) fn activate_worker(
    slots: u32,
    scaffold: Option<&[MultiSeqHybridKvBuffers]>,
    max_prompt_tokens: usize,
) -> Result<bool> {
    let (active, plan) = decide_for_scaffold(slots, scaffold, max_prompt_tokens)?;
    activation::set_worker_active(active);
    tracing::info!(
        active,
        mode = ?activation::mode(),
        slots,
        per_slot_requested_bytes = plan.map(|plan| plan.per_slot_bytes),
        worst_case_requested_bytes = plan.and_then(|plan| plan.total_bytes),
        quota_bytes = anchor_budget::LIMIT,
        "Gemma full-input checkpoint worker decision"
    );
    Ok(active)
}

/// Worker side: a tag only takes effect on an activated worker thread.
pub(super) fn effective(params: &super::SamplingParams) -> Option<&Checkpoint> {
    params
        .gemma_full_input_checkpoint
        .as_ref()
        .filter(|_| activation::worker_active())
}

pub(super) fn is_quota_refusal(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<anchor_budget::ReservationError>()
        .is_some()
}

/// The Hybrid anchor capture roles that reserve quota on an activated worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum AnchorRole {
    FullInput,
    ExactImage,
    StableBoundary,
    RequestStartRollback,
}

/// Every Hybrid anchor capture on an activated worker reserves quota first.
/// A refusal never fails a request: the capture is skipped (`Ok(None)`), the
/// slot keeps whatever anchor it already had, and the request is served as
/// with the checkpoint off (a later cancellation may then reset cold).
/// Identity, cursor, substrate and allocation failures are returned as-is.
pub(super) fn capture_or_skip<T>(
    slot: crate::serve::multi_seq_kv::SlotId,
    role: AnchorRole,
    capture: Result<T>,
) -> Result<Option<T>> {
    match capture {
        Ok(anchor) => Ok(Some(anchor)),
        Err(error) if is_quota_refusal(&error) => {
            tracing::warn!(
                slot = slot.0,
                ?role,
                error = %error,
                "Gemma anchor capture skipped: CPU anchor quota refused; previous anchor kept"
            );
            Ok(None)
        }
        Err(error) => Err(error),
    }
}



/// Production capture seam: finished input cursor, never a zero-length forward.
pub(super) fn capture(
    guard: &super::Gemma4KvGuard<'_>,
    slot: crate::serve::multi_seq_kv::SlotId,
    prompt: &[u32],
    tag: &Checkpoint,
) -> Result<crate::inference::models::gemma4::kv_cache::GemmaHybridSlotAnchor> {
    tag.validate(prompt)?;
    super::validate_gemma4_slot_cursor(guard, slot, prompt.len())?;
    let hybrid = guard
        .hybrid
        .as_ref()
        .ok_or_else(|| anyhow!("Gemma full input requires actual Hybrid KV"))?;
    let anchor = crate::inference::models::gemma4::kv_cache::snapshot_gemma_hybrid_slot_anchor(
        hybrid,
        slot,
        guard.model.weights.kv_graft_len() + prompt.len(),
    )?;
    tracing::info!(slot = slot.0, prompt_tokens = prompt.len(),
        input_tokens_sha256 = %hex::encode(tag.tokens_sha256), cpu_payload_bytes = anchor.total_bytes(),
        "Gemma full-input checkpoint captured; publication pending");
    Ok(anchor)
}
