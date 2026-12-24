//! Issue #727 (spill and restore on reclaim) for the Qwen SlotAware worker.
//!
//! With more agent conversations than slots, admission hands a request a
//! slot that still holds another conversation's resumable state. Before this
//! module, that state was discarded, so which conversation later resumed and
//! which recomputed its prefix depended on arrival order. Cold prefill and
//! live-tail resume differ numerically, so the order changed the output.
//!
//! Admission now copies the discarded state into a host spill store: the
//! slot's cache state ([`HybridKvSlotSpill`]) plus exactly the ledger slot
//! affinity reads (the retained token prefix with its speculative boundary,
//! and the prompt anchor). A later request whose prompt matches a spilled
//! ledger better than the slot it was granted, by the same longest-prefix
//! rule affinity applies to idle slots, gets the spill restored into its
//! granted slot. Admission then takes the same live-tail or anchor resume it
//! would have taken had the conversation kept its slot.
//!
//! The store and the reclaim decision ([`plan_reclaim`]) are shared with
//! the Gemma worker (`slot_spill`): a fixed byte budget
//! (`serve.slot_spill_budget`), a fixed entry cap
//! (`SLOT_SPILL_ENTRIES_PER_SLOT` per worker slot) and oldest-stamp
//! eviction, so every outcome is a function of the request sequence alone.
//! A spill runs only when admission would otherwise
//! discard a granted slot's state: the request matches nothing in the slot
//! (cold), a better-matching spill is restored over it, the request rewinds
//! to an anchor and diverges before the live tail ends, or an embedding takes
//! the slot. A full-live extension copies nothing. If a divergent rewind's
//! copy exceeds the spill budget, its request keeps the existing K1 parent
//! instead of publishing a child checkpoint. Empty stores skip lookup.

use anyhow::Context;

use super::slot_spill::{plan_reclaim, ResumePreference, SlotSpillStore, SpillInsert, VictimSpill};
use super::{
    qwen35_state_fits, qwen35_slot_affinity, Qwen35RetainedPrefix,
    Qwen35SlotPreference, SlotId,
};
use crate::inference::models::qwen35::kv_cache::{HybridKvCache, HybridKvSlotSpill};
use crate::serve::api::engine_qwen35::{
    anchor_store::{draft_owned_bytes, DFlash2CheckpointIncompatible, DraftRestore,
        Qwen35Anchor as Qwen35PromptAnchor, Qwen35AnchorStore},
    Qwen35SpecPrefixBoundary,
};
use crate::inference::spec_decode::dflash2::runtime::{DFlash2LaneCheckpoint, DFlash2Runtime};
use crate::inference::vision::PromptPictures;
use super::qwen35_saved::Qwen35Saver;
use mlx_native::MlxDevice;
use std::sync::Arc;

const LOG_TARGET: &str = "hf2q::serve::api::engine_qwen35::slot_spill";

impl ResumePreference for Qwen35SlotPreference {
    fn cached_tokens(&self) -> usize {
        self.cached_tokens
    }

    fn restores_prompt_anchor(&self) -> bool {
        self.restore_prompt_anchor
    }
}

/// One reclaimed conversation: its slot's cache state and its resume ledger.
pub(super) struct Qwen35SlotSpill {
    pub(super) source_slot: u32,
    pub(super) kv: HybridKvSlotSpill,
    pub(super) retained: Qwen35RetainedPrefix,
    pub(super) anchor: Qwen35AnchorStore,
    pub(super) live_draft: Option<Arc<DFlash2LaneCheckpoint>>,
}

pub(super) type Qwen35SlotSpillStore = SlotSpillStore<Qwen35SlotSpill>;

/// Admission's resume and request-owned checkpoint publication policy.
#[derive(Clone, Copy, Debug)]
pub(super) struct Qwen35ReclaimResult {
    pub(super) preference: Option<Qwen35SlotPreference>,
    pub(super) preserve_committed_parent: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Qwen35VictimSpillResult {
    Stored,
    BudgetRefused,
}

pub(super) fn include_carry_owners(
    store: &Qwen35SlotSpillStore,
    owners: &mut crate::inference::models::qwen35::carry_memory::CarryOwners,
) {
    for (_, entry) in store.newest_first() {
        if let Some(spec) = entry.payload.retained.spec.as_ref() {
            owners.include(&spec.pending_target_hidden);
        }
        if let Some(image) = &entry.payload.live_draft {
            image.include_carry_owners(owners);
        }
        entry.payload.anchor.include_carry_owners(owners);
    }
}

/// The (retained, anchor) prefixes a conversation's ledger offers a request,
/// filtered by vision compatibility exactly as slot affinity filters idle
/// slots: a retained prefix is usable only when it holds the request's
/// pictures, or only text before them, and an anchor of the same
/// conversation is beside it.
pub(super) fn qwen35_resume_candidate<'a>(
    retained: &'a Qwen35RetainedPrefix,
    anchor: Option<&'a Qwen35PromptAnchor>,
    request_pictures: &PromptPictures,
) -> (&'a [u32], Option<&'a [u32]>) {
    let retained_matches = anchor.is_some()
        && qwen35_state_fits(
            &retained.pictures,
            retained.len(),
            request_pictures,
        );
    let anchor_matches = anchor.is_some_and(|anchor| {
        qwen35_state_fits(
            &anchor.pictures,
            anchor.prompt_tokens.len(),
            request_pictures,
        )
    });
    (
        if retained_matches {
            retained.as_slice()
        } else {
            &[]
        },
        anchor
            .filter(|_| anchor_matches)
            .map(|anchor| anchor.prompt_tokens.as_slice()),
    )
}

/// The part of the prompt that `retained` may hold: all of it, or none when
/// the same tokens stand for other pictures.
fn prompt_beside_retained<'a>(
    retained: &Qwen35RetainedPrefix,
    prompt_tokens: &'a [u32],
    request_pictures: &PromptPictures,
) -> &'a [u32] {
    if qwen35_state_fits(
        &retained.pictures,
        retained.len(),
        request_pictures,
    ) {
        prompt_tokens
    } else {
        &[]
    }
}

/// The longest-prefix candidate among `(index, retained, anchor)` ledgers,
/// by slot affinity's rule. Candidates come newest first, so equal matches
/// resolve to the newest. The returned preference's `slot` is meaningless
/// (it carries the index); the caller substitutes the granted slot.
pub(super) fn qwen35_best_ledger_match<'a>(
    candidates: impl IntoIterator<Item = (usize, &'a [u32], Option<&'a [u32]>)>,
    prompt_tokens: &[u32],
) -> Option<(usize, Qwen35SlotPreference)> {
    let preference = qwen35_slot_affinity(
        candidates
            .into_iter()
            .map(|(index, retained, anchor)| (index, retained, anchor, None, false)),
        prompt_tokens,
    )?
    .preference();
    Some((preference.slot.0 as usize, preference))
}

fn best_spill_match(
    store: &Qwen35SlotSpillStore,
    prompt_tokens: &[u32],
    request_pictures: &PromptPictures,
    require_paired: bool,
) -> Option<(usize, Qwen35SlotPreference)> {
    if store.is_empty() {
        return None;
    }
    qwen35_best_ledger_match(
        store.newest_first().map(|(index, entry)| {
            let anchor = entry.payload.anchor.deepest_prefix_for_route(
                prompt_tokens,
                request_pictures,
                require_paired,
            );
            let (retained, anchor) = qwen35_resume_candidate(
                &entry.payload.retained,
                anchor,
                request_pictures,
            );
            let retained = if require_paired && !entry.payload.retained.draft_prefix.maintained() {
                &[][..]
            } else { retained };
            (index, retained, anchor)
        }),
        prompt_tokens,
    )
}

fn in_place_for_route(
    slot: SlotId, retained: &Qwen35RetainedPrefix, anchors: &Qwen35AnchorStore,
    prompt: &[u32], pictures: &PromptPictures,
    original: Option<Qwen35SlotPreference>, require_paired: bool,
) -> Option<Qwen35SlotPreference> {
    if !require_paired { return original; }
    let anchor = anchors.deepest_prefix_for_route(prompt, pictures, true);
    let (live, anchor) = qwen35_resume_candidate(retained, anchor, pictures);
    let live = if retained.draft_prefix.maintained() { live } else { &[][..] };
    qwen35_best_ledger_match([(slot.0 as usize, live, anchor)], prompt)
        .map(|(_, preference)| Qwen35SlotPreference { slot, ..preference })
}

fn ledger_tokens(retained: &Qwen35RetainedPrefix, anchors: &Qwen35AnchorStore) -> usize {
    retained.len().max(
        anchors
            .committed()
            .iter()
            .map(|anchor| anchor.prompt_tokens.len())
            .max()
            .unwrap_or(0),
    )
}

/// Host-side bytes of a ledger, charged to the spill budget with the cache
/// copy so the store bound covers everything an entry keeps alive.
fn ledger_bytes(retained: &Qwen35RetainedPrefix, anchors: &Qwen35AnchorStore) -> usize {
    let spec = |spec: &Option<Qwen35SpecPrefixBoundary>| {
        spec.as_ref()
            .map_or(0, |spec| spec.pending_target_hidden.byte_len())
    };
    retained
        .len()
        .saturating_mul(std::mem::size_of::<u32>())
        .saturating_add(spec(&retained.spec))
        .saturating_add(anchors.owned_bytes())
}

fn validate_carried_prefixes(
    retained: &Qwen35RetainedPrefix, anchors: &Qwen35AnchorStore,
) -> anyhow::Result<()> {
    for old in anchors.committed().iter().chain(anchors.pending()) {
        if !retained.tokens.starts_with(&old.prompt_tokens) {
            return Err(DFlash2CheckpointIncompatible(
                "carried anchor no longer belongs to the retained live token prefix").into());
        }
    }
    Ok(())
}

/// Spill the conversation that held `slot` (see [`VictimSpill`]).
/// Budget refusal leaves the slot and ledger untouched; a copy's caller must
/// preserve its committed parent rather than publish the divergent child.
fn spill_qwen35_victim(
    kv: &HybridKvCache,
    store: &mut Qwen35SlotSpillStore,
    slot: SlotId,
    retained: &mut Qwen35RetainedPrefix,
    anchor: &mut Qwen35AnchorStore,
    mode: VictimSpill,
    mut draft: DraftRestore<'_>,
) -> anyhow::Result<Qwen35VictimSpillResult> {
    validate_carried_prefixes(retained, anchor)?;
    let tokens = ledger_tokens(retained, anchor);
    let kv_bytes = kv.slot_spill_bytes_with_anchors(
        slot, anchor.committed().iter().chain(anchor.pending()).map(|old| &old.kv))?;
    let eligible = retained.draft_prefix.maintained();
    if eligible && draft.is_none() {
        return Err(DFlash2CheckpointIncompatible("maintained live spill has no runtime").into());
    }
    let shared_draft = if eligible {
        anchor.committed().iter().find(|old| old.prompt_tokens == retained.tokens)
            .and_then(|old| old.draft.clone())
    } else { None };
    let draft_bytes = if eligible && shared_draft.is_none() {
        draft.as_ref().expect("eligible drafter").1.lane_checkpoint_owned_bytes(slot.0 as usize)?
            .checked_add(2 * std::mem::size_of::<usize>())
            .context("Qwen spill draft estimate overflow")?
    } else { 0 };
    let bytes = u64::try_from(kv_bytes.saturating_add(ledger_bytes(retained, anchor))
        .saturating_add(draft_bytes)).unwrap_or(u64::MAX);
    if !store.admits(bytes) {
        tracing::info!(
            target: LOG_TARGET,
            slot = slot.0,
            tokens,
            bytes,
            copy = mode == VictimSpill::Copy,
            outcome = "budget_refused",
            "Qwen35 slot spill not stored: entry exceeds the spill budget"
        );
        return Ok(Qwen35VictimSpillResult::BudgetRefused);
    }
    let ticket = anchor.begin_capture()?;
    let snapshot = (|| -> anyhow::Result<_> {
        let live_draft = if eligible {
            let tokens = retained.as_slice();
            if kv.sequence_len_for_slot(slot)? as usize != tokens.len() {
                return Err(DFlash2CheckpointIncompatible("live spill target/token cursor").into());
            }
            match shared_draft {
                Some(image) => Some(image),
                None => {
                    let (device, runtime) = draft.as_mut().expect("eligible drafter");
                    let image = runtime.snapshot_lane_checkpoint(device, slot.0 as usize)?;
                    runtime.validate_lane_checkpoint(slot.0 as usize, &image, tokens)
                        .context(DFlash2CheckpointIncompatible("live spill token binding"))?;
                    Some(Arc::new(image))
                }
            }
        } else { None };
        Ok((live_draft, kv.spill_slot_with_anchors(
            slot, anchor.committed().iter().chain(anchor.pending()).map(|old| &old.kv))?))
    })();
    let closed = anchor.finish_capture(ticket);
    let (live_draft, spilled) = snapshot?;
    closed?;
    let extra_draft_bytes = live_draft.as_ref().map_or(0, |image| {
        if anchor.committed().iter().filter_map(|old| old.draft.as_ref())
            .any(|old| Arc::ptr_eq(image, old)) { 0 } else { draft_owned_bytes(image) }
    });
    let bytes = u64::try_from(kv_bytes.saturating_add(ledger_bytes(retained, anchor))
        .saturating_add(extra_draft_bytes)).unwrap_or(u64::MAX);
    let (retained, anchor) = match mode {
        VictimSpill::Move => {
            let empty = anchor.empty_like();
            (std::mem::take(retained), std::mem::replace(anchor, empty))
        }
        VictimSpill::Copy => (retained.clone(), anchor.clone()),
        VictimSpill::Keep => unreachable!("Keep does not spill a victim"),
    };
    let payload = Qwen35SlotSpill {
        source_slot: slot.0,
        kv: spilled,
        retained,
        anchor,
        live_draft,
    };
    match store.insert(bytes, payload) {
        SpillInsert::Stored { stamp, evicted } => {
            for entry in evicted {
                tracing::debug!(
                    target: LOG_TARGET,
                    slot = entry.payload.source_slot,
                    stamp = entry.stamp,
                    tokens = ledger_tokens(&entry.payload.retained, &entry.payload.anchor),
                    bytes = entry.bytes,
                    "Qwen35 slot spill evicted (oldest stamp)"
                );
            }
            tracing::info!(
                target: LOG_TARGET,
                slot = slot.0,
                stamp,
                tokens,
                bytes,
                copy = mode == VictimSpill::Copy,
                outcome = "stored",
                entries = store.len(),
                resident_bytes = store.resident_bytes(),
                "Qwen35 slot spilled"
            );
        }
        SpillInsert::Rejected(_) => unreachable!("admission was checked before the copy"),
    }
    Ok(Qwen35VictimSpillResult::Stored)
}

/// Spill a slot an embedding request takes over: its ledger is cleared.
pub(super) fn spill_reclaimed_qwen35_slot(
    kv: &HybridKvCache,
    store: &mut Qwen35SlotSpillStore,
    slot: SlotId,
    retained: &mut Qwen35RetainedPrefix,
    anchor: &mut Qwen35AnchorStore,
    draft: DraftRestore<'_>,
) -> anyhow::Result<()> {
    if !retained.is_empty() || !anchor.is_empty() {
        spill_qwen35_victim(kv, store, slot, retained, anchor, VictimSpill::Move, draft)?;
    }
    Ok(())
}

/// With `--kv-persist`: save the conversation that is about to leave `slot`,
/// or that goes on in it and was not saved for long.
pub(super) fn save_leaving(
    saver: &Qwen35Saver, kv: &mut HybridKvCache, slot: SlotId,
    retained: &mut Qwen35RetainedPrefix, anchor: &Qwen35AnchorStore,
    prompt_tokens: &[u32], request_pictures: &PromptPictures, draft: DraftRestore<'_>,
) -> anyhow::Result<()> {
    if prompt_beside_retained(retained, prompt_tokens, request_pictures).starts_with(&retained.tokens)
        && !saver.overdue(retained) {
        return Ok(());
    }
    saver.finish(kv, slot, retained, anchor, draft)
}

/// With `--kv-persist`, before [`reclaim_qwen35_slot`]: put the conversation
/// that the request continues among the spills if the disk has more of it than
/// memory. The disk may be slow, so this is no GPU transaction.
#[allow(clippy::too_many_arguments)]
pub(super) fn lend_from_disk(
    saver: &Qwen35Saver,
    kv: &HybridKvCache,
    store: &mut Qwen35SlotSpillStore,
    slot: SlotId,
    retained: &[Qwen35RetainedPrefix],
    anchor: &Qwen35AnchorStore,
    in_place: Option<Qwen35SlotPreference>,
    prompt_tokens: &[u32],
    request_pictures: &PromptPictures,
    device: &MlxDevice,
    runtime: Option<&DFlash2Runtime>,
    require_paired: bool,
) {
    let in_place = in_place_for_route(slot, &retained[slot.0 as usize], anchor, prompt_tokens, request_pictures,
        in_place, require_paired);
    let spilled = best_spill_match(store, prompt_tokens, request_pictures, require_paired);
    let cached = in_place.into_iter().chain(spilled.map(|(_, preference)| preference))
        .map(|preference| preference.cached_tokens).max().unwrap_or(0);
    let held: Vec<u64> = retained.iter().map(|r| r.saved.id())
        .chain(store.newest_first().map(|(_, entry)| entry.payload.retained.saved.id()))
        .collect();
    let found = saver.load(kv, prompt_tokens, request_pictures, cached, require_paired, &held,
        anchor, device, runtime);
    if let Some(spill) = found {
        let bytes = spill.kv.total_bytes() + ledger_bytes(&spill.retained, &spill.anchor);
        store.lend(bytes as u64, spill);
    }
}

/// Generation admission's reclaim step, run once the scheduler granted
/// `slot`. Spills the slot's previous conversation when this admission
/// discards it, restores the best-matching spilled conversation when it
/// resumes more of the prompt than the slot does in place, and returns its
/// resume preference and checkpoint publication policy.
///
/// An `Err` means the slot cannot safely resume; the caller must reset it and
/// clear its ledger. Budget refusal is a successful admission, not an error.
#[allow(clippy::too_many_arguments)]
pub(super) fn reclaim_qwen35_slot(
    kv: &mut HybridKvCache,
    store: &mut Qwen35SlotSpillStore,
    slot: SlotId,
    retained: &mut Qwen35RetainedPrefix,
    anchor: &mut Qwen35AnchorStore,
    in_place: Option<Qwen35SlotPreference>,
    prompt_tokens: &[u32],
    request_pictures: &PromptPictures,
    mut draft: DraftRestore<'_>,
    require_paired: bool,
) -> anyhow::Result<Qwen35ReclaimResult> {
    let raw_spill_match = best_spill_match(
        store, prompt_tokens, request_pictures, false);
    let spill_match = if require_paired {
        best_spill_match(store, prompt_tokens, request_pictures,
            true)
    } else { raw_spill_match };
    let selected_in_place = in_place_for_route(slot, retained, anchor, prompt_tokens,
        request_pictures, in_place, require_paired);
    if require_paired && (in_place.is_some() || raw_spill_match.is_some())
        && selected_in_place.is_none() && spill_match.is_none() {
        return Err(DFlash2CheckpointIncompatible(
            "eligible continuation has no compatible paired ancestor").into());
    }
    let live_prompt = prompt_beside_retained(
        retained, prompt_tokens, request_pictures);
    let plan = plan_reclaim(
        selected_in_place,
        spill_match,
        live_prompt,
        retained.as_slice(),
        !retained.is_empty() || !anchor.is_empty(),
    );
    // Take the matched entry before spilling the victim so the victim's
    // insertion can never evict it.
    let restore = plan
        .restore
        .map(|(index, preference)| (store.take(index), preference));
    let copy_refused = if plan.victim != VictimSpill::Keep {
        let outcome = spill_qwen35_victim(kv, store, slot, retained, anchor, plan.victim,
            draft.as_mut().map(|(device, runtime)| (*device, &mut **runtime)))?;
        plan.victim == VictimSpill::Copy && outcome == Qwen35VictimSpillResult::BudgetRefused
    } else { false };
    let Some((mut entry, preference)) = restore else {
        let extends_live = selected_in_place.is_some() && !retained.is_empty()
            && live_prompt.starts_with(retained.as_slice());
        return Ok(Qwen35ReclaimResult {
            preference: selected_in_place,
            preserve_committed_parent: anchor.keeps_live_parent() && (copy_refused || extends_live),
        });
    };
    let tokens = ledger_tokens(&entry.payload.retained, &entry.payload.anchor);
    validate_carried_prefixes(&entry.payload.retained, &entry.payload.anchor)?;
    if entry.payload.retained.draft_prefix.maintained()
        && (draft.is_none() || entry.payload.live_draft.is_none()) {
        return Err(DFlash2CheckpointIncompatible("maintained spill has no live draft image/runtime").into());
    }
    if let Some((_, runtime)) = draft.as_mut() {
        for old in entry.payload.anchor.committed().iter().chain(entry.payload.anchor.pending()) {
            if old.draft_prefix.maintained() {
                let image = old.draft.as_ref().ok_or(DFlash2CheckpointIncompatible(
                    "maintained spilled anchor has no draft image"))?;
                runtime.validate_lane_checkpoint(slot.0 as usize, image, &old.prompt_tokens)
                    .context(DFlash2CheckpointIncompatible("spilled anchor token binding or geometry"))?;
            }
        }
        if let Some(image) = entry.payload.live_draft.as_ref() {
            entry.payload.kv.validate_logical_token_boundary(entry.payload.retained.tokens.len())?;
            runtime.prepare_lane_checkpoint_restore(
                slot.0 as usize, image, &entry.payload.retained.tokens)
                .context(DFlash2CheckpointIncompatible("restored spill token binding or geometry"))?;
        } else {
            runtime.prepare_lane_checkpoint_change(slot.0 as usize)?;
        }
    } else if entry.payload.anchor.committed().iter().chain(entry.payload.anchor.pending())
        .any(|old| old.draft_prefix.maintained()) {
        return Err(DFlash2CheckpointIncompatible("maintained spilled anchor has no runtime").into());
    }
    let target_plan = kv.plan_slot_spill_restore(slot, &entry.payload.kv)?;
    for old in entry.payload.anchor.committed().iter().chain(entry.payload.anchor.pending()) {
        target_plan.validate_anchor(&old.kv)?;
    }
    let ticket = entry.payload.anchor.begin_capture()?;
    let restored = (|| -> anyhow::Result<()> {
        let receipt = target_plan.apply()?;
        entry.payload.anchor.rebind_restored_checkpoints(&receipt)?;
        if let (Some((device, runtime)), Some(image)) =
            (draft.as_mut(), entry.payload.live_draft.as_ref()) {
            runtime.restore_lane_checkpoint(device, slot.0 as usize, image)?;
        }
        if entry.payload.live_draft.is_none() {
            if let Some((_, runtime)) = draft.as_mut() {
                runtime.clear_lane(slot.0 as usize)?;
            }
        }
        entry.payload.anchor.finish_capture(ticket)?;
        Ok(())
    })();
    if let Err(error) = restored {
        entry.payload.anchor.poison_and_clear();
        anchor.poison_and_clear();
        retained.clear_all();
        if let Some((_, runtime)) = draft.as_mut() {
            if let Err(invalidation) = runtime.clear_lane(slot.0 as usize) {
                return Err(invalidation.context(format!(
                    "invalidate Qwen draft lane after failed paired spill restore: {error:#}")));
            }
        }
        return Err(error.context("Qwen paired live spill restore"));
    }
    *retained = entry.payload.retained;
    *anchor = entry.payload.anchor;
    anchor.rebind_slot(slot.0 as usize);
    tracing::debug!(
        target: LOG_TARGET,
        slot = slot.0,
        from_slot = entry.payload.source_slot,
        stamp = entry.stamp,
        tokens,
        bytes = entry.bytes,
        cached_tokens = preference.cached_tokens,
        anchor = preference.restore_prompt_anchor,
        "Qwen35 slot spill restored"
    );
    let preference = Qwen35SlotPreference { slot, ..preference };
    // A restored ledger may itself be an ancestor fork, not a full-live
    // continuation. Retain it before the caller rewinds its live cache.
    let live_prompt = prompt_beside_retained(
        retained, prompt_tokens, request_pictures);
    let restored_plan = plan_reclaim::<usize, _>(
        Some(preference), None, live_prompt, retained.as_slice(), true);
    let copy_refused = if restored_plan.victim == VictimSpill::Copy {
        spill_qwen35_victim(kv, store, slot, retained, anchor, VictimSpill::Copy, draft)?
            == Qwen35VictimSpillResult::BudgetRefused
    } else { false };
    let extends_live = !retained.is_empty() && live_prompt.starts_with(retained.as_slice());
    Ok(Qwen35ReclaimResult {
        preference: Some(preference),
        preserve_committed_parent: anchor.keeps_live_parent() && (copy_refused || extends_live),
    })
}

#[cfg(test)]
#[path = "qwen35_slot_spill_tests.rs"]
mod tests;
