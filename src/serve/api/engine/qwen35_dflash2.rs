//! Slot-aware Qwen DFlash2 decode group.


use crate::inference::models::qwen35::joint_mixer_fused;
use crate::inference::models::qwen35::joint_projection::JointProjectionKernel;
use crate::inference::models::qwen35::joint_step_options::{
    DFlash2VerifyOptions, JointStepOptions,
};
use crate::inference::models::qwen35::verify_attn_tile;
use crate::inference::spec_decode::dflash2::route_profile::{self, switch};
use crate::serve::api::engine::qwen35_joint_decode::Qwen35JointDecodeConfig;
use crate::serve::api::engine_qwen35::{
    anchor_store::Qwen35AnchorStore, Qwen35DFlash2Forward, Qwen35DecodeState,
};
use crate::serve::api::registry::ModelRegistration;
use crate::serve::api::engine_qwen35::decode_route_evidence::DFlash2Refusal;

use super::{
    is_fatal_command_buffer_error, settle_qwen35_decode_lane, EngineSupervisor,
    InflightBatchedScheduler, PromptCache, Qwen35FatalFailure, Qwen35FatalReply, Qwen35KvGuard,
    Qwen35RetainedPrefix, Qwen35Slot, Qwen35SlotWork, Qwen35WorkerFatalKind, SlotHandle, SlotReply,
};

pub(super) enum Qwen35DFlash2Run {
    NotEligible,
    Ran { serial: Vec<SlotHandle> },
    Fatal(Qwen35FatalFailure),
}

struct Lane {
    handle: SlotHandle,
    reply: SlotReply,
    state: Qwen35DecodeState,
}

fn reinstall(slots: &mut [Option<Qwen35Slot>], lanes: impl IntoIterator<Item = Lane>) {
    for lane in lanes {
        let index = lane.handle.slot_id.0 as usize;
        debug_assert!(slots[index].is_none());
        slots[index] = Some((Qwen35SlotWork::Decode(lane.state), lane.reply, lane.handle));
    }
}

/// The serving route resolver, shared with real-artifact exactness acquisition.
pub(in crate::serve::api) fn resolved_dflash2_forward(
    config: Qwen35JointDecodeConfig,
    prefill_pending: bool,
) -> Qwen35DFlash2Forward {
    let tail_block = crate::serve::api::engine_qwen35::dflash2_tail_block_arm();
    let tail_on = tail_block != Some(false);
    let draft_prefetch = tail_on && !prefill_pending
        && crate::serve::api::engine_qwen35::dflash2_draft_prefetch();
    let decisions = if tail_on {
        crate::serve::api::engine_qwen35::dflash2_decision_route()
    } else {
        crate::serve::api::engine_qwen35::Qwen35DecisionRoute::HostLogits
    };
    Qwen35DFlash2Forward {
        mode: config.mode,
        dense_ffn: config.dense_ffn,
        plain: config.step,
        options: JointStepOptions {
            projection: JointProjectionKernel::Canonical,
            pooled_outputs: route_profile::is_on(switch("HF2Q_QWEN_JOINT_POOLED_OUTPUTS")),
            verify_attention_tile: verify_attn_tile::enabled(),
            verify_mixer_fused: joint_mixer_fused::enabled(),
            dflash2: DFlash2VerifyOptions { hold_layer_outputs: draft_prefetch },
        },
        draft_prefetch,
        decisions,
        tail_block,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_qwen35_dflash2(
    guard: &mut Qwen35KvGuard<'_>,
    scheduler: &mut InflightBatchedScheduler,
    slots: &mut [Option<Qwen35Slot>],
    retained_tokens: &mut [Qwen35RetainedPrefix],
    prompt_caches: &mut [PromptCache],
    prompt_anchors: &mut [Qwen35AnchorStore],
    registration: Option<&ModelRegistration>,
    handles: &[SlotHandle],
    decode_ready_lanes: usize,
    kv_bytes_per_token: u64,
    config: Option<Qwen35JointDecodeConfig>,
    supervisor: &EngineSupervisor,
) -> Qwen35DFlash2Run {
    let kv = guard.kv.as_ref().expect("kv Some during loop");
    let runtime = guard.model.dflash2.as_ref();
    let mut selected = Vec::new();
    let mut serial = Vec::new();
    for &handle in handles {
        let Some((work, reply, installed)) =
            slots.get_mut(handle.slot_id.0 as usize).and_then(Option::as_mut)
        else { continue; };
        let Qwen35SlotWork::Decode(state) = work else { continue; };
        let refusal = if *installed != handle {
            Some(DFlash2Refusal::GenerationUnavailable)
        } else if reply.client_closed() {
            Some(DFlash2Refusal::ClientClosed)
        } else if runtime.is_none() {
            Some(DFlash2Refusal::NotProvisioned)
        } else if config.is_none() {
            Some(DFlash2Refusal::NoJointConfiguration)
        } else if kv.la_capture_active() {
            Some(DFlash2Refusal::ActiveTargetCapture)
        } else if prompt_anchors[handle.slot_id.0 as usize].open_transaction().is_some() {
            Some(DFlash2Refusal::AnchorTransaction)
        } else if let Err(reason) = state.dflash2_readiness(kv) {
            Some(reason)
        } else if !runtime.expect("provisioned above").lane_lengths()
            .get(handle.slot_id.0 as usize).is_some_and(|&draft_cursor| {
                let waiting = kv.drafter_backlog.as_ref()
                    .map_or(0, |backlog| backlog.tokens(handle.slot_id.0 as usize).len());
                kv.sequence_len_for_slot(handle.slot_id)
                    .is_ok_and(|target_cursor| draft_cursor + waiting == target_cursor as usize)
            }) {
            state.record_dflash2_refusal(DFlash2Refusal::DrafterCursorMismatch);
            state.emit_route_summary();
            return Qwen35DFlash2Run::Fatal(Qwen35FatalFailure {
                handle: Some(handle),
                reply: Qwen35FatalReply::None,
                error: crate::serve::api::engine_qwen35::anchor_store::DFlash2CheckpointIncompatible(
                    "eligible target/drafter decode cursors differ").into(),
                kind: Qwen35WorkerFatalKind::Invariant,
            });
        } else { None };
        if let Some(reason) = refusal {
            state.record_dflash2_refusal(reason);
            serial.push(handle);
        } else {
            selected.push(handle);
        }
    }
    if selected.is_empty() {
        return Qwen35DFlash2Run::NotEligible;
    }
    let config = config.expect("selected lanes require joint configuration");
    selected.sort_by_key(|handle| handle.slot_id);
    // A slot still in prefill appends to its draft ring before the next
    // DFlash2 step, which drops a draft committed ahead of that step: this
    // step then leaves the draft to the next one.
    let prefill_pending = slots
        .iter()
        .flatten()
        .any(|(work, _, _)| matches!(work, Qwen35SlotWork::Prefill(_)));

    let mut lanes = Vec::with_capacity(selected.len());
    for handle in selected {
        let index = handle.slot_id.0 as usize;
        match slots[index].take() {
            Some((Qwen35SlotWork::Decode(state), reply, installed)) if installed == handle => {
                lanes.push(Lane {
                    handle,
                    reply,
                    state,
                });
            }
            other => {
                slots[index] = other;
                reinstall(slots, lanes);
                return Qwen35DFlash2Run::Fatal(Qwen35FatalFailure {
                    handle: Some(handle),
                    reply: Qwen35FatalReply::None,
                    error: anyhow::anyhow!("Qwen DFlash2 lane changed before execution"),
                    kind: Qwen35WorkerFatalKind::Invariant,
                });
            }
        }
    }

    // Engagement is recorded where each request's verified window commits,
    // never inferred from a process-wide route-selection notification.
    tracing::debug!(
        target: "hf2q::serve::api::engine_qwen35::progress",
        lanes = lanes.len(),
        serial = serial.len(),
        turn_lanes = handles.len(),
        path = "joint",
        "Qwen DFlash2 decode turn"
    );
    let step = {
        let _native_invocation = scheduler.trace_transaction(
            "qwen35",
            "dflash2_step",
            &lanes.iter().map(|lane| lane.handle).collect::<Vec<_>>(),
        );
        let mut states = lanes
            .iter_mut()
            .map(|lane| &mut lane.state)
            .collect::<Vec<_>>();
        guard.model.run_dflash2_step(
            guard.kv.as_mut().expect("kv Some during loop"),
            &mut states,
            resolved_dflash2_forward(config, prefill_pending),
            supervisor,
            &|error| !supervisor.is_healthy() || is_fatal_command_buffer_error(error),
        )
    };
    let ticks = match step {
        Ok(ticks) => ticks,
        Err(error) => {
            let mut owned = lanes.into_iter();
            let mut first = owned.next().expect("a DFlash2 step has at least one lane");
            first.state.emit_route_summary();
            reinstall(slots, owned);
            return Qwen35DFlash2Run::Fatal(Qwen35FatalFailure {
                handle: Some(first.handle),
                reply: Qwen35FatalReply::Slot(first.reply),
                error,
                kind: Qwen35WorkerFatalKind::Gpu,
            });
        }
    };
    super::qwen35_joint_decode::record_c2_decode_lane_steps(
        decode_ready_lanes, ticks.iter().filter(|tick| tick.is_ok()).count(), 0, "dflash2", "joint",
    );

    let mut owned = lanes.into_iter().zip(ticks);
    while let Some((lane, tick)) = owned.next() {
        let handle = lane.handle;
        if let Some(fatal) = settle_qwen35_decode_lane(
            guard,
            scheduler,
            slots,
            retained_tokens,
            prompt_caches,
            prompt_anchors,
            registration,
            handle,
            lane.reply,
            lane.state,
            tick,
            kv_bytes_per_token,
            supervisor,
        ) {
            reinstall(slots, owned.map(|(lane, _)| lane));
            return Qwen35DFlash2Run::Fatal(fatal);
        }
        let index = handle.slot_id.0 as usize;
        while matches!(
            &slots[index],
            Some((Qwen35SlotWork::Decode(state), _, installed))
                if *installed == handle && state.has_pending_speculation_output()
        ) {
            let Some((Qwen35SlotWork::Decode(mut state), reply, installed)) = slots[index].take()
            else {
                unreachable!("checked above");
            };
            let tick = state.joint_mtp_drain_tick(guard.model);
            if let Some(fatal) = settle_qwen35_decode_lane(
                guard,
                scheduler,
                slots,
                retained_tokens,
                prompt_caches,
                prompt_anchors,
                registration,
                installed,
                reply,
                state,
                tick,
                kv_bytes_per_token,
                supervisor,
            ) {
                reinstall(slots, owned.map(|(lane, _)| lane));
                return Qwen35DFlash2Run::Fatal(fatal);
            }
        }
    }
    Qwen35DFlash2Run::Ran { serial }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::models::qwen35::joint_decode_routes::{
        JointDenseFfnRoute, JointRouteMode,
    };
    use crate::inference::spec_decode::dflash2::route_profile::{ResolvedRoutes, RouteProfile};
    use std::sync::Arc;

    #[test]
    fn dflash_verifier_uses_the_admitted_model_pool_switch_not_plain_joint_options() {
        let config = |pooled_outputs| Qwen35JointDecodeConfig {
            max_rows: 4,
            mode: JointRouteMode::PaddedMvExt,
            dense_ffn: JointDenseFfnRoute::SerialBuilder,
            solo: true,
            step: JointStepOptions { pooled_outputs, ..JointStepOptions::default() },
            joint_mtp: false,
        };
        let profile = Arc::new(ResolvedRoutes::resolve(
            Some(RouteProfile::Qwen38), &|_| None, &|_| None,
        ));
        let fresh = Arc::new(ResolvedRoutes::resolve(
            Some(RouteProfile::Qwen38),
            &|row| (row.name == "HF2Q_QWEN_JOINT_POOLED_OUTPUTS")
                .then(|| "retained output capacity does not fit".to_owned()),
            &|_| None,
        ));
        let plain = Arc::new(ResolvedRoutes::resolve(None, &|_| None, &|_| None));
        let _profile = route_profile::bind(profile);
        assert!(resolved_dflash2_forward(config(false), false).options.pooled_outputs);
        {
            let _fresh = route_profile::bind(fresh);
            assert!(!resolved_dflash2_forward(config(true), false).options.pooled_outputs);
            {
                let _plain = route_profile::bind(plain);
                assert!(!resolved_dflash2_forward(config(true), false).options.pooled_outputs);
            }
            assert!(!resolved_dflash2_forward(config(true), false).options.pooled_outputs);
        }
        assert!(resolved_dflash2_forward(config(false), false).options.pooled_outputs);
    }
}
