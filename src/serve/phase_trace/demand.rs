//! Prospective diagnostic demand. Executor availability remains separately false.
use super::SlotState;
use crate::serve::scheduler::SlotHandle;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::cell::RefCell;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Config {
    pub population_policy: Policy,
    pub qwen_prefill_chunk_tokens: u32,
}
#[derive(Clone, Copy, Deserialize, Serialize)]
pub(super) enum Policy {
    #[serde(rename = "queued_forward_demand_v3")]
    QueuedForwardDemandV3,
}
impl Config {
    pub(super) fn validate(&self, diagnostic: Option<bool>) -> Result<(), String> {
        if diagnostic != Some(true) || self.qwen_prefill_chunk_tokens != 128 {
            return Err("queued demand requires explicit native diagnostic and fixed128 quantum".into());
        }
        Ok(())
    }
}

pub(super) fn deserialize_optional<'de, D: serde::Deserializer<'de>>(d: D)
    -> Result<Option<Config>, D::Error> {
    Config::deserialize(d).map(Some)
}

// Actual owning worker only; no HTTP thread or scheduler-phase inference.
thread_local! {
    static READY: RefCell<Vec<SlotState>> = const { RefCell::new(Vec::new()) };
}
fn same_owner(a: &SlotState, b: &SlotState) -> bool {
    a.slot_id == b.slot_id && a.generation == b.generation
        && a.request_id == b.request_id && a.phase == b.phase
}
fn input_ready(s: &SlotState) -> bool {
    s.forward_eligibility == Some(true) && s.runnable_forward == Some(true)
        && s.blocked.is_none()
}
fn decorate(states: &[SlotState], cause: &str, selected: &[SlotHandle],
    previous: &[SlotState]) -> Value {
    json!(states.iter().map(|s| {
        let mut value = json!(s);
        let selected_owner = selected.iter().any(|h| h.slot_id.0 == s.slot_id
            && h.generation == s.generation);
        let state = if cause == "owning_worker_work_state" {
            if input_ready(s) { "QueuedInputReady" }
            else if s.runnable_forward.is_some() { "NoForwardDemand" }
            else { "Unknown" }
        } else if cause == "owning_worker_enter_transaction" {
            match previous.iter().find(|old| same_owner(old, s)) {
                Some(old) if input_ready(old) && s.forward_eligibility == Some(true) => {
                    if selected_owner { "SelectedForwardPending" }
                    else { "WaitingForOwningExecutor" }
                }
                Some(_) if s.forward_eligibility == Some(false) => "NoForwardDemand",
                _ => "Unknown",
            }
        } else { "Unknown" };
        value["forward_demand_state"] = json!(state);
        value["selected_forward_owner"] = json!(selected_owner);
        value
    }).collect::<Vec<_>>())
}

pub(super) fn enrich(states: &[SlotState], cause: &str, selected: &[SlotHandle]) -> Value {
    READY.with(|ready| {
        let mut previous = ready.borrow_mut();
        let result = decorate(states, cause, selected, &previous);
        if cause == "owning_worker_work_state" { *previous = states.to_vec(); }
        else if cause != "owning_worker_enter_transaction" { previous.clear(); }
        result
    })
}
