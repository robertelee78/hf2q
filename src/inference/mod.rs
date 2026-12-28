//! Per-model inference modules.
//!
//! This is the home for architecture-specific inference code that does not
//! fit inside `src/serve/forward_mlx.rs` (which is Gemma-4-shaped).
//!
//! Per `project_model_class_split.md`: all model-specific code lives in a
//! per-model file under `models/`, not in generic infra.
//!
//! Populated by ADR-013 (Qwen3.5 / Qwen3.5-MoE).

pub mod models;
pub(crate) mod device_settle;
pub(crate) mod native_codecs;
pub(crate) mod native_observation;
pub(crate) mod route_host;
pub mod spec_decode;
pub(crate) mod stage_profile;
pub mod vision;

/// ADR-053 — GLP (GGUF Layer Projection) runtime steering.
pub mod glp;

/// ADR-059 — KV-cache grafts (context-space steering artifacts).
pub mod graft;

pub(crate) mod expert_dispatch;
pub(crate) mod gguf_contract;
pub(crate) mod gguf_storage;
/// Issue #727 — slot-major KV row copies shared by every family's
/// reclaimed-slot spill.
pub(crate) mod kv_slot_rows;
