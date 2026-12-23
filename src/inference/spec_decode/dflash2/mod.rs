//! Family-neutral DFlash2 speculative-decoding core (ADR-067).
//!
//! Family adapters bind target hidden capture, verifier state, rollback and
//! checkpoint identity. This module owns the shared checkpoint schema and draft
//! operations; it never selects an approximately compatible target family.

pub mod adapters;
pub mod config;
pub mod forward;
pub mod metadata;
#[cfg(test)]
mod probe;
pub(crate) mod route_profile;
pub mod proposal_repetition;
pub mod runtime;
pub mod runtime_memory;
pub mod schema;
pub mod selector;
pub mod staged;
pub mod tensors;
pub(crate) mod verify_budget;
pub mod weights;
pub mod workspace;
