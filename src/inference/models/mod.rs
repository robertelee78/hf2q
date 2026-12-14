//! Per-architecture model implementations.
//!
//! Each sub-module owns its own config parser, tensor-name table,
//! forward-pass graph builder, and KV-cache management. Modules do NOT
//! depend on each other in their composers; primitives in
//! `bert::bert_gpu` are arch-agnostic GPU kernels reused by `nomic_bert`
//! to avoid duplication of the linear / layer-norm / attention building
//! blocks.

pub mod bert;
pub mod deepseek4;
pub mod gemma4;
pub mod inkling2_loop;
pub mod nomic_bert;
pub mod qwen35;
pub mod qwen3vl_text;
pub mod qwen4exp;
pub(crate) mod route_default;
