//! DeepSeek-V4-Flash inference primitives.
//!
//! This module is deliberately architecture-specific. DeepSeek-V4's
//! sqrt-softplus router and Hyper-Connection residual mixer are not
//! interchangeable with the Qwen or Gemma graphs.

pub(crate) mod admission;
pub mod attention;
mod attention_entry;
mod attention_forward;
mod attention_weights;
pub mod cache;
mod cache_buffers;
mod cache_window_write;
mod compressed_attention;
mod compressed_attention_common;
mod compressed_attention_indexer;
mod compressed_attention_main;
mod compressed_attention_weights;
pub mod compressor;
mod compressor_tail;
pub mod config;
mod decode_cohort;
pub mod dspark;
pub mod engram;
mod expert_union;
mod ffn_forward;
pub mod flash1017;
pub mod forward;
mod forward_support;
pub mod hyper_connection;
mod joint_decode;
mod joint_decode_core;
mod joint_decode_routes;
mod joint_decode_rows;
pub mod layer_plan;
pub mod model;
mod output_forward;
mod prefill_annotations;
mod prefill_flash_attention;
pub mod residency;
pub(crate) mod resource_admission;
#[cfg(test)]
mod resource_scratch_tests;
pub mod rope;
mod route_defaults;
pub mod routing;
mod row_matmul;
mod rows_step;
mod submission;
pub mod tokenizer;
mod verifier_forward;
pub mod weights;

pub use config::{Deepseek4Config, Deepseek4Variant};
pub(crate) use forward_support::{
    decode_scratch_stats, prefill_scratch_stats, release_decode_scratch, release_prefill_scratch,
    TransientScratchStats,
};
pub(crate) use joint_decode::MAX_JOINT_DECODE_ROWS;
pub use model::Deepseek4Model;
pub use residency::Deepseek4Weights;
pub(crate) use verifier_forward::{
    matrix_prefill_chunk_len, MAX_COOPERATIVE_PREFILL_ROWS, MIN_MATRIX_APPEND_TOKENS,
};

#[cfg(test)]
mod attention_forward_tests;
#[cfg(test)]
mod chunk_split_invariance_tests;
#[cfg(test)]
mod cache_tests;
#[cfg(test)]
mod cooperative_fault;
#[cfg(test)]
mod ds4_attn_microbench_tests;
#[cfg(test)]
mod ds4_batch_probe_tests;
#[cfg(test)]
mod joint_decode_rows_tests;
#[cfg(test)]
mod ds4_bench_support;
#[cfg(test)]
mod ds4_file_kernel_parity_tests;
#[cfg(test)]
mod ds4_op_microbench_tests;
#[cfg(test)]
mod ds4_prefill_microbench_tests;
#[cfg(test)]
mod ds4_file_parity_tests;
#[cfg(test)]
mod ffn_forward_tests;
#[cfg(test)]
mod forward_tests;
#[cfg(test)]
pub(crate) mod mixed_step_tests;
#[cfg(test)]
mod model_tests;
#[cfg(test)]
mod real_artifact_cohort_tests;
#[cfg(test)]
mod real_artifact_decode_cohort_tests;
#[cfg(test)]
mod real_artifact_joint_decode_tests;
#[cfg(test)]
mod real_artifact_mixed_step_tests;
#[cfg(test)]
mod real_artifact_tests;
#[cfg(test)]
mod golden_corpus;
#[cfg(test)]
mod golden_capture;
#[cfg(test)]
mod real_artifact_rows_step_tests;
#[cfg(test)]
mod residency_tests;
#[cfg(test)]
mod row_matmul_tests;
#[cfg(test)]
mod row_exact_matvec_tests;
#[cfg(test)]
mod rows_step_tests;
#[cfg(test)]
mod moe_schedule_tests;
#[cfg(test)]
mod ds4_tail_rows_microbench_tests;

pub const ARCH_DEEPSEEK4: &str = "deepseek4";
pub const ARCH_DEEPSEEK41: &str = "deepseek41";

#[cfg(test)]
mod bounded_map_ledger;
