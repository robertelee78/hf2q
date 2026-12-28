//! ADR-033 P3 — convert orchestration scaffolding.
//!
//! Wires `StandardPolicy::target_for` + `GgmlQuantizer::quantize` +
//! `GgufWriter` into a single self-contained pipeline driver, so the
//! integration shape can be exercised end-to-end on synthetic tensors
//! before the per-arch safetensors mappers (P4+) come online.
//!
//! This module is intentionally **not** wired into `cmd_convert` (the
//! legacy two-pass pipeline at `src/main.rs::cmd_convert`); the legacy
//! pipeline stays load-bearing until P6 deletes it. Per
//! [[feedback-no-backwards-compat-2026-05-18]]: this is new code — no
//! migration shims.
//!
//! Per [[feedback-no-loop-suppression-2026-05-17]]: the orchestrator
//! returns typed errors; the only place where a tensor escapes the
//! `StandardPolicy` → `GgmlQuantizer` pipeline is the
//! vision/audio-pattern gate in [`crate::quantize::ggml_quants::vision`].
//! Matched tensors emit F16 directly; unmatched tensors that fail the
//! policy / quantizer surface as `OrchestratorError::*` — never silent
//! F16 demotion.

pub mod arch;
pub mod cli_driver;
mod evidence_source;
pub(crate) mod imatrix_out;
pub mod model_card;
pub mod orchestrator;
pub mod quant_selector;
pub mod receipt;
pub mod sleef_expf;
pub mod source_dtype;
pub mod source_reader;
pub mod tensor_lineage;
pub mod tokenizer;

pub(crate) use cli_driver::recover_conversion_publication;
pub use cli_driver::{run_convert, ConvertArgs, ConvertError, ConvertMode};
pub use orchestrator::{
    ConvertOrchestrator, OrchestratorError, PlanEntry, PlannedSizeSummary, PlannedTypeSize,
    PreparedSplitWrite, SplitMemberPlan, SplitPlanError, StreamingWriter,
};
pub use quant_selector::{approximate_for_apex, QuantSelector, QuantSelectorError};
pub use receipt::{ReceiptError, RemoteConversionSource};
pub use source_reader::{HfModelSource, HfTensor, SourceError, TensorMeta};
pub use tensor_lineage::{ConversionSourceDisposition, VerifiedConversionEvidenceContext};
pub use tokenizer::{build_tokenizer_metadata, TokenizerError};
