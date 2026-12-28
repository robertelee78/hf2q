//! `ConvertOrchestrator` — end-to-end driver wiring the new
//! `StandardPolicy` → `GgmlQuantizer` → `GgufWriter` pipeline.
//!
//! Per ADR-033 §P3 + the real-model OOM finding 2026-05-18: the
//! orchestrator was refactored from a buffered API (collect every
//! tensor's F32 payload into `Vec<StagedTensor>` before quantize +
//! collect every quantized payload into `Vec<Prepared>` before write)
//! into a **streaming** API that quantizes and writes one tensor at a
//! time. Peak resident set during convert is now bounded by the largest
//! single tensor's F32 working buffer + its quantized payload, instead
//! of the whole model. See ADR-033 §"Open Issues / Real-Model Findings"
//! for the full triage.
//!
//! Lifecycle (single-shot):
//!
//! 1. [`ConvertOrchestrator::new`] / [`ConvertOrchestrator::new_with_apex`]
//!    — pin to one `ftype` / `arch` / shape.
//! 2. [`add_metadata`] — stage GGUF KV pairs (cheap, metadata-only).
//! 3. [`plan_tensors`] — provide the FULL list of tensors as
//!    [`PlanEntry`] (name + shape + source_dtype + layer_index — no
//!    payload bytes). The orchestrator runs the policy pre-pass + per-
//!    tensor `target_for` decisions, recording each tensor's ggml_type
//!    and payload size in a compact `Vec<PlannedTensor>`.
//! 4. [`begin_write`] — emit the GGUF header, every KV, every
//!    tensor-info reservation, and pad-to-alignment. Returns a
//!    [`StreamingWriter`] handle that owns the underlying sink.
//! 5. [`StreamingWriter::stream_tensor`] — one call per ordinary tensor,
//!    or `begin_tensor_chunks` → repeated row-aligned
//!    `stream_tensor_chunk` → `finish_tensor_chunks` for a fused tensor.
//!    Chunk mode bounds working memory to one expert/row batch.
//! 6. [`StreamingWriter::finalize`] — seek-back to fill tensor offsets
//!    and flush the underlying writer.
//!
//! No silent F16 demotion outside the vision/audio gate — any other
//! quantization / shape failure surfaces as [`OrchestratorError`].

use std::collections::HashMap;
use std::io::{Seek, Write};

use half::{bf16, f16};
use sha2::{Digest, Sha256};

use crate::backends::gguf::types::MetaValue;
use crate::backends::gguf::writer::{GgufWriter, WriterError};
use crate::convert::quant_selector::Deepseek41Profile;
use crate::core::provenance::tensor_execution::LogicalF32Hasher;
use crate::quantize::ggml_quants::apex::{ApexError, ApexPolicy};
use crate::quantize::ggml_quants::quantizer::Quantizer;
use crate::quantize::ggml_quants::standard_policy::{
    tensor_type_fallback, HParams, LlmType, QsState, StandardPolicy, TensorCategory,
};
use crate::quantize::ggml_quants::{
    is_audio_tensor_pattern, is_vision_tensor_pattern, quantizer_for, ArchName,
    Deepseek4AgenticQ2Policy, GgmlType, GgufFtype, QuantizeError, SourceDtype, TensorRef,
};

mod deepseek41_profile;
mod raw_mxfp4;
pub(crate) use raw_mxfp4::RawMxfp4ExpertEvidence;
mod engram;
pub(crate) use engram::EngramTableEvidence;
mod split;
mod imatrix_binding;
pub(crate) use imatrix_binding::ImatrixRowSegment;
use imatrix_binding::BoundImatrixSegment;
pub use split::{PreparedSplitWrite, SplitMemberPlan, SplitPlanError};
use split::Storage;

/// Errors raised by [`ConvertOrchestrator::plan_tensors`] /
/// [`ConvertOrchestrator::begin_write`] /
/// [`StreamingWriter::stream_tensor`] / [`StreamingWriter::finalize`].
/// Wraps the typed errors from the policy / quantizer / writer layers —
/// no silent demotion paths exist anywhere inside the orchestrator.
#[derive(Debug)]
pub enum OrchestratorError {
    /// `StandardPolicy::target_for` or `GgmlQuantizer::quantize`
    /// rejected a tensor (shape misalignment, no Quantizer impl,
    /// etc.). Propagated unmodified per the no-fallback rule.
    Quantize(QuantizeError),

    /// `ApexPolicy::target_for` rejected a tensor (unsupported arch,
    /// dense model, missing layer index, etc.). Per
    /// [[feedback-no-loop-suppression-2026-05-17]]: surfaced as a typed
    /// error, never silently demoted to F16 or a dense-policy fallback.
    Apex(ApexError),

    /// Underlying `GgufWriter` failure (I/O, payload-size mismatch,
    /// duplicate / missing tensor payload). Propagated unmodified.
    Writer(WriterError),
    Source(crate::convert::source_reader::SourceError),
    /// Metadata-only split preparation refused the proposed physical layout.
    SplitPlan(SplitPlanError),

    /// Caller violated the streaming protocol — e.g. called
    /// `stream_tensor` with an out-of-bounds plan index, or in the
    /// wrong plan order, or with F32 data whose `len()` does not match
    /// the plan's `shape.iter().product()`. Per
    /// [[feedback-no-loop-suppression-2026-05-17]]: hard error, never
    /// silent skip.
    StreamProtocol(String),

    /// ADR-033 §P4b apply-time imatrix mismatch. Surfaces when the
    /// attached imatrix has an entry for the tensor being quantized,
    /// but the recorded `n_per_row` doesn't match the model's. Per
    /// [[feedback-no-loop-suppression-2026-05-17]]: hard error rather
    /// than a silent downgrade to the no-imatrix path.
    Imatrix(crate::quantize::imatrix::ImatrixError),
}

impl std::fmt::Display for OrchestratorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OrchestratorError::Quantize(e) => write!(f, "convert/quantize: {e}"),
            OrchestratorError::Apex(e) => write!(f, "convert/apex: {e}"),
            OrchestratorError::Writer(e) => write!(f, "convert/writer: {e}"),
            OrchestratorError::Source(e) => write!(f, "convert/source: {e}"),
            OrchestratorError::SplitPlan(e) => write!(f, "convert/split-plan: {e}"),
            OrchestratorError::StreamProtocol(s) => write!(f, "convert/stream-protocol: {s}"),
            OrchestratorError::Imatrix(e) => write!(f, "convert/imatrix: {e}"),
        }
    }
}

impl std::error::Error for OrchestratorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            OrchestratorError::Quantize(e) => Some(e),
            OrchestratorError::Apex(e) => Some(e),
            OrchestratorError::Writer(e) => Some(e),
            OrchestratorError::Source(e) => Some(e),
            OrchestratorError::SplitPlan(e) => Some(e),
            OrchestratorError::StreamProtocol(_) => None,
            OrchestratorError::Imatrix(e) => Some(e),
        }
    }
}

impl From<crate::quantize::imatrix::ImatrixError> for OrchestratorError {
    fn from(e: crate::quantize::imatrix::ImatrixError) -> Self {
        OrchestratorError::Imatrix(e)
    }
}

impl From<QuantizeError> for OrchestratorError {
    fn from(e: QuantizeError) -> Self {
        OrchestratorError::Quantize(e)
    }
}

impl From<ApexError> for OrchestratorError {
    fn from(e: ApexError) -> Self {
        OrchestratorError::Apex(e)
    }
}

impl From<WriterError> for OrchestratorError {
    fn from(e: WriterError) -> Self {
        OrchestratorError::Writer(e)
    }
}

impl From<crate::convert::source_reader::SourceError> for OrchestratorError {
    fn from(error: crate::convert::source_reader::SourceError) -> Self {
        Self::Source(error)
    }
}

/// One tensor in the convert plan — name + GGUF-order shape +
/// `source_dtype` + optional layer index. **No payload bytes.**
///
/// `shape` is in GGUF order (innermost dim first; see the
/// [`GgufWriter::reserve_tensor_info`] doc). For a PyTorch-shape weight
/// `[out_dim, in_dim]`, callers reverse to `[in_dim, out_dim]` once at
/// the safetensors → orchestrator boundary; the orchestrator does NOT
/// re-reverse internally. Per ADR-033 §P2 codex-0d28ae3f review.
#[derive(Debug, Clone)]
pub struct PlanEntry {
    pub name: String,
    /// GGUF-order shape (innermost-first). `shape[0]` is `n_per_row`.
    pub shape: Vec<usize>,
    pub source_dtype: SourceDtype,
    pub layer_index: Option<usize>,
}

/// Internal representation of one tensor after the policy has decided
/// its ggml_type. Carries the GGUF-order dims + ggml_type + the expected
/// f32 element count for stream-time validation. **No payload bytes.**
#[derive(Debug, Clone)]
struct PlannedTensor {
    name: String,
    dims_gguf: Vec<u64>,
    ggml_type: GgmlType,
    /// `shape.iter().product()` — used to validate the F32 buffer the
    /// caller hands to `stream_tensor` matches the plan.
    expected_numel: usize,
    /// Innermost dim — `quantizer.quantize(..., n_per_row, ..)` consumes
    /// this. Stored to avoid recomputing from dims_gguf at stream time.
    n_per_row: usize,
    /// V4.1 bypasses the legacy F16 intermediate before quantization.
    f32_intermediate: bool,
    /// Only original packed sources may use the MXFP4 raw lane.
    raw_mxfp4: bool,
}

fn encode_planned_tensor_payload(
    planned: &PlannedTensor,
    data: &[f32],
    element_offset: usize,
    imatrix: Option<&[f32]>,
) -> Result<(Vec<u8>, Option<Vec<f32>>), OrchestratorError> {
    Ok(match planned.ggml_type {
        GgmlType::F16 => {
            let mut payload = Vec::with_capacity(data.len() * 2);
            for &value in data {
                payload.extend_from_slice(&f16::from_f32(value).to_le_bytes());
            }
            (payload, None)
        }
        GgmlType::BF16 => {
            let mut payload = Vec::with_capacity(data.len() * 2);
            for &value in data {
                payload.extend_from_slice(&bf16::from_f32(value).to_le_bytes());
            }
            (payload, None)
        }
        GgmlType::F32 => {
            let mut payload = Vec::with_capacity(data.len() * 4);
            for &value in data {
                payload.extend_from_slice(&value.to_le_bytes());
            }
            (payload, None)
        }
        GgmlType::I32 => {
            let mut payload = Vec::with_capacity(data.len() * 4);
            for &value in data {
                if !value.is_finite()
                    || value.fract() != 0.0
                    || value < i32::MIN as f32
                    || value > i32::MAX as f32
                {
                    return Err(OrchestratorError::StreamProtocol(format!(
                        "tensor `{}` contains non-I32 routing value {value}",
                        planned.name
                    )));
                }
                payload.extend_from_slice(&(value as i32).to_le_bytes());
            }
            (payload, None)
        }
        _ => {
            let quantizer = quantizer_for(planned.ggml_type)?;
            let quantize = |values: &[f32]| -> Result<Vec<u8>, QuantizeError> {
                let Some(weights) = imatrix.filter(|weights| weights.len() > planned.n_per_row) else {
                    return quantizer.quantize(values, planned.n_per_row, imatrix);
                };
                // GGUF ne[1] rows belong to each ne[2] expert. A streamed
                // chunk may begin inside one expert and cross several.
                let expert_elements = planned.n_per_row * planned.dims_gguf[1] as usize;
                let first_expert = element_offset / expert_elements;
                if values.len() <= expert_elements - element_offset % expert_elements {
                    return quantizer.quantize(values, planned.n_per_row, Some(
                        &weights[first_expert * planned.n_per_row..(first_expert + 1) * planned.n_per_row],
                    ));
                }
                let mut payload = Vec::with_capacity(
                    values.len() / planned.ggml_type.block_size() * planned.ggml_type.type_size(),
                );
                let mut consumed = 0;
                while consumed < values.len() {
                    let position = element_offset + consumed;
                    let expert = position / expert_elements;
                    let count = (expert_elements - position % expert_elements)
                        .min(values.len() - consumed);
                    let importance = &weights[expert * planned.n_per_row..(expert + 1) * planned.n_per_row];
                    payload.extend_from_slice(&quantizer.quantize(
                        &values[consumed..consumed + count],
                        planned.n_per_row,
                        Some(importance),
                    )?);
                    consumed += count;
                }
                Ok(payload)
            };
            if planned.f32_intermediate {
                return Ok((quantize(data)?, None));
            }
            // Canonical first writes an F16 intermediate and reads it back
            // before quantizing. This helper is the single byte-authority
            // used by both the streaming writer and persisted replay.
            let f16_roundtrip: Vec<f32> = data
                .iter()
                .map(|&value| f16::from_f32(value).to_f32())
                .collect();
            let payload = quantize(&f16_roundtrip)?;
            (payload, Some(f16_roundtrip))
        }
    })
}

/// One GGML storage type's contribution to a metadata-only convert plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedTypeSize {
    pub ggml_type: GgmlType,
    pub tensor_count: usize,
    pub payload_bytes: u64,
}

/// Exact tensor-payload estimate available before any source weight is
/// materialized or output file is created. `aligned_payload_bytes` includes
/// the GGUF-required 32-byte padding after every tensor; the small metadata
/// header is intentionally reported separately by the caller as overhead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedSizeSummary {
    pub tensor_count: usize,
    pub payload_bytes: u64,
    pub aligned_payload_bytes: u64,
    pub by_type: Vec<PlannedTypeSize>,
}

#[derive(Default)]
struct SizingSink {
    position: u64,
}

impl Write for SizingSink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.position = self
            .position
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| std::io::Error::other("planned GGUF size overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for SizingSink {
    fn seek(&mut self, position: std::io::SeekFrom) -> std::io::Result<u64> {
        let next = match position {
            std::io::SeekFrom::Start(position) => Some(position),
            std::io::SeekFrom::Current(delta) => self.position.checked_add_signed(delta),
            std::io::SeekFrom::End(_) => None,
        }
        .ok_or_else(|| std::io::Error::other("invalid planned GGUF sizing seek"))?;
        self.position = next;
        Ok(next)
    }
}

/// Pipeline driver for the new ADR-033 convert path. See module-level
/// docs for the lifecycle contract.
///
/// Policy selection: by default the orchestrator routes per-tensor type
/// decisions through [`StandardPolicy::target_for`] (mirroring the
/// peer's canonical per-tensor type selection). When constructed via
/// [`new_with_apex`] it routes through [`ApexPolicy::target_for`]
/// instead — used by `--quant apex-<tier>` on the convert-v2 CLI per
/// ADR-033 §"Plan" / Pa. The shape-misalignment fallback
/// ([`tensor_type_fallback`]) runs for both policies; only the
/// type-pick algorithm changes.
pub struct ConvertOrchestrator {
    ftype: GgufFtype,
    arch: ArchName,
    hparams: HParams,
    /// `Some` when an Apex tier was selected; mutually exclusive with
    /// the StandardPolicy path. The two policies cannot run in the same
    /// convert invocation.
    apex_policy: Option<ApexPolicy>,
    /// Architecture-specific overlay for the DeepSeek-V4 agent profile.
    /// Mutually exclusive with `apex_policy`; its base policy is standard
    /// `MostlyQ2_K`, so expert down projections receive Q3_K.
    deepseek4_agentic_q2: bool,
    engram_encoding: Option<crate::convert::quant_selector::EngramEncoding>,
    deepseek41_profile: Option<Deepseek41Profile>,
    metadata: Vec<(String, MetaValue)>,
    /// Populated by `plan_tensors`. Empty before planning, in plan order
    /// during/after planning. Drained slot-by-slot during streaming.
    planned: Vec<PlannedTensor>,
    /// ADR-033 §P4b — per-tensor row-importance vectors used by the
    /// imatrix-aware quantize codepath (Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS,
    /// ...). `None` for runs without `--imatrix <file>` (or for non-I tiers
    /// where the policy gate doesn't load one). The orchestrator threads
    /// the per-tensor slice into `quantizer.quantize(..., Some(imatrix))`
    /// at `StreamingWriter::stream_tensor`. Built once at convert init by
    /// `with_imatrix`.
    imatrix: Option<crate::quantize::imatrix::ImatrixData>,
    imatrix_segments: Vec<BoundImatrixSegment>,
}

impl ConvertOrchestrator {
    /// Construct an orchestrator pinned to one `ftype` / `arch` / shape.
    ///
    /// `hparams` is the per-model `n_expert` / `n_head` / `n_head_kv`
    /// snapshot consumed by [`StandardPolicy::target_for`] for the
    /// counter-walk + `n_gqa` branches. Real callers populate this
    /// from the safetensors-side config; tests pass synthetic values.
    pub fn new(ftype: GgufFtype, arch: ArchName, hparams: HParams) -> Self {
        Self {
            ftype,
            arch,
            hparams,
            apex_policy: None,
            deepseek4_agentic_q2: false,
            engram_encoding: None,
            deepseek41_profile: None,
            metadata: Vec::new(),
            planned: Vec::new(),
            imatrix: None,
            imatrix_segments: Vec::new(),
        }
    }

    /// Construct an orchestrator that routes per-tensor type decisions
    /// through `apex_policy` instead of [`StandardPolicy`]. `ftype` is
    /// the closest-standard approximation for the GGUF
    /// `general.file_type` byte (see `quant_selector::approximate_for_apex`);
    /// every tensor's recorded ggml_type comes from `apex_policy`
    /// regardless.
    ///
    /// The `arch` argument MUST match `apex_policy.arch` — the convert
    /// dispatcher already does this when it builds the policy from the
    /// detected arch.
    pub fn new_with_apex(
        ftype: GgufFtype,
        arch: ArchName,
        hparams: HParams,
        apex_policy: ApexPolicy,
    ) -> Self {
        Self {
            ftype,
            arch,
            hparams,
            apex_policy: Some(apex_policy),
            deepseek4_agentic_q2: false,
            engram_encoding: None,
            deepseek41_profile: None,
            metadata: Vec::new(),
            planned: Vec::new(),
            imatrix: None,
            imatrix_segments: Vec::new(),
        }
    }

    /// Construct the DeepSeek-V4 agent profile. This is deliberately a
    /// distinct constructor so other architectures' standard Q2_K output is
    /// byte-stable and cannot inherit V4-specific Q8 pins accidentally.
    pub fn new_deepseek4_agentic_q2(arch: ArchName, hparams: HParams) -> Self {
        assert_eq!(
            arch,
            ArchName::Deepseek4,
            "DeepSeek-V4 agentic quantization cannot be applied to another architecture"
        );
        Self {
            ftype: GgufFtype::MostlyQ2_K,
            arch,
            hparams,
            apex_policy: None,
            deepseek4_agentic_q2: true,
            engram_encoding: None,
            deepseek41_profile: None,
            metadata: Vec::new(),
            planned: Vec::new(),
            imatrix: None,
            imatrix_segments: Vec::new(),
        }
    }

    /// ADR-033 §P4b — attach an imatrix to this convert run so the
    /// streaming writer threads per-tensor row-importance vectors into
    /// `quantizer.quantize(..., Some(imatrix))`. Idempotent setter — call
    /// once at convert init before `plan_tensors`. `None` overrides any
    /// previously-set imatrix back to the no-calibration path.
    ///
    /// Used by the convert dispatcher when `--imatrix <file>` resolves
    /// (loaded `ImatrixData`) or when `--imatrix-corpus` computes one
    /// in-tree. Without P4b's wiring (pre-2026-05-22), `--imatrix` was
    /// silently dropped at `cli_driver.rs:518` — apex-i-quality produced
    /// byte-identical output to apex-quality (SHA256 verified). See
    /// `[[project-adr033-p4b-unimplemented-2026-05-22]]`.
    pub fn with_imatrix(mut self, imatrix: Option<crate::quantize::imatrix::ImatrixData>) -> Self {
        self.imatrix = imatrix;
        self
    }

    /// Explicit storage pin: no shape fallback or profile substitution.
    pub fn with_engram_encoding(
        mut self,
        encoding: crate::convert::quant_selector::EngramEncoding,
    ) -> Self {
        self.engram_encoding = Some(encoding);
        self
    }

    pub(super) fn with_deepseek41_profile(mut self, profile: Deepseek41Profile) -> Self {
        self.deepseek41_profile = Some(profile);
        self
    }

    /// Stage one GGUF metadata KV pair. Written in insertion order
    /// during [`begin_write`].
    pub fn add_metadata(&mut self, key: String, value: MetaValue) {
        self.metadata.push((key, value));
    }

    /// Plan every tensor in one batch.
    ///
    /// Runs the policy pre-pass (counts `n_attention_wv` / `n_ffn_down`
    /// / `n_ffn_gate` / `n_ffn_up` so QsState has them populated before
    /// per-tensor `target_for`), then walks `entries` in order, picking
    /// a `ggml_type` per tensor and recording it.
    ///
    /// **Metadata-only** — no F32 / payload bytes touched. After this
    /// returns, the caller can begin writing; payload bytes are then
    /// pulled in via `stream_tensor` one tensor at a time.
    ///
    /// Per [[feedback-no-loop-suppression-2026-05-17]]: every typed
    /// policy / quantizer error surfaces here, before any GGUF bytes
    /// are emitted. Clean failure mode — no partial files.
    pub fn plan_tensors(&mut self, entries: Vec<PlanEntry>) -> Result<(), OrchestratorError> {
        if !self.planned.is_empty() {
            return Err(OrchestratorError::StreamProtocol(format!(
                "plan_tensors called twice (already planned {} tensors)",
                self.planned.len()
            )));
        }

        // -----------------------------------------------------------------
        // Compute a canonical visit-order permutation for the policy walk
        // (does NOT reorder `entries` itself — the caller's `stream_tensor`
        // protocol uses input-order indices and we preserve that).
        //
        // The canonical quantizer visits tensors in GGUF storage order
        // which `convert_hf_to_gguf.py` emits as: globals → blk.0.* → blk.1.*
        // → ... → blk.<n_layer-1>.* (numeric layer, name-sorted within each).
        // hf2q's HfModelSource iterates HF safetensors v0.3 in **lexical name
        // order**: blk.0, blk.1, blk.10, blk.11, ..., blk.19, blk.2, ...
        //
        // The mismatch is benign for the WRITE side (the peer loads by name),
        // but `target_for` advances `qs.i_attention_wv` per visit and the
        // Q5_K_M attn_v branch at `standard_policy.rs:556` uses that counter
        // DIRECTLY (no `layer_info` parsing).
        // So a lexical visit order makes `use_more_bits(visit_count, n_layer)`
        // fire on the wrong layer indices — measured as 12 attn_v Q5_K↔Q6_K
        // swaps vs canonical on Gemma 4 26B Q5_K_M (docs §10.2).
        //
        // Fix: compute the canonical-order permutation, run the policy walk
        // in that order so qs counters advance canonically, then un-permute
        // `self.planned` back to input order. Result: `planned[i]` still
        // matches `entries[i]` (stream protocol intact), but the ggml_type
        // assignments byte-match canonical for every tensor.
        // -----------------------------------------------------------------
        fn canonical_sort_key(name: &str) -> (u32, u32, &str) {
            if let Some(rest) = name.strip_prefix("blk.") {
                if let Some(dot) = rest.find('.') {
                    if let Ok(n) = rest[..dot].parse::<u32>() {
                        return (1, n, name);
                    }
                }
            }
            (0, 0, name)
        }
        let mut canonical_order: Vec<usize> = (0..entries.len()).collect();
        canonical_order.sort_by(|&a, &b| {
            canonical_sort_key(&entries[a].name).cmp(&canonical_sort_key(&entries[b].name))
        });

        // -----------------------------------------------------------------
        // Pre-pass: count attn_v tensors and hardcode n_ffn_{down,gate,up}
        // to hparams.n_layer.
        //
        // Canonical quantize-state counter seeding:
        //   - attn_v counter is INCREMENTED per visited attn_v-like tensor
        //   - ffn_{down,gate,up} counters are HARDCODED to `n_layer`
        //
        // The hardcode matters for MoE arches where both `<L>.ffn_down.weight`
        // AND `<L>.ffn_down_exps.weight` classify as `TensorCategory::FfnDown`.
        // Counting tensors would double the denominator (e.g., 60 instead of
        // 30 for a Gemma 4 26B MoE with 30 layers), causing `use_more_bits`
        // to land on the wrong layer indices — measured 1.188× perplexity
        // regression vs canonical on Gemma 4 26B Q5_K_M (see
        // `docs/adr/033-real-model-findings/2026-05-19-quality-equivalence-gemma4-26b.md`
        // §8 for the diagnosis trace).
        //
        // The counters do NOT count vision/audio tensors — those skip
        // the policy entirely and don't increment any `i_*` counter.
        // -----------------------------------------------------------------
        let mut n_attention_wv: i32 = 0;
        for e in &entries {
            if is_vision_tensor_pattern(&e.name) || is_audio_tensor_pattern(&e.name) {
                continue;
            }
            if TensorCategory::classify(&e.name).is_attn_v() {
                n_attention_wv += 1;
            }
        }

        let mut qs = QsState::new(self.ftype, self.arch, LlmType::Other, self.hparams);
        qs.has_imatrix = self.imatrix.is_some();
        qs.n_attention_wv = n_attention_wv;
        qs.n_ffn_down = self.hparams.n_layer as i32;
        qs.n_ffn_gate = self.hparams.n_layer as i32;
        qs.n_ffn_up = self.hparams.n_layer as i32;
        // Canonical seeding: has_tied_embeddings starts true and is cleared when
        // `output.weight` is observed in the model. Without this clear,
        // non-tied models (those with a real output.weight tensor)
        // incorrectly promote token_embd.weight via the Output/tied
        // branch in StandardPolicy::target_for at standard_policy.rs:411.
        // Detection: scan the plan's entries for an "output.weight" name.
        if entries.iter().any(|e| e.name == "output.weight") {
            qs.has_tied_embeddings = false;
        }

        let policy = StandardPolicy::new();

        // Per-tensor: pick ggml_type. Payload size is also recorded for
        // stream-time validation. No payload bytes consumed here.
        //
        // Policy walk runs in CANONICAL order (so qs counters advance to
        // match the peer), but results are stored in `planned[]` indexed
        // by the input position so `stream_tensor(i, data)` semantics are
        // unchanged. See top-of-function note about `canonical_order`.
        let mut planned: Vec<Option<PlannedTensor>> = (0..entries.len()).map(|_| None).collect();
        for &orig_idx in &canonical_order {
            let e = &entries[orig_idx];
            let dims_gguf: Vec<u64> = e.shape.iter().map(|&d| d as u64).collect();
            let expected_numel = e.shape.iter().try_fold(1usize, |count, &dim| {
                count.checked_mul(dim).ok_or(SplitPlanError::SizeOverflow)
            })?;
            let n_per_row = *e.shape.first().filter(|&&dim| dim != 0).ok_or_else(|| {
                SplitPlanError::InvalidTensor { name: e.name.clone() }
            })?;

            // MTP-layer override: canonical `convert_hf_to_gguf.py:base.py:821-851`
            // applies F32-keep for ffn_gate_inp/ffn_gate_inp_shexp via
            // `match_model_tensor_name(name, FFN_GATE_INP, bid)` which returns
            // False when `bid >= n_text_layers` (MTP layer is not in the arch's
            // per-layer FFN_GATE_INP tensor map). The F32 override therefore
            // doesn't apply on MTP layers, and the tensor falls through to F16
            // default storage (base.py:875). Mirror this here.
            let is_mtp_layer = self.hparams.n_mtp_layers > 0
                && e.layer_index
                    .map(|li| li >= (self.hparams.n_layer - self.hparams.n_mtp_layers) as usize)
                    .unwrap_or(false);
            let mtp_ffn_gate_inp_demote = is_mtp_layer
                && (e.name.contains("ffn_gate_inp.weight")
                    || e.name.contains("ffn_gate_inp_shexp.weight"));

            if self.ftype == GgufFtype::MostlyMXFP4_MOE
                && self.apex_policy.is_none()
                && e.name.ends_with("_exps.weight")
                && e.shape.len() == 3 && e.shape[2] > 1
                && e.source_dtype != SourceDtype::Mxfp4E2M1
            {
                return Err(OrchestratorError::StreamProtocol(format!(
                    "tensor `{}`: MXFP4 routed experts require original packed E2M1/E8M0, not {:?}",
                    e.name, e.source_dtype
                )));
            }
            let ggml_type = if let Some(profile) = self.deepseek41_profile {
                profile.storage(e, n_per_row)?
            } else if self.arch == ArchName::Deepseek41
                && e.name == "per_layer_token_embd.weight"
                && self.engram_encoding.is_some()
            {
                let encoding = self.engram_encoding.expect("explicit encoding");
                let ty = encoding.ggml_type();
                if e.shape.len() != 2 || n_per_row % ty.block_size() != 0 {
                    return Err(QuantizeError::NotBlockAligned {
                        ggml_type: ty, n_per_row, block_size: ty.block_size(),
                    }.into());
                }
                if ty == GgmlType::MXFP8 && e.source_dtype != SourceDtype::Fp8E4M3 {
                    return Err(crate::convert::source_reader::SourceError::InvalidDeepseek41(
                        "MXFP8 Engram output requires original FP8 E4M3/E8M0 source".into(),
                    ).into());
                }
                ty
            } else if matches!(e.source_dtype, SourceDtype::I32 | SourceDtype::I64) {
                // Hash routing is a lookup table, not a float weight.
                GgmlType::I32
            } else if self.ftype == GgufFtype::AllF32 && self.apex_policy.is_none() {
                // Float-only conversion must not enter quantized head/embedding
                // promotion or the modality defaults below.
                GgmlType::F32
            } else if is_vision_tensor_pattern(&e.name)
                || is_audio_tensor_pattern(&e.name)
                || mtp_ffn_gate_inp_demote
            {
                // Vision / audio modality gate. Canonical's
                // MmprojModel.tensor_force_quant (base.py) returns:
                //   - F16 if ftype == MOSTLY_F16 and name in
                //     {.patch_embd.weight, .patch_merger.weight}
                //   - F32 otherwise for patch_embd/patch_merger
                //   - default False (no force) for other tensors → then
                //     n_dims<2 / substring rules apply per
                //     `tensor_allows_quantization` (llama-quant.cpp:285+)
                //
                // hf2q's rule: vision tensors that match F32-keep
                // patterns (1-D scalars, *_norm.weight, .position_embd,
                // etc.) STAY F32. The exception is .patch_embd which
                // gets F16 when the current ftype is f16 (matches
                // canonical's tensor_force_quant intent).
                // mtp_ffn_gate_inp_demote stays F16 unconditionally
                // (per canonical base.py:875).
                if mtp_ffn_gate_inp_demote {
                    GgmlType::F16
                } else if is_f32_keep_tensor(&e.name, e.shape.len())
                    && !e.name.contains(".patch_embd")
                {
                    GgmlType::F32
                } else {
                    GgmlType::F16
                }
            } else if (self.arch == ArchName::Deepseek41
                && ((e.source_dtype == SourceDtype::F32 && !e.name.ends_with("_exps.weight"))
                    || e.name.ends_with(".engram_gate.weight")))
                || is_f32_keep_tensor(&e.name, e.shape.len()) {
                // F32-keep gate — emit the F32 row-major payload as-is.
                // See `is_f32_keep_tensor` doc for the rule list.
                GgmlType::F32
            } else {
                let tref = TensorRef {
                    name: &e.name,
                    shape: &e.shape,
                    source_dtype: e.source_dtype,
                    arch: self.arch,
                    layer_index: e.layer_index,
                };
                let category = TensorCategory::classify(&e.name);
                // Branch on policy: ApexPolicy if `--quant apex-<tier>`,
                // else StandardPolicy. Both feed through
                // `tensor_type_fallback` for shape misalignment.
                match &self.apex_policy {
                    Some(ap) => {
                        let picked = ap.target_for(&tref)?;
                        tensor_type_fallback(picked, tref.n_per_row())?
                    }
                    None => {
                        let picked = policy.target_for(&mut qs, &tref, category)?;
                        if self.deepseek4_agentic_q2 {
                            let promoted =
                                Deepseek4AgenticQ2Policy::new().target_for(&tref, picked);
                            tensor_type_fallback(promoted, tref.n_per_row())?
                        } else {
                            picked
                        }
                    }
                }
            };
            if ggml_type == GgmlType::MXFP4 && e.source_dtype != SourceDtype::Mxfp4E2M1 {
                return Err(OrchestratorError::StreamProtocol(format!(
                    "tensor `{}`: MXFP4 output requires original packed E2M1/E8M0 source; float MXFP4 encoding is unsupported",
                    e.name
                )));
            }

            planned[orig_idx] = Some(PlannedTensor {
                name: e.name.clone(),
                dims_gguf,
                ggml_type,
                expected_numel,
                n_per_row,
                f32_intermediate: self.arch == ArchName::Deepseek41,
                raw_mxfp4: ggml_type == GgmlType::MXFP4,
            });
        }
        if (self.engram_encoding.is_some() || self.deepseek41_profile.is_some())
            && !entries.iter().any(|entry| entry.name == "per_layer_token_embd.weight")
        {
            return Err(crate::convert::source_reader::SourceError::InvalidDeepseek41(
                "explicit Engram selector requires configured source tables".into(),
            ).into());
        }

        // Every orig_idx in 0..entries.len() appears in canonical_order
        // exactly once (it's a permutation), so every slot is Some.
        self.planned = planned
            .into_iter()
            .map(|p| p.expect("permutation covers all indices"))
            .collect();
        if let Some(table) = self.planned.iter().find(|entry|
            entry.name == "per_layer_token_embd.weight"
                && matches!(entry.ggml_type, GgmlType::MXFP8 | GgmlType::Q8_0 | GgmlType::Q6_K | GgmlType::Q5_K))
        {
            let encoding = if table.ggml_type == GgmlType::MXFP8 {
                "mxfp8_e4m3_e8m0_32"
            } else {
                table.ggml_type.name()
            };
            self.metadata.push(("deepseek41.engram.encoding".into(), MetaValue::String(encoding.into())));
        }
        Ok(())
    }

    /// Exact, lossless drafter storage. No base quant policy or F16 roundtrip.
    pub(crate) fn plan_dspark_tensors(
        &mut self,
        entries: Vec<(PlanEntry, GgmlType)>,
    ) -> Result<(), OrchestratorError> {
        if !self.planned.is_empty() {
            return Err(OrchestratorError::StreamProtocol("drafter already planned".into()));
        }
        for (entry, ggml_type) in entries {
            let n_per_row = *entry.shape.first().filter(|&&n| n > 0)
                .ok_or(SplitPlanError::SizeOverflow)?;
            let expected_numel = entry.shape.iter().try_fold(1usize, |a, &b|
                a.checked_mul(b).filter(|_| b > 0).ok_or(SplitPlanError::SizeOverflow))?;
            if n_per_row % ggml_type.block_size() != 0
                || !matches!(ggml_type, GgmlType::F32 | GgmlType::BF16 | GgmlType::MXFP4)
                || (ggml_type == GgmlType::MXFP4 && entry.source_dtype != SourceDtype::Mxfp4E2M1) {
                return Err(OrchestratorError::StreamProtocol("invalid lossless drafter storage".into()));
            }
            self.planned.push(PlannedTensor {
                name: entry.name,
                dims_gguf: entry.shape.into_iter().map(|n| n as u64).collect(),
                ggml_type, expected_numel, n_per_row,
                f32_intermediate: true,
                raw_mxfp4: ggml_type == GgmlType::MXFP4,
            });
        }
        Ok(())
    }

    /// Number of planned tensors. Zero before `plan_tensors` runs.
    pub fn planned_count(&self) -> usize {
        self.planned.len()
    }

    /// Re-run the exact planned storage encoder for one complete tensor and
    /// derive the same evidence that the streaming writer records. Persisted
    /// receipt verification uses this method so codec selection, the F16
    /// roundtrip, and payload bytes come from current production policy/code,
    /// never from the untrusted sidecar.
    #[allow(dead_code)] // persisted Dynamic evidence replay is staged behind D2b
    pub(crate) fn reproduce_tensor_write_evidence(
        &self,
        tensor_idx: usize,
        data: &[f32],
        relative_payload_offset: u64,
    ) -> Result<TensorWriteEvidence, OrchestratorError> {
        let planned = self.planned.get(tensor_idx).ok_or_else(|| {
            OrchestratorError::StreamProtocol(format!(
                "reproduce_tensor_write_evidence: idx {tensor_idx} out of range"
            ))
        })?;
        if data.len() != planned.expected_numel {
            return Err(OrchestratorError::StreamProtocol(format!(
                "reproduce_tensor_write_evidence: tensor `{}` data length {} != planned numel {}",
                planned.name,
                data.len(),
                planned.expected_numel
            )));
        }
        if self.imatrix.is_some() {
            return Err(OrchestratorError::StreamProtocol(
                "stored-evidence v1 replay does not admit imatrix state".into(),
            ));
        }
        let (payload, f16_roundtrip) = encode_planned_tensor_payload(planned, data, 0, None)?;
        let mut converted_hasher = Sha256::new();
        for value in data {
            converted_hasher.update(value.to_bits().to_le_bytes());
        }
        let mut logical_shape = planned.dims_gguf.clone();
        logical_shape.reverse();
        let converted_logical_f32_sha256 =
            crate::core::provenance::tensor_execution::logical_f32_sha256(&logical_shape, data)
                .map_err(|error| OrchestratorError::StreamProtocol(error.to_string()))?;
        let (f16_roundtrip_f32_bytes_sha256, f16_roundtrip_logical_f32_sha256) =
            if let Some(roundtrip) = f16_roundtrip.as_ref() {
                let mut bytes_hasher = Sha256::new();
                for value in roundtrip {
                    bytes_hasher.update(value.to_bits().to_le_bytes());
                }
                (
                    Some(hex::encode(bytes_hasher.finalize())),
                    Some(
                        crate::core::provenance::tensor_execution::logical_f32_sha256(
                            &logical_shape,
                            roundtrip,
                        )
                        .map_err(|error| OrchestratorError::StreamProtocol(error.to_string()))?,
                    ),
                )
            } else {
                (None, None)
            };
        Ok(TensorWriteEvidence {
            plan_index: tensor_idx,
            tensor_name: planned.name.clone(),
            dims_gguf_innermost_first: planned.dims_gguf.clone(),
            ggml_type: planned.ggml_type,
            converted_f32_bytes_sha256: hex::encode(converted_hasher.finalize()),
            converted_logical_f32_sha256,
            f16_roundtrip_f32_bytes_sha256,
            f16_roundtrip_logical_f32_sha256,
            payload_sha256: hex::encode(Sha256::digest(&payload)),
            payload_bytes: u64::try_from(payload.len()).map_err(|_| {
                OrchestratorError::StreamProtocol(format!(
                    "tensor `{}` payload length is not representable",
                    planned.name
                ))
            })?,
            relative_payload_offset,
        })
    }

    /// Calculate exact payload bytes for the current metadata-only plan.
    pub fn planned_size_summary(&self) -> Result<PlannedSizeSummary, OrchestratorError> {
        let mut payload_bytes = 0u64;
        let mut aligned_payload_bytes = 0u64;
        let mut by_type: HashMap<GgmlType, (usize, u64)> = HashMap::new();

        for tensor in &self.planned {
            if tensor.n_per_row == 0 || tensor.expected_numel % tensor.n_per_row != 0 {
                return Err(OrchestratorError::StreamProtocol(format!(
                    "planned tensor `{}` has invalid numel/row shape {}/{}",
                    tensor.name, tensor.expected_numel, tensor.n_per_row
                )));
            }
            let rows = tensor.expected_numel / tensor.n_per_row;
            let bytes = rows
                .checked_mul(tensor.ggml_type.row_size(tensor.n_per_row))
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    OrchestratorError::StreamProtocol(format!(
                        "planned payload size overflow for `{}`",
                        tensor.name
                    ))
                })?;
            payload_bytes = payload_bytes.checked_add(bytes).ok_or_else(|| {
                OrchestratorError::StreamProtocol("planned payload total overflow".into())
            })?;
            let aligned = bytes
                .checked_add(31)
                .map(|value| value & !31)
                .ok_or_else(|| {
                    OrchestratorError::StreamProtocol("planned aligned payload overflow".into())
                })?;
            aligned_payload_bytes =
                aligned_payload_bytes.checked_add(aligned).ok_or_else(|| {
                    OrchestratorError::StreamProtocol("planned aligned total overflow".into())
                })?;
            let entry = by_type.entry(tensor.ggml_type).or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.checked_add(bytes).ok_or_else(|| {
                OrchestratorError::StreamProtocol("planned per-type total overflow".into())
            })?;
        }

        let mut by_type: Vec<_> = by_type
            .into_iter()
            .map(
                |(ggml_type, (tensor_count, payload_bytes))| PlannedTypeSize {
                    ggml_type,
                    tensor_count,
                    payload_bytes,
                },
            )
            .collect();
        by_type.sort_by_key(|entry| entry.ggml_type.name());

        Ok(PlannedSizeSummary {
            tensor_count: self.planned.len(),
            payload_bytes,
            aligned_payload_bytes,
            by_type,
        })
    }

    /// Exact final GGUF length for the metadata and tensor plan, including
    /// the header, tensor-info table, and every required alignment byte.
    pub fn planned_output_bytes(&self) -> Result<u64, OrchestratorError> {
        let payload = self.planned_size_summary()?.aligned_payload_bytes;
        let mut writer = GgufWriter::new(SizingSink::default());
        writer.write_header(self.planned.len() as u64, self.metadata.len() as u64)?;
        for (key, value) in &self.metadata {
            writer.write_metadata_kv(key, value)?;
        }
        for tensor in &self.planned {
            writer.reserve_tensor_info(&tensor.name, &tensor.dims_gguf, tensor.ggml_type)?;
        }
        writer.pad_to_alignment()?;
        writer
            .into_inner()
            .position
            .checked_add(payload)
            .ok_or_else(|| OrchestratorError::StreamProtocol("planned GGUF size overflow".into()))
    }

    /// Open the GGUF writer in streaming mode.
    ///
    /// Writes the GGUF header, every staged KV pair, every tensor-info
    /// reservation (with placeholder offsets), and pads to alignment.
    /// Returns a [`StreamingWriter`] that holds the underlying sink +
    /// the plan; callers then push one tensor's F32 data at a time via
    /// [`StreamingWriter::stream_tensor`] in plan order.
    ///
    /// Per the lifecycle contract: `plan_tensors` MUST be called first.
    /// Calling `begin_write` with zero planned tensors writes a
    /// header-only GGUF (acceptance test 4).
    pub fn begin_write<W: Write + Seek>(
        self,
        writer: W,
    ) -> Result<StreamingWriter<W>, OrchestratorError> {
        self.begin_write_internal(writer, false)
    }

    /// Evidence-producing writer. Ordinary conversion uses [`begin_write`]
    /// and pays no hashing cost; only the explicit D2b path enables these
    /// incremental provenance hashes.
    pub(crate) fn begin_write_with_evidence<W: Write + Seek>(
        self,
        writer: W,
    ) -> Result<StreamingWriter<W>, OrchestratorError> {
        self.begin_write_internal(writer, true)
    }

    fn begin_write_internal<W: Write + Seek>(
        self,
        writer: W,
        capture_evidence: bool,
    ) -> Result<StreamingWriter<W>, OrchestratorError> {
        let Self {
            metadata,
            planned,
            imatrix,
            imatrix_segments,
            ..
        } = self;

        let mut w = GgufWriter::new(writer);
        w.write_header(planned.len() as u64, metadata.len() as u64)?;

        for (k, v) in &metadata {
            w.write_metadata_kv(k, v)?;
        }

        // Reserve every tensor-info entry (placeholder offsets — filled
        // by `finalize` via seek-back). Per ADR-033 §P2: this is the
        // exact ordering the seek-back writer requires (all info entries
        // BEFORE pad_to_alignment BEFORE the first payload).
        for p in &planned {
            w.reserve_tensor_info(&p.name, &p.dims_gguf, p.ggml_type)?;
        }

        w.pad_to_alignment()?;

        Ok(StreamingWriter {
            writer: Storage::Single(w),
            planned,
            next_idx: 0,
            active_chunks: None,
            completed_tensor_evidence: capture_evidence.then(Vec::new),
            imatrix,
            imatrix_segments,
            coverage_quantized: 0,
            coverage_with_imatrix: 0,
            coverage_missing: Vec::new(),
        })
    }
}

/// Streaming GGUF writer returned by [`ConvertOrchestrator::begin_write`].
///
/// Owns the underlying sink + the plan. Ordinary tensors may use one
/// `stream_tensor` call. Fused tensors use row-aligned chunks so peak
/// working memory is `max_chunk_elements × 4` for the caller buffer,
/// the same-sized F16-roundtrip F32 buffer, and one chunk payload.
pub struct StreamingWriter<W: Write + Seek> {
    writer: Storage<W>,
    planned: Vec<PlannedTensor>,
    next_idx: usize,
    active_chunks: Option<ActiveTensorChunks>,
    completed_tensor_evidence: Option<Vec<TensorWriteEvidence>>,
    /// ADR-033 §P4b — optional imatrix data for per-tensor row-importance
    /// weighting at `quantizer.quantize`. Looked up per tensor by name in
    /// `tensor_imatrix`. None for non-i-tier convert runs.
    imatrix: Option<crate::quantize::imatrix::ImatrixData>,
    imatrix_segments: Vec<BoundImatrixSegment>,
    /// ADR-033 §P4b coverage tracker — accumulated across `stream_tensor`
    /// calls when an imatrix is attached. Emitted at `finalize` so the
    /// operator can audit how completely the imatrix covered the
    /// quantized tensors (a partial imatrix-collection run silently
    /// quantizes some tensors without calibration; this surfaces that).
    coverage_quantized: usize,
    coverage_with_imatrix: usize,
    coverage_missing: Vec<String>,
}

#[derive(Debug)]
struct ActiveTensorChunks {
    tensor_idx: usize,
    total_elements: usize,
    chunk_count: usize,
    max_chunk_elements: usize,
    max_input_f32_bytes: usize,
    max_f16_roundtrip_f32_bytes: usize,
    max_quantized_payload_bytes: usize,
    max_working_vec_bytes: usize,
    raw_mxfp4: bool,
    converted_f32_bytes_hasher: Option<Sha256>,
    converted_logical_f32_hasher: Option<LogicalF32Hasher>,
    f16_roundtrip_f32_bytes_hasher: Option<Sha256>,
    f16_roundtrip_logical_f32_hasher: Option<LogicalF32Hasher>,
    payload_hasher: Option<Sha256>,
    payload_bytes: usize,
    imatrix: Option<Vec<f32>>,
}

/// Exact byte evidence captured at the authoritative conversion/write seam.
///
/// These hashes are accumulated incrementally, preserving the streaming
/// memory bound. Raw-byte hashes cover the little-endian F32 stream, while
/// logical hashes additionally frame the exact outermost-first shape.
/// Quantized tensors bind the canonical F16-to-F32 roundtrip consumed by the
/// quantizer. The payload hash covers exactly the bytes handed to the GGUF
/// writer, before alignment padding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TensorWriteEvidence {
    pub(crate) plan_index: usize,
    pub(crate) tensor_name: String,
    pub(crate) dims_gguf_innermost_first: Vec<u64>,
    pub(crate) ggml_type: GgmlType,
    pub(crate) converted_f32_bytes_sha256: String,
    pub(crate) converted_logical_f32_sha256: String,
    pub(crate) f16_roundtrip_f32_bytes_sha256: Option<String>,
    pub(crate) f16_roundtrip_logical_f32_sha256: Option<String>,
    pub(crate) payload_sha256: String,
    pub(crate) payload_bytes: u64,
    pub(crate) relative_payload_offset: u64,
}

/// Observable bound receipt for one chunk-streamed tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorChunkStats {
    pub total_elements: usize,
    pub chunk_count: usize,
    pub max_chunk_elements: usize,
    pub max_input_f32_bytes: usize,
    pub max_f16_roundtrip_f32_bytes: usize,
    pub max_quantized_payload_bytes: usize,
    pub max_working_vec_bytes: usize,
}

impl<W: Write + Seek> StreamingWriter<W> {
    fn update_f32_hasher(hasher: &mut Sha256, values: &[f32]) {
        for value in values {
            hasher.update(value.to_le_bytes());
        }
    }

    /// ADR-033 §P4b — look up the per-tensor row-importance vector for
    /// `tensor_name` from the attached imatrix.
    ///
    /// Returns:
    /// - `Ok(Some(weights))` — imatrix has an entry for this tensor and
    ///   shapes match; the slice is the per-tensor importance vector
    ///   ready to feed `quantizer.quantize(..., Some(&weights))`.
    /// - `Ok(None)` — either no imatrix attached, or the tensor wasn't
    ///   intercepted during collection (legitimate gap; the quantizer
    ///   runs without calibration for this tensor). The caller may log
    ///   this as a coverage warning at finalize time.
    /// - `Err(ImatrixError::ApplyShapeMismatch)` — imatrix has an entry
    ///   for this tensor BUT the recorded `n_per_row` doesn't match the
    ///   model's. Hard error per the no-silent-fallback rule — wrong
    ///   imatrix file is worse than no imatrix because mis-calibration
    ///   biases the quantization in the wrong direction.
    ///
    /// Dense weights retain their existing raw-sum behavior. MoE weights
    /// remain expert-major, normalized by each expert's own count as in
    /// the peer's GGUF imatrix loader. Unobserved experts receive unit
    /// weights, exactly as in the pinned peer; experts are never averaged.
    fn tensor_imatrix(
        &self,
        tensor_name: &str,
        n_per_row: usize,
    ) -> Result<Option<Vec<f32>>, crate::quantize::imatrix::ImatrixError> {
        let Some(data) = self.imatrix.as_ref() else {
            return Ok(None);
        };
        let Some(acc) = data.loaded.accumulator(tensor_name) else {
            return Ok(None);
        };
        if acc.n_per_row != n_per_row {
            // Hard error — wrong imatrix file.
            return Err(crate::quantize::imatrix::ImatrixError::ApplyShapeMismatch {
                tensor: tensor_name.to_string(),
                imatrix_n_per_row: acc.n_per_row,
                model_n_per_row: n_per_row,
            });
        }
        if acc.n_mat == 0 || acc.values.is_empty() {
            return Ok(None);
        }
        if acc.n_mat == 1 {
            // Dense — `values` is already shaped [n_per_row].
            return Ok(Some(acc.values[..n_per_row].to_vec()));
        }
        let mut weights = acc.values.clone();
        for (expert, values) in weights.chunks_exact_mut(n_per_row).enumerate() {
            let count = acc.counts[expert] as f32;
            if count > 0.0 {
                for value in values {
                    *value /= count;
                }
            } else {
                values.fill(1.0);
            }
        }
        Ok(Some(weights))
    }

    /// Number of tensors remaining to stream.
    pub fn tensors_remaining(&self) -> usize {
        self.planned.len() - self.next_idx
    }

    /// Total number of planned tensors (constant for the lifetime of
    /// the writer).
    pub fn planned_count(&self) -> usize {
        self.planned.len()
    }

    pub(crate) fn uses_raw_mxfp4(&self, tensor_idx: usize) -> bool {
        self.planned[tensor_idx].raw_mxfp4
    }

    fn validate_next_tensor(
        &self,
        tensor_idx: usize,
        caller: &str,
    ) -> Result<(), OrchestratorError> {
        if tensor_idx >= self.planned.len() {
            return Err(OrchestratorError::StreamProtocol(format!(
                "{caller}: idx {tensor_idx} out of range (planned {})",
                self.planned.len()
            )));
        }
        if tensor_idx != self.next_idx {
            return Err(OrchestratorError::StreamProtocol(format!(
                "{caller}: out-of-order call (got idx {tensor_idx}, expected {})",
                self.next_idx
            )));
        }
        Ok(())
    }

    /// Begin streaming one planned tensor as row-aligned F32 chunks.
    /// At most one tensor may be active and tensors remain strictly in
    /// plan order.
    pub fn begin_tensor_chunks(&mut self, tensor_idx: usize) -> Result<(), OrchestratorError> {
        self.begin_chunks(tensor_idx, false)
    }

    fn begin_chunks(&mut self, tensor_idx: usize, raw_mxfp4: bool) -> Result<(), OrchestratorError> {
        self.validate_next_tensor(tensor_idx, "begin_tensor_chunks")?;
        if let Some(active) = self.active_chunks.as_ref() {
            return Err(OrchestratorError::StreamProtocol(format!(
                "begin_tensor_chunks: tensor {} is already active",
                active.tensor_idx
            )));
        }

        let p = &self.planned[tensor_idx];
        let raw_payload = p.raw_mxfp4 || p.ggml_type == GgmlType::MXFP8;
        if raw_payload != raw_mxfp4 || (raw_payload && self.completed_tensor_evidence.is_some()) {
            return Err(OrchestratorError::StreamProtocol(format!(
                "tensor `{}`: original-byte and F32 evidence/stream lanes cannot be mixed", p.name
            )));
        }
        let quantized = !raw_mxfp4 && !matches!(
            p.ggml_type,
            GgmlType::F16 | GgmlType::BF16 | GgmlType::F32 | GgmlType::I32
        );
        let capture_evidence = self.completed_tensor_evidence.is_some();
        let mut logical_shape = p.dims_gguf.clone();
        logical_shape.reverse();
        let converted_logical_f32_hasher = capture_evidence
            .then(|| LogicalF32Hasher::new(&logical_shape))
            .transpose()
            .map_err(|error| {
                OrchestratorError::StreamProtocol(format!(
                    "begin_tensor_chunks: tensor `{}` has invalid logical shape: {error}",
                    p.name
                ))
            })?;
        let f16_roundtrip_logical_f32_hasher = (quantized && capture_evidence)
            .then(|| LogicalF32Hasher::new(&logical_shape))
            .transpose()
            .map_err(|error| {
                OrchestratorError::StreamProtocol(format!(
                    "begin_tensor_chunks: tensor `{}` has invalid roundtrip shape: {error}",
                    p.name
                ))
            })?;
        let imatrix = if quantized {
            self.tensor_imatrix(&p.name, p.n_per_row)?
        } else {
            None
        };
        if let Some(weights) = imatrix.as_ref() {
            let model_n_mat = p.dims_gguf.get(2).copied().unwrap_or(1) as usize;
            let imatrix_n_mat = weights.len() / p.n_per_row;
            if imatrix_n_mat != model_n_mat {
                return Err(crate::quantize::imatrix::ImatrixError::ApplyExpertMismatch {
                    tensor: p.name.clone(),
                    imatrix_n_mat,
                    model_n_mat,
                }.into());
            }
        }
        self.writer.begin_tensor_payload(tensor_idx, &self.planned)?;
        if quantized {
            self.coverage_quantized += 1;
            if imatrix.is_some() || self.imatrix_segments.iter().any(|s| s.tensor_idx == tensor_idx) {
                self.coverage_with_imatrix += 1;
            } else if self.imatrix.is_some() {
                self.coverage_missing.push(p.name.clone());
            }
        }
        self.active_chunks = Some(ActiveTensorChunks {
            tensor_idx,
            total_elements: 0,
            chunk_count: 0,
            max_chunk_elements: 0,
            max_input_f32_bytes: 0,
            max_f16_roundtrip_f32_bytes: 0,
            max_quantized_payload_bytes: 0,
            max_working_vec_bytes: 0,
            raw_mxfp4,
            converted_f32_bytes_hasher: capture_evidence.then(Sha256::new),
            converted_logical_f32_hasher,
            f16_roundtrip_f32_bytes_hasher: (quantized && capture_evidence).then(Sha256::new),
            f16_roundtrip_logical_f32_hasher,
            payload_hasher: capture_evidence.then(Sha256::new),
            payload_bytes: 0,
            imatrix,
        });
        Ok(())
    }

    /// Quantize and write one complete-row chunk of the active tensor.
    /// The temporary F16-roundtrip and quantized buffers are bounded by
    /// this chunk, then dropped before the caller materializes the next.
    pub fn stream_tensor_chunk(
        &mut self,
        tensor_idx: usize,
        data: &[f32],
    ) -> Result<(), OrchestratorError> {
        let active = self.active_chunks.as_ref().ok_or_else(|| {
            OrchestratorError::StreamProtocol(format!(
                "stream_tensor_chunk: tensor {tensor_idx} was not begun"
            ))
        })?;
        if active.tensor_idx != tensor_idx {
            return Err(OrchestratorError::StreamProtocol(format!(
                "stream_tensor_chunk: tensor {tensor_idx} does not match active tensor {}",
                active.tensor_idx
            )));
        }
        if active.raw_mxfp4 {
            return Err(OrchestratorError::StreamProtocol(
                "F32 chunks cannot enter the raw MXFP4 lane".into(),
            ));
        }
        if data.is_empty() {
            return Err(OrchestratorError::StreamProtocol(format!(
                "stream_tensor_chunk: tensor `{}` received an empty chunk",
                self.planned[tensor_idx].name
            )));
        }

        let p = &self.planned[tensor_idx];
        if data.len() % p.n_per_row != 0 {
            return Err(OrchestratorError::StreamProtocol(format!(
                "stream_tensor_chunk: tensor `{}` chunk length {} is not row-aligned to {}",
                p.name,
                data.len(),
                p.n_per_row
            )));
        }
        let total_elements = active
            .total_elements
            .checked_add(data.len())
            .ok_or_else(|| {
                OrchestratorError::StreamProtocol(format!(
                    "stream_tensor_chunk: tensor `{}` element count overflow",
                    p.name
                ))
            })?;
        if total_elements > p.expected_numel {
            return Err(OrchestratorError::StreamProtocol(format!(
                "stream_tensor_chunk: tensor `{}` cumulative length {} exceeds planned numel {}",
                p.name, total_elements, p.expected_numel
            )));
        }

        let (payload, f16_roundtrip) = self.encode_imatrix_chunk(
            tensor_idx, data, active.total_elements, active.imatrix.as_deref(),
        )?;

        let input_f32_bytes = data
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                OrchestratorError::StreamProtocol(format!(
                    "stream_tensor_chunk: tensor `{}` input byte count overflow",
                    p.name
                ))
            })?;
        let quantized = !matches!(
            p.ggml_type,
            GgmlType::F16 | GgmlType::BF16 | GgmlType::F32 | GgmlType::I32
        );
        let f16_roundtrip_f32_bytes = if f16_roundtrip.is_some() { input_f32_bytes } else { 0 };
        let quantized_payload_bytes = if quantized { payload.len() } else { 0 };
        // A chunk crossing an expert boundary assembles its final payload
        // while one expert's encoded segment is live. Include that bounded
        // temporary in the streaming working-vector bound.
        let expert_payload_scratch = if active.imatrix.as_ref()
            .is_some_and(|weights| weights.len() > p.n_per_row)
        {
            let expert_elements = p.n_per_row * p.dims_gguf[1] as usize;
            if data.len() > expert_elements - active.total_elements % expert_elements {
                data.len().min(expert_elements) / p.ggml_type.block_size() * p.ggml_type.type_size()
            } else {
                0
            }
        } else {
            0
        };
        let working_vec_bytes = input_f32_bytes
            .checked_add(f16_roundtrip_f32_bytes)
            .and_then(|bytes| bytes.checked_add(payload.len()))
            .and_then(|bytes| bytes.checked_add(expert_payload_scratch))
            .ok_or_else(|| {
                OrchestratorError::StreamProtocol(format!(
                    "stream_tensor_chunk: tensor `{}` working byte count overflow",
                    p.name
                ))
            })?;

        self.writer
            .write_tensor_payload_chunk(tensor_idx, &payload)?;
        let active = self
            .active_chunks
            .as_mut()
            .expect("active tensor validated above");
        if let Some(hasher) = active.converted_f32_bytes_hasher.as_mut() {
            Self::update_f32_hasher(hasher, data);
        }
        if let Some(hasher) = active.converted_logical_f32_hasher.as_mut() {
            hasher.update(data).map_err(|error| {
                OrchestratorError::StreamProtocol(format!(
                    "stream_tensor_chunk: tensor `{}` logical hash failed: {error}",
                    p.name
                ))
            })?;
        }
        if let (Some(raw_hasher), Some(logical_hasher), Some(values)) = (
            active.f16_roundtrip_f32_bytes_hasher.as_mut(),
            active.f16_roundtrip_logical_f32_hasher.as_mut(),
            f16_roundtrip.as_deref(),
        ) {
            Self::update_f32_hasher(raw_hasher, values);
            logical_hasher.update(values).map_err(|error| {
                OrchestratorError::StreamProtocol(format!(
                    "stream_tensor_chunk: tensor `{}` roundtrip logical hash failed: {error}",
                    p.name
                ))
            })?;
        }
        if let Some(hasher) = active.payload_hasher.as_mut() {
            hasher.update(&payload);
        }
        active.payload_bytes =
            active
                .payload_bytes
                .checked_add(payload.len())
                .ok_or_else(|| {
                    OrchestratorError::StreamProtocol(format!(
                        "stream_tensor_chunk: tensor `{}` payload byte count overflow",
                        p.name
                    ))
                })?;
        active.total_elements = total_elements;
        active.chunk_count += 1;
        active.max_chunk_elements = active.max_chunk_elements.max(data.len());
        active.max_input_f32_bytes = active.max_input_f32_bytes.max(input_f32_bytes);
        active.max_f16_roundtrip_f32_bytes = active
            .max_f16_roundtrip_f32_bytes
            .max(f16_roundtrip_f32_bytes);
        active.max_quantized_payload_bytes = active
            .max_quantized_payload_bytes
            .max(quantized_payload_bytes);
        active.max_working_vec_bytes = active.max_working_vec_bytes.max(working_vec_bytes);
        Ok(())
    }

    /// Finish the active tensor after validating its exact planned
    /// element and payload lengths.
    pub fn finish_tensor_chunks(
        &mut self,
        tensor_idx: usize,
    ) -> Result<TensorChunkStats, OrchestratorError> {
        let active = self.active_chunks.as_ref().ok_or_else(|| {
            OrchestratorError::StreamProtocol(format!(
                "finish_tensor_chunks: tensor {tensor_idx} was not begun"
            ))
        })?;
        if active.tensor_idx != tensor_idx {
            return Err(OrchestratorError::StreamProtocol(format!(
                "finish_tensor_chunks: tensor {tensor_idx} does not match active tensor {}",
                active.tensor_idx
            )));
        }
        let expected = self.planned[tensor_idx].expected_numel;
        if active.total_elements != expected {
            return Err(OrchestratorError::StreamProtocol(format!(
                "finish_tensor_chunks: tensor `{}` received {} elements, expected {}",
                self.planned[tensor_idx].name, active.total_elements, expected
            )));
        }

        self.writer.finish_tensor_payload(tensor_idx)?;
        let relative_payload_offset =
            self.writer
                .tensor_payload_offset(tensor_idx)
                .ok_or_else(|| {
                    OrchestratorError::StreamProtocol(format!(
                        "finish_tensor_chunks: tensor `{}` has no committed payload offset",
                        self.planned[tensor_idx].name
                    ))
                })?;
        let mut active = self.active_chunks.take().expect("validated active tensor");
        let planned = &self.planned[tensor_idx];
        let payload_bytes = u64::try_from(active.payload_bytes).map_err(|_| {
            OrchestratorError::StreamProtocol(format!(
                "finish_tensor_chunks: tensor `{}` payload byte count is not representable",
                planned.name
            ))
        })?;
        if let Some(completed) = self.completed_tensor_evidence.as_mut() {
            let converted_raw = active.converted_f32_bytes_hasher.take().ok_or_else(|| {
                OrchestratorError::StreamProtocol(format!(
                    "finish_tensor_chunks: tensor `{}` is missing its raw evidence hasher",
                    planned.name
                ))
            })?;
            let converted_logical =
                active.converted_logical_f32_hasher.take().ok_or_else(|| {
                    OrchestratorError::StreamProtocol(format!(
                        "finish_tensor_chunks: tensor `{}` is missing its logical evidence hasher",
                        planned.name
                    ))
                })?;
            let payload = active.payload_hasher.take().ok_or_else(|| {
                OrchestratorError::StreamProtocol(format!(
                    "finish_tensor_chunks: tensor `{}` is missing its payload evidence hasher",
                    planned.name
                ))
            })?;
            completed.push(TensorWriteEvidence {
                plan_index: tensor_idx,
                tensor_name: planned.name.clone(),
                dims_gguf_innermost_first: planned.dims_gguf.clone(),
                ggml_type: planned.ggml_type,
                converted_f32_bytes_sha256: hex::encode(converted_raw.finalize()),
                converted_logical_f32_sha256: converted_logical.finalize().map_err(|error| {
                    OrchestratorError::StreamProtocol(format!(
                        "finish_tensor_chunks: tensor `{}` logical hash failed: {error}",
                        planned.name
                    ))
                })?,
                f16_roundtrip_f32_bytes_sha256: active
                    .f16_roundtrip_f32_bytes_hasher
                    .take()
                    .map(|hasher| hex::encode(hasher.finalize())),
                f16_roundtrip_logical_f32_sha256: active
                    .f16_roundtrip_logical_f32_hasher
                    .take()
                    .map(LogicalF32Hasher::finalize)
                    .transpose()
                    .map_err(|error| {
                        OrchestratorError::StreamProtocol(format!(
                            "finish_tensor_chunks: tensor `{}` roundtrip logical hash failed: {error}",
                            planned.name
                        ))
                    })?,
                payload_sha256: hex::encode(payload.finalize()),
                payload_bytes,
                relative_payload_offset,
            });
        }
        self.next_idx += 1;
        Ok(TensorChunkStats {
            total_elements: active.total_elements,
            chunk_count: active.chunk_count,
            max_chunk_elements: active.max_chunk_elements,
            max_input_f32_bytes: active.max_input_f32_bytes,
            max_f16_roundtrip_f32_bytes: active.max_f16_roundtrip_f32_bytes,
            max_quantized_payload_bytes: active.max_quantized_payload_bytes,
            max_working_vec_bytes: active.max_working_vec_bytes,
        })
    }

    /// Stream one complete tensor. This compatibility wrapper uses the
    /// same begin/chunk/finish protocol as bounded fused-expert writes.
    pub fn stream_tensor(
        &mut self,
        tensor_idx: usize,
        data: &[f32],
    ) -> Result<TensorChunkStats, OrchestratorError> {
        self.validate_next_tensor(tensor_idx, "stream_tensor")?;

        let p = &self.planned[tensor_idx];
        if data.len() != p.expected_numel {
            return Err(OrchestratorError::StreamProtocol(format!(
                "stream_tensor: tensor `{}` data length {} != planned numel {}",
                p.name,
                data.len(),
                p.expected_numel
            )));
        }
        self.begin_tensor_chunks(tensor_idx)?;
        if !data.is_empty() {
            self.stream_tensor_chunk(tensor_idx, data)?;
        }
        self.finish_tensor_chunks(tensor_idx)
    }

    /// Seek-back to fill tensor offsets and flush. Must be called after
    /// every planned tensor has been streamed; otherwise the writer
    /// surfaces `WriterError::MissingTensorPayloads` per the existing
    /// `GgufWriter::finalize` contract.
    pub fn finalize(self) -> Result<(), OrchestratorError> {
        self.finalize_inner().map(|_| ())
    }

    /// Finalize the GGUF and return exact tensor evidence only after every
    /// directory offset has been committed successfully.
    pub(crate) fn finalize_with_evidence(
        self,
    ) -> Result<Vec<TensorWriteEvidence>, OrchestratorError> {
        self.finalize_inner()?.ok_or_else(|| {
            OrchestratorError::StreamProtocol(
                "finalize_with_evidence called on an ordinary writer".into(),
            )
        })
    }

    fn finalize_inner(mut self) -> Result<Option<Vec<TensorWriteEvidence>>, OrchestratorError> {
        if let Some(active) = self.active_chunks.as_ref() {
            return Err(OrchestratorError::StreamProtocol(format!(
                "finalize: tensor {} still has an active chunk stream",
                active.tensor_idx
            )));
        }
        if self.next_idx != self.planned.len() {
            return Err(OrchestratorError::StreamProtocol(format!(
                "finalize: only {} of {} planned tensors streamed",
                self.next_idx,
                self.planned.len()
            )));
        }
        self.writer.finalize()?;

        // ADR-033 §P4b coverage report — only emit when an imatrix was
        // attached. Tells the operator how many quantized tensors actually
        // received imatrix calibration. A 0% coverage indicates the
        // imatrix file mapped to no quantized tensors (likely wrong file
        // or wrong arch). Partial coverage is legitimate (e.g. dense
        // tensors using Q6_K which are imatrix-insensitive), but the
        // first 10 missing names are listed so the operator can spot
        // unexpected gaps.
        if self.imatrix.is_some() && self.coverage_quantized > 0 {
            let pct = (self.coverage_with_imatrix as f64 / self.coverage_quantized as f64) * 100.0;
            eprintln!(
                "[hf2q imatrix coverage] {}/{} quantized tensors used imatrix calibration ({:.1}%)",
                self.coverage_with_imatrix, self.coverage_quantized, pct
            );
            if !self.coverage_missing.is_empty() {
                let preview_n = self.coverage_missing.len().min(10);
                eprintln!(
                    "[hf2q imatrix coverage] {} quantized tensor(s) had no matching imatrix entry; first {}:",
                    self.coverage_missing.len(),
                    preview_n
                );
                for name in self.coverage_missing.iter().take(preview_n) {
                    eprintln!("[hf2q imatrix coverage]   - {name}");
                }
                if self.coverage_missing.len() > preview_n {
                    eprintln!(
                        "[hf2q imatrix coverage]   … and {} more",
                        self.coverage_missing.len() - preview_n
                    );
                }
            }
        }

        Ok(self.completed_tensor_evidence)
    }
}

/// Predicate: should this tensor be emitted as F32-raw, skipping the
/// policy / quantizer entirely?
///
/// Mirrors the peer's canonical quantization-eligibility predicate
/// (eligibility false → the source dtype is written unchanged, which
/// for our F32 in-memory representation means F32 on disk).
///
/// **Rules** (inverted from the canonical predicate; we return `true`
/// to mean "keep as F32"):
///
/// 1. `n_dims < 2` — scalars and 1-D vectors are never quantized.
///    Catches `router.scale`, `router.per_expert_scale`,
///    `layer_scalar`, all `*_norm.weight` that happen to be 1-D, etc.
/// 2. Name does NOT end in `.weight` — the "ends with 'weight'" gate.
///    Catches `.scale` sub-name extensions Gemma 4 uses for router
///    scales.
/// 3. Name contains `_norm.weight`.
/// 4. Name contains `ffn_gate_inp.weight` — the router-gate
///    projection is small and stays F32.
/// 5. Name contains `altup` / `laurel` / `per_layer_model_proj` —
///    Gemma3n patterns; benign for arches that don't carry them.
/// 6. Name contains `ssm_conv1d` / `shortconv.conv.weight` /
///    `time_mix_*` / `attn_rel_b.weight` / `.position_embd` /
///    `sam.pos_embd` / `sam.neck.` / `sam.net_` / `.rel_pos` /
///    `.patch_embd` / `.patch_merger`.
/// 7. Gemma 4 synthesized `rope_freqs.weight` — the table carries
///    exact `1.0` / `1e30` magic values; quantizing would saturate
///    `1e30` to inf (F16) or zero (Q4_0). Already covered by rule
///    (3) `_norm.weight` ? No — `rope_freqs.weight` doesn't contain
///    `_norm`, but it IS 1-D so rule (1) catches it.  Keep the
///    explicit rule too as a load-bearing comment anchor.
///
/// **NOT included** (intentionally — the peer quantizes these):
///   - `output.weight` is quantized by default (only kept F32 when
///     `--quantize-output-tensor 0`).
///   - `token_embd.weight` is quantized normally.
///   - Per-layer dense `mlp.{gate,up,down}_proj.weight` always quantized.
fn is_f32_keep_tensor(name: &str, n_dims: usize) -> bool {
    // Rule (1): scalars + 1-D vectors.
    if n_dims < 2 {
        return true;
    }
    // Rule (2): names not ending in `.weight` (Gemma 4 emits
    // `.scale` sub-names that lack the `.weight` suffix).
    if !name.ends_with(".weight") {
        return true;
    }
    // Rules (3)-(7): substring patterns. Same order as the canonical
    // predicate for readability.
    //
    // BERT positional + token-type embeddings — the canonical rule is
    // an exact match on the bare `position_embd.weight` /
    // `token_types.weight` names for BERT-family arches. The later
    // `.position_embd` substring rule catches multimodal SAM-style
    // names with a leading dot (e.g. `v.position_embd`), so it does
    // NOT cover this case.
    name == "position_embd.weight"       // BERT
        || name == "token_types.weight"  // BERT
        || name.contains("_norm.weight")        // (3)
        || name.contains("ffn_gate_inp.weight") // (4)
        || name.contains("altup")        // (5)
        || name.contains("laurel")       // (5)
        || name.contains("per_layer_model_proj") // (5)
        || name.contains("ssm_conv1d")   // (6)
        || name.contains("shortconv.conv.weight") // (6)
        || name.contains("time_mix_first.weight")
        || name.contains("time_mix_w0.weight")
        || name.contains("time_mix_w1.weight")
        || name.contains("time_mix_w2.weight")
        || name.contains("time_mix_v0.weight")
        || name.contains("time_mix_v1.weight")
        || name.contains("time_mix_v2.weight")
        || name.contains("time_mix_a0.weight")
        || name.contains("time_mix_a1.weight")
        || name.contains("time_mix_a2.weight")
        || name.contains("time_mix_g1.weight")
        || name.contains("time_mix_g2.weight")
        || name.contains("time_mix_decay_w1.weight")
        || name.contains("time_mix_decay_w2.weight")
        || name.contains("time_mix_lerp_fused.weight")
        || name.contains("attn_rel_b.weight")  // (6)
        || name.contains(".position_embd") // (6)
        || name.contains("sam.pos_embd")   // (6)
        || name.contains("sam.neck.")      // (6)
        || name.contains("sam.net_")       // (6)
        || name.contains(".rel_pos")       // (6)
        || name.contains(".patch_embd")    // (6)
        || name.contains(".patch_merger")  // (6)
        || name == "rope_freqs.weight" // (7) Gemma 4 synthesized
}

// -----------------------------------------------------------------------------
// Synthetic-end-to-end driver — usable from integration tests + adhoc probes.
// -----------------------------------------------------------------------------

/// A staged-tensor record for the synthetic driver. Carries the full
/// F32 payload so tests can plumb everything in one buffer (the streaming
/// driver pulls data on-demand from `HfModelSource::iter_tensors`).
#[derive(Debug, Clone)]
pub struct StagedTensor {
    pub name: String,
    /// GGUF-order shape (innermost-first).
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    pub source_dtype: SourceDtype,
    pub layer_index: Option<usize>,
}

/// Run a self-contained synthetic conversion: plan all tensors, then
/// stream their payloads in plan order. Equivalent to driving the
/// orchestrator directly; exists so callers (P3 integration tests,
/// downstream P4 driver tests) have one stable entry point.
pub fn convert_synthetic<W: Write + Seek>(
    ftype: GgufFtype,
    arch: ArchName,
    hparams: HParams,
    metadata: Vec<(String, MetaValue)>,
    tensors: Vec<StagedTensor>,
    writer: W,
) -> Result<(), OrchestratorError> {
    let mut orch = ConvertOrchestrator::new(ftype, arch, hparams);
    for (k, v) in metadata {
        orch.add_metadata(k, v);
    }
    let entries: Vec<PlanEntry> = tensors
        .iter()
        .map(|t| PlanEntry {
            name: t.name.clone(),
            shape: t.shape.clone(),
            source_dtype: t.source_dtype,
            layer_index: t.layer_index,
        })
        .collect();
    orch.plan_tensors(entries)?;
    let mut sw = orch.begin_write(writer)?;
    for (idx, t) in tensors.iter().enumerate() {
        sw.stream_tensor(idx, &t.data)?;
    }
    sw.finalize()
}
