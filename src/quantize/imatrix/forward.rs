//! Forward-pass driver — Phase B intercept infrastructure.
//!
//! ## Status: Stage 1 SHIPPED, Stage 2-4 IN PROGRESS
//!
//! Per ADR-033 §Pi the forward-pass driver runs hf2q's existing decoder
//! forward-pass over the calibration corpus chunks, intercepting the
//! input activations to each linear layer being quantized.
//!
//! Per the 2026-05-19 Risk 2 spike result (ADR-033 §Risk 2 "Spike
//! result"): **Metal-native accumulation is acceptable.** Stock
//! `llama-imatrix`'s CPU activation order is empirically infeasible to
//! mirror — p99 rel-err is 21% even on the spike's same-fixture
//! same-corpus run. The Pi Phase B acceptance gate is **downstream
//! quality** (perplexity / cosine of the resulting I-tier quant vs the
//! non-I sibling), not bit-equivalence of the imatrix intermediate.
//!
//! ## Stage 1 — Hook trait + minimal intercept (SHIPPED)
//!
//! [`ImatrixCollector`] is the trait the in-tree driver installs via
//! [`install_collector`]. The intercept point lives in
//! [`crate::serve::forward_mlx_shared::dispatch_qmatmul`] — when both a
//! collector and a per-call name hint (set via [`with_collector`] or
//! [`set_name_hint`]) are present, the dispatch site:
//!
//! 1. Syncs the input buffer (commit_and_wait via the shared encoder).
//! 2. Slices `&[f32]` from the input buffer.
//! 3. Calls [`ImatrixCollector::record`] with the tensor name + slice.
//!
//! When either is `None` (the production-default state), the hot path
//! takes one branch (a `Cell::get()` on a thread-local) and proceeds
//! unchanged. Per [[feedback-no-loop-suppression-2026-05-17]] this is a
//! one-branch addition, not a runtime-degradation path.
//!
//! ## Stage 2 — In-tree driver (Phase B)
//!
//! [`collect_imatrix`] constructs an [`AccumulatorRegistry`]-backed
//! collector, drives the per-arch decoder over the tokenized corpus,
//! and returns an [`crate::quantize::imatrix::ImatrixData`].
//!
//! ## Phase A workaround (still supported)
//!
//! Operators can also generate `.imatrix.gguf` externally via stock
//! `llama-imatrix` and feed it back via `--imatrix <file>` — Phase A
//! loader path. Both producer and consumer coexist per the brief.

use std::cell::RefCell;
use std::path::PathBuf;

use super::corpus::CorpusBytes;
use super::error::ImatrixError;
use crate::quantize::ggml_quants::ArchName;
use crate::serve::multi_seq_kv::SlotId;

/// In-tree imatrix collector — installed by [`collect_imatrix`] (Stage
/// 2) and consumed by [`crate::serve::forward_mlx_shared::dispatch_qmatmul`].
///
/// Convention: the caller (intercept site in `dispatch_qmatmul`) hands
/// in the **F32 input row** (the activation that's about to be matmul'd
/// against the weight). The collector accumulates `in_sum2[i] += row[i]²`
/// into its per-tensor [`super::accumulator::Accumulator`] — mirroring
/// `llama-imatrix`'s per-row accumulation.
///
/// `tensor_name` is the canonical GGUF tensor name (e.g.
/// `"blk.0.attn_q.weight"`). It MUST match the name the convert
/// orchestrator will emit, or the [`super::gguf_loader::LoadedImatrix`]
/// at convert time won't find the per-tensor accumulator.
///
/// Two intercept paths feed this trait:
///
///   - [`intercept_qmatmul_with_hint`] — dense matmuls
///     (`dispatch_qmatmul`). Calls [`Self::record`] once per token
///     row.
///   - [`intercept_qmatmul_id_with_hint`] — MoE fused matmuls
///     (`quantized_matmul_id_ggml_pooled`,
///     [`mlx_native::GgmlQuantizedMatmulIdParams`]). Calls
///     [`Self::record_moe`] once per (token, routed-expert) pair —
///     up to `top_k` calls per token, with the SAME input row but a
///     different `expert_id` argument each time.
///
/// Both intercepts deliver exactly one token row per call. The MoE
/// per-expert split mirrors canonical `imatrix.cpp:310-330` for
/// `GGML_OP_MUL_MAT_ID`: each routed expert sees the activation in
/// its own per-expert `Accumulator` slot at
/// `values[expert_id * n_per_row + j]`.
///
/// Required methods: implementations MUST define both. Dense-only
/// test collectors typically impl `record_moe` as a panic / no-op;
/// MoE-aware production collectors dispatch via
/// [`super::accumulator::Accumulator::absorb_moe`].
pub trait ImatrixCollector {
    /// Called by `intercept_qmatmul_with_hint` BEFORE the matmul.
    /// `tensor_name` is the canonical GGUF tensor name being
    /// multiplied against; `input_row` is exactly ONE token's F32
    /// activation row, length `n_per_row`. The intercept site is
    /// responsible for slicing the m-row prefill buffer into
    /// per-token rows before invoking this — implementations can
    /// assume every call delivers exactly one row.
    fn record(&mut self, tensor_name: &str, input_row: &[f32]);

    /// Called by `intercept_qmatmul_id_with_hint` BEFORE the MoE
    /// fused matmul, ONCE per (token, routed-expert) pair.
    /// `tensor_name` is the canonical GGUF name (e.g.
    /// `"blk.5.ffn_gate_up_exps.weight"`); `expert_id` is the index
    /// of the routed expert in `0..n_experts`; `input_row` is the
    /// shared per-token F32 activation row (same value for every
    /// routed expert of that token).
    ///
    /// Mirrors `imatrix.cpp:310-330` for `GGML_OP_MUL_MAT_ID`. The
    /// collector typically stores per-expert sum-of-squares at
    /// `values[expert_id * n_per_row + j]` and bumps
    /// `counts[expert_id] += 1` per call.
    fn record_moe(&mut self, tensor_name: &str, expert_id: usize, input_row: &[f32]);
}

thread_local! {
    /// Active collector for this thread, or `None` for production decode.
    ///
    /// Held in a `RefCell` so the intercept site can `borrow_mut()`. The
    /// outer `Option` is the fast-path `is_none()` check; when `None`
    /// the hot path takes ONE branch and proceeds.
    static IMATRIX_COLLECTOR: RefCell<Option<Box<dyn ImatrixCollector>>> = const { RefCell::new(None) };
}

/// Cheap-to-construct hint that gets lazily formatted into a canonical
/// GGUF tensor name when (and only when) an [`ImatrixCollector`] is
/// active. The intercept site reads this enum inline — no thread-local
/// String, no `format!` allocation on the production fast path.
///
/// Stage 2 plumbing replaced Stage 1's thread-local `IMATRIX_NAME_HINT`
/// with this inline-hint API. Per [[feedback-no-backwards-compat-2026-05-18]]
/// the thread-local API has been deleted, not aliased.
#[derive(Debug, Clone, Copy)]
pub enum ImatrixHint<'a> {
    /// Skip — intercept is a no-op regardless of collector state. Use
    /// for matmuls whose inputs are post-RoPE / post-norm activations
    /// being read by SDPA (the `sdpa_out`-driven `o_proj` is named,
    /// but the *output* projection's "input" is the attention's output
    /// row — capturing it doesn't help an imatrix of the o_proj weight
    /// itself; the relevant capture is upstream).
    None,
    /// Global tensor: GGUF name is exactly `name` (no formatting).
    /// Example: `ImatrixHint::Global("token_embd.weight")`.
    Global(&'a str),
    /// Per-block tensor: GGUF name is `"blk.{layer}.{tag}.weight"`.
    /// `tag` is the canonical GGUF middle slot — e.g., `"attn_q"`,
    /// `"attn_k"`, `"attn_v"`, `"attn_output"`, `"ffn_gate"`,
    /// `"ffn_up"`, `"ffn_down"`, `"ffn_gate_inp"`,
    /// `"ffn_gate_up_exps"`, `"ffn_down_exps"`.
    Layered { tag: &'a str, layer: usize },
}

/// Install `collector` into the thread-local slot for the duration of
/// `body`. Restores the previous collector (typically `None`) at the
/// end. Safe to nest.
///
/// `body` receives no arguments — the in-tree driver should construct
/// the model + tokenize the corpus + invoke the decoder forward pass
/// inside the closure; the intercept site reads the thread-local on
/// every `dispatch_qmatmul`.
pub fn with_collector<C, F, R>(collector: C, body: F) -> R
where
    C: ImatrixCollector + 'static,
    F: FnOnce() -> R,
{
    let prev = IMATRIX_COLLECTOR.with(|slot| slot.replace(Some(Box::new(collector))));
    // Use a guard so we restore even on panic — though panics in the
    // forward pass already abort the convert run, the guard keeps the
    // thread-local consistent for any after-unwind diagnostics.
    struct Guard {
        prev: Option<Box<dyn ImatrixCollector>>,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            IMATRIX_COLLECTOR.with(|slot| {
                *slot.borrow_mut() = self.prev.take();
            });
        }
    }
    let _guard = Guard { prev };
    body()
}

/// Intercept entry point — called by [`crate::serve::forward_mlx_shared::dispatch_qmatmul`]
/// at the top of the function. Returns immediately if no collector is
/// installed (the production-default fast path).
///
/// `hint` carries the canonical GGUF tensor name (or `None` to skip
/// this dispatch). `m` is the number of token rows in the input buffer
/// (i.e. the M dimension of the matmul; decode m=1, prefill m=seq_len).
/// `n_per_row` is the per-row activation width (K dimension of the
/// matmul; equal to `weight.info.cols`). `materialize_buffer` is a
/// closure that produces the FULL F32 input as a single `Vec<f32>` of
/// length `m * n_per_row` when invoked — kept opaque so the intercept
/// site decides the sync strategy (`commit_and_wait + as_slice`, or a
/// no-op for already-host data). The closure is NOT called when
/// collection is disabled.
///
/// Per-row dispatch: the intercept slices the materialized buffer into
/// `m` contiguous chunks of `n_per_row` and calls
/// [`ImatrixCollector::record`] once per token row. This matches
/// canonical llama-imatrix semantics, where the
/// per-row sum-of-squares accumulator advances `counts[mat_id] += 1`
/// per absorbed row — NOT once per dispatch.
///
/// If the materialized buffer length doesn't equal `m * n_per_row` the
/// intercept returns [`ImatrixError::ShapeMismatch`]. Per the codex
/// review 2026-05-19 + [[feedback-no-loop-suppression-2026-05-17]] this
/// is a typed error, not a silent skip — silently dropping activation
/// data would bias the imatrix output. The `dispatch_qmatmul` caller
/// propagates as an `anyhow::Error` and the forward pass aborts loudly
/// so the operator sees the wiring bug.
///
/// Fast path overhead: one `RefCell::borrow().is_none()` check (one
/// load + branch). Per [[feedback-no-loop-suppression-2026-05-17]] this
/// is a one-branch addition, not a runtime-degradation path.
pub fn intercept_qmatmul_with_hint<F>(
    hint: ImatrixHint<'_>,
    m: usize,
    n_per_row: usize,
    materialize_buffer: F,
) -> Result<(), ImatrixError>
where
    F: FnOnce() -> Option<Vec<f32>>,
{
    // Fast path: if no collector installed, return immediately.
    if !is_active() {
        return Ok(());
    }
    // No allocation until we know the collector wants this dispatch.
    let name = match hint {
        ImatrixHint::None => return Ok(()),
        ImatrixHint::Global(s) => s.to_string(),
        ImatrixHint::Layered { tag, layer } => format!("blk.{layer}.{tag}.weight"),
    };

    IMATRIX_COLLECTOR.with(|slot| -> Result<(), ImatrixError> {
        let mut borrow = slot.borrow_mut();
        let collector = match borrow.as_deref_mut() {
            Some(c) => c,
            None => return Ok(()),
        };
        let buf = match materialize_buffer() {
            Some(r) => r,
            None => return Ok(()),
        };
        let expected = m.saturating_mul(n_per_row);
        if buf.len() != expected {
            return Err(ImatrixError::ShapeMismatch {
                tensor: name,
                m,
                n_per_row,
                got: buf.len(),
                expected,
            });
        }
        if n_per_row == 0 || m == 0 {
            // Zero-row dispatch — nothing to absorb, not an error.
            return Ok(());
        }
        // Accumulate per token row.
        for row in buf.chunks_exact(n_per_row) {
            collector.record(&name, row);
        }
        Ok(())
    })
}

/// True when a collector is currently installed on this thread. Used by
/// the intercept site to skip even the `Cell::get()` for the name hint
/// when nothing's listening — a strictly-tighter fast path than
/// [`intercept_qmatmul`]'s default-None branch.
pub fn is_active() -> bool {
    IMATRIX_COLLECTOR.with(|slot| slot.borrow().is_some())
}

/// Intercept entry point for MoE FUSED matmuls dispatched through
/// `mlx_native::quantized_matmul_id_ggml_pooled` (the
/// [`mlx_native::GgmlQuantizedMatmulIdParams`] path used by Qwen3.5/3.6
/// MoE and Gemma 4-A4B's MoE expert dispatches). The dense intercept
/// [`intercept_qmatmul_with_hint`] does NOT see these — they bypass
/// `dispatch_qmatmul` entirely.
///
/// Contract (canonical llama-imatrix for `GGML_OP_MUL_MAT_ID`):
///
/// ```text
/// for each token in 0..n_tokens:
///   row = input_buffer[token * n_per_row..(token+1) * n_per_row]
///   for j in 0..top_k:
///     expert_id = expert_ids[token * top_k + j]
///     e.values[expert_id * n_per_row + col] += row[col]² for col
///     e.counts[expert_id] += 1
/// ```
///
/// The intercept fires [`ImatrixCollector::record_moe`] exactly
/// `n_tokens * top_k` times: once per (token, routed-expert) pair,
/// with the SAME row but a different `expert_id` each iteration.
///
/// Materialization closures:
///   - `materialize_input` produces the F32 input buffer as a single
///     `Vec<f32>` of length `n_tokens * n_per_row`. The intercept
///     site does `commit_and_wait + as_slice::<f32>()` on the input
///     MlxBuffer (same as the dense path).
///   - `materialize_expert_ids` produces the routing buffer as a
///     `Vec<u32>` of length `n_tokens * top_k`. Read from
///     `moe_expert_ids`; that buffer is populated upstream by
///     `fused_moe_routing_f32`.
///
/// Either closure returning `None` causes the intercept to silently
/// skip this dispatch — the production materialization path can fail
/// if the GPU encoder is in a weird state, and one missing dispatch
/// is recoverable (the next chunk's data still feeds the imatrix).
/// Shape mismatches (closures return wrong-size buffers) ARE typed
/// errors per the no-loop-suppression rule.
///
/// Fast path: same single `is_active()` load + branch as the dense
/// intercept; closures are only invoked when a collector is installed
/// and the hint is non-`None`.
pub fn intercept_qmatmul_id_with_hint<FInput, FIds>(
    hint: ImatrixHint<'_>,
    n_tokens: usize,
    top_k: usize,
    n_per_row: usize,
    materialize_input: FInput,
    materialize_expert_ids: FIds,
) -> Result<(), ImatrixError>
where
    FInput: FnOnce() -> Option<Vec<f32>>,
    FIds: FnOnce() -> Option<Vec<u32>>,
{
    if !is_active() {
        return Ok(());
    }
    let name = match hint {
        ImatrixHint::None => return Ok(()),
        ImatrixHint::Global(s) => s.to_string(),
        ImatrixHint::Layered { tag, layer } => format!("blk.{layer}.{tag}.weight"),
    };

    IMATRIX_COLLECTOR.with(|slot| -> Result<(), ImatrixError> {
        let mut borrow = slot.borrow_mut();
        let collector = match borrow.as_deref_mut() {
            Some(c) => c,
            None => return Ok(()),
        };

        let input = match materialize_input() {
            Some(b) => b,
            None => return Ok(()),
        };
        let expert_ids = match materialize_expert_ids() {
            Some(b) => b,
            None => return Ok(()),
        };

        let expected_input = n_tokens.saturating_mul(n_per_row);
        if input.len() != expected_input {
            return Err(ImatrixError::ShapeMismatch {
                tensor: name,
                m: n_tokens,
                n_per_row,
                got: input.len(),
                expected: expected_input,
            });
        }
        let expected_ids = n_tokens.saturating_mul(top_k);
        if expert_ids.len() != expected_ids {
            return Err(ImatrixError::ShapeMismatch {
                tensor: format!("{name}::expert_ids"),
                m: n_tokens,
                n_per_row: top_k,
                got: expert_ids.len(),
                expected: expected_ids,
            });
        }

        if n_tokens == 0 || n_per_row == 0 || top_k == 0 {
            return Ok(());
        }

        // imatrix.cpp:310-330 — for each routed expert of each token,
        // accumulate the SAME shared row into the per-expert slot.
        for tok in 0..n_tokens {
            let row = &input[tok * n_per_row..(tok + 1) * n_per_row];
            for k_idx in 0..top_k {
                let expert_id = expert_ids[tok * top_k + k_idx] as usize;
                collector.record_moe(&name, expert_id, row);
            }
        }
        Ok(())
    })
}

/// Driver-side parameters for an in-tree imatrix run.
#[derive(Debug, Clone)]
pub struct ComputeImatrixParams {
    /// HF model directory (config.json + safetensors).
    pub hf_dir: PathBuf,
    /// Corpus text payload.
    pub corpus: CorpusBytes,
    /// `n_ctx` used by the forward pass. `chunk_size = n_ctx / n_parallel`
    /// per ADR-033 §Pi (default `n_parallel = 1` ⇒ chunks the corpus
    /// into `n_ctx`-token windows).
    pub n_ctx: u32,
    /// Detected source arch (gemma4 / qwen35moe / etc.).
    pub arch: ArchName,
}

/// Stage 3 — in-tree forward-pass driver for imatrix generation.
///
/// Pipeline (per ADR-033 §Pi):
///   1. Convert `hf_dir` to a temporary F16 GGUF via `run_convert`.
///   2. Load the inner GGUF via `LoadedModel::load`. Supported arches:
///      Gemma 4 plus dense and MoE Qwen3.5-family decoders; other arches
///      surface [`ImatrixError::UnsupportedArchForDriver`].
///   3. Tokenize `params.corpus` via the model's tokenizer.
///   4. Chunk tokens into `params.n_ctx`-sized windows via
///      [`super::corpus::chunk_tokens`]; partial trailing chunks
///      dropped (mirrors `imatrix.cpp:960`).
///   5. For each chunk: install a
///      [`AccumulatorRegistry`]-backed collector via
///      [`with_collector`]; call the arch-specific prefill primitive
///      (Gemma: `forward_prefill(chunk, 1, &mut ctx)`; Qwen35Moe:
///      `Qwen35Model::forward_gpu_last_logits(chunk, positions,
///      &mut kv_cache)`); collector is automatically dropped on
///      scope exit. Dense Qwen uses the same forward path with a
///      single-matrix collector rather than routed-expert accumulation.
///   6. Pack the accumulated registry into [`super::ImatrixData`]
///      with [`super::ImatrixProvenance::Computed`] provenance.
///
/// All failure modes surface as typed [`ImatrixError`] variants
/// (ConvertFailed / ModelLoadFailed / UnsupportedArchForDriver /
/// TokenizationFailed / ForwardPassFailed / CorpusTooShort) per the
/// no-loop-suppression rule.
///
/// Cost note: a single chunk of `forward_prefill` on a 26B-A4B Gemma
/// model takes several seconds; a full cdv3 corpus (~50k tokens at
/// the default `n_ctx=512` ⇒ ~100 chunks) is operator-time, not
/// CI-time. The driver intentionally has no per-test fixture —
/// operators invoke it via `hf2q convert <hf-dir> --quant
/// apex-i-balanced --imatrix-corpus cdv3` (Stage 3c.2 CLI wiring
/// SHIPPED 2026-05-19; `--imatrix-n-ctx <N>` flag SHIPPED at
/// commit `71abbed5` overrides the 512 default).
pub fn compute_imatrix(params: &ComputeImatrixParams) -> Result<super::ImatrixData, ImatrixError> {
    use crate::quantize::ggml_quants::ArchName as Arch;
    use std::sync::{Arc, Mutex};

    // ---- 1. Validate input + create tempdir for F16 GGUF ---------------
    if !params.hf_dir.is_dir() {
        return Err(ImatrixError::ConvertFailed {
            detail: format!(
                "hf_dir `{}` does not exist or is not a directory",
                params.hf_dir.display()
            ),
        });
    }
    // Gemma 4 plus dense and MoE Qwen3.5-family graphs are wired
    // for the driver. Other arches surface a typed error pointing at
    // the supported set.
    if !matches!(
        params.arch,
        Arch::Gemma4 | Arch::Qwen35 | Arch::Qwen35Moe | Arch::Qwen35MoeFull,
    ) {
        return Err(ImatrixError::UnsupportedArchForDriver {
            arch: params.arch.name().to_string(),
            supported: &["gemma4", "qwen35", "qwen35moe"],
        });
    }
    let tmp = tempfile::tempdir().map_err(ImatrixError::Io)?;
    // Inner-convert quant: F16 for Gemma 4 (the loader accepts F16
    // expert weights for the SwiGLU MoE kernel), Q8_0 for Qwen 3.5/3.6
    // MoE (Qwen35Model::load_from_gguf rejects F16 expert weights —
    // `gate/up expert weights have unsupported quant type F16`. Q8_0
    // is the canonical llama-imatrix inner format anyway: it's lossless
    // enough at 8 bits/weight that imatrix importance weighting is
    // representative of the underlying activation distribution).
    let inner_ftype = match params.arch {
        Arch::Qwen35Moe | Arch::Qwen35MoeFull => {
            crate::quantize::ggml_quants::ftype::GgufFtype::MostlyQ8_0
        }
        _ => crate::quantize::ggml_quants::ftype::GgufFtype::MostlyF16,
    };
    let inner_ext = match inner_ftype {
        crate::quantize::ggml_quants::ftype::GgufFtype::MostlyQ8_0 => "q8_0",
        _ => "f16",
    };
    let f16_path = tmp.path().join(format!("model.{inner_ext}.gguf"));

    // ---- 2. Run inner convert (F16 / Q8_0) ----------------------------
    let convert_args = crate::convert::cli_driver::ConvertArgs {
        hf_dir: params.hf_dir.clone(),
        selector: crate::convert::quant_selector::QuantSelector::Standard(inner_ftype),
        output: f16_path.clone(),
        no_clobber: false,
        dry_run: false,
        imatrix: None,
        imatrix_corpus: None,
        imatrix_out: None,
        // The inner convert never collects an imatrix (it's the inner
        // build that the imatrix driver itself feeds forward passes
        // through). `imatrix_n_ctx` is consulted ONLY when
        // `imatrix_corpus` is set, so None here is structurally safe.
        imatrix_n_ctx: None,
        // The inner convert is always text-decoder; automatic paired
        // conversion belongs only to the top-level operator command.
        mode: crate::convert::cli_driver::ConvertMode::TextOnly,
        // Inner imatrix conversion consumes the already-local source.
        remote_source: None,
    };
    crate::convert::cli_driver::run_convert(convert_args).map_err(|e| {
        ImatrixError::ConvertFailed {
            detail: format!("{e:?}"),
        }
    })?;

    // ---- 3. Load model via existing inference loader -------------------
    let load_opts = crate::serve::api::engine::LoadOptions {
        model_path: f16_path.clone(),
        tokenizer_path: None,
        config_path: None,
        dwq_overlay_path: None,
        kv_persist_dir: None,
        kv_persist_budget_bytes: 0,
        glp_path: None,
        glp_alpha: None,
        kv_graft_path: None,
        mmproj_path: None,
        lcp_resume_budget: crate::serve::kv_persist::lcp_registry::LcpResumeBudget::DEFAULT,
    };
    let mut loaded = crate::serve::api::engine::LoadedModel::load(&load_opts).map_err(|e| {
        ImatrixError::ModelLoadFailed {
            detail: format!("{e:?}"),
        }
    })?;
    // Extract BOS token id from the F16 GGUF for the per-chunk
    // BOS-replacement that canonical llama-imatrix performs
    // (it replaces the first token of each chunk with BOS when the
    // vocab is configured to add BOS. Without this step every
    // mid-corpus chunk starts with whatever token happens to land
    // at the chunk boundary, and the LM's positional prior is
    // wrong from the first activation onward).
    //
    // Re-open the F16 GGUF header (cheap; mmap header parse) to
    // read `tokenizer.ggml.bos_token_id` — mirrors the canonical
    // pattern at `src/serve/api/engine.rs:2243`. Qwen 3.5/3.6 GGUFs
    // typically omit this key (tokenizer adds no BOS), so `None` is
    // expected and disables per-chunk BOS replacement for those arches.
    let bos_token_id: Option<u32> = mlx_native::gguf::GgufFile::open(&f16_path)
        .ok()
        .and_then(|g| g.metadata_u32("tokenizer.ggml.bos_token_id"));

    // ---- 4. Tokenize corpus -------------------------------------------
    //
    // Pass `add_special_tokens=true` to mirror llama-imatrix's
    // corpus tokenization. This adds
    // the BOS at index 0 if the vocab is configured to do so;
    // matches the canonical chunk-boundary tokenization.
    let tokenizer = loaded.tokenizer();
    let encoding = tokenizer
        .encode(
            params.corpus.text.as_str(),
            /* add_special_tokens */ true,
        )
        .map_err(|e| ImatrixError::TokenizationFailed {
            detail: format!("{e:?}"),
        })?;
    let tokens: Vec<u32> = encoding.get_ids().to_vec();

    // ---- 5. Chunk + per-chunk BOS replacement -------------------------
    let raw_chunks = super::corpus::chunk_tokens(&tokens, params.n_ctx as usize);
    if raw_chunks.is_empty() {
        return Err(ImatrixError::CorpusTooShort {
            corpus_label: params.corpus.label.clone(),
            token_count: tokens.len(),
            n_ctx: params.n_ctx,
        });
    }
    // Materialize each chunk as an owned Vec so the BOS replacement
    // doesn't mutate the underlying corpus buffer (chunk_tokens
    // returns read-only slices into `tokens`).
    let chunks: Vec<Vec<u32>> = raw_chunks
        .iter()
        .map(|chunk| {
            let mut owned: Vec<u32> = chunk.to_vec();
            if let Some(bos) = bos_token_id {
                if !owned.is_empty() {
                    owned[0] = bos;
                }
            }
            owned
        })
        .collect();
    let chunk_count = chunks.len();

    // ---- 6. Build shared collector ------------------------------------
    let registry = Arc::new(Mutex::new(super::accumulator::AccumulatorRegistry::new()));

    /// MoE-aware collector backed by a shared `AccumulatorRegistry`.
    /// Registers each tensor lazily on first record; dense tensors
    /// get `n_mat=1`, MoE-routed tensors get `n_mat=n_experts`.
    /// Per [[feedback-no-loop-suppression-2026-05-17]]: shape /
    /// expert-id violations panic the forward pass loudly rather
    /// than silently corrupt the accumulator — collection is one-
    /// shot operator-time, recovery doesn't help.
    struct SharedCollector {
        registry: Arc<Mutex<super::accumulator::AccumulatorRegistry>>,
        n_experts: usize,
    }
    impl ImatrixCollector for SharedCollector {
        fn record(&mut self, name: &str, row: &[f32]) {
            let mut reg = self
                .registry
                .lock()
                .expect("imatrix registry mutex poisoned");
            let acc = reg.register(name, row.len(), 1).expect(
                "imatrix dense register: shape mismatch (re-register with different n_per_row)",
            );
            acc.absorb_dense(row)
                .expect("imatrix dense absorb: row length mismatch (intercept should have caught)");
        }
        fn record_moe(&mut self, name: &str, expert_id: usize, row: &[f32]) {
            let mut reg = self
                .registry
                .lock()
                .expect("imatrix registry mutex poisoned");
            let acc = reg
                .register(name, row.len(), self.n_experts)
                .expect("imatrix moe register: shape mismatch (re-register with different shape)");
            acc.absorb_moe(expert_id, row)
                .expect("imatrix moe absorb: expert_id out of range or row mismatch");
        }
    }

    // ---- 7. Drive forward pass over each chunk ------------------------
    //
    // Arch-specific prefill: Gemma 4 uses `forward_prefill(chunk, 1,
    // &mut ctx)`; dense and MoE Qwen3.5-family models use
    // `Qwen35Model::forward_gpu_last_logits(chunk, positions, &mut
    // kv_cache)` with a fresh HybridKvCache per chunk + 4-axis
    // mRoPE positions (Stage 3b.4). Both call the same intercept
    // hooks (`intercept_qmatmul_with_hint` for dense matmuls,
    // `intercept_qmatmul_id_with_hint` for MoE-routed matmuls).
    use crate::serve::api::engine::LoadedModel;
    let n_experts = match &loaded {
        LoadedModel::Gemma(g) => g.config.num_experts,
        LoadedModel::Qwen35(q) => q
            .model
            .cfg
            .moe
            .as_ref()
            .map(|m| m.num_experts as usize)
            .unwrap_or(1),
        _ => {
            return Err(ImatrixError::UnsupportedArchForDriver {
                arch: format!("{:?}", params.arch),
                supported: &["gemma4", "qwen35", "qwen35moe"],
            })
        }
    };

    match &mut loaded {
        LoadedModel::Gemma(gemma) => {
            for (chunk_index, chunk) in chunks.iter().enumerate() {
                let collector = SharedCollector {
                    registry: Arc::clone(&registry),
                    n_experts,
                };
                // forward_prefill returns the argmax of the last-row
                // logits. We don't need it for imatrix; the activations
                // were captured via the installed collector during the
                // prefill itself.
                let result: anyhow::Result<u32> = with_collector(collector, || {
                    gemma.weights.forward_prefill(
                        chunk.as_slice(),
                        /* max_decode_tokens */ 1,
                        &mut gemma.ctx,
                    )
                });
                result.map_err(|e| ImatrixError::ForwardPassFailed {
                    chunk_index,
                    chunk_count,
                    detail: format!("{e:?}"),
                })?;
            }
        }
        LoadedModel::Qwen35(qwen) => {
            // Allocate ONE HybridKvCache sized for the largest chunk
            // (all chunks are `n_ctx` except possibly the final tail
            // which `chunk_tokens` drops). Reset per chunk via fresh
            // allocation so positions always restart at 0 — matches
            // canonical llama-imatrix's per-chunk seq reset semantics.
            use crate::inference::models::qwen35::kv_cache::HybridKvCache;
            use mlx_native::MlxDevice;
            let device = MlxDevice::new().map_err(|e| ImatrixError::ForwardPassFailed {
                chunk_index: 0,
                chunk_count,
                detail: format!("MlxDevice::new: {e:?}"),
            })?;
            let max_seq = params.n_ctx;
            for (chunk_index, chunk) in chunks.iter().enumerate() {
                // 4-axis mRoPE positions [4 * len] axis-major, all axes
                // = 0..len. Matches `build_positions(0, len)` at
                // `forward_gpu.rs:7035` — text-only chunks have no
                // vision regions so all four axes use the linear text
                // position.
                let chunk_len = chunk.len();
                let mut positions = vec![0i32; 4 * chunk_len];
                for axis in 0..4 {
                    for t in 0..chunk_len {
                        positions[axis * chunk_len + t] = t as i32;
                    }
                }
                let mut kv_cache =
                    HybridKvCache::new(&qwen.model.cfg, &device, max_seq, /* n_parallel */ 1)
                        .map_err(|e| ImatrixError::ForwardPassFailed {
                            chunk_index,
                            chunk_count,
                            detail: format!("HybridKvCache::new: {e:?}"),
                        })?;
                let collector = SharedCollector {
                    registry: Arc::clone(&registry),
                    n_experts,
                };
                let result: anyhow::Result<Vec<f32>> = with_collector(collector, || {
                    // ADR-040 Phase B4b (2026-05-24): imatrix calibration is
                    // single-seq tooling (allocates `HybridKvCache` with
                    // `n_parallel=1` above). Pass `SlotId(0)` to match the
                    // sole slot and preserve pre-B4b byte-identical behaviour.
                    qwen.model.forward_gpu_last_logits(
                        chunk.as_slice(),
                        &positions,
                        &mut kv_cache,
                        SlotId(0),
                    )
                });
                result.map_err(|e| ImatrixError::ForwardPassFailed {
                    chunk_index,
                    chunk_count,
                    detail: format!("{e:?}"),
                })?;
            }
        }
        _ => {
            return Err(ImatrixError::UnsupportedArchForDriver {
                arch: format!("{:?}", params.arch),
                supported: &["gemma4", "qwen35", "qwen35moe"],
            })
        }
    }

    // ---- 8. Pack into ImatrixData -------------------------------------
    let registry = Arc::try_unwrap(registry)
        .map_err(|_| ImatrixError::ForwardPassFailed {
            chunk_index: 0,
            chunk_count: 0,
            detail: "internal: registry Arc had outstanding clones at pack time (collector leak)"
                .to_string(),
        })?
        .into_inner()
        .expect("imatrix registry mutex poisoned");
    let loaded = super::gguf_loader::LoadedImatrix {
        source_path: format!("<computed:{}>", params.corpus.label),
        datasets: vec![params.corpus.label.clone()],
        chunk_count: chunk_count as u32,
        chunk_size: params.n_ctx,
        registry,
    };
    Ok(super::ImatrixData {
        loaded,
        provenance: super::ImatrixProvenance::Computed {
            corpus_label: params.corpus.label.clone(),
            n_ctx: params.n_ctx,
        },
    })
}
